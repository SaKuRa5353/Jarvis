"""Wakeword 'Джарвис' через Vosk с VAD-гейтом.

В тишине крутится только дешёвый Silero VAD (~0.3% CPU). Тяжёлый
KaldiRecognizer включается на речь и получает pre-roll (~0.4 сек
предыдущих кадров), чтобы первое слово не обрезалось.
"""

import os
import time
from collections import deque
from collections.abc import Callable, Iterator
from typing import Any

from config import (
    SAMPLE_RATE,
    VAD_FRAME,
    VAD_MIN_SILENCE_SEC,
    VAD_SPEECH_THRESHOLD,
    WAKE_WORDS,
    WW_MAX_UTTERANCE_SEC,
    WW_PREROLL_SEC,
)
from src.audio import Subscriber
from src.logger import get_logger
from src.silero_vad import SileroVAD
from src.vosk_model import get_vosk_model, text_of

logger = get_logger("wakeword")

# Включается переменной окружения JARVIS_WAKE_DEBUG=1
_WAKE_DEBUG = os.getenv("JARVIS_WAKE_DEBUG") == "1"


def _wake_debug(msg: str) -> None:
    """Вывод диагностики wakeword при JARVIS_WAKE_DEBUG=1."""
    if _WAKE_DEBUG:
        logger.info("[WAKE-DEBUG] %s", msg)


class WakewordDetector:
    """Слушает подписку микрофона и ловит обращение 'Джарвис'."""

    def __init__(
        self,
        sub: Subscriber,
        model: Any | None = None,
        wake_words: tuple[str, ...] = WAKE_WORDS,
        sample_rate: int = SAMPLE_RATE,
    ) -> None:
        self.sub = sub
        self.model = model or get_vosk_model()
        self.wake_words = wake_words
        self.sample_rate = sample_rate
        self.vad = SileroVAD(sample_rate)

    def is_match(self, text: str) -> bool:
        return any(word in text for word in self.wake_words)

    def _new_recognizer(self):
        try:
            from vosk import KaldiRecognizer
        except ModuleNotFoundError as exc:
            if exc.name != "vosk":
                raise
            raise RuntimeError("Для wakeword установите зависимость vosk") from exc
        rec = KaldiRecognizer(self.model, self.sample_rate)
        rec.SetWords(True)
        return rec

    # ──────────────────── VAD-ГЕЙТ ────────────────────

    def phrases(
        self,
        should_stop: Callable[[], bool] | None = None,
        deadline: float | None = None,
    ) -> Iterator[str]:
        """Генератор текста каждой произнесённой фразы.

        Тишину считает только Silero VAD. Как только prob > порога —
        включаем KaldiRecognizer, скармливаем ему pre-roll и дальше все
        кадры. После VAD_MIN_SILENCE_SEC тишины — FinalResult и yield.

        Важно: Vosk внутри себя (Kaldi endpoint detector) может завершить
        сегмент раньше, чем внешний VAD. Если AcceptWaveform() вернул True,
        завершённый сегмент нужно забрать через Result() и сохранить до
        конца фразы, иначе он потеряется.
        """
        frame = VAD_FRAME
        sps = self.sample_rate / frame  # кадров в секунду
        pre_roll_max = max(1, round(WW_PREROLL_SEC * sps))
        min_silence = max(1, round(VAD_MIN_SILENCE_SEC * sps))
        max_frames = round(WW_MAX_UTTERANCE_SEC * sps)

        self.vad.reset()
        pre_roll: deque[bytes] = deque(maxlen=pre_roll_max)
        rec = None
        silence = 0
        frames = 0

        # Собранные текстовые сегменты внутри одной VAD-фразы:
        # завершённые через AcceptWaveform()==True + финальный хвост.
        segments: list[str] = []

        # Диагностика текущей фразы
        phrase_recognizers_created = 0
        phrase_frames_checked = 0
        phrase_frames_above = 0
        phrase_max_prob = 0.0
        phrase_accept_true = 0
        phrase_result_calls = 0

        while True:
            if should_stop is not None and should_stop():
                return
            if deadline is not None and time.monotonic() > deadline:
                return

            self.sub.check()
            try:
                chunk = self.sub.read(frame, timeout=0.5)
            except TimeoutError:
                continue

            audio = chunk.tobytes()
            prob = self.vad.prob(chunk)

            if rec is None:
                # ── Спящий режим: только VAD ──
                pre_roll.append(audio)
                if prob > VAD_SPEECH_THRESHOLD:
                    _wake_debug(
                        f"VAD start speech: prob={prob:.3f} > {VAD_SPEECH_THRESHOLD} "
                        f"(pre_roll_frames={len(pre_roll)})"
                    )
                    rec = self._new_recognizer()
                    phrase_recognizers_created += 1
                    segments = []
                    for old in pre_roll:
                        if rec.AcceptWaveform(old):
                            result_text = text_of(rec.Result())
                            phrase_result_calls += 1
                            phrase_accept_true += 1
                            is_wake = any(w in result_text for w in self.wake_words)
                            _wake_debug(
                                f"pre-roll Result(): len={len(result_text)} "
                                f"wakeword={is_wake}"
                            )
                            segments.append(result_text)
                    pre_roll.clear()
                    silence = 0
                    frames = 0

                    # Сброс счётчиков фразы
                    phrase_frames_checked = 0
                    phrase_frames_above = 0
                    phrase_max_prob = 0.0
                    phrase_accept_true = 0
                    phrase_result_calls = 0
                continue

            # ── Бодрствующий режим: VAD + Vosk ──
            phrase_frames_checked += 1
            if prob > phrase_max_prob:
                phrase_max_prob = prob
            if prob > VAD_SPEECH_THRESHOLD:
                phrase_frames_above += 1

            if rec.AcceptWaveform(audio):
                phrase_accept_true += 1
                result_text = text_of(rec.Result())
                phrase_result_calls += 1
                is_wake = any(w in result_text for w in self.wake_words)
                _wake_debug(
                    f"Result(): len={len(result_text)} wakeword={is_wake}"
                )
                segments.append(result_text)

            frames += 1
            if prob > VAD_SPEECH_THRESHOLD:
                silence = 0
            else:
                silence += 1

            if silence >= min_silence or frames >= max_frames:
                final_text = text_of(rec.FinalResult())
                phrase_result_calls += 1
                is_wake = any(w in final_text for w in self.wake_words)
                _wake_debug(
                    f"FinalResult(): len={len(final_text)} wakeword={is_wake}"
                )
                segments.append(final_text)
                rec = None
                text = " ".join(part for part in segments if part).strip()
                _wake_debug(
                    f"phrase end: frames_checked={phrase_frames_checked} "
                    f"frames_above={phrase_frames_above} "
                    f"max_prob={phrase_max_prob:.3f} "
                    f"recognizers={phrase_recognizers_created} "
                    f"accept_true={phrase_accept_true} "
                    f"result_calls={phrase_result_calls} "
                    f"final_len={len(text)} "
                    f"wakeword={any(w in text for w in self.wake_words) if text else False}"
                )
                if text:
                    yield text
                segments = []

    # ──────────────────── ПУБЛИЧНОЕ ────────────────────

    def wait(self) -> str:
        """Блокирующе ждёт wakeword. Возвращает распознанную фразу целиком."""
        logger.info("💤 Жду 'Джарвис'...")
        self.sub.drain()

        for text in self.phrases():
            logger.debug("Vosk услышал: %s", text)
            if self.is_match(text):
                logger.info("🎯 Услышал wakeword")
                logger.debug("🎯 Распознанный текст wakeword: %s", text)
                return text

        return ""  # недостижимо: без should_stop/deadline генератор вечен

    def strip_wakeword(self, text: str) -> str:
        """Убирает wakeword из фразы, возвращает хвост команды."""
        t = text.lower()
        for ww in self.wake_words:
            t = t.replace(ww, "").strip()
        return t

    def wait_or_done(
        self,
        is_done: Callable[[], bool],
        timeout: float = 30.0,
    ) -> bool:
        """Слушает микрофон до timeout секунд.

        Возвращает:
            True  — услышал wakeword (нужно прервать операцию)
            False — is_done() стал True (операция завершилась сама)
        """
        self.sub.drain()
        deadline = time.monotonic() + timeout

        for text in self.phrases(should_stop=is_done, deadline=deadline):
            if self.is_match(text):
                logger.info("🛑 Прерывание по wakeword")
                logger.debug("🛑 Распознанный текст прерывания: %s", text)
                return True

        return False