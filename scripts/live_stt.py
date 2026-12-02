#!/usr/bin/env python3
"""Live-сравнение STT: Vosk и Faster-Whisper.

Автономный инструмент: говорите в микрофон и смотрите распознанный текст
в терминале. За один запуск работает ровно один backend, поэтому движки
не конкурируют за CPU и микрофон.

  vosk    — настоящий потоковый движок: частичный результат (partial)
            обновляется по ходу речи, финальная фраза выдаётся после паузы.
  faster  — НЕ нативный стриминг. Faster-Whisper повторно распознаёт
            накопленное аудио скользящего окна не чаще раза в
            --update-interval секунд; такой текст помечается как
            «предварительный» и может меняться. После паузы в речи
            выдаётся финальный текст по всей фразе.

Микрофон открывается через тот же `src.audio.Microphone`, что и Jarvis, и
выбирается по конфигурации JARVIS_DEVICE_NAME / JARVIS_HOSTAPI /
JARVIS_DEVICE (.env, config.py); индекс устройства здесь не задан.
LLM, TTS и обработка команд не запускаются, распознанный текст ничего не
выполняет. Записи и транскрипты не сохраняются и не логируются.
Faster-Whisper берётся только из существующей локальной папки модели:
сеть и автоматическая загрузка запрещены. Остановка — Ctrl-C.

Примеры:
    python scripts/live_stt.py --backend vosk
    python scripts/live_stt.py --backend faster --model /путь/к/локальной/модели
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

# Запуск как `python scripts/live_stt.py`: корень проекта должен быть в sys.path.
_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from config import SAMPLE_RATE, VAD_FRAME, VAD_SPEECH_THRESHOLD  # noqa: E402

# Значения по умолчанию, безопасные для CPU i7-7700HQ.
DEFAULT_UPDATE_INTERVAL_SEC = 2.0
DEFAULT_WINDOW_SIZE_SEC = 5.0
DEFAULT_FINAL_DELAY_SEC = 1.0

# Не распознаём окна короче этого (Whisper на обрывках шумит).
MIN_AUDIO_SEC = 0.5
# Сколько тишины перед началом речи сохраняем, чтобы не срезать начало фразы.
PREROLL_SEC = 0.3
# Предел длины одной фразы в буфере (защита памяти при бесконечной речи).
MAX_UTTERANCE_SEC = 60.0
# Размер блока чтения для Vosk (100 мс).
VOSK_CHUNK = SAMPLE_RATE // 10

_CLEAR_EOL = "\033[K"


def _positive(value: str) -> float:
    number = float(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("значение должно быть больше нуля")
    return number


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--backend",
        required=True,
        choices=["vosk", "faster"],
        help="Движок распознавания: vosk (стриминг) или faster (повторное "
        "распознавание накопленного аудио, не нативный стриминг).",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help=(
            "(faster) Путь к УЖЕ СУЩЕСТВУЮЩЕЙ локальной папке модели "
            "Faster-Whisper (с model.bin). Обязателен для faster; "
            "автоматическая загрузка запрещена."
        ),
    )
    parser.add_argument(
        "--update-interval",
        type=_positive,
        default=DEFAULT_UPDATE_INTERVAL_SEC,
        metavar="SEC",
        help=(
            "(faster) Минимальный интервал между повторными распознаваниями "
            f"окна, сек. По умолчанию {DEFAULT_UPDATE_INTERVAL_SEC}."
        ),
    )
    parser.add_argument(
        "--window-size",
        type=_positive,
        default=DEFAULT_WINDOW_SIZE_SEC,
        metavar="SEC",
        help=(
            "(faster) Длина скользящего окна для предварительного текста, "
            f"сек. По умолчанию {DEFAULT_WINDOW_SIZE_SEC}."
        ),
    )
    parser.add_argument(
        "--final-delay",
        type=_positive,
        default=DEFAULT_FINAL_DELAY_SEC,
        metavar="SEC",
        help=(
            "(faster) Пауза тишины после речи перед финальным результатом, "
            f"сек. По умолчанию {DEFAULT_FINAL_DELAY_SEC}. "
            "Vosk определяет конец фразы собственным детектором."
        ),
    )
    args = parser.parse_args(argv)
    # Проверка до любых попыток открыть микрофон или загрузить модель.
    if args.backend == "faster" and args.model is None:
        parser.error(
            "для --backend faster обязателен --model <путь к существующей "
            "локальной папке модели>"
        )
    return args


def _check_model_dir(model_path: Path) -> None:
    """Проверяет локальную модель Faster-Whisper. Ничего не скачивает."""
    if not model_path.is_dir():
        raise FileNotFoundError(
            f"Папка модели Faster-Whisper не найдена: {model_path}. "
            "Скрипт ничего не загружает из сети: подготовьте модель заранее "
            "и укажите путь к ней через --model."
        )
    if not (model_path / "model.bin").is_file():
        raise FileNotFoundError(
            f"В {model_path} нет model.bin — это не папка модели "
            "Faster-Whisper (формат CTranslate2)."
        )


# ─── Vosk ───────────────────────────────────────────────────────────────────


def _vosk_text(raw_json: str, key: str) -> str:
    try:
        return str(json.loads(raw_json).get(key, "")).strip()
    except (ValueError, AttributeError):
        return ""


class VoskStreamer:
    """Потоковый распознаватель Vosk.

    ``accept`` возвращает True, когда Vosk сам определил конец фразы; тогда
    ``result_text`` отдаёт финальный текст. Пока фраза идёт, актуален
    ``partial_text``."""

    def __init__(self, sample_rate: int = SAMPLE_RATE, model: Any = None) -> None:
        self.sample_rate = sample_rate
        try:
            from vosk import KaldiRecognizer
        except ModuleNotFoundError as exc:
            if exc.name != "vosk":
                raise
            raise RuntimeError("backend vosk недоступен: установите зависимость vosk") from exc
        if model is None:
            from src.vosk_model import get_vosk_model

            model = get_vosk_model()
        self._rec = KaldiRecognizer(model, self.sample_rate)

    def accept(self, chunk: bytes) -> bool:
        """Кормит сырым PCM int16 моно; True — фраза закончилась."""
        return bool(self._rec.AcceptWaveform(chunk))

    def partial_text(self) -> str:
        return _vosk_text(self._rec.PartialResult(), "partial")

    def result_text(self) -> str:
        """Финальный текст завершённой фразы (после accept() == True)."""
        return _vosk_text(self._rec.Result(), "text")

    def flush_text(self) -> str:
        """Принудительно завершает текущую фразу (при остановке)."""
        return _vosk_text(self._rec.FinalResult(), "text")


# ─── Faster-Whisper ─────────────────────────────────────────────────────────


class FasterWindower:
    """Повторное распознавание накопленного аудио (не нативный стриминг).

    ``recognize_lagged`` не чаще раза в ``update_interval_sec`` распознаёт
    последние ``window_size_sec`` секунд и возвращает предварительный текст;
    в промежутках возвращает ``None``. ``transcribe`` — полное распознавание
    без ограничения по интервалу (для финального текста)."""

    def __init__(
        self,
        model_path: Path,
        sample_rate: int = SAMPLE_RATE,
        *,
        update_interval_sec: float = DEFAULT_UPDATE_INTERVAL_SEC,
        window_size_sec: float = DEFAULT_WINDOW_SIZE_SEC,
    ) -> None:
        _check_model_dir(model_path)
        try:
            from faster_whisper import WhisperModel
        except ModuleNotFoundError as exc:
            if exc.name != "faster_whisper":
                raise
            raise RuntimeError(
                "backend faster недоступен: установите зависимость "
                "pip install faster-whisper"
            ) from exc

        # local_files_only: даже при странной структуре папки не ходим в сеть.
        self._model = WhisperModel(
            str(model_path),
            device="cpu",
            compute_type="int8",
            local_files_only=True,
        )
        self._sample_rate = sample_rate
        self._update_interval = update_interval_sec
        self._window_size = window_size_sec
        self._last_recognize_time: float | None = None

    def reset(self, now: float) -> None:
        """Начинает отсчёт интервала заново (начало новой фразы)."""
        self._last_recognize_time = now

    def transcribe(self, chunks: list[np.ndarray], *, beam_size: int = 5) -> str:
        """Распознаёт переданные блоки int16 целиком. Пустой результат — ''."""
        if not chunks:
            return ""
        audio = np.concatenate(chunks).astype(np.float32) / 32768.0
        segments, _info = self._model.transcribe(
            audio,
            language="ru",
            beam_size=beam_size,
            condition_on_previous_text=False,
        )
        return " ".join(s.text.strip() for s in segments if s.text.strip())

    def recognize_lagged(self, chunks: list[np.ndarray], now: float) -> str | None:
        """Предварительный текст последнего окна или ``None``.

        ``None`` — интервал ещё не прошёл, аудио слишком мало либо текста
        нет. Первый вызов лишь запускает отсчёт интервала."""
        if self._last_recognize_time is None:
            self._last_recognize_time = now
            return None
        if now - self._last_recognize_time < self._update_interval:
            return None

        total = sum(len(c) for c in chunks)
        if total < MIN_AUDIO_SEC * self._sample_rate:
            return None

        need = int(self._window_size * self._sample_rate)
        window: list[np.ndarray] = []
        acc = 0
        for chunk in reversed(chunks):
            window.append(chunk)
            acc += len(chunk)
            if acc >= need:
                break
        window.reverse()

        self._last_recognize_time = now
        # Для предварительного текста берём быстрый жадный проход.
        return self.transcribe(window, beam_size=1) or None


# ─── Циклы распознавания ────────────────────────────────────────────────────


def _show_interim(label: str, text: str) -> None:
    print(f"\r{_CLEAR_EOL}[{label}] {text}", end="", flush=True)


def _show_final(label: str, text: str) -> None:
    print(f"\r{_CLEAR_EOL}[{label}] {text}", flush=True)


def run_vosk(
    sub: Any,
    streamer: VoskStreamer,
    should_stop: Callable[[], bool] = lambda: False,
) -> None:
    """Читает микрофон, показывает partial и финальные фразы Vosk.

    Цикл завершается, когда ``should_stop()`` вернёт True (или по Ctrl-C
    снаружи). Таймаут чтения не вечный: при каждом таймауте проверяется,
    жив ли поток микрофона."""
    last_partial = ""
    while not should_stop():
        try:
            chunk = sub.read(VOSK_CHUNK, timeout=0.5)
        except TimeoutError:
            sub.check()
            continue

        if streamer.accept(chunk.tobytes()):
            text = streamer.result_text()
            last_partial = ""
            if text:
                _show_final("vosk финал          ", text)
        else:
            partial = streamer.partial_text()
            if partial and partial != last_partial:
                last_partial = partial
                _show_interim("vosk промежуточный ", partial)

    tail = streamer.flush_text()
    if tail:
        _show_final("vosk финал          ", tail)


def run_faster(
    sub: Any,
    windower: FasterWindower,
    vad_prob: Callable[[np.ndarray], float],
    final_delay_sec: float,
    should_stop: Callable[[], bool] = lambda: False,
    clock: Callable[[], float] = time.monotonic,
) -> None:
    """Предварительный текст по ходу речи и финальный — после паузы."""
    delay_frames = max(1, int(final_delay_sec * SAMPLE_RATE / VAD_FRAME))
    preroll_frames = max(1, int(PREROLL_SEC * SAMPLE_RATE / VAD_FRAME))
    max_frames = int(MAX_UTTERANCE_SEC * SAMPLE_RATE / VAD_FRAME)

    buffer: list[np.ndarray] = []
    speaking = False
    silence_frames = 0
    last_prelim = ""

    while not should_stop():
        try:
            chunk = sub.read(VAD_FRAME, timeout=0.5)
        except TimeoutError:
            sub.check()
            continue

        buffer.append(chunk)
        is_speech = vad_prob(chunk) > VAD_SPEECH_THRESHOLD

        if not speaking:
            if not is_speech:
                del buffer[:-preroll_frames]  # храним только короткий preroll
                continue
            speaking = True
            silence_frames = 0
            windower.reset(clock())
        elif is_speech:
            silence_frames = 0
        else:
            silence_frames += 1

        if len(buffer) > max_frames:
            del buffer[: len(buffer) - max_frames]

        if silence_frames >= delay_frames:
            final = windower.transcribe(buffer)
            if final:
                _show_final("faster финал        ", final)
            else:
                print(f"\r{_CLEAR_EOL}", end="", flush=True)
            buffer.clear()
            speaking = False
            silence_frames = 0
            last_prelim = ""
            continue

        prelim = windower.recognize_lagged(buffer, clock())
        if prelim and prelim != last_prelim:
            last_prelim = prelim
            _show_interim("faster предварит. ", prelim)


# ─── main ───────────────────────────────────────────────────────────────────


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)  # некорректные аргументы завершают процесс с кодом 2

    # 1. Загружаем движок до открытия микрофона: загрузка модели долгая,
    #    а микрофон не должен копить аудио, пока мы ждём.
    try:
        if args.backend == "faster":
            windower = FasterWindower(
                args.model,
                SAMPLE_RATE,
                update_interval_sec=args.update_interval,
                window_size_sec=args.window_size,
            )
        else:
            streamer = VoskStreamer(SAMPLE_RATE)
    except (FileNotFoundError, RuntimeError, OSError) as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 2 if isinstance(exc, FileNotFoundError) else 1

    vad_prob: Callable[[np.ndarray], float] | None = None
    if args.backend == "faster":
        try:
            from src.silero_vad import SileroVAD

            vad_prob = SileroVAD(SAMPLE_RATE).prob
        except (RuntimeError, OSError) as exc:
            print(f"Не удалось загрузить VAD: {exc}", file=sys.stderr)
            return 1

    # 2. Микрофон — по конфигурации Jarvis, без жёстко заданного индекса.
    from src.audio import Microphone

    mic = Microphone()
    try:
        mic.start()
    except Exception as exc:
        print(f"Не удалось открыть микрофон: {exc}", file=sys.stderr)
        return 1
    sub = mic.subscribe()

    print(f"Backend: {args.backend}. Микрофон: device={mic.device}. Говорите, Ctrl-C — выход.")
    if args.backend == "faster":
        print(
            "Faster-Whisper не стримит: окно распознаётся повторно раз в "
            f"{args.update_interval:g} с (текст «предварит.» может меняться), "
            "финал — после паузы."
        )
    try:
        if args.backend == "vosk":
            run_vosk(sub, streamer)
        else:
            assert vad_prob is not None
            run_faster(sub, windower, vad_prob, args.final_delay)
    except KeyboardInterrupt:
        print("\nОстановлено пользователем.")
    finally:
        sub.close()
        mic.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
