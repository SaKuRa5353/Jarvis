"""Тесты обработки Vosk-сегментов в WakewordDetector.phrases().

Проверяем публичное поведение:
- AcceptWaveform() == True до завершения VAD-фразу не теряет текст.
- wakeword в раннем завершённом сегменте обнаруживается.
- Несколько сегментов и финального хвоста собираются в правильном порядке.
- Нет ложного дублирования сегментов.
"""

from __future__ import annotations

import json
import time
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest

from src.wakeword import WakewordDetector
from src.audio import Subscriber


class FakeSubscriber:
    """Подписка, отдающая заранее заготовленные numpy-кадры (int16)."""

    def __init__(self, frames: list[np.ndarray]):
        self._frames = frames
        self._idx = 0
        self._drained = False

    def check(self) -> None:
        pass

    def read(self, n_samples: int, timeout: float | None = None) -> np.ndarray:
        del n_samples, timeout
        if self._idx >= len(self._frames):
            raise TimeoutError("no frames")
        frame = self._frames[self._idx]
        self._idx += 1
        return frame

    def drain(self) -> None:
        self._drained = True


class FakeVAD:
    """VAD с заранее заданной последовательностью вероятностей."""

    def __init__(self, probs: list[float]):
        self._probs = probs
        self._idx = 0

    def reset(self) -> None:
        self._idx = 0

    def prob(self, frame_int16: np.ndarray) -> float:
        del frame_int16
        if self._idx < len(self._probs):
            p = self._probs[self._idx]
        else:
            p = self._probs[-1] if self._probs else 0.1
        self._idx += 1
        return p


class FakeRecognizer:
    """Фейковый KaldiRecognizer с эмуляцией семантики vosk 0.3.45.

    Args:
        completions: список (номер_вызова_AcceptWaveform, текст_сегмента).
            Нумерация вызовов начинается с 1.
        final_text: текст, который вернёт FinalResult().
    """

    def __init__(
        self,
        completions: list[tuple[int, str]],
        final_text: str = "",
    ) -> None:
        self._completions = {idx: text for idx, text in completions}
        self._final_text = final_text
        self._call_count = 0
        self.result_calls: list[int] = []
        self.final_called = False

    def SetWords(self, words: bool) -> None:
        del words

    def AcceptWaveform(self, data: bytes) -> int:
        del data
        self._call_count += 1
        return 1 if self._call_count in self._completions else 0

    def Result(self) -> str:
        self.result_calls.append(self._call_count)
        text = self._completions.get(self._call_count, "")
        return json.dumps({"text": text})

    def FinalResult(self) -> str:
        self.final_called = True
        return json.dumps({"text": self._final_text})

    def PartialResult(self) -> str:
        return json.dumps({"partial": ""})


def _make_frames(count: int, samples: int = 512) -> list[np.ndarray]:
    return [np.zeros(samples, dtype=np.int16) for _ in range(count)]


def _build_detector(
    frames: list[np.ndarray],
    vad_probs: list[float],
    recognizer: FakeRecognizer,
) -> WakewordDetector:
    det = WakewordDetector.__new__(WakewordDetector)
    det.sub = FakeSubscriber(frames)
    det.model = object()
    det.wake_words = ("джарвис", "jarvis")
    det.sample_rate = 16000
    det.vad = FakeVAD(vad_probs)
    det._new_recognizer = lambda: recognizer  # type: ignore[method-assign]
    return det


def _collect_one_phrase(det: WakewordDetector) -> list[str]:
    """Собирает ровно одну фразу из детектора, используя deadline."""
    # timeout=5.0 должен хватить на обработку наших тестовых фреймов
    texts = []
    for text in det.phrases(deadline=time.monotonic() + 5.0):
        texts.append(text)
        break  # одна фраза достаточно
    return texts


# ──────────────────────────────────────────────────────────────
# Сценарий А: AcceptWaveform() == True до конца VAD, wakeword внутри
# ──────────────────────────────────────────────────────────────

def test_wakeword_in_early_completed_segment():
    """Ранний завершённый Vosk-сегмент с wakeword не теряется."""
    speech_frames = 30
    silence_frames = 26
    frames = _make_frames(4 + speech_frames + silence_frames)
    vad_probs = [0.1] * 4 + [0.9] * speech_frames + [0.1] * silence_frames
    # Завершение сегмента на 8-м awake-кадре (глобальный вызов #12 = 4 pre + 8 awake)
    rec = FakeRecognizer(completions=[(12, "джарвис")], final_text="открой код")

    det = _build_detector(frames, vad_probs, rec)
    texts = _collect_one_phrase(det)

    assert texts == ["джарвис открой код"], f"got: {texts}"
    assert det.is_match(texts[0]) is True
    assert len(rec.result_calls) == 1
    assert rec.final_called is True


# ──────────────────────────────────────────────────────────────
# Сценарий Б: несколько завершённых сегментов + финальный хвост
# ──────────────────────────────────────────────────────────────

def test_multiple_completed_segments_and_tail():
    """Несколько AcceptWaveform()==True собираются в правильном порядке."""
    speech_frames = 50
    silence_frames = 26
    frames = _make_frames(4 + speech_frames + silence_frames)
    vad_probs = [0.1] * 4 + [0.9] * speech_frames + [0.1] * silence_frames
    rec = FakeRecognizer(
        completions=[(10, "джарвис"), (18, "как")],
        final_text="меня зовут",
    )

    det = _build_detector(frames, vad_probs, rec)
    texts = _collect_one_phrase(det)

    assert texts == ["джарвис как меня зовут"], f"got: {texts}"
    assert det.is_match(texts[0]) is True
    assert len(rec.result_calls) == 2
    assert rec.final_called is True


# ──────────────────────────────────────────────────────────────
# Сценарий В: нет промежуточных завершений — только FinalResult
# ──────────────────────────────────────────────────────────────

def test_no_intermediate_completions_only_final():
    """Регрессия: старый путь (только FinalResult) продолжает работать."""
    speech_frames = 20
    silence_frames = 26
    frames = _make_frames(4 + speech_frames + silence_frames)
    vad_probs = [0.1] * 4 + [0.9] * speech_frames + [0.1] * silence_frames
    rec = FakeRecognizer(completions=[], final_text="джарвис")

    det = _build_detector(frames, vad_probs, rec)
    texts = _collect_one_phrase(det)

    assert texts == ["джарвис"], f"got: {texts}"
    assert det.is_match(texts[0]) is True
    assert len(rec.result_calls) == 0
    assert rec.final_called is True


# ──────────────────────────────────────────────────────────────
# Сценарий Г: финальный хвост пуст, но ранний сегмент есть
# ──────────────────────────────────────────────────────────────

def test_final_tail_empty_early_segment_preserved():
    """Короткое 'Джарвис' — FinalResult пуст, но ранний сегмент сохранён."""
    speech_frames = 20
    silence_frames = 26
    frames = _make_frames(4 + speech_frames + silence_frames)
    vad_probs = [0.1] * 4 + [0.9] * speech_frames + [0.1] * silence_frames
    rec = FakeRecognizer(completions=[(12, "джарвис")], final_text="")

    det = _build_detector(frames, vad_probs, rec)
    texts = _collect_one_phrase(det)

    assert texts == ["джарвис"], f"got: {texts}"
    assert det.is_match(texts[0]) is True


# ──────────────────────────────────────────────────────────────
# Сценарий Д: end-to-end через wait_or_done (публичное API)
# ──────────────────────────────────────────────────────────────

def test_wait_or_done_detects_wake_in_early_segment():
    """wait_or_done находит wakeword в раннем сегменте."""
    speech_frames = 30
    silence_frames = 26
    frames = _make_frames(4 + speech_frames + silence_frames)
    vad_probs = [0.1] * 4 + [0.9] * speech_frames + [0.1] * silence_frames
    rec = FakeRecognizer(completions=[(12, "джарвис")], final_text="как дела")

    det = _build_detector(frames, vad_probs, rec)
    interrupted = det.wait_or_done(lambda: False, timeout=10.0)
    assert interrupted is True


# ──────────────────────────────────────────────────────────────
# Сценарий Е: pre-roll тоже обрабатывает AcceptWaveform()==True
# ──────────────────────────────────────────────────────────────

def test_pre_roll_accept_waveform_handled():
    """Если pre-roll уже завершил сегмент — он учитывается."""
    frames = _make_frames(12 + 20 + 26)
    vad_probs = [0.1] * 12 + [0.9] * 20 + [0.1] * 26
    rec = FakeRecognizer(completions=[(3, "джарвис")], final_text="")

    det = _build_detector(frames, vad_probs, rec)
    texts = _collect_one_phrase(det)

    assert texts == ["джарвис"], f"got: {texts}"
    assert det.is_match(texts[0]) is True