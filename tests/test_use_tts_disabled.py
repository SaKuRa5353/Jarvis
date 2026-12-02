"""Безопасные тесты полного отключения TTS."""
from __future__ import annotations

import threading

import pytest

from src import assistant


@pytest.fixture()
def disabled(monkeypatch):
    import src.tts as legacy
    import src.tts_piper as piper

    def fail(*_args, **_kwargs):
        pytest.fail("TTS вызван при USE_TTS=0")

    for name in ("_synthesize", "_play_file", "_play_now", "_get_voice"):
        monkeypatch.setattr(legacy, name, fail)
    for name in ("_legacy_speak", "_legacy_speak_phrase", "_legacy_stop_speaking", "_run_piper", "_play_wav"):
        monkeypatch.setattr(piper, name, fail)
    monkeypatch.setattr(assistant, "USE_TTS", False)
    monkeypatch.setattr(legacy, "USE_TTS", False)
    monkeypatch.setattr(piper, "USE_TTS", False)
    return legacy, piper


@pytest.fixture()
def enabled(monkeypatch):
    import src.tts as legacy
    import src.tts_piper as piper

    monkeypatch.setattr(legacy, "USE_TTS", True)
    monkeypatch.setattr(piper, "USE_TTS", True)
    return legacy, piper


def test_piper_and_legacy_text_paths_are_silent(disabled, monkeypatch):
    legacy, piper = disabled
    called: list[object] = []
    monkeypatch.setattr(legacy, "_synthesize", lambda *a, **k: called.append("synth"))
    monkeypatch.setattr(legacy, "_play_file", lambda *a, **k: called.append("play"))
    monkeypatch.setattr(piper._tts_queue, "put", lambda item: called.append("queue"))

    piper.speak("текст", callback=lambda ok: called.append("callback"))
    legacy.speak("текст")

    assert called == []


def test_phrase_paths_are_silent(disabled, monkeypatch):
    legacy, piper = disabled
    called: list[object] = []
    assert piper.speak_phrase("welcome") is None
    assert legacy.speak_phrase("welcome") is False
    assert called == []


def test_stop_and_sentence_speaker_are_noops(disabled, monkeypatch):
    legacy, piper = disabled
    called: list[object] = []
    piper.stop_speaking()
    speaker = legacy.SentenceSpeaker()
    assert speaker._player is None
    speaker.feed("Длинный ответ. Ещё предложение.")
    speaker.finish()
    speaker.stop()

    assert speaker.started() is False
    assert called == []


def test_interrupt_paths_do_not_wait_when_disabled(disabled, monkeypatch):
    _legacy, piper = disabled
    monkeypatch.setattr(piper, "speak", lambda *a, **k: None)
    detector = threading.Event()
    detector.wait_or_done = lambda *a, **k: pytest.fail("ожидание TTS при USE_TTS=0")
    detector.sub = type("Sub", (), {"drain": staticmethod(lambda: pytest.fail("drain"))})()

    assistant._speak_with_interrupt(detector, "текст")
    assistant._speak_no_interrupt(detector, "текст")


def test_enabled_piper_path_remains_available(enabled, monkeypatch):
    _legacy, piper = enabled
    def callback(_ok: bool) -> None:
        return None
    monkeypatch.setattr(piper, "_run_piper", lambda _job: pytest.fail("синтез в тесте"))
    monkeypatch.setattr(piper, "_play_wav", lambda _job: pytest.fail("воспроизведение в тесте"))
    piper.speak("привет", callback=callback)
    assert piper._tts_queue.get_nowait() == ("привет", callback)
    assert piper._tts_queue.empty()
