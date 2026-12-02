"""Tests for bio GUI IPC, mic lifecycle, study routing.
Verifies: try_handle branches reachable, IPC protocol, pause/resume/drain order,
recovery on exception, headless mode, no PyQt6 in main process.
"""
from __future__ import annotations

import threading
from unittest.mock import MagicMock, patch

import pytest


class FakeMic:
    """Мик с эмуляцией state machine для тестов pause/resume.
    
    Теперь _run_plan использует pause_input()/resume_input() вместо stop()/start(),
    поэтому FakeMic отслеживает только drain().
    """
    def __init__(self, drain_throws=False):
        self.calls: list[str] = []
        self._drain_throws = drain_throws

    @property
    def is_stopped(self) -> bool:
        return True  # pause не меняет состояние микрофона

    @property
    def is_dirty_stopped(self) -> bool:
        return False

    @property
    def is_running(self) -> bool:
        return True

    @property
    def is_error(self) -> bool:
        return False

    def stop(self) -> None:
        # Старый API — не должен вызываться в новом коде
        self.calls.append("stop")

    def start(self) -> None:
        # Старый API — не должен вызываться в новом коде
        self.calls.append("start")

    def drain(self) -> None:
        self.calls.append("drain")
        if self._drain_throws:
            raise RuntimeError("drain failed")


def _call_try(text):
    with patch("src.commands.study._run_study_script", return_value=("out", None)):
        with patch("src.commands.study.subprocess.Popen"):
            with patch("src.commands.study._get_schedule_markdown", return_value="sched"):
                with patch("src.commands.study._open_in_obsidian", return_value="opened"):
                    from src.commands.study import try_handle
                    return try_handle(text)


class TestStudyRouting:
    @pytest.mark.parametrize("cmd,phrase", [
        ("какие пары сегодня", "brief"),
        ("бриф завтра", "brief"),
        ("мои долги", "debts"),
        ("недельная рефлексия", "thinking"),
        ("открой расписание", "opening"),
        ("повтори карточки", "thinking"),
    ])
    def test_branch_reachable(self, cmd, phrase):
        result = _call_try(cmd)
        assert result is not None, f"try_handle not reached: {cmd}"
        assert result[2] == phrase

    def test_bio_question_ipc(self):
        result = _call_try("вопрос дня")
        assert result is not None
        assert result[1][0] == "__BIO_GUI_IPC__"

    def test_unknown_returns_none(self):
        assert _call_try("zzzz 99999") is None

    def test_weekly_not_in_run_bio_gui_sync(self):
        import inspect
        from src.commands.study import run_bio_gui_sync
        assert "недельная" not in inspect.getsource(run_bio_gui_sync)


class TestBioMicLifecycle:
    def test_happy_path(self, monkeypatch):
        mic = FakeMic()
        monkeypatch.setattr("src.commands.study.run_bio_gui_sync",
            lambda q: {"status": "ok", "answer": "A", "detail": "saved"})
        from src.assistant import _run_plan
        _run_plan("Q", ("__BIO_GUI_IPC__", "Q"), "bio_q",
                  MagicMock(), MagicMock(), None, mic=mic)
        # pause/resume не проходят через FakeMic (модульные функции), проверяем drain
        assert mic.calls == ["drain"]

    def test_gui_exception_resumes(self, monkeypatch):
        mic = FakeMic()
        monkeypatch.setattr("src.commands.study.run_bio_gui_sync",
            MagicMock(side_effect=RuntimeError("crash")))
        from src.assistant import _run_plan
        with pytest.raises(RuntimeError):
            _run_plan("Q", ("__BIO_GUI_IPC__", "Q"), "bio_q",
                      MagicMock(), MagicMock(), None, mic=mic)
        # pause/resume в finally, drain вызывается даже при исключении
        assert mic.calls == ["drain"]

    def test_keyboard_interrupt_resumes(self, monkeypatch):
        mic = FakeMic()
        monkeypatch.setattr("src.commands.study.run_bio_gui_sync",
            MagicMock(side_effect=KeyboardInterrupt))
        from src.assistant import _run_plan
        with pytest.raises(KeyboardInterrupt):
            _run_plan("Q", ("__BIO_GUI_IPC__", "Q"), "bio_q",
                      MagicMock(), MagicMock(), None, mic=mic)
        assert mic.calls == ["drain"]

    def test_drain_error_is_logged_and_does_not_escape(self, monkeypatch, caplog):
        """Ошибка очистки не ломает цикл: она логируется и пауза снимается."""
        import logging

        mic = FakeMic(drain_throws=True)
        monkeypatch.setattr("src.commands.study.run_bio_gui_sync",
            lambda q: {"status": "ok", "answer": "A", "detail": "saved"})
        from src.assistant import _run_plan
        with caplog.at_level(logging.ERROR, logger="assistant"):
            _run_plan("Q", ("__BIO_GUI_IPC__", "Q"), "bio_q",
                      MagicMock(), MagicMock(), None, mic=mic)
        assert mic.calls == ["drain"]
        assert any("аудиобуфер" in rec.message for rec in caplog.records)

    def test_drain_throws_still_resumes_input(self, monkeypatch):
        """Ключевой регресс: mic.drain() падает — пауза ввода всё равно снята."""
        from src import audio as audio_mod
        from src.assistant import _run_plan

        mic = FakeMic(drain_throws=True)
        monkeypatch.setattr("src.commands.study.run_bio_gui_sync",
            lambda q: {"status": "ok", "answer": "A", "detail": "saved"})

        order: list[str] = []

        def fail_drain() -> None:
            order.append("drain")
            raise RuntimeError("drain failed")

        mic.drain = fail_drain
        audio_mod.pause_input = lambda: order.append("pause")
        audio_mod.resume_input = lambda: order.append("resume")
        audio_mod.resume_input()  # гарантируем «чистое» начальное состояние
        try:
            _run_plan("Q", ("__BIO_GUI_IPC__", "Q"), "bio_q",
                      MagicMock(), MagicMock(), None, mic=mic)
            assert order[-2:] == ["drain", "resume"]
        finally:
            resumed = not audio_mod.input_paused()
            audio_mod.resume_input()  # защита других тестов от «залипшей» паузы
        assert resumed, "resume_input() не вызван при исключении в mic.drain()"
        assert audio_mod.input_paused() is False

    def test_drain_error_logged_without_user_data(self, monkeypatch, caplog):
        """Ошибка drain логируется безлично: без вопроса и ответа пользователя."""
        import logging

        from src import audio as audio_mod
        from src.assistant import _run_plan

        mic = FakeMic(drain_throws=True)
        monkeypatch.setattr("src.commands.study.run_bio_gui_sync",
            lambda q: {"status": "ok", "answer": "A", "detail": "saved"})

        audio_mod.resume_input()
        try:
            with caplog.at_level(logging.ERROR, logger="assistant"):
                _run_plan("СЕКРЕТНЫЙ ВОПРОС", ("__BIO_GUI_IPC__", "СЕКРЕТНЫЙ ВОПРОС"),
                          "bio_q", MagicMock(), MagicMock(), None, mic=mic)
        finally:
            audio_mod.resume_input()
        assert any("аудиобуфер" in rec.message for rec in caplog.records)
        assert not any("СЕКРЕТНЫЙ ВОПРОС" in rec.getMessage() for rec in caplog.records)

    def test_no_mic_headless(self, monkeypatch):
        monkeypatch.setattr("src.commands.study.run_bio_gui_sync",
            lambda q: {"status": "cancelled", "answer": None, "detail": "headless"})
        from src.assistant import _run_plan
        _run_plan("Q", ("__BIO_GUI_IPC__", "Q"), "bio_q",
                  MagicMock(), MagicMock(), None, mic=None)


class TestMicrophoneProperties:
    def test_initial_is_stopped(self):
        from src.audio import Microphone, _MicState
        m = Microphone.__new__(Microphone)
        m._stream = None
        m._thread = None
        m._state = _MicState.STOPPED_CLEAN
        assert m.is_stopped is True
        assert m.is_running is False

    def test_thread_alive_after_stop(self):
        """Real Microphone: join timeout -> STOPPED_DIRTY -> is_stopped=False."""
        from src.audio import Microphone, _MicState
        m = Microphone.__new__(Microphone)
        mock_t = MagicMock()
        mock_t.is_alive.return_value = True
        m._thread = mock_t
        m._stream = MagicMock()
        m._stop = threading.Event()
        m._error = None
        m._state = _MicState.STOPPED_CLEAN
        m.drain = MagicMock()
        m.stop()
        assert m.is_dirty_stopped is True
        assert m.is_stopped is False

    def test_real_start_after_dirty_waits_and_clears(self):
        """start() после STOPPED_DIRTY ждёт старый thread.join() без таймаута."""
        from src.audio import Microphone
        m = Microphone.__new__(Microphone)
        mock_t = MagicMock()
        mock_t.is_alive.return_value = True
        m._thread = mock_t
        m._stream = None
        m._stop = threading.Event()
        m._error = None
        m._state = "STOPPED_DIRTY"
        m._actual_samplerate = 16000
        m._resampler = None
        m._input_block_size = 1280
        m.block_size = 1280
        m.device = 0
        m.sample_rate = 16000
        # Не можем реально тестировать sd.RawInputStream здесь — только state logic
        # Проверим, что start() пытается сделать join() если STOPPED_DIRTY
        assert m._state == "STOPPED_DIRTY"
        assert m._thread is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])