"""Тесты маршрутизации всех веток try_handle() в src/commands/study.py.

Убеждаемся, что каждая команда действительно возвращается из try_handle,
а не является мёртвым кодом внутри другой функции.
"""
from __future__ import annotations

import subprocess
from unittest.mock import MagicMock, patch

import pytest


def _call_try_handle(text: str):
    """Вызывает study.try_handle с моками внешних зависимостей."""
    with patch("src.commands.study._run_study_script", return_value=("stdout_text", None)):
        with patch("src.commands.study.subprocess.Popen"):
            with patch("src.commands.study._get_schedule_markdown", return_value="sched"):
                with patch("src.commands.study._open_in_obsidian", return_value="opened"):
                    from src.commands.study import try_handle
                    return try_handle(text)


# ── Брифы ──

class TestBriefs:
    def test_brief_today(self):
        result = _call_try_handle("какие пары сегодня")
        assert result is not None
        assert result[2] == "brief"

    def test_brief_tomorrow(self):
        result = _call_try_handle("бриф завтра")
        assert result is not None
        assert result[2] == "brief"


# ── Долги ──

class TestDebts:
    def test_debts(self):
        result = _call_try_handle("мои долги")
        assert result is not None
        assert result[2] == "debts"


# ── Био-вопрос ──

class TestBioQuestion:
    def test_bio_question_returns_ipc_action(self):
        result = _call_try_handle("вопрос дня")
        assert result is not None
        response, action, phrase_key = result
        assert isinstance(action, tuple)
        assert action[0] == "__BIO_GUI_IPC__"
        assert phrase_key == "bio_question"


# ── Недельная рефлексия (была в мёртвом коде) ──

class TestWeeklyReflection:
    def test_weekly_reflection_reachable(self):
        """Подтверждаем, что ветка внутри try_handle(), а не в run_bio_gui_sync."""
        result = _call_try_handle("недельная рефлексия")
        assert result is not None
        response, action, phrase_key = result
        assert "Запускаю" in response
        assert action is None
        assert phrase_key == "thinking"


# ── Расписание в Obsidian (было в мёртвом коде) ──

class TestSchedule:
    def test_open_schedule_reachable(self):
        result = _call_try_handle("открой расписание")
        assert result is not None
        response, action, phrase_key = result
        assert response == "opened"
        assert phrase_key == "opening"


# ── Карточки (были в мёртвом коде) ──

class TestCards:
    def test_cards_reachable(self):
        result = _call_try_handle("повтори карточки")
        assert result is not None
        response, action, phrase_key = result
        assert "Запускаю" in response
        assert action is None
        assert phrase_key == "thinking"


# ── Неизвестная команда ──

class TestUnknown:
    def test_unknown_returns_none(self):
        result = _call_try_handle("полностью случайный текст 12345")
        assert result is None


# ── Проверка: ветки не находятся внутри run_bio_gui_sync ──

class TestStructureIntegrity:
    def test_run_bio_gui_sync_does_not_contain_weekly(self):
        """run_bio_gui_sync не должен содержать ветку недельной рефлексии."""
        import inspect
        from src.commands.study import run_bio_gui_sync
        source = inspect.getsource(run_bio_gui_sync)
        assert "недельная рефлексия" not in source

    def test_try_handle_contains_all_branches(self):
        """try_handle содержит все ветки."""
        import inspect
        from src.commands.study import try_handle
        source = inspect.getsource(try_handle)
        for phrase in [
            "какие пары сегодня",
            "мои долги",
            "вопрос дня",
            "недельная рефлексия",
            "открой расписание",
            "повтори карточки",
        ]:
            assert phrase in source, f"try_handle missing branch: {phrase}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])