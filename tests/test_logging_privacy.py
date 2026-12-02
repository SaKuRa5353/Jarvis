"""Регрессионные проверки отсутствия пользовательских данных в INFO-логах."""

from __future__ import annotations

import logging
from types import SimpleNamespace

from src import assistant
from src.commands import weather
from src.llm_tools import execute_tool


def _messages(caplog) -> str:
    return "\n".join(record.getMessage() for record in caplog.records)


def test_weather_city_is_debug_only(monkeypatch, caplog) -> None:
    """Город не должен попадать в обычный INFO-лог."""
    city = "СекретныйГород-Пример"

    def run(*args: object, **kwargs: object) -> SimpleNamespace:
        del args, kwargs
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(weather.subprocess, "run", run)

    caplog.set_level(logging.INFO)
    assert weather._fetch_weather(city) is None
    assert city not in _messages(caplog)

    caplog.clear()
    caplog.set_level(logging.DEBUG)
    assert weather._fetch_weather(city) is None
    assert city in _messages(caplog)


def test_invalid_tool_json_is_debug_only(caplog) -> None:
    """Содержимое повреждённого JSON не должно сохраняться на WARNING."""
    raw_json = '{"query": "секретный пользовательский запрос"'

    caplog.set_level(logging.INFO)
    assert execute_tool("open_site", raw_json) is None
    assert raw_json not in _messages(caplog)

    caplog.clear()
    caplog.set_level(logging.DEBUG)
    assert execute_tool("open_site", raw_json) is None
    assert raw_json in _messages(caplog)


def test_window_context_is_debug_only(caplog) -> None:
    """Имя активного окна не должно попадать в обычный INFO-лог."""
    window_name = "Секретный документ пользователя"

    class AbandonedAsk:
        abandoned = True

    def plan_command(_text: str, _llm: object):
        return assistant.LLM_MARKER, None, None

    caplog.set_level(logging.INFO)
    assistant._process_command(
        text="расскажи что-нибудь",
        llm=object(),
        detector=object(),
        plan_command_func=plan_command,
        _ask_fn=lambda *_args, **_kwargs: AbandonedAsk(),
        _speak_fn=lambda *_args, **_kwargs: None,
        _get_window_ctx=lambda: window_name,
    )
    assert window_name not in _messages(caplog)

    caplog.clear()
    caplog.set_level(logging.DEBUG)
    assistant._process_command(
        text="расскажи что-нибудь",
        llm=object(),
        detector=object(),
        plan_command_func=plan_command,
        _ask_fn=lambda *_args, **_kwargs: AbandonedAsk(),
        _speak_fn=lambda *_args, **_kwargs: None,
        _get_window_ctx=lambda: window_name,
    )
    assert window_name in _messages(caplog)
