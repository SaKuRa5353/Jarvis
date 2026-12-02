"""Тесты повторов и отмены LLM-запросов (src/llm.py) без реального Ollama.

Покрытые сценарии:
- обычные запросы: повтор при временных ошибках (APIConnectionError,
  APITimeoutError, 408/429/5xx), без повтора при 400, экспоненциальный
  backoff 0.5 → 1.0 с, исчерпание попыток → ask() возвращает None;
- стриминг: повтор только до первого чанка, после чанка повтор невозможен
  (текст в on_delta не дублируется, tool call не выполняется дважды);
- отмена: Event прерывает backoff (включая стриминг), после отмены
  новые запросы не стартуют, tool-вызов отменённого запроса не
  выполняется повторно.

Реальная сеть, Ollama, биопамять и AGE-ключи не нужны; time.sleep и
Event.wait мокуются.
"""

from __future__ import annotations

import sys
import threading
from collections.abc import Generator
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import call, patch

import httpx2
from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.llm import JarvisLLM, _is_retryable_error  # noqa: E402

_OLLAMA_URL = "http://localhost:11434/v1/chat/completions"

def _request() -> httpx2.Request:
    """HTTP-запрос для построения openai-исключений без сети."""
    return httpx2.Request("POST", _OLLAMA_URL)

def _connection_error() -> APIConnectionError:
    return APIConnectionError(request=_request())

def _timeout_error() -> APITimeoutError:
    return APITimeoutError(_request())

def _status_error(status_code: int) -> APIStatusError:
    response = httpx2.Response(status_code, request=_request())
    return APIStatusError(f"HTTP {status_code}", response=response, body=None)

def _text_response(content: str) -> SimpleNamespace:
    """Объект ответа в формате OpenAI-SDK: текстовый ответ без tool-вызовов."""
    message = SimpleNamespace(content=content, tool_calls=None, reasoning=None)
    choice = SimpleNamespace(message=message, finish_reason="stop")
    return SimpleNamespace(choices=[choice])

def _tool_call(expression: str) -> SimpleNamespace:
    return SimpleNamespace(
        index=0,
        id="call_calc",
        function=SimpleNamespace(
            name="calculate", arguments='{"expression":"' + expression + '"}'
        ),
    )

def _tool_response(expression: str) -> SimpleNamespace:
    """Ответ, в котором модель просит вызвать calculate."""
    message = SimpleNamespace(content=None, tool_calls=[_tool_call(expression)])
    choice = SimpleNamespace(message=message, finish_reason="tool_calls")
    return SimpleNamespace(choices=[choice])

def _chunk(
    content: str | None = None,
    finish_reason: str | None = None,
    tool_calls: list[object] | None = None,
) -> SimpleNamespace:
    delta = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(
        choices=[SimpleNamespace(delta=delta, finish_reason=finish_reason)]
    )

def _stream_chunks(text: str) -> list[SimpleNamespace]:
    return [_chunk(content=text), _chunk(finish_reason="stop")]

def _stream_then_error(
    chunks: list[SimpleNamespace], error: Exception
) -> Generator[object, None, None]:
    """Генератор-поток: отдаёт чанки и падает ошибкой прямо в итерации."""

    def generate() -> Generator[object, None, None]:
        yield from chunks
        raise error

    return generate()

class ScriptedCompletions:
    """Фейк client.chat.completions: выдаёт результаты по сценарию.

    Каждый элемент сценария — Exception (поднять) или объект (вернуть).
    """

    def __init__(self, outcomes: list[object]) -> None:
        self.outcomes = list(outcomes)
        self.calls = 0

    def create(self, **_kwargs: object) -> object:
        self.calls += 1
        if not self.outcomes:
            raise AssertionError("запросов больше, чем элементов сценария")
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

def _make_llm(scripted: ScriptedCompletions) -> JarvisLLM:
    """JarvisLLM без __init__: без Ollama, сети, биопамяти и AGE."""
    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=scripted.create))
    )
    llm = object.__new__(JarvisLLM)
    llm.model = "test-model"
    llm.history: list[dict[str, str]] = []
    llm.client = cast(OpenAI, fake_client)
    return llm

def test_retry_policy_constants() -> None:
    """Спека: не более 3 попыток, экспоненциальный backoff 0.5 с → 1.0 с."""
    from src.llm import LLM_RETRY_ATTEMPTS, LLM_RETRY_BASE_DELAY

    assert LLM_RETRY_ATTEMPTS == 3
    assert LLM_RETRY_BASE_DELAY == 0.5

def test_retryable_policy() -> None:
    """Повторяются только временные ошибки: 408, 429, 5xx, тайм-ауты, сеть."""
    assert _is_retryable_error(_connection_error()) is True
    assert _is_retryable_error(_timeout_error()) is True
    for code in (408, 429, 500, 502, 503):
        assert _is_retryable_error(_status_error(code)) is True
    # обычные 4xx (включая 409) повторять запрещено
    for code in (400, 401, 403, 404, 409, 422):
        assert _is_retryable_error(_status_error(code)) is False
    assert _is_retryable_error(ValueError("неизвестная ошибка")) is False

# ── обычные запросы ──────────────────────────────────────────────

def test_connection_error_retried() -> None:
    scripted = ScriptedCompletions([_connection_error(), _text_response("Привет!")])
    llm = _make_llm(scripted)
    with patch("src.llm.time.sleep") as mock_sleep:
        result = llm.ask("привет")
    assert result == ("Привет!", None)
    assert scripted.calls == 2
    assert mock_sleep.call_args_list == [call(0.5)]
    assert len(llm.history) == 2  # успешный запрос сохранился в истории

def test_timeout_error_retried() -> None:
    scripted = ScriptedCompletions([_timeout_error(), _text_response("ок")])
    llm = _make_llm(scripted)
    with patch("src.llm.time.sleep") as mock_sleep:
        result = llm.ask("привет")
    assert result == ("ок", None)
    assert scripted.calls == 2
    mock_sleep.assert_called_once_with(0.5)

def test_http_408_retried() -> None:
    scripted = ScriptedCompletions([_status_error(408), _text_response("ок")])
    llm = _make_llm(scripted)
    with patch("src.llm.time.sleep"):
        result = llm.ask("привет")
    assert result == ("ок", None)
    assert scripted.calls == 2

def test_http_429_retried() -> None:
    scripted = ScriptedCompletions([_status_error(429), _text_response("ок")])
    llm = _make_llm(scripted)
    with patch("src.llm.time.sleep"):
        result = llm.ask("привет")
    assert result == ("ок", None)
    assert scripted.calls == 2

def test_http_400_not_retried() -> None:
    scripted = ScriptedCompletions([_status_error(400), _text_response("не должно прийти")])
    llm = _make_llm(scripted)
    with patch("src.llm.time.sleep") as mock_sleep:
        result = llm.ask("привет")
    assert result is None
    assert scripted.calls == 1
    mock_sleep.assert_not_called()

def test_http_5xx_retried_with_exponential_backoff() -> None:
    scripted = ScriptedCompletions(
        [_status_error(500), _status_error(503), _text_response("готово")]
    )
    llm = _make_llm(scripted)
    with patch("src.llm.time.sleep") as mock_sleep:
        result = llm.ask("привет")
    assert result == ("готово", None)
    assert scripted.calls == 3
    assert mock_sleep.call_args_list == [call(0.5), call(1.0)]

def test_retries_exhausted_returns_none() -> None:
    scripted = ScriptedCompletions([_status_error(500)] * 3)
    llm = _make_llm(scripted)
    with patch("src.llm.time.sleep") as mock_sleep:
        result = llm.ask("привет")
    assert result is None
    assert scripted.calls == 3
    assert mock_sleep.call_args_list == [call(0.5), call(1.0)]

# ── стриминг ─────────────────────────────────────────────────────

def test_streaming_error_before_first_chunk_retried() -> None:
    scripted = ScriptedCompletions([_connection_error(), _stream_chunks("Привет, мир")])
    llm = _make_llm(scripted)
    deltas: list[str] = []
    with patch("src.llm.time.sleep") as mock_sleep:
        result = llm.ask("привет", on_delta=deltas.append)
    assert result == ("Привет, мир", None)
    assert scripted.calls == 2
    assert deltas == ["Привет, мир"]
    mock_sleep.assert_called_once_with(0.5)

def test_streaming_error_after_first_chunk_not_retried() -> None:
    """Ошибка после первого чанка не повторяется — текст мог уйти в TTS."""
    scripted = ScriptedCompletions(
        [_stream_then_error([_chunk(content="Прив")], _connection_error())]
    )
    llm = _make_llm(scripted)
    deltas: list[str] = []
    result = llm.ask("привет", on_delta=deltas.append)
    assert result is None
    assert scripted.calls == 1
    assert deltas == ["Прив"]  # фрагмент успел уйти в on_delta перед ошибкой

def test_streaming_on_delta_no_duplicates() -> None:
    """Склеенный текст передаётся в on_delta ровно один раз."""
    scripted = ScriptedCompletions(
        [
            [
                _chunk(content="Прив"),
                _chunk(content="ет"),
                _chunk(finish_reason="stop"),
            ]
        ]
    )
    llm = _make_llm(scripted)
    deltas: list[str] = []
    result = llm.ask("привет", on_delta=deltas.append)
    assert result == ("Привет", None)
    assert deltas == ["Прив", "ет"]  # по одному на каждый фрагмент стрима
    assert scripted.calls == 1

def test_streaming_empty_first_chunk_allows_retry() -> None:
    """Пустой первый chunk (без content/tool_calls) не блокирует retry."""
    # Сначала пустой chunk (choices есть, но delta без content и tool_calls),
    # потом ошибка соединения В ТОМ ЖЕ потоке — retry должен сработать.
    scripted = ScriptedCompletions(
        [
            _stream_then_error([_chunk(content=None)], _connection_error()),
            _stream_chunks("OK"),
        ]
    )
    llm = _make_llm(scripted)
    with patch("src.llm.time.sleep") as mock_sleep:
        result = llm.ask("привет", on_delta=lambda _c: None)
    assert result == ("OK", None)
    assert scripted.calls == 2  # retry сработал несмотря на пустой chunk
    assert mock_sleep.call_args_list == [call(0.5)]

def test_streaming_partial_then_error_returns_none() -> None:
    """Ошибка после получения первых delta: частичный ответ не возвращается."""
    scripted = ScriptedCompletions(
        [_stream_then_error([_chunk(content="Перв")], _connection_error())]
    )
    llm = _make_llm(scripted)
    deltas: list[str] = []
    result = llm.ask("привет", on_delta=deltas.append)
    assert result is None
    assert scripted.calls == 1
    assert deltas == ["Перв"]  # фрагмент ушёл в on_delta, но итог — None

def test_cancel_during_tool_execution() -> None:
    """Отмена, сработавшая во время выполнения tool: tool запускается, но отмена игнорируется."""
    scripted = ScriptedCompletions([_tool_response("2+2")])
    llm = _make_llm(scripted)
    cancel = threading.Event()

    def blocking_tool(name: str, args: str) -> tuple[str, str | None]:
        cancel.set()  # ставим отмену ПОСЛЕ начала выполнения tool
        return ("4", None)

    with patch("src.llm.execute_tool", side_effect=blocking_tool):
        result = llm.ask("вычисли 2+2", cancel=cancel)
    # tool выполнился несмотря на отмену (текущее поведение)
    assert result == ("4", None)

def test_streaming_tool_call_not_repeated() -> None:
    """Повтор запроса после ошибки до первого чанка — tool call один раз."""
    scripted = ScriptedCompletions(
        [
            _timeout_error(),
            [
                _chunk(tool_calls=[_tool_call("3*4")]),
                _chunk(finish_reason="tool_calls"),
            ],
        ]
    )
    llm = _make_llm(scripted)
    with patch("src.llm.execute_tool", return_value=("12", None)) as tool_mock, patch(
        "src.llm.time.sleep"
    ):
        result = llm.ask("вычисли три на четыре", on_delta=lambda _c: None)
    assert result == ("12", None)
    assert scripted.calls == 2
    assert tool_mock.call_count == 1

def test_streaming_retries_exhausted_returns_none() -> None:
    scripted = ScriptedCompletions([_status_error(503)] * 3)
    llm = _make_llm(scripted)
    with patch("src.llm.time.sleep") as mock_sleep:
        result = llm.ask("привет", on_delta=lambda _c: None)
    assert result is None
    assert scripted.calls == 3
    assert mock_sleep.call_args_list == [call(0.5), call(1.0)]

def test_streaming_error_after_service_fragment_no_retry() -> None:
    """T8: служебный фрагмент «calcul» до обрыва — ни повтор, ни озвучка.

    Чанк с контентом уже получен, поэтому по принятой retry-политике
    (got_chunk на любом чанке с контентом) повтор запрещён; служебный
    фрагмент, не подтверждённый как calculate(, не уходит в on_delta,
    а частичный ответ не возвращается через ask().
    """
    scripted = ScriptedCompletions(
        [_stream_then_error([_chunk(content="calcul")], _connection_error())]
    )
    llm = _make_llm(scripted)
    deltas: list[str] = []
    result = llm.ask("вычисли что-нибудь", on_delta=deltas.append)
    assert result is None  # частичный ответ не возвращается
    assert scripted.calls == 1  # повтор НЕ выполнен
    assert deltas == []  # служебный фрагмент не ушёл в on_delta

# ── tool call в обычных запросах ─────────────────────────────────

def test_tool_call_not_repeated_after_transient_error() -> None:
    """После повторного запроса tool call выполняется ровно один раз."""
    scripted = ScriptedCompletions([_connection_error(), _tool_response("2+2")])
    llm = _make_llm(scripted)
    with patch("src.llm.execute_tool", return_value=("4", None)) as tool_mock, patch(
        "src.llm.time.sleep"
    ):
        result = llm.ask("вычисли два плюс два")
    assert result == ("4", None)
    assert scripted.calls == 2
    assert tool_mock.call_count == 1

# ── отмена ───────────────────────────────────────────────────────

def test_cancel_during_backoff_stops_retries() -> None:
    scripted = ScriptedCompletions(
        [_status_error(500), _text_response("никогда не придёт")]
    )
    llm = _make_llm(scripted)
    cancel = threading.Event()
    with patch.object(cancel, "wait", return_value=True) as mock_wait, patch(
        "src.llm.time.sleep"
    ) as mock_sleep:
        result = llm.ask("привет", cancel=cancel)
    assert result is None
    assert scripted.calls == 1  # вторая попытка не стартовала
    mock_wait.assert_called_once_with(0.5)
    mock_sleep.assert_not_called()

def test_cancel_during_streaming_backoff_stops_retries() -> None:
    scripted = ScriptedCompletions([_status_error(500), _stream_chunks("никогда")])
    llm = _make_llm(scripted)
    cancel = threading.Event()
    with patch.object(cancel, "wait", return_value=True) as mock_wait, patch(
        "src.llm.time.sleep"
    ) as mock_sleep:
        result = llm.ask("привет", on_delta=lambda _c: None, cancel=cancel)
    assert result is None
    assert scripted.calls == 1
    mock_wait.assert_called_once_with(0.5)
    mock_sleep.assert_not_called()

def test_cancel_before_first_request() -> None:
    scripted = ScriptedCompletions([_text_response("не должен прийти")])
    llm = _make_llm(scripted)
    cancel = threading.Event()
    cancel.set()
    with patch("src.llm.execute_tool") as tool_mock:
        result = llm.ask("привет", cancel=cancel)
    assert result is None
    assert scripted.calls == 0  # ни одного HTTP-запроса
    tool_mock.assert_not_called()  # и никакого tool-вызова

def test_cancel_before_first_streaming_request() -> None:
    scripted = ScriptedCompletions([_stream_chunks("не должен прийти")])
    llm = _make_llm(scripted)
    cancel = threading.Event()
    cancel.set()
    result = llm.ask("привет", on_delta=lambda _c: None, cancel=cancel)
    assert result is None
    assert scripted.calls == 0

def test_no_tool_after_cancelled_request() -> None:
    """Отмена во время backoff: tool call отменённого запроса не выполняется."""
    scripted = ScriptedCompletions([_connection_error(), _tool_response("2+2")])
    llm = _make_llm(scripted)
    cancel = threading.Event()
    with patch.object(cancel, "wait", return_value=True), patch(
        "src.llm.execute_tool"
    ) as tool_mock:
        result = llm.ask("вычисли два плюс два", cancel=cancel)
    assert result is None
    assert scripted.calls == 1
    tool_mock.assert_not_called()
    # История не пополнилась: отменённый запрос ничего не записал.
    assert len(llm.history) == 0