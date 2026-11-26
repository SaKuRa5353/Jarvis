"""Unit-тесты LLM-ответов и маршрутизации function calling."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from openai import OpenAI  # noqa: E402

from src.llm import junk_phrase  # noqa: E402


def _tool_response(expression: str) -> SimpleNamespace:
    call = SimpleNamespace(
        id="call_calc",
        function=SimpleNamespace(
            name="calculate",
            arguments='{"expression":"' + expression + '"}',
        ),
    )
    message = SimpleNamespace(content=None, tool_calls=[call], reasoning=None)
    choice = SimpleNamespace(message=message, finish_reason="tool_calls")
    return SimpleNamespace(choices=[choice])


def _text_stream(contents: list[str]) -> list[SimpleNamespace]:
    """Поток из нескольких текстовых чанков + финальный finish-чанк."""
    chunks: list[SimpleNamespace] = [
        SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(content=t, tool_calls=None))]
        )
        for t in contents
    ]
    chunks.append(
        SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop", delta=None)])
    )
    return chunks


def _make_streaming_llm(chunks: list[SimpleNamespace]) -> object:
    """JarvisLLM без __init__, стриминг которого отдаёт готовый список чанков."""
    from src.llm import JarvisLLM

    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **_: chunks))
    )
    llm = object.__new__(JarvisLLM)
    llm.model = "test"
    llm.history = []
    llm.client = cast(OpenAI, fake_client)
    return llm


def test_streaming_single_chunk_calculate_filtered() -> None:
    """T1: целая служебная конструкция в одном чанке не уходит в TTS."""
    llm = _make_streaming_llm(_text_stream(['calculate(expression="80 * 80")']))
    deltas: list[str] = []
    result = llm.ask("вычисли 80 на 80", on_delta=deltas.append)
    assert deltas == []  # содержимое конструкции не попало в on_delta
    assert result == ("Не удалось выполнить вычисление. Повторите вопрос.", None)


def test_streaming_split_calculate_prefix_filtered() -> None:
    """T2: префикс calculate( разрезан между чанками — фильтр держит границы."""
    chunks = _text_stream(["calcul", "ate(expression=", '"80 * 80")'])
    llm = _make_streaming_llm(chunks)
    deltas: list[str] = []
    result = llm.ask("вычисли 80 на 80", on_delta=deltas.append)
    assert "".join(deltas) == ""
    assert "calculate" not in "".join(deltas)
    assert result == ("Не удалось выполнить вычисление. Повторите вопрос.", None)


def test_streaming_arbitrary_split_calculate_filtered() -> None:
    """T3: конструкция разбита на произвольные мелкие части."""
    chunks = _text_stream(
        ["cal", "cu", "la", "te(", "expression=", '"80 * 80"', ")"]
    )
    llm = _make_streaming_llm(chunks)
    deltas: list[str] = []
    result = llm.ask("вычисли 80 на 80", on_delta=deltas.append)
    assert "".join(deltas) == ""
    assert result is not None
    assert "calculate" not in "".join(deltas)


def test_streaming_calculate_between_normal_text_preserved() -> None:
    """T4: обычный текст до и после конструкции сохраняется в исходном порядке."""
    chunks = _text_stream(
        [
            "Сейчас вычислю. ",
            'calculate(expression="80 * 80")',
            " Результат — 640.",
        ]
    )
    llm = _make_streaming_llm(chunks)
    deltas: list[str] = []
    result = llm.ask("вычисли 80 на 80", on_delta=deltas.append)
    assert deltas == ["Сейчас вычислю. ", " Результат — 640."]
    joined = "".join(deltas)
    assert "calculate" not in joined
    assert joined.startswith("Сейчас вычислю.")
    assert joined.endswith("Результат — 640.")
    assert result is not None


def test_streaming_regular_calculate_word_not_filtered() -> None:
    """T5: обычное слово calculate (без скобки) не фильтруется."""
    text = "Чтобы calculate значение, нужно сначала разобраться."
    llm = _make_streaming_llm(_text_stream([text]))
    deltas: list[str] = []
    result = llm.ask("объясни", on_delta=deltas.append)
    assert "".join(deltas) == text  # ничего не потеряно, слово на месте
    assert "calculate" in "".join(deltas)


def test_streaming_calculator_word_prefix_not_lost() -> None:
    """T6: похожий префикс «calculator» полностью возвращается в поток."""
    chunks = _text_stream(["cal", "culator — это инструмент."])
    llm = _make_streaming_llm(chunks)
    deltas: list[str] = []
    result = llm.ask("что такое калькулятор", on_delta=deltas.append)
    assert "".join(deltas) == "calculator — это инструмент."
    assert result is not None


def test_streaming_multiple_calculate_constructions_filtered() -> None:
    """T7: несколько служебных конструкций в одном ответе фильтруются все."""
    chunks = _text_stream(
        ['calculate(expression="1+1") ', 'calculate(expression="2+2")']
    )
    llm = _make_streaming_llm(chunks)
    deltas: list[str] = []
    result = llm.ask("вычисли", on_delta=deltas.append)
    joined = "".join(deltas)
    assert "calculate" not in joined
    assert joined.strip() == ""  # остался только разделяющий пробел
    assert result is not None


def test_junk_answers_map_to_phrase_key() -> None:
    assert junk_phrase("Не расслышал") == "not_listened"
    assert junk_phrase("не придумывай факты") == "not_listened"


def test_real_answers_are_not_junk() -> None:
    assert junk_phrase("Сколько будет четыре") is None
    assert junk_phrase("Привет! Чем помочь?") is None


def test_natural_language_arithmetic_routes_to_calculate(monkeypatch: object) -> None:
    """Фраза пользователя приводит к tool call и точному числовому ответу."""
    del monkeypatch
    from src.llm import JarvisLLM

    fake_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **_: _tool_response("sin(pi/2)"),
            )
        )
    )
    llm = object.__new__(JarvisLLM)
    llm.model = "test"
    llm.history = []
    llm.client = cast(OpenAI, fake_client)

    result = llm.ask("сколько будет синус пи пополам")
    assert result == ("1", None)


def test_raw_json_in_text_is_not_spoken_or_executed() -> None:
    """Модель прислала JSON в виде обычного текста: проверяем что он
    НЕ исполняется как инструмент и НЕ попадает в on_delta/TTS."""
    from src.llm import JarvisLLM

    raw_json = '{"name": "calculate", "arguments": {"expression": "2+2"}}'
    message = SimpleNamespace(content=raw_json, tool_calls=None, reasoning=None)
    choice = SimpleNamespace(message=message, finish_reason="stop")

    def make_response(**kwargs: object) -> SimpleNamespace | list[object]:
        if kwargs.get("stream"):
            return [
                SimpleNamespace(choices=[], delta=SimpleNamespace(content="")),
                SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop", delta=None)]),
            ]
        return SimpleNamespace(choices=[choice])

    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=make_response))
    )

    llm = object.__new__(JarvisLLM)
    llm.model = "test"
    llm.history = []
    llm.client = cast(OpenAI, fake_client)

    delta_chunks: list[str] = []

    def on_delta(chunk: str) -> None:
        delta_chunks.append(chunk)

    # non-streaming path — JSON остаётся обычным текстом
    with patch.object(llm, "client", fake_client, create=True):
        result = llm.ask("вычисли два плюс два")
        assert result is not None
        answer, phrase_key = result
        assert answer != "4"
        assert delta_chunks == []

    # streaming path — чанки content не должны превратиться в tool call
    with patch.object(llm, "client", fake_client, create=True):
        delta_chunks.clear()
        result = llm.ask("вычисли два плюс два", on_delta=on_delta)
        assert result is not None
        answer, phrase_key = result
        assert answer != "4"


def test_structured_tool_call_still_works() -> None:
    """Структурированный tool_call (через SDK) обрабатывается корректно."""
    from src.llm import JarvisLLM

    call_ns = SimpleNamespace(
        id="call_1",
        index=0,
        function=SimpleNamespace(name="calculate", arguments='{"expression":"3*4"}'),
    )
    message = SimpleNamespace(content=None, tool_calls=[call_ns], reasoning=None)
    choice = SimpleNamespace(message=message, finish_reason="tool_calls")

    def make_response(**kwargs: object) -> SimpleNamespace | list[object]:
        if kwargs.get("stream"):
            return [
                SimpleNamespace(choices=[], delta=SimpleNamespace(content="")),
                SimpleNamespace(
                    choices=[SimpleNamespace(delta=SimpleNamespace(tool_calls=[call_ns]))]
                ),
                SimpleNamespace(choices=[SimpleNamespace(finish_reason="tool_calls", delta=None)]),
            ]
        return SimpleNamespace(choices=[choice])

    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=make_response))
    )

    llm = object.__new__(JarvisLLM)
    llm.model = "test"
    llm.history = []
    llm.client = cast(OpenAI, fake_client)

    delta_chunks: list[str] = []

    def on_delta(chunk: str) -> None:
        delta_chunks.append(chunk)

    with patch.object(llm, "client", fake_client, create=True):
        result = llm.ask("вычисли три умножить на четыре", on_delta=on_delta)

    assert result == ("12", None)


def test_literal_calculate_text_becomes_safe_answer_and_is_not_streamed() -> None:
    """Буквальный tool-текст не должен попадать в ответ или поток TTS."""
    from src.llm import JarvisLLM

    literal = 'calculate(expression="sin(pi два)")'
    message = SimpleNamespace(content=literal, tool_calls=None, reasoning=None)
    choice = SimpleNamespace(message=message, finish_reason="stop")
    fake_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **_: SimpleNamespace(choices=[choice]),
            )
        )
    )
    llm = object.__new__(JarvisLLM)
    llm.model = "test"
    llm.history = []
    llm.client = cast(OpenAI, fake_client)

    result = llm.ask("синус от пи, делённого на два")

    assert result is not None
    answer, _phrase = result
    assert "calculate(" not in answer
    assert answer == "Не удалось выполнить вычисление. Повторите вопрос."


def test_streaming_literal_calculate_text_never_reaches_tts() -> None:
    """Служебная строка в streaming content не передаётся в on_delta."""
    from src.llm import JarvisLLM

    literal = 'calculate(expression="восемьдесят звёздочка восемьдесят")'
    choice = SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason="stop",
                delta=SimpleNamespace(content=literal, tool_calls=None),
            )
        ]
    )
    fake_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=lambda **_: [choice])
        )
    )
    llm = object.__new__(JarvisLLM)
    llm.model = "test"
    llm.history = []
    llm.client = cast(OpenAI, fake_client)
    deltas: list[str] = []

    result = llm.ask("80 умножить на 80", on_delta=deltas.append)

    assert deltas == []
    assert result == ("Не удалось выполнить вычисление. Повторите вопрос.", None)
