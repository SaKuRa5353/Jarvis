"""Пакет команд. Собирает все модули и экспортирует plan_command."""

from __future__ import annotations

import re
from typing import Any

import config
from src.commands import apps, hardware, sensors, study, system, weather, web
from src.intent import CATALOG, classify, supports
from src.llm import JarvisLLM
from src.logger import get_logger
from src.metrics import timed

logger = get_logger("commands")

# Команды, которым НЕ нужен llm.
# sensors стоит раньше weather: «температура процессора» не должна
# уйти в погодный обработчик по слову «температур».
# Ключ — идентификатор модуля из Intent.handler (intent.py).
_SIMPLE_HANDLERS: list[tuple[str, Any]] = [
    ("apps", apps),
    ("system", system),
    ("sensors", sensors),
    ("web", web),
    ("weather", weather),
]

# Команды, которым НУЖЕН llm (передаём вторым аргументом)
_LLM_HANDLERS = [hardware]

LLM_MARKER = "__LLM__"
REJECTED_MARKER = "__REJECTED__"

# Модуль-ключ -> (функция try_handle, требует llm).
# Используется интент-веткой: intent.action_allowed -> вызов модуля.
_INTENT_HANDLER_REGISTRY: dict[str, tuple[Any, bool]] = {
    "apps": (apps.try_handle, False),
    "system": (system.try_handle, False),
    "sensors": (sensors.try_handle, False),
    "web": (web.try_handle, False),
    "weather": (weather.try_handle, False),
    "hardware": (hardware.try_handle, True),
    "study": (study.try_handle, False),  # не требует LLM
}

_INTENT_MODULE_BY_NAME: dict[str, str] = {
    intent.name: intent.handler for intent in CATALOG if intent.handler is not None
}

# ── Служебная команда: очистка истории диалога ──
# Формулировки узкие и специфичные, чтобы не ловить «забудь про долги»
# или «заблокируй» (общее слово «забудь» само по себе не триггер).
_HISTORY_RESET_PATTERNS = (
    "забудь всё",
    "забудь все",
    "очисти историю",
    "очисти память диалога",
    "сбрось диалог",
    "начни с чистого листа",
)

def _wants_history_reset(text: str) -> bool:
    return any(p in text for p in _HISTORY_RESET_PATTERNS)


def _run_intent(intent_name: str, text: str, llm: JarvisLLM) -> Any:
    """Делегирует действие модулю из каталога. Возвращает результат или None."""
    module_key = _INTENT_MODULE_BY_NAME.get(intent_name)
    entry = _INTENT_HANDLER_REGISTRY.get(module_key) if module_key else None
    if entry is None:
        return None
    handler, needs_llm = entry
    return handler(text, llm) if needs_llm else handler(text)

@timed("commands.plan_command")
def plan_command(text: str, llm: JarvisLLM):
    """Возвращает (response_text, action_callable, phrase_key) или (None, None, None).

    Если правила не сработали — возвращает (LLM_MARKER, None, None).
    LLM-вызов делает assistant.py (для прерывания).
    """
    t = re.sub(r'\bджарвис\b[,\s]*', '', text.lower()).strip()

    # Служебная команда: сброс истории диалога. Стоит ДО интент-цепочки:
    # классификатор не обучен на этой фразе и не должен решать её судьбу.
    if _wants_history_reset(t):
        llm.clear_history()
        logger.info("[commands] история диалога очищена голосовой командой")
        return "Хорошо, забыла всё, о чём мы говорили", None, "done"

    # Интент-цепочка: Bayes-классификатор решает, выполнять ли действие.
    if config.INTENT_ENABLED:
        intent_result = classify(t)
        if intent_result.intent is not None and not intent_result.action_allowed:
            # Отказ по порогам — терминальный результат для командной ветки.
            # Иначе legacy-правила обходят защиту и всё равно возвращают action.
            return REJECTED_MARKER, None, None
        if intent_result.action_allowed and intent_result.intent is not None:
            handler_result = _run_intent(intent_result.intent, t, llm)
            if handler_result is not None:
                return handler_result

    for handler_key, handler in _SIMPLE_HANDLERS:
        result = handler.try_handle(t)
        if result is not None:
            # Отказ классификатора не должен обходиться через прежние правила.
            if (
                config.INTENT_ENABLED
                and result[1] is not None
                and not any(
                    supports(t, item)
                    for item in CATALOG
                    if item.handler == handler_key and item.dangerous
                )
            ):
                return LLM_MARKER, None, None
            return result

    for handler in _LLM_HANDLERS:
        result = handler.try_handle(t, llm)
        if result is not None:
            return result

    # Ничего не сработало — маркер для LLM
    return LLM_MARKER, None, None