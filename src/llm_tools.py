"""LLM tools: function calling для qwen2.5:3b-instruct.

Принцип (как в Irene): модель НИЧЕГО не выполняет сама — она только
выбирает функцию и аргументы. Выполнение на стороне Python, строго по
белым спискам. qwen2.5:3b иногда игнорирует enum (например
«открой языка» → app="языка") — валидация обязательна.

execute_tool() возвращает (answer_text, phrase_key) либо None, и
запускает действие сразу (fire-and-forget subprocess). Разговорные
ответы модель даёт обычным текстом (без tool) — их можно стримить.

Белые списки и JSON-схемы TOOLS генерируются из единого реестра
src/commands/registry.py — добавление цели возможно без правки здесь.
"""

import json
import re
from urllib.parse import quote

from src.actions import open_url, run
from src.command_registry import APPS, SITES, SYSTEM_ACTIONS
from src.logger import get_logger
from src.mathcore.arith import ArithError, safe_eval
from src.metrics import timed

logger = get_logger("llm_tools")

_NUMBER_WORDS = {
    "ноль": "0", "один": "1", "одна": "1", "два": "2", "две": "2",
    "три": "3", "четыре": "4", "пять": "5", "шесть": "6", "семь": "7",
    "восемь": "8", "девять": "9", "десять": "10", "двадцать": "20",
    "тридцать": "30", "сорок": "40", "пятьдесят": "50",
    "шестьдесят": "60", "семьдесят": "70", "восемьдесят": "80",
    "девяносто": "90", "сто": "100",
}
_MATH_WORDS = {
    "умножить": "*", "умножитьна": "*", "звездочка": "*", "звёздочка": "*",
    "плюс": "+", "минус": "-", "делить": "/", "деленный": "/",
    "делённый": "/", "деленного": "/", "делённого": "/",
    "деленная": "/", "делённая": "/", "деленной": "/", "делённой": "/",
}
_FUNCTION_WORDS = {"синус": "sin", "косинус": "cos"}

def normalize_math_expression(expr: str) -> str | None:
    """Нормализует распространённые русские STT-слова в арифметику."""
    normalized = expr.lower().replace("ё", "е").replace(",", " ")
    normalized = re.sub(r"\bот\b|\bна\b|\bиз\b|\bи\b", " ", normalized)
    normalized = re.sub(r"(?<=\w)\s+(?=\w)", " ", normalized).strip()
    tokens = normalized.split()
    result: list[str] = []
    for token in tokens:
        compact = token.replace(" ", "")
        if compact in _NUMBER_WORDS:
            result.append(_NUMBER_WORDS[compact])
        elif compact in _MATH_WORDS:
            result.append(_MATH_WORDS[compact])
        elif compact in {"пи", "п"}:
            result.append("pi")
        elif compact in _FUNCTION_WORDS:
            result.append(_FUNCTION_WORDS[compact])
        else:
            result.append(token)
    expression = "".join(result)
    if expression.startswith(("sin", "cos")) and "(" not in expression:
        expression = expression.replace("sin", "sin(", 1).replace("cos", "cos(", 1) + ")"
    expression = re.sub(r"\s+", "", expression)
    return expression or None

def _is_literal_tool_text(text: str) -> bool:
    """Распознаёт служебный tool-текст, который нельзя показывать пользователю."""
    return bool(re.search(r"\bcalculate\s*\(|['\"]?name['\"]?\s*:\s*['\"]", text, re.I))

SAFE_TOOL_FALLBACK = "Не удалось выполнить вычисление. Повторите вопрос."

def evaluate_expression(expr: str) -> float | None:
    """Вычисляет безопасное математическое выражение. None — если невалидно."""
    try:
        return safe_eval(expr)
    except ArithError:
        return None

def _format_math_answer(result: float) -> str:
    """Число → строка для ответа (целое без .0)."""
    if float(result).is_integer():
        return str(int(result))
    return f"{result:.6f}".rstrip("0").rstrip(".")

# ── Схемы для OpenAI-compatible API (Ollama) — генерируются из реестра ──

def _build_tools() -> list[dict]:
    tools: list[dict] = [
        {
            "type": "function",
            "function": {
                "name": "open_site",
                "description": "Открыть сайт в браузере: "
                               + ", ".join(SITES.keys()) + ".",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "site": {
                            "type": "string",
                            "enum": list(SITES.keys()),
                            "description": "Какой сайт открыть",
                        },
                    },
                    "required": ["site"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "open_app",
                "description": "Запустить приложение на компьютере.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "app": {
                            "type": "string",
                            "enum": list(APPS.keys()),
                            "description": "Какое приложение запустить",
                        },
                    },
                    "required": ["app"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "web_search",
                "description": "Искать что-то в Google, когда просят найти или загуглить.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string",
                                  "description": "Что искать (только предмет поиска, без глаголов)"},
                    },
                    "required": ["query"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "system_action",
                "description": "Действие с системой: скриншот, блокировка экрана, громкость.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": list(SYSTEM_ACTIONS.keys()),
                            "description": "Какое действие выполнить",
                        },
                    },
                    "required": ["action"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "calculate",
                "description": "Вычисли математическое выражение (арифметика, степени, тригонометрия). "
                               "Использовать для точных вычислений: «сколько будет 2+2», «sin(pi/2)», «(2+3)*4».",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "expression": {
                            "type": "string",
                            "description": "Математическое выражение, например «2+2» или «sin(pi/2)»",
                        },
                    },
                    "required": ["expression"],
                },
            },
        },
    ]
    return tools

TOOLS = _build_tools()

@timed("llm.tool")
def execute_tool(name: str, raw_args) -> tuple[str, str | None] | None:
    """Выполняет выбранный моделью tool. None — аргументы невалидны."""
    if isinstance(raw_args, str):
        try:
            args = json.loads(raw_args)
        except json.JSONDecodeError:
            logger.warning("[tool] получен некорректный JSON")
            logger.debug("[tool] raw JSON: %s", raw_args)
            return None
    else:
        args = raw_args or {}

    if name == "open_site":
        site = str(args.get("site", "")).lower().strip()
        target = SITES.get(site)
        if target is None:
            return None
        open_url(target.url)
        return f"Открываю {target.phrase}", "opening"

    if name == "open_app":
        app = str(args.get("app", "")).lower().strip()
        target = APPS.get(app)
        if target is None:
            return None
        run(target.cmd)
        return f"Открываю {target.phrase}", "opening"

    if name == "web_search":
        query = str(args.get("query", "")).strip()
        if len(query) < 2:
            return None
        open_url(f"https://www.google.com/search?q={quote(query)}")
        return f"Ищу {query}", None

    if name == "system_action":
        action = str(args.get("action", "")).lower().strip()
        sa = SYSTEM_ACTIONS.get(action)
        if sa is None:
            return None
        if sa.cmd is None:  # особое исполнение — скриншот
            # Ленивый импорт: src.commands.system тянет commands/__init__,
            # который импортирует llm — круг. Здесь импорт легален.
            from src.commands.system import _make_screenshot
            _make_screenshot()
        else:
            run(sa.cmd)
        return sa.answer, sa.phrase_key

    if name == "calculate":
        expr = str(args.get("expression") or "").strip()
        expr = normalize_math_expression(expr)
        if not expr:
            return None
        result = evaluate_expression(expr)
        if result is None:
            logger.warning("[tool] получено невалидное математическое выражение")
            logger.debug("[tool] calculate expression: %s", expr)
            return None
        answer = _format_math_answer(result)
        logger.debug("[tool] calculate(%s) = %s", expr, result)
        return answer, None

    logger.warning("[tool] неизвестный tool: %s", name)
    return None