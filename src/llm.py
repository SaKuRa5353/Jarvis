"""LLM через локальный Ollama. История диалога персистентна: хранится
в data/llm_history.json и восстанавливается после перезапуска процесса.

Поддерживает function calling (tools): модель выбирает функцию и
аргументы, выполняет их Python по белым спискам (src/llm_tools.py).

Для раннего старта TTS есть режим стриминга: ask(..., on_delta=cb)
отдаёт куски текстового ответа в колбэк по мере генерации; tool-вызовы
при этом накапливаются и обрабатываются как обычно (они приходят
одним куском в конце — подтверждения всё равно готовые фразы).
"""

from __future__ import annotations

import json
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from src.crypto import get_age_encryptor

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    OpenAI,
)

from config import (
    LLM_EMPTY_FALLBACK,
    LLM_MAX_TOKENS,
    LLM_MODEL,
    LLM_NUM_THREADS,
    LLM_SYSTEM_PROMPT,
    LLM_TEMPERATURE,
    LLM_THINK_MODE,
    LLM_THINKING,
    LLM_THINKING_MAX_TOKENS,
    LLM_TIMEOUT_SEC,
    LLM_TOOLS_HINT,
    LLM_TOOLS_MAX_TOKENS,
    MAX_HISTORY_MESSAGES,
    OLLAMA_BASE_URL,
)
from src.llm_tools import SAFE_TOOL_FALLBACK, TOOLS, _is_literal_tool_text, execute_tool
from src.logger import get_logger
from src.metrics import timed

logger = get_logger("llm")

# ── Персистентность истории диалога ──
# Файл рядом с проектом: <корень>/data/llm_history.json
HISTORY_PATH = Path(__file__).resolve().parent.parent / "data" / "llm_history.json"

# Ответы-пустышки: не добавляем их в историю, чтобы модель не копировала
# собственную ошибку из контекста. Значение — ключ готовой фразы, которой
# ассистент заменит синтез.
JUNK_ANSWERS = {
    "не расслышал": "not_listened",
    "не придумывай факты": "not_listened",
}

LLM_RETRY_ATTEMPTS = 3
LLM_RETRY_BASE_DELAY = 0.5

class LLMRequestCancelled(Exception):
    """Запрос LLM отменён до завершения (cancel установлен).

    Бросается, когда отмена пришлась на момент перед попыткой или во
    время backoff. В ask() ловится общим except и превращается в None:
    после отмены tool не выполняется и новый запрос не запускается.
    """

def _is_word_char(ch: str) -> bool:
    """Символ считается «словным» в смысле границы слова (как в ``\\b`` ре).

    Учитывает Unicode-буквы и цифры (кириллица — слово), плюс ``_``.
    Нужен, чтобы корректно определять границу слова перед ``calculate``.
    """
    return ch.isalnum() or ch == "_"

class _ToolTextFilter:
    """Потоковый фильтр служебного ``calculate(...)`` в стриминге TTS.

    Модель иногда отдаёт ``calculate(...)`` обычным текстом (не tool_call).
    Такой служебный текст нельзя озвучивать. Фильтр учитывает, что
    конструкция может быть разрезана на чанки произвольной длины:
    пока неясно, начинается ли служебная конструкция или это обычное слово
    ``calculate`` (например, в разговорной фразе), хвост удерживается и не
    уходит в ``on_delta``. После подтверждения (открывающая скобка) всё до
    соответствующей закрывающей скобки (с учётом вложенности) пропускается;
    если конструкция не подтвердилась, накопленный текст возвращается в
    обычный поток без потери символов. Весь ответ не накапливается —
    только небольшой «неопределённый» хвост.

    Внутри строковых литералов (двойные/одинарные кавычки, с учётом
    экранирования ``\\``, ``\"``, ``\'``) скобки игнорируются для
    подсчёта вложенности.
    """

    _CANDIDATE = "calculate"
    # Сколько пробелов/табов допустимо между словом и «(»; дальше — обычный
    # текст. Граничит поиск ``calculate\\s*(`` в потоке.
    _MAX_WS = 4

    def __init__(self) -> None:
        # "normal" | "prefix" | "wait_paren" | "in_tool"
        self._state = "normal"
        self._held = ""  # удержанный кандид-префикс (и пробелы после слова)
        self._last_char: str | None = None  # последний «обычный» символ, для \b
        self._ws = 0  # пробелов в wait_paren
        self._depth = 0  # вложенность скобок внутри in_tool
        # Состояние строкового литерала внутри in_tool:
        # None / '"' / "'" — кавычка, открывшая строку
        self._string_quote: str | None = None
        # Предыдущий символ был обратным слешем (экранирование)
        self._escape = False

    def add(self, chunk: str) -> str:
        """Пропускает чанк, возвращает подтверждённый обычный текст (может быть "")."""
        out: list[str] = []
        for ch in chunk:
            self._feed(ch, out)
        return "".join(out)

    def flush(self) -> str:
        """Конец потока: выпускает удержанный обычный текст.

        Незакрытую служебную конструкцию (``in_tool``) в TTS не отправляет.
        """
        text = self._held if self._state in ("prefix", "wait_paren") else ""
        self._state = "normal"
        self._held = ""
        self._string_quote = None
        self._escape = False
        return text

    def _feed(self, ch: str, out: list[str]) -> None:
        if self._state == "in_tool":
            self._handle_in_tool(ch)
            return

        if self._state == "prefix":
            if ch == self._CANDIDATE[len(self._held)]:
                self._held += ch
                if self._held == self._CANDIDATE:
                    self._state = "wait_paren"
                    self._ws = 0
            else:
                # Не совпало — удержанное обычное слово, возвращаем в поток.
                out.append(self._held + ch)
                self._state = "normal"
                self._held = ""
                self._last_char = ch
            return

        if self._state == "wait_paren":
            if ch == "(":
                # Подтверждено: служебная конструкция, скрываем до закрытия.
                self._state = "in_tool"
                self._depth = 1
                self._held = ""
                self._string_quote = None
                self._escape = False
                return
            if ch in " \t":
                self._ws += 1
                if self._ws > self._MAX_WS:
                    out.append(self._held + ch)
                    self._state = "normal"
                    self._held = ""
                    self._last_char = ch
                else:
                    self._held += ch
                return
            # Любая иная буква/символ: слово «calculate» было обычным.
            out.append(self._held + ch)
            self._state = "normal"
            self._held = ""
            self._last_char = ch
            return

        # normal
        if ch == self._CANDIDATE[0] and (
            self._last_char is None or not _is_word_char(self._last_char)
        ):
            self._state = "prefix"
            self._held = ch
        else:
            out.append(ch)
            self._last_char = ch

    def _handle_in_tool(self, ch: str) -> None:
        """Обработка символа внутри подтверждённой служебной конструкции.

        Учитывает строковые литералы и экранирование: скобки внутри строк
        не меняют вложенность.
        """
        # Экранирование: \\ \" \'
        if self._escape:
            self._escape = False
            return

        if ch == "\\":
            self._escape = True
            return

        # Вход/выход из строкового литерала
        if self._string_quote is None:
            if ch == '"' or ch == "'":
                self._string_quote = ch
            elif ch == "(":
                self._depth += 1
            elif ch == ")":
                self._depth -= 1
                if self._depth <= 0:
                    self._state = "normal"
                    self._last_char = ch
        else:
            # Внутри строки — ищем закрывающую кавычку (учитывая экранирование)
            if ch == self._string_quote:
                self._string_quote = None

def _is_retryable_error(error: Exception) -> bool:
    """Временная ли ошибка — разрешено ли повторить запрос.

    Повторяются: сбой соединения (APIConnectionError), таймаут
    (APITimeoutError) и APIStatusError с кодами 408, 429 и 5xx.
    Обычные 4xx (400, 404, 409 и т.п.) и прочие исключения не
    повторяются.
    """
    if isinstance(error, (APIConnectionError, APITimeoutError)):
        return True
    if isinstance(error, APIStatusError):
        return error.status_code in {408, 429} or error.status_code >= 500
    return False

def junk_phrase(answer: str) -> str | None:
    """Ключ готовой фразы, если ответ — мусор, иначе None."""
    key = answer.lower().strip().rstrip(".,!?;:")
    return JUNK_ANSWERS.get(key)

class JarvisLLM:
    def __init__(self, model: str = LLM_MODEL) -> None:
        self.client = OpenAI(
            base_url=OLLAMA_BASE_URL,
            api_key="ollama",
            timeout=LLM_TIMEOUT_SEC,
        )
        self.model = model
        self.history: list[dict] = []
        self._load_history()

    def _load_history(self) -> None:
        """Восстанавливает историю диалога после перезапуска процесса.

        Читает зашифрованный файл (.age); если его нет — открытый JSON
        (совместимость со старыми версиями).
        """
        encrypted = HISTORY_PATH.with_suffix(HISTORY_PATH.suffix + ".age")
        try:
            if encrypted.exists():
                raw = get_age_encryptor().decrypt_to_string(encrypted)
            elif HISTORY_PATH.exists():
                raw = HISTORY_PATH.read_text(encoding="utf-8")
            else:
                return
            data = json.loads(raw)
            if isinstance(data, list):
                self.history = [
                    m
                    for m in data
                    if isinstance(m, dict)
                    and m.get("role") in ("user", "assistant")
                    and isinstance(m.get("content"), str)
                ][-MAX_HISTORY_MESSAGES:]
                logger.info(
                    "[LLM] история восстановлена: %d сообщений (%s)",
                    len(self.history),
                    encrypted.name if encrypted.exists() else HISTORY_PATH.name,
                )
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            logger.warning("[LLM] не удалось загрузить историю: %s", exc)
            self.history = []

    def _save_history(self) -> None:
        """Шифрует историю age-ключом; сбой записи не ломает диалог.

        Открытый текст живёт только во временном файле между записью и
        шифрованием; на диске остаётся исключительно .age.
        """
        tmp: Path | None = None
        try:
            HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".json", delete=False,
                dir=HISTORY_PATH.parent, encoding="utf-8",
            ) as f:
                json.dump(self.history, f, ensure_ascii=False, indent=1)
                tmp = Path(f.name)
            encrypted = HISTORY_PATH.with_suffix(HISTORY_PATH.suffix + ".age")
            get_age_encryptor().encrypt_file(tmp, encrypted)
            tmp = None  # encrypt_file удалил вход
            # Старый открытый файл (до миграции) больше не нужен
            HISTORY_PATH.unlink(missing_ok=True)
        except (OSError, subprocess.CalledProcessError) as exc:
            logger.warning("[LLM] не удалось сохранить историю: %s", exc)
        finally:
            if tmp is not None:
                # Гарантия: открытый текст не остаётся на диске при любом сбое
                tmp.unlink(missing_ok=True)

    def clear_history(self) -> None:
        self.history = []
        try:
            HISTORY_PATH.with_suffix(HISTORY_PATH.suffix + ".age").unlink(missing_ok=True)
            HISTORY_PATH.unlink(missing_ok=True)
        except OSError as exc:
            logger.warning("[LLM] не удалось удалить файл истории: %s", exc)

    def _trim_history(self) -> None:
        if len(self.history) > MAX_HISTORY_MESSAGES:
            self.history = self.history[-MAX_HISTORY_MESSAGES:]

    def _create_with_retry(
        self,
        cancel: threading.Event | None = None,
        **request: object,
    ) -> object:
        """Обычный (non-streaming) запрос к LLM с ограниченным числом повторов.

        Всего не более LLM_RETRY_ATTEMPTS попыток; exponential backoff
        LLM_RETRY_BASE_DELAY * 2**(n-1) — 0.5 с, 1.0 с. Повторяются только
        временные ошибки (_is_retryable_error); остальные пробрасываются
        как есть, а после исчерпания попыток бросается последняя временная
        ошибка — ask() обработает её своим механизмом и вернёт None.

        Отмена: перед каждой попыткой и перед backoff проверяется
        cancel.is_set(). Ожидание идёт через cancel.wait(delay), чтобы
        отмена мгновенно прервала запрос; без cancel — time.sleep(delay).
        После отмены новый запрос не запускается: бросается
        LLMRequestCancelled (tool при этом выполнен не будет).
        """
        last_error: Exception | None = None
        for attempt in range(1, LLM_RETRY_ATTEMPTS + 1):
            if cancel is not None and cancel.is_set():
                logger.info(
                    "[LLM] отмена перед попыткой %d — запрос не запускается",
                    attempt,
                )
                raise LLMRequestCancelled("запрос отменён до начала") from None
            try:
                return self.client.chat.completions.create(**request)
            except Exception as error:
                last_error = error
                if not _is_retryable_error(error):
                    raise
                if attempt >= LLM_RETRY_ATTEMPTS:
                    logger.warning(
                        "[LLM] временная ошибка, попытки исчерпаны (%d): %s",
                        LLM_RETRY_ATTEMPTS,
                        error,
                    )
                    raise
                delay = LLM_RETRY_BASE_DELAY * 2 ** (attempt - 1)
                logger.warning(
                    "[LLM] временная ошибка (%d/%d), повтор через %.1f с: %s",
                    attempt,
                    LLM_RETRY_ATTEMPTS,
                    delay,
                    error,
                )
                if cancel is not None:
                    if cancel.wait(delay):
                        logger.info(
                            "[LLM] отмена во время backoff — повтор не запускается"
                        )
                        raise LLMRequestCancelled("запрос отменён во время ожидания") from None
                else:
                    time.sleep(delay)
        # Страховка для статического анализа: каждая итерация цикла
        # завершается только return или raise, нормального выхода нет.
        if last_error is None:
            last_error = LLMRequestCancelled("нет активных попыток")
        raise last_error

    @timed("llm.ask")
    def ask(
        self,
        text: str,
        context: str | None = None,
        on_delta: Callable[[str], None] | None = None,
        cancel: threading.Event | None = None,
    ) -> tuple[str, str | None] | None:
        """Отправляет запрос в LLM с tools (function calling).

        context — необязательная строка окружения (например, активное окно).
        Попадает только в системный промпт текущего запроса.

        on_delta(chunk) — если задан, текстовый ответ запрашивается
        в режиме стриминга, и каждый кусок текста уходит в колбэк по мере
        генерации (ранний старт TTS).

        Возвращает (ответ, ключ_готовой_фразы) или None при ошибке.
        Если модель вызвала tool — действие уже выполнено, ответ —
        текст подтверждения.
        """
        system_prompt = f"{LLM_SYSTEM_PROMPT}\n{LLM_TOOLS_HINT}"
        if context:
            system_prompt = f"{system_prompt}\n{context}"

        messages: list[dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            *self.history,
            {"role": "user", "content": text},
        ]

        # tools передаются всегда → фактический лимит LLM_TOOLS_MAX_TOKENS.
        # LLM_MAX_TOKENS применяется, только если tools отключат.
        if TOOLS:
            max_tokens = (
                LLM_THINKING_MAX_TOKENS if LLM_THINKING else LLM_TOOLS_MAX_TOKENS
            )
        else:
            max_tokens = LLM_MAX_TOKENS

        # Think-параметры собираем ОТДЕЛЬНО от dict(): так не теряется
        # extra_body с options.num_thread.
        extra_body: dict = {"options": {"num_thread": LLM_NUM_THREADS}}
        extra: dict = {}
        if not LLM_THINKING:
            if LLM_THINK_MODE == "think":
                # SDK openai подмешивает extra_body в тело JSON как есть ->
                # Ollama видит поле "think" верхнего уровня, где и ожидает.
                extra_body["think"] = False
            elif LLM_THINK_MODE == "effort":
                extra["reasoning_effort"] = "none"

        request = dict(
            model=self.model,
            messages=messages,
            temperature=LLM_TEMPERATURE,
            max_tokens=max_tokens,
            tools=TOOLS,
            tool_choice="auto",
            extra_body=extra_body,
            **extra,
        )

        finish_reason: str | None = None
        reasoning_text = ""
        raw: str | None = None
        tool_calls: list[object] | None = None

        try:
            if on_delta is None:
                choice = self._create_with_retry(cancel=cancel, **request).choices[0]
                msg = choice.message
                tool_calls = getattr(msg, "tool_calls", None)
                raw = msg.content
                finish_reason = getattr(choice, "finish_reason", None)
                reasoning_text = getattr(msg, "reasoning", None) or getattr(
                    msg, "reasoning_content", None
                ) or ""
            else:
                raw, tool_calls, finish_reason = self._ask_streaming(
                    on_delta=on_delta, cancel=cancel, **request
                )

            if tool_calls:
                # Запрос могли отменить, пока модель думала: выполнять
                # действие после отмены нельзя (см. лог 2026-10-27 23:03).
                if cancel is not None and cancel.is_set():
                    logger.info("[LLM] отменено до выполнения tool")
                    return None
                result = self._run_tool(tool_calls[0])
                if cancel is not None and cancel.is_set():
                    logger.warning("[LLM] отменено во время tool — действие могло выполниться")
                return result
        except Exception as e:
            logger.error("[LLM error] %s", e)
            return None

        if raw is None:
            logger.warning("[LLM] пустой ответ")
            return None
        # Сырой JSON в поле content не обрабатываем — только структурированные
        # tool_calls проходят маршрутизацию через execute_tool(). Это
        # предотвращает случайное озвучивание служебных конструкций и
        # выполнение произвольного кода.
        answer = raw.strip()
        if _is_literal_tool_text(answer):
            logger.warning("[LLM] модель вернула служебный tool-текст вместо вызова")
            return SAFE_TOOL_FALLBACK, None
        # Пустой ответ = thinking съел весь бюджет, content не отдан.
        # Озвучивать нечего: без подмены TTS синтезирует тишину (~1.5 с).
        if not answer:
            logger.warning(
                "[LLM] пустой ответ (reasoning=%d симв., finish=%s) — "
                "замена на фразу %s",
                len(reasoning_text), finish_reason, LLM_EMPTY_FALLBACK,
            )
            if reasoning_text:
                logger.debug("[LLM reasoning] %s", reasoning_text[:300])
            return "Не расслышал", LLM_EMPTY_FALLBACK

        # Ответ, обрезанный по max_tokens, озвучивать как полноценный нельзя:
        # половина фразы звучит как ошибка распознавания.
        if finish_reason == "length":
            logger.warning(
                "[LLM] ответ оборван по max_tokens=%s",
                request.get("max_tokens"),
            )

        # Не сохраняем мусорные ответы — модель не будет их копировать.
        junk = junk_phrase(answer)
        if junk:
            logger.warning("[LLM] мусор в ответе: %s", answer)
            return answer, junk

        self._append_history(text, answer)
        return answer, None

    def _ask_streaming(
        self,
        on_delta: Callable[[str], None],
        cancel: threading.Event | None = None,
        **request: object,
    ) -> tuple[str | None, list | None, str | None]:
        """Стриминговый запрос: текст уходит в on_delta, tool-вызовы копятся.

        Возвращает (текст_ответа, [tool_call] или None). Куски tool-вызова
        (id, имя, аргументы) приходят порознь и склеиваются по index.

        Повтор при временной ошибке разрешён только до получения первого
        чанка: после первого чанка повторять запрос запрещено — текст мог
        уже уйти в TTS, а повтор заставил бы on_delta дублировать куски и
        выполнить tool call дважды. С этого момента любая ошибка
        пробрасывается в ask() (вернёт None). Отмена — как в
        _create_with_retry: проверка перед каждой попыткой и через
        cancel.wait() во время backoff.
        """
        for attempt in range(1, LLM_RETRY_ATTEMPTS + 1):
            if cancel is not None and cancel.is_set():
                logger.info(
                    "[LLM] отмена перед попыткой %d — стриминг не запускается",
                    attempt,
                )
                return None, None, None

            parts: list[str] = []
            reasoning_parts: list[str] = []
            calls: dict[int, dict] = {}
            finish: str | None = None
            # После первого чанка повтор запрещён — накопленный текст и
            # tool-вызовы уже имеют значение.
            got_chunk = False
            # Потоковый фильтр служебного calculate(...): создаётся на каждую
            # попытку, чтобы при повторе не «перетёкало» состояние из прошлого
            # обрыва.
            tool_filter = _ToolTextFilter()

            try:
                for chunk in self.client.chat.completions.create(  # type: ignore[call-overload]
                    **request, stream=True
                ):
                    if cancel is not None and cancel.is_set():
                        logger.info("[LLM] стриминг прерван по отмене")
                        break
                    if not chunk.choices:
                        continue
                    choice = chunk.choices[0]
                    delta = choice.delta
                    if getattr(choice, "finish_reason", None):
                        finish = choice.finish_reason
                    if delta is None:
                        continue
                    # Полезный chunk: есть контент или tool_calls.
                    # Пустые служебные chunk-и не считаются — повтор остаётся допустимым.
                    if getattr(delta, "content", None) or getattr(delta, "tool_calls", None):
                        got_chunk = True
                    # Накапливаем контент для финальной проверки на literal tool text.
                    if getattr(delta, "content", None):
                        content = delta.content
                        parts.append(content)
                        # Потоковая фильтрация служебного calculate(...) с
                        # учётом границ чанков: в on_delta уходит только
                        # подтверждённый обычный текст (ранний старт TTS),
                        # служебные конструкции не озвучиваются.
                        clean = tool_filter.add(content)
                        if clean:
                            on_delta(clean)
                    # Ollama у reasoning-моделей кладёт рассуждение в отдельное поле.
                    rdelta = getattr(delta, "reasoning_content", None) or getattr(
                        delta, "reasoning", None
                    )
                    if rdelta:
                        reasoning_parts.append(rdelta)
                    for tc in getattr(delta, "tool_calls", None) or ():
                        slot = calls.setdefault(tc.index, {"id": "", "name": "", "args": ""})
                        if tc.id:
                            slot["id"] = tc.id
                        if tc.function is not None:
                            if tc.function.name:
                                slot["name"] = tc.function.name
                            if tc.function.arguments:
                                slot["args"] += tc.function.arguments
            except Exception as error:
                if got_chunk:
                    # Текст мог уйти в TTS, tool-вызов повторился бы дважды —
                    # повтор невозможен, ошибка уходит в ask().
                    raise
                if not _is_retryable_error(error):
                    raise
                if attempt >= LLM_RETRY_ATTEMPTS:
                    raise
                delay = LLM_RETRY_BASE_DELAY * 2 ** (attempt - 1)
                logger.warning(
                    "[LLM] стриминг: временная ошибка до первого чанка "
                    "(%d/%d), повтор через %.1f с: %s",
                    attempt,
                    LLM_RETRY_ATTEMPTS,
                    delay,
                    error,
                )
                if cancel is not None:
                    if cancel.wait(delay):
                        logger.info(
                            "[LLM] отмена во время backoff — стриминг не повторяется"
                        )
                        return None, None, None
                else:
                    time.sleep(delay)
                continue

            # Поток завершён без ошибок — выходим из цикла повторов
            break

        if cancel is not None and cancel.is_set():
            return None, None, finish

        # Конец потока: выпускаем удержанный обычный текст (если он не
        # оказался частью незавершённой служебной конструкции — её не
        # озвучиваем). Служебные чанки, не подтвердившиеся как calculate(,
        # здесь и возвращаются в TTS без потери символов.
        pending = tool_filter.flush()
        if pending:
            on_delta(pending)

        answer = "".join(parts)
        if calls:
            first = calls[min(calls)]
            call = SimpleNamespace(
                id=first["id"],
                function=SimpleNamespace(name=first["name"], arguments=first["args"]),
            )
            return None, [call], finish
        if _is_literal_tool_text(answer):
            return answer, None, finish
        if reasoning_parts:
            logger.debug("[LLM reasoning stream] %s", "".join(reasoning_parts)[:300])
        return "".join(parts), None, finish

    def _run_tool(self, call: object) -> tuple[str, str | None]:
        """Выполняет выбранный моделью tool."""
        func = getattr(call, "function", None)
        name = getattr(func, "name", None) if func is not None else None
        arguments = getattr(func, "arguments", None) if func is not None else None
        if not name or not isinstance(arguments, str):
            logger.warning("[tool] получен невалидный объект вызова")
            return "Не расслышал", "not_listened"
        result = execute_tool(name, arguments)
        if result is None:
            logger.warning("[tool] %s получил невалидные аргументы", name)
            logger.debug("[tool] аргументы: %s", arguments)
            return "Не расслышал", "not_listened"
        answer, phrase_key = result
        logger.debug("[tool] %s(%s) → %s", name, arguments, answer)
        # Подтверждения действий НЕ пишем в историю: 3B-модель
        # начинает копировать их («открой X» → «Открываю вконтакт»)
        # на следующем запросе.
        return answer, phrase_key

    def _append_history(self, text: str, answer: str) -> None:
        self.history.append({"role": "user", "content": text})
        self.history.append({"role": "assistant", "content": answer})
        self._trim_history()
        self._save_history()