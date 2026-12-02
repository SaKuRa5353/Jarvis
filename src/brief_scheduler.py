"""Adaptive daily brief scheduler."""
from __future__ import annotations

import datetime
import logging
import re
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

from config import (
    BRIEF_ADAPTIVE,
    BRIEF_EVENING_HOUR,
    BRIEF_MORNING_HOUR,
    STUDY_CORE_ROOT,
)

PYTHON = sys.executable
DAILY_BRIEF_SCRIPT = Path(STUDY_CORE_ROOT) / "scripts" / "daily_brief.py"
BIO_AI_SCRIPT = Path(STUDY_CORE_ROOT) / "scripts" / "bio_ai.py"

_logger = logging.getLogger("brief_scheduler")

# ── Deduplication state ──
_morning_done: set[str] = set()
_evening_done: set[str] = set()
_dedup_lock = threading.Lock()

# Файловые маркеры дедупликации — переживают перезапуск процесса
BRIEF_STATE_DIR = Path(STUDY_CORE_ROOT) / "data" / "brief_state"

# Type alias for TTS speak function
# Accepts (text, *args) - backend-specific signatures vary
TtsSpeakFunc = Callable[..., None]


def _run_script(script: Path, *args: str) -> tuple[str, str]:
    """Run study-core script and return (stdout, stderr)."""
    cmd = [PYTHON, str(script), *args]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    return result.stdout.strip(), result.stderr.strip() if result.stderr else ""


def _is_confirmation_message(out: str) -> bool:
    """Check if script output is just the Telegram confirmation line.

    daily_brief.py prints: "✅ Бриф на today отправлен в Telegram + notify-send"
    This is NOT the schedule text — it's just a side-effect confirmation.
    """
    out_lower = out.lower()
    return "бриф на" in out_lower and "отправлен" in out_lower and "telegram" in out_lower


def _has_classes_today() -> bool:
    """Check if there are classes today via daily_brief (--check-only, без побочных эффектов)."""
    out, _ = _run_script(DAILY_BRIEF_SCRIPT, "--date", "today", "--check-only")
    if not out or _is_confirmation_message(out):
        return False
    return "нет пар" not in out.lower() and "нет уроков" not in out.lower()


def _has_classes_tomorrow() -> bool:
    """Check if there are classes tomorrow (--check-only, без побочных эффектов)."""
    out, _ = _run_script(DAILY_BRIEF_SCRIPT, "--date", "tomorrow", "--check-only")
    if not out or _is_confirmation_message(out):
        return False
    return "нет пар" not in out.lower() and "нет уроков" not in out.lower()


def _get_weekday() -> int:
    """Return weekday (0=Monday, 6=Sunday)."""
    return datetime.datetime.now().weekday()


def generate_morning_brief() -> str:
    """Generate adaptive morning brief."""
    weekday = _get_weekday()
    is_weekend = weekday >= 5  # Sat=5, Sun=6

    parts = []

    # Greeting
    parts.append("Доброе утро")

    # Weather — через готовую команду погоды (fallback не мешает брифу)
    try:
        from src.commands.weather import get_current_weather_text
        weather = get_current_weather_text()
        parts.append(weather if weather else "Погода: данные недоступны")
    except Exception:
        _logger.warning("Погода недоступна", exc_info=True)
        parts.append("Погода: данные недоступны")

    # Schedule logic
    if BRIEF_ADAPTIVE:
        if is_weekend:
            if weekday == 5:  # Saturday
                if _has_classes_tomorrow():  # Sunday has classes
                    parts.append("Завтра воскресенье, но есть пары. Подготовимся.")
                else:
                    parts.append("Выходной. Пар нет. Можно отдохнуть.")
            else:  # Sunday
                if _has_classes_tomorrow():  # Monday has classes
                    parts.append("Воскресенье. Завтра понедельник — рабочий день.")
                else:
                    parts.append("Воскресенье. Завтра тоже выходной.")
        else:
            # Weekday - full brief
            brief_out, _ = _run_script(DAILY_BRIEF_SCRIPT, "--date", "today")
            if _is_confirmation_message(brief_out):
                parts.append("Расписание на сегодня — отправлено в Telegram.")
            elif brief_out and "нет пар" not in brief_out.lower():
                parts.append("Расписание на сегодня:")
                parts.append(brief_out)
            else:
                parts.append("Сегодня пар нет.")

    # Bio question
    bio_out, _ = _run_script(BIO_AI_SCRIPT, "--mode", "daily_question")
    if bio_out:
        parts.append("Вопрос дня:")
        parts.append(bio_out)

    return "\n".join(parts)


def generate_evening_brief() -> str:
    """Generate adaptive evening brief."""
    weekday = _get_weekday()

    parts = []

    parts.append("Добрый вечер")

    if BRIEF_ADAPTIVE:
        if weekday == 4:  # Friday
            parts.append("Пятница. Неделя заканчивается.")
            if _has_classes_tomorrow():
                parts.append("Завтра суббота, но есть пары.")
        elif weekday == 6:  # Sunday
            parts.append("Воскресенье. Готовимся к неделе.")
            if _has_classes_tomorrow():
                parts.append("Завтра понедельник — пары есть.")
        elif weekday == 5:  # Saturday
            if _has_classes_tomorrow():
                parts.append("Завтра воскресенье, но пары есть.")
        else:
            # Weekday - check tomorrow
            if _has_classes_tomorrow():
                brief_out, _ = _run_script(DAILY_BRIEF_SCRIPT, "--date", "tomorrow")
                if _is_confirmation_message(brief_out):
                    parts.append("Завтрашнее расписание — отправлено в Telegram.")
                elif brief_out and "нет пар" not in brief_out.lower():
                    parts.append("Завтрашнее расписание:")
                    parts.append(brief_out)

    # Debts reminder
    from src.commands.study import _run_study_script
    debts_out, _ = _run_study_script("manage.py", "debts")
    if debts_out and "долг" in debts_out.lower():
        parts.append("Напоминаю о долгах:")
        parts.append(debts_out[:500])  # Truncate

    return "\n".join(parts)


# ──────────────────── РАЗБИВКА НА ПРЕДЛОЖЕНИЯ ────────────────────
# Наивный brief.split(".") ломает даты («16.01.2026» → три куска),
# сокращения («т.д.», «т.п.») и инициалы. Здесь точки в датах и
# типовых сокращениях защищаются плейсхолдером до разбиения.

_DOT_PLACEHOLDER = "<DOT>"

_PROTECTED_PATTERNS = (
    # Даты и десятичные дроби: 16.01.2026, 3.14
    (re.compile(r"(\d)\.(\d)"), r"\1" + _DOT_PLACEHOLDER + r"\2"),
    # Распространённые сокращения: т.д., т.п., др., пр., см., напр., т.е.
    (
        re.compile(r"\b(т|п|др|пр|см|напр|е)\.(?=\s|$)", re.IGNORECASE),
        r"\1" + _DOT_PLACEHOLDER,
    ),
)

_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?…])\s+(?=[А-ЯЁA-Z0-9«])")


def _split_sentences(text: str) -> list[str]:
    """Делит текст на предложения, не ломая даты и сокращения."""
    protected = text
    for pattern, repl in _PROTECTED_PATTERNS:
        protected = pattern.sub(repl, protected)

    raw = _SENTENCE_BOUNDARY.split(protected)
    return [
        s.replace(_DOT_PLACEHOLDER, ".").strip()
        for s in raw
        if s.replace(_DOT_PLACEHOLDER, ".").strip()
    ]


def _speak_brief(brief: str, tts_speak_func: TtsSpeakFunc) -> None:
    """Озвучить бриф с паузой входа на всё время воспроизведения (защита от эха).

    Бриф не имеет barge-in слушателя: пока Piper звучит из колонок,
    эхо собственного голоса (усиленное JARVIS_MIC_GAIN) должно не попадать
    в микрофон, иначе wakeword-конвейер распознаёт собственный голос Джарвиса.
    После опустения Piper-очереди ввод возобновляется.
    """
    from src.audio import pause_input, resume_input
    from src.tts_piper import is_speaking

    pause_input()
    try:
        for sentence in _split_sentences(brief):
            tts_speak_func(sentence, None)
        # Ждём, пока Piper-очередь воспроизведения опустеет (эхо-хвост закрыт)
        _wait_tts_drained(is_speaking)
    finally:
        resume_input()


def _wait_tts_drained(is_speaking_func: Callable[[], bool], timeout_sec: float = 180.0) -> None:
    """Ждёт, пока очередь TTS опустеет, с таймаутом."""
    deadline = time.monotonic() + timeout_sec
    while is_speaking_func() and time.monotonic() < deadline:
        time.sleep(0.2)


def run_morning_brief(tts_speak_func: TtsSpeakFunc) -> str:
    """Run morning brief synchronously (for startup)."""
    brief = generate_morning_brief()
    _speak_brief(brief, tts_speak_func)
    return brief


def run_evening_brief(tts_speak_func: TtsSpeakFunc) -> str:
    """Run evening brief synchronously."""
    brief = generate_evening_brief()
    _speak_brief(brief, tts_speak_func)
    return brief


def should_run_morning_brief() -> bool:
    """Check if we should run morning brief now."""
    now = datetime.datetime.now()
    return (
        BRIEF_MORNING_HOUR <= now.hour < BRIEF_MORNING_HOUR + 2 and
        now.minute < 30  # Only first 30 min of the hour
    )


def should_run_evening_brief() -> bool:
    """Check if we should run evening brief now."""
    now = datetime.datetime.now()
    return (
        BRIEF_EVENING_HOUR <= now.hour < BRIEF_EVENING_HOUR + 2 and
        now.minute < 30
    )


# ── Dedup + non-blocking execution ──


def _today_str() -> str:
    return datetime.date.today().isoformat()


def is_morning_brief_needed() -> bool:
    """True if morning brief is in window AND has not run yet today."""
    with _dedup_lock:
        if _today_str() in _morning_done:
            return False
    return should_run_morning_brief()


def is_evening_brief_needed() -> bool:
    """True if evening brief is in window AND has not run yet today."""
    with _dedup_lock:
        if _today_str() in _evening_done:
            return False
    return should_run_evening_brief()


def _claim_brief(done: set[str], name: str) -> bool:
    """Атомарно резервирует бриф на сегодня: память + файл-маркер (переживает перезапуск).

    Возвращает True, если бриф ещё не был запущен/запрошен сегодня,
    и фиксирует факт запуска. Это предотвращает двойной запуск,
    если check_and_dispatch_briefs вызывается снова пока первый
    воркер ещё работает (race между стартовым вызовом и главным циклом).
    """
    marker = BRIEF_STATE_DIR / f"{name}_{_today_str()}.done"
    with _dedup_lock:
        if _today_str() in done or marker.exists():
            return False
        try:
            BRIEF_STATE_DIR.mkdir(parents=True, exist_ok=True)
            marker.touch()
        except OSError:
            _logger.warning("Не удалось создать маркер %s — дедуп только в памяти", marker)
        done.add(_today_str())
        return True


def run_morning_brief_async(tts_speak_func: TtsSpeakFunc) -> None:
    """Run morning brief in a background thread (non-blocking).

    Claim происходит до старта воркера — повторный вызов, пока бриф
    ещё выполняется, отклоняется.
    """
    if not _claim_brief(_morning_done, "morning"):
        return

    def _worker() -> None:
        try:
            run_morning_brief(tts_speak_func)
        except Exception:
            _logger.error("Утренний бриф: ошибка", exc_info=True)

    threading.Thread(target=_worker, daemon=True, name="morning-brief").start()


def run_evening_brief_async(tts_speak_func: TtsSpeakFunc) -> None:
    """Run evening brief in a background thread (non-blocking)."""
    if not _claim_brief(_evening_done, "evening"):
        return

    def _worker() -> None:
        try:
            run_evening_brief(tts_speak_func)
        except Exception:
            _logger.error("Вечерний бриф: ошибка", exc_info=True)

    threading.Thread(target=_worker, daemon=True, name="evening-brief").start()


def check_and_dispatch_briefs(tts_speak_func: TtsSpeakFunc) -> None:
    """Check windows + dedup and dispatch needed briefs to background threads.

    Safe to call every main-loop iteration: returns immediately if no brief
    is needed or if one is already in-flight/finished for today.
    """
    if is_morning_brief_needed():
        _logger.info("🌅 Запускаю утренний бриф (в фоне)")
        run_morning_brief_async(tts_speak_func)
    if is_evening_brief_needed():
        _logger.info("🌆 Запускаю вечерний бриф (в фоне)")
        run_evening_brief_async(tts_speak_func)