#!/usr/bin/env python3
"""Voice commands for study-core: briefs, debts, biography, schedule."""
from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from config import (
    JARVIS_CACHE_DIR,
    PETRSU_LOGIN,
    PETRSU_PASSWORD,
    SCHEDULE_CACHE_TTL_HOURS,
    STUDY_CORE_ROOT,
)
from src.logger import get_logger

logger = get_logger("commands.study")

PYTHON = sys.executable
STUDY_SCRIPTS_DIR = Path(STUDY_CORE_ROOT) / "scripts"
BIO_GUI_SCRIPT = Path(__file__).resolve().parent.parent / "gui" / "bio_gui.py"

# Таймаут рукопожатия: дочерний GUI-процесс обязан ответить «ready» в
# течение этих секунд после запуска, иначе он считается сломанным.
BIO_GUI_HANDSHAKE_TIMEOUT_SEC = 10.0

# Общий таймаут ожидания ответа пользователя в GUI (включая рукопожатие).
# Если пользователь не ответил за это время — диалог считается отменённым.
# Значение достаточно большое, чтобы пользователь успел прочитать вопрос и ввести ответ.
BIO_GUI_TOTAL_TIMEOUT_SEC = 60.0

# Cache for schedule
_schedule_cache: str | None = None
_schedule_cache_time: float = 0
_cache_ttl = SCHEDULE_CACHE_TTL_HOURS * 3600


def _run_study_script(script: str, *args) -> tuple[str, str | None]:
    """Run study-core script, return (stdout, stderr)."""
    cmd = [PYTHON, str(STUDY_SCRIPTS_DIR / script), *args]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    return result.stdout.strip(), result.stderr.strip() if result.stderr else None


def try_handle(text: str):
    text = text.lower()

    # ─── БРИФЫ ───
    if any(w in text for w in ["какие пары сегодня", "бриф сегодня", "расписание сегодня", "пары сегодня"]):
        out, err = _run_study_script("daily_brief.py", "--date", "today")
        return out or "Пар сегодня нет", None, "brief"

    if any(w in text for w in ["какие пары завтра", "бриф завтра", "расписание завтра", "пары завтра"]):
        out, err = _run_study_script("daily_brief.py", "--date", "tomorrow")
        return out or "Пар завтра нет", None, "brief"

    # ─── ДОЛГИ ───
    if any(w in text for w in ["мои долги", "список долгов", "какие долги", "долги"]):
        out, err = _run_study_script("manage.py", "debts")
        return out or "Долгов нет", None, "debts"

    # ─── БИОГРАФИЯ: вопрос дня ───
    if any(w in text for w in ["вопрос дня", "задай вопрос", "био вопрос", "вопрос биографии"]):
        out, err = _run_study_script("bio_ai.py", "--mode", "daily_question")
        question = out or "Вопрос не сгенерирован"

        return question, ("__BIO_GUI_IPC__", question), "bio_question"

    # ─── БИОГРАФИЯ: недельная рефлексия ───
    if any(w in text for w in ["недельная рефлексия", "рефлексия за неделю", "итоги недели"]):
        subprocess.Popen([PYTHON, str(STUDY_SCRIPTS_DIR / "bio_ai.py"), "--mode", "weekly"])
        return "Запускаю недельную рефлексию, пришлю результат когда будет готов", None, "thinking"

    # ─── РАСПИСАНИЕ: открыть в Obsidian ───
    if any(w in text for w in ["открой расписание", "покажи расписание", "расписание в обсидиан", "расписание в obsidian"]):
        schedule_md = _get_schedule_markdown()
        msg = _open_in_obsidian(schedule_md, "schedule_22404.md")
        return msg, None, "opening"

    # ─── КАРТОЧКИ: повторение ───
    if any(w in text for w in ["повтори карточки", "начать повторение", "карточки"]):
        # Run in background
        subprocess.Popen([PYTHON, str(STUDY_SCRIPTS_DIR / "cards.py"), "review"])
        return "Запускаю повторение карточек", None, "thinking"

    return None


def _display_available() -> bool:
    """Проверяет, доступен ли дисплей для GUI (X11 или Wayland)."""
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def run_bio_gui_sync(question: str) -> dict:
    """
    Запускает био-GUI subprocess синхронно и возвращает результат.

    Returns:
        dict с ключами:
        - status: "ok" | "cancelled" | "error"
        - answer: str | None
        - detail: str (дополнительная информация при ошибке/отмене)
    """
    if not _display_available():
        return {"status": "cancelled", "answer": None, "detail": "headless: no display available"}

    proc = None
    try:
        proc = subprocess.Popen(
            [PYTHON, str(BIO_GUI_SCRIPT)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,  # наследуем stderr родителя — диагностика видна, deadlock невозможен
            text=True,
            env=os.environ,  # Qt сам выберет нативную платформу (wayland/xcb)
        )

        # Отправляем вопрос по stdin
        try:
            question_json = json.dumps({"question": question})
            proc.stdin.write(question_json + "\n")
            proc.stdin.flush()
        finally:
            proc.stdin.close()

        # Reader thread + queue для неблокирующего чтения с таймаутом
        import queue
        lines_q: queue.Queue[str | None] = queue.Queue()

        def _pump_stdout() -> None:
            try:
                for line in proc.stdout:
                    lines_q.put(line)
            finally:
                lines_q.put(None)  # EOF sentinel

        pump = threading.Thread(target=_pump_stdout, daemon=True)
        pump.start()

        # Handshake с таймаутом
        try:
            ready_line = lines_q.get(timeout=BIO_GUI_HANDSHAKE_TIMEOUT_SEC)
        except queue.Empty:
            raise RuntimeError("Handshake timeout: child did not send 'ready'") from None

        if ready_line is None or ready_line.strip() != "ready":
            raise RuntimeError(f"Bad handshake: got {ready_line!r}")

        # Ответ с общим таймаутом (handshake + ввод пользователя).
        # Если таймаут истёк — считаем диалог отменённым.
        try:
            result_line = lines_q.get(timeout=BIO_GUI_TOTAL_TIMEOUT_SEC)
        except queue.Empty:
            logger.warning("Био-GUI: таймаут ожидания ответа пользователя (%.1f сек)", BIO_GUI_TOTAL_TIMEOUT_SEC)
            return {"status": "cancelled", "answer": None, "detail": "timeout waiting for user answer"}

        if result_line is None:
            return {"status": "error", "answer": None, "detail": "child exited without answer"}

        try:
            result = json.loads(result_line.strip())
        except json.JSONDecodeError:
            return {"status": "error", "answer": None, "detail": f"malformed JSON: {result_line!r}"}

        if result.get("status") == "ok":
            ans = result.get("answer", "")
            if ans:
                save_bio_answer(ans, question)
            return {"status": "ok", "answer": ans, "detail": "saved"}
        if result.get("status") == "cancelled":
            return {"status": "cancelled", "answer": None, "detail": "user cancelled"}
        return {"status": "error", "answer": None, "detail": str(result)}

    except Exception as e:
        return {"status": "error", "answer": None, "detail": f"{type(e).__name__}: {e}"}

    finally:
        if proc is not None and proc.poll() is None:
            # Ждём штатное завершение короткое время, затем kill
            try:
                proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                with contextlib.suppress(Exception):
                    proc.wait(timeout=1.0)
        # stdout закрывается при сборке мусора, но можно явно
        if proc is not None:
            with contextlib.suppress(Exception):
                proc.stdout.close()


def _get_schedule_markdown() -> str:
    """Get schedule as markdown (cached, with PetrSU parsing)."""
    global _schedule_cache, _schedule_cache_time

    now = time.time()

    if _schedule_cache and (now - _schedule_cache_time) < _cache_ttl:
        return _schedule_cache

    # Try to parse from PetrSU
    schedule_md = _parse_petrsu_schedule()

    if not schedule_md:
        # Fallback: generate from study-core DB
        out, _ = _run_study_script("manage.py", "schedule", "--format", "markdown")
        schedule_md = out or "Расписание недоступно"

    _schedule_cache = schedule_md
    _schedule_cache_time = now
    return schedule_md


def _parse_petrsu_schedule() -> str | None:
    """Parse schedule from PetrSU website using Playwright."""
    if not PETRSU_LOGIN or not PETRSU_PASSWORD or PETRSU_LOGIN == "your_login_here":
        return None

    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        return None

    cache_dir = Path(JARVIS_CACHE_DIR)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / "schedule_22404.md"

    # Check file cache
    if cache_file.exists():
        age = time.time() - cache_file.stat().st_mtime
        if age < _cache_ttl:
            return cache_file.read_text(encoding="utf-8")

    # Run Playwright scraper in thread (blocking)
    result = {"schedule": None, "error": None}

    def _scrape():
        try:
            with sync_playwright() as p:
                browser = p.chromium.launch(headless=True)
                context = browser.new_context(
                    viewport={"width": 1920, "height": 1080},
                    user_agent="Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"
                )
                page = context.new_page()

                # Login
                page.goto("https://petrsu.ru/login", wait_until="networkidle")
                page.fill('input[name="username"]', PETRSU_LOGIN)
                page.fill('input[name="password"]', PETRSU_PASSWORD)
                page.click('button[type="submit"]')
                page.wait_for_load_state("networkidle")

                # Go to schedule
                page.goto("https://petrsu.ru/schedule/term?group=22404", wait_until="networkidle")
                page.wait_for_selector("table.schedule, .schedule-table, [class*='schedule']", timeout=10000)

                # Extract schedule (adapt selectors to actual site)
                schedule_data = page.evaluate("""() => {
                    const rows = document.querySelectorAll('table tr, .schedule-row');
                    const data = [];
                    rows.forEach(row => {
                        const cells = row.querySelectorAll('td, th');
                        const texts = Array.from(cells).map(c => c.innerText.trim());
                        if (texts.some(t => t)) data.push(texts);
                    });
                    return data;
                }""")

                browser.close()

                # Convert to markdown
                if schedule_data:
                    md = ["# Расписание группы 22404\n", "| День | Время | Предмет | Преподаватель | Кабинет |", "|------|-------|---------|---------------|---------|"]
                    for row in schedule_data:
                        if len(row) >= 5:
                            md.append(f"| {' | '.join(row[:5])} |")
                    result["schedule"] = "\n".join(md)
        except Exception as e:
            result["error"] = str(e)

    thread = threading.Thread(target=_scrape, daemon=True)
    thread.start()
    thread.join(timeout=30)

    if result["error"]:
        print(f"[PetrSU Schedule] Error: {result['error']}")
        return None

    if result["schedule"]:
        cache_file.write_text(result["schedule"], encoding="utf-8")
        return result["schedule"]

    return None


def _open_in_obsidian(content: str, filename: str = "schedule.md") -> str:
    """Write content to temp file and open with xdg-open."""
    temp_dir = Path(JARVIS_CACHE_DIR) / "obsidian_export"
    temp_dir.mkdir(parents=True, exist_ok=True)
    file_path = temp_dir / filename

    file_path.write_text(content, encoding="utf-8")

    # Open with xdg-open (uses default .md handler - Obsidian if configured)
    subprocess.Popen(["xdg-open", str(file_path)], start_new_session=True)

    return f"Открыл {filename} в редакторе по умолчанию"


def save_bio_answer(answer_text: str, question: str) -> str:
    """Save bio answer to encrypted daily note."""
    temp_path: Path | None = None
    try:
        from datetime import datetime

        from src.crypto import get_age_encryptor

        encryptor = get_age_encryptor()

        BIO_ROOT = Path("/mnt/hdd_storage/УЧЁБА/Биография")
        DAILY_DIR = BIO_ROOT / "03_Текущий_период" / "Ежедневные_микро-заметки"
        DAILY_DIR.mkdir(parents=True, exist_ok=True)

        today = datetime.now().strftime("%Y-%m-%d")
        filepath = DAILY_DIR / f"{today}.md"

        entry = f"\n## [{datetime.now().strftime('%H:%M')}] (GUI)\n\n**Вопрос:** {question}\n\n**Ответ:**\n{answer_text}\n"

        # Write to temp file, encrypt, replace
        with tempfile.NamedTemporaryFile(mode="w", suffix=".md", delete=False) as f:
            if filepath.with_suffix(".md.age").exists():
                # Read existing, decrypt, append
                try:
                    existing = encryptor.decrypt_to_string(filepath.with_suffix(".md.age"))
                    f.write(existing + "\n---\n\n" + entry)
                except Exception:
                    f.write(f"# {today}\n\n{entry}")
            else:
                f.write(f"# {today}\n\n{entry}")
            temp_path = Path(f.name)

        # Encrypt (encrypt_file удаляет temp_path при успехе)
        encrypted_path = encryptor.encrypt_file(temp_path, filepath.with_suffix(".md.age"))
        temp_path = None

        return f"✅ Ответ зашифрован и сохранён в {encrypted_path.name}"
    except Exception as e:
        return f"❌ Ошибка сохранения: {e}"
    finally:
        # Гарантия: открытый текст не остаётся на диске при любом сбое
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)