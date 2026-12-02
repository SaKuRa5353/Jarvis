"""Unit-тесты для brief_scheduler (без железа/сети/Ollama)."""
from __future__ import annotations

import threading
from unittest.mock import patch

import pytest

import src.brief_scheduler as bs

# ── Fixtures ──

@pytest.fixture(autouse=True)
def _reset_state(tmp_path, monkeypatch):
    """Сбрасываем состояние модуля и изолируем файловые маркеры.

    BRIEF_STATE_DIR подменяется на tmp-каталог: иначе маркеры от реальных
    запусков брифов (~/.local/share/study-core/data/brief_state/*.done)
    заставляют _claim_brief отклонять запуск, и тесты диспача падают.
    """
    monkeypatch.setattr(bs, "BRIEF_STATE_DIR", tmp_path)
    bs._morning_done.clear()
    bs._evening_done.clear()
    yield
    bs._morning_done.clear()
    bs._evening_done.clear()

# ── Tests: double-dispatch prevention (claim at dispatch time) ──

def test_evening_brief_dispatched_once():
    """Повторный вызов check_and_dispatch_briefs в течение того же дня
    не должен запускать второй воркер (claim при диспаче)."""
    calls = []
    done_event = threading.Event()

    with patch("src.brief_scheduler.should_run_evening_brief", return_value=True), \
         patch("src.brief_scheduler.should_run_morning_brief", return_value=False), \
         patch("src.brief_scheduler.run_evening_brief") as mock_run:

        def _worker_side_effect(tts):
            calls.append(1)
            done_event.set()

        mock_run.side_effect = _worker_side_effect

        # Первый диспатч
        bs.check_and_dispatch_briefs(lambda *a, **k: None)
        # Второй диспатч сразу (воркер первого ещё не отработал)
        bs.check_and_dispatch_briefs(lambda *a, **k: None)

        # Ждём завершения воркера
        done_event.wait(timeout=2.0)

    # run_evening_brief должен быть вызван ровно 1 раз
    assert len(calls) == 1
    # После первого диспатча is_evening_brief_needed должна вернуть False
    assert bs.is_evening_brief_needed() is False

def test_morning_brief_dispatched_once():
    """Аналогичный тест для утреннего брифа."""
    calls = []
    done_event = threading.Event()

    with patch("src.brief_scheduler.should_run_morning_brief", return_value=True), \
         patch("src.brief_scheduler.should_run_evening_brief", return_value=False), \
         patch("src.brief_scheduler.run_morning_brief") as mock_run:

        def _worker_side_effect(tts):
            calls.append(1)
            done_event.set()

        mock_run.side_effect = _worker_side_effect

        bs.check_and_dispatch_briefs(lambda *a, **k: None)
        bs.check_and_dispatch_briefs(lambda *a, **k: None)

        done_event.wait(timeout=2.0)

    assert len(calls) == 1
    assert bs.is_morning_brief_needed() is False

def test_claim_prevents_reentry_while_worker_running():
    """Прямой вызов run_evening_brief_async дважды подряд — второй отклоняется."""
    with patch("src.brief_scheduler.should_run_evening_brief", return_value=True):
        # Первый вызов — claim успешен
        bs.run_evening_brief_async(lambda *a, **k: None)
        # Второй вызов сразу — claim должен вернуть False, воркер не стартует
        bs.run_evening_brief_async(lambda *a, **k: None)

    # Внутри воркера run_evening_brief не должен вызываться второй раз
    assert bs.is_evening_brief_needed() is False

# ── Tests: файловые маркеры дедупликации ──

def test_claim_creates_marker_file(tmp_path):
    """Успешный claim создаёт файл-маркер, который переживает перезапуск."""
    assert bs._claim_brief(bs._evening_done, "evening") is True
    marker = tmp_path / "evening_2026-12-02.done"
    # Дата подставляется динамически — проверяем по маске
    markers = list(tmp_path.glob("evening_*.done"))
    assert len(markers) == 1

def test_claim_rejected_when_marker_exists(tmp_path):
    """Маркер с диска (после перезапуска процесса) блокирует повторный бриф."""
    marker = tmp_path / f"evening_{bs._today_str()}.done"
    marker.touch()
    assert bs._claim_brief(set(), "evening") is False

def test_claim_falls_back_to_memory_when_disk_unavailable(tmp_path, monkeypatch):
    """Если маркер создать не удалось (диск только для чтения) — дедуп работает в памяти."""
    def _touch_fail(self, *a, **k):
        raise OSError("read-only filesystem")
    monkeypatch.setattr(type(tmp_path), "touch", _touch_fail, raising=False)

    assert bs._claim_brief(bs._morning_done, "morning") is True
    assert bs._today_str() in bs._morning_done

# ── Tests: _has_classes_today / _has_classes_tomorrow fail-safe ──

def test_has_classes_empty_output_is_false():
    """Пустой stdout → нет пар (fail-safe)."""
    with patch("src.brief_scheduler._run_script", return_value=("", "")):
        assert bs._has_classes_today() is False
        assert bs._has_classes_tomorrow() is False

def test_has_classes_confirmation_message_is_false():
    """Confirmation message ('Бриф на ... отправлен в Telegram') → нет пар."""
    out = "✅ Бриф на today отправлен в Telegram + notify-send"
    with patch("src.brief_scheduler._run_script", return_value=(out, "")):
        assert bs._has_classes_today() is False
        assert bs._has_classes_tomorrow() is False

def test_has_classes_no_classes_text_is_false():
    """Текст содержит 'нет пар' → нет пар."""
    out = "Сегодня нет пар, отдыхаем"
    with patch("src.brief_scheduler._run_script", return_value=(out, "")):
        assert bs._has_classes_today() is False
        assert bs._has_classes_tomorrow() is False

def test_has_classes_schedule_text_is_true():
    """Расписание без 'нет пар' → пары есть."""
    out = "09:00 Математика, 11:00 Физика"
    with patch("src.brief_scheduler._run_script", return_value=(out, "")):
        assert bs._has_classes_today() is True
        assert bs._has_classes_tomorrow() is True