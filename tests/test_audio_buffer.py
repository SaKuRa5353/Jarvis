"""Регрессионные тесты целостности данных в Subscriber.read().

Проверяет сохранение аудиоданных при TimeoutError, перенос остатка,
чтение из нескольких блоков и политику drop-oldest.
"""

from __future__ import annotations

import numpy as np
import pytest

import src.audio as audio_module
from src.audio import BroadcastBuffer, Subscriber


@pytest.fixture(autouse=True)
def _unity_mic_gain(monkeypatch):
    """Изолируем тесты от MIC_GAIN из конфига.

    Subscriber.read() умножает данные на MIC_GAIN (у пользователя 8 через
    JARVIS_MIC_GAIN), из-за чего проверки значений падают: 42 → 336.
    Фикстура ставит gain = 1.0 на время каждого теста.
    """
    monkeypatch.setattr(audio_module, "MIC_GAIN", 1.0)


def _push_blocks(broadcast: BroadcastBuffer, *blocks: np.ndarray) -> None:
    """Добавляет массивы int16 в очередь подписчика."""
    for block in blocks:
        broadcast.push(block.tobytes())

# ─────────────────────────────────────────────────────────────────────
# Базовые свойства чтения
# ─────────────────────────────────────────────────────────────────────

def test_exact_read_returns_requested_samples() -> None:
    """Точное чтение: возвращается ровно n_samples."""
    broadcast = BroadcastBuffer()
    sub = broadcast.subscribe()
    block = np.full(1000, 42, dtype=np.int16)
    _push_blocks(broadcast, block)

    result = sub.read(1000, timeout=0.1)
    assert len(result) == 1000
    np.testing.assert_array_equal(result, block)

def test_leftover_carryover() -> None:
    """Перенос остатка: хвост блока доступен следующему чтению."""
    broadcast = BroadcastBuffer()
    sub = broadcast.subscribe()
    block = np.arange(1280, dtype=np.int16)
    _push_blocks(broadcast, block)

    first = sub.read(512, timeout=0.1)
    second = sub.read(512, timeout=0.1)
    third = sub.read(256, timeout=0.1)

    assert [len(first), len(second), len(third)] == [512, 512, 256]
    np.testing.assert_array_equal(
        np.concatenate([first, second, third]), block
    )

def test_multiple_blocks_combined() -> None:
    """Несколько блоков: один вызов собирает данные из нескольких."""
    broadcast = BroadcastBuffer()
    sub = broadcast.subscribe()
    block1 = np.full(500, 1, dtype=np.int16)
    block2 = np.full(500, 2, dtype=np.int16)
    _push_blocks(broadcast, block1, block2)

    result = sub.read(1000, timeout=0.1)
    assert len(result) == 1000
    np.testing.assert_array_equal(result[:500], block1)
    np.testing.assert_array_equal(result[500:], block2)

# ─────────────────────────────────────────────────────────────────────
# Критический сценарий потери данных (баг в parts[-1])
# ─────────────────────────────────────────────────────────────────────

def test_timeout_preserves_all_extracted_data() -> None:
    """Все извлечённые данные сохраняются при TimeoutError.

    Два блока по 100 сэмплов, запрос 500 → извлечено 200,
    ожидаем TimeoutError, далее все 200 доступны.
    """
    broadcast = BroadcastBuffer()
    sub = broadcast.subscribe()
    block1 = np.full(100, 1, dtype=np.int16)
    block2 = np.full(100, 2, dtype=np.int16)
    _push_blocks(broadcast, block1, block2)

    with pytest.raises(TimeoutError):
        sub.read(500, timeout=0.1)

    result = sub.read(200, timeout=0.1)
    assert len(result) == 200
    np.testing.assert_array_equal(result[:100], block1)
    np.testing.assert_array_equal(result[100:], block2)

def test_timeout_preserves_data_with_three_blocks() -> None:
    """Три блока, запрос больше суммы → все три сохраняются."""
    broadcast = BroadcastBuffer()
    sub = broadcast.subscribe()
    b1 = np.full(100, 1, dtype=np.int16)
    b2 = np.full(100, 2, dtype=np.int16)
    b3 = np.full(100, 3, dtype=np.int16)
    _push_blocks(broadcast, b1, b2, b3)

    with pytest.raises(TimeoutError):
        sub.read(500, timeout=0.1)

    result = sub.read(300, timeout=0.1)
    assert len(result) == 300
    np.testing.assert_array_equal(result[:100], b1)
    np.testing.assert_array_equal(result[100:200], b2)
    np.testing.assert_array_equal(result[200:], b3)

def test_existing_leftover_combined_with_new_data() -> None:
    """Существующий _leftover корректно сочетается с новыми данными."""
    broadcast = BroadcastBuffer()
    sub = broadcast.subscribe()
    block0 = np.arange(1000, dtype=np.int16)
    _push_blocks(broadcast, block0)
    first = sub.read(512, timeout=0.1)
    np.testing.assert_array_equal(first, block0[:512])

    block1 = np.full(100, 10, dtype=np.int16)
    block2 = np.full(100, 20, dtype=np.int16)
    _push_blocks(broadcast, block1, block2)

    with pytest.raises(TimeoutError):
        sub.read(700, timeout=0.1)

    result = sub.read(688, timeout=0.1)
    assert len(result) == 688
    expected = np.concatenate([block0[512:], block1, block2])
    np.testing.assert_array_equal(result, expected)

def test_timeout_with_no_data_at_all() -> None:
    """Timeout без данных: _leftover остаётся пустым."""
    broadcast = BroadcastBuffer()
    sub = broadcast.subscribe()

    with pytest.raises(TimeoutError):
        sub.read(100, timeout=0.1)

    assert len(sub._leftover) == 0

# ─────────────────────────────────────────────────────────────────────
# Переполнение очереди
# ─────────────────────────────────────────────────────────────────────

def test_queue_overflow_drops_oldest() -> None:
    """Переполнение очереди: старые блоки выбрасываются (drop-oldest)."""
    broadcast = BroadcastBuffer()
    sub = broadcast.subscribe(maxsize=3)

    for i in range(5):
        block = np.full(100, i, dtype=np.int16)
        _push_blocks(broadcast, block)

    result = sub.read(300, timeout=0.1)
    assert len(result) == 300
    np.testing.assert_array_equal(result[:100], np.full(100, 2, dtype=np.int16))
    np.testing.assert_array_equal(result[100:200], np.full(100, 3, dtype=np.int16))
    np.testing.assert_array_equal(result[200:], np.full(100, 4, dtype=np.int16))