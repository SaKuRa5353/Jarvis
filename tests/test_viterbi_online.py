"""Регресс: пошаговый OnlineViterbi совпадает с полным HMM.viterbi."""

from __future__ import annotations

import numpy as np
import pytest

from src.mathcore.viterbi import HMM, OnlineViterbi


@pytest.fixture
def hmm() -> HMM:
    """Модель 2 состояния (0 — тишина, 1 — речь) с несимметричными переходами."""
    return HMM(
        n_states=2,
        A=np.array([[0.9, 0.1], [0.3, 0.7]]),
        pi=np.array([0.8, 0.2]),
        emissions=[(2.0, 5.0), (5.0, 2.0)],
    )


def test_online_matches_batch(hmm: HMM) -> None:
    rng = np.random.default_rng(42)
    for _ in range(20):
        # Синтетическая последовательность с участками тишины и речи
        probs = np.clip(
            np.concatenate([
                rng.uniform(0.0, 0.3, size=15),
                rng.uniform(0.7, 1.0, size=10),
                rng.uniform(0.0, 0.3, size=8),
                rng.uniform(0.6, 1.0, size=12),
            ]),
            0.0,
            1.0,
        )
        expected_path, expected_logp = hmm.viterbi(probs)

        ov = OnlineViterbi(hmm)
        online_states = [ov.step(float(p)) for p in probs]
        path, logp = ov.finish()

        assert path == expected_path
        assert logp == pytest.approx(expected_logp)
        # Текущее лучшее состояние на последнем шаге — конец пути
        assert online_states[-1] == expected_path[-1]


def test_online_empty_finish(hmm: HMM) -> None:
    ov = OnlineViterbi(hmm)
    assert ov.finish() == ([], 0.0)


def test_online_rejects_bad_prob(hmm: HMM) -> None:
    ov = OnlineViterbi(hmm)
    with pytest.raises(ValueError, match="должна принадлежать"):
        ov.step(1.5)
    with pytest.raises(ValueError, match="должна принадлежать"):
        ov.step(float("nan"))


def test_online_single_frame(hmm: HMM) -> None:
    ov = OnlineViterbi(hmm)
    ov.step(0.9)  # высокая вероятность речи
    path, _ = ov.finish()
    assert path == [1]