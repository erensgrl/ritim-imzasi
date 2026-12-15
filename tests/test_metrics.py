"""Tests for src/eval/metrics.py (A3, contract 8)."""

import numpy as np
import pandas as pd
import pytest

from src.eval.metrics import attack_success_rate, compute_eer, per_user_eer, rates_at

GENUINE = np.array([0.9, 0.8, 0.7, 0.4])
IMPOSTOR = np.array([0.6, 0.5, 0.3, 0.2])


def test_separated_scores_give_zero_eer() -> None:
    genuine = np.array([3.0, 4.0, 5.0])
    impostor = np.array([0.0, 1.0, 2.0])
    eer, tau = compute_eer(genuine, impostor)
    assert eer == 0.0
    assert rates_at(genuine, impostor, tau) == (0.0, 0.0)


def test_identical_distributions_give_half_eer() -> None:
    rng = np.random.default_rng(0)
    eer, _ = compute_eer(rng.normal(size=5000), rng.normal(size=5000))
    assert abs(eer - 0.5) < 0.03


def test_eer_on_hand_example() -> None:
    eer, tau = compute_eer(GENUINE, IMPOSTOR)
    assert eer == pytest.approx(0.25)
    assert tau == pytest.approx(0.6)


def test_eer_matches_rates_at_threshold() -> None:
    rng = np.random.default_rng(1)
    genuine, impostor = rng.normal(1.0, 1.0, 3000), rng.normal(-1.0, 1.0, 3000)
    eer, tau = compute_eer(genuine, impostor)
    far, frr = rates_at(genuine, impostor, tau)
    assert far == pytest.approx(eer, abs=0.01)
    assert frr == pytest.approx(eer, abs=0.01)


def test_rates_at_hand_example() -> None:
    # tau 0.55: impostor 0.6 accepted (FAR 1/4), genuine 0.4 rejected (FRR 1/4).
    assert rates_at(GENUINE, IMPOSTOR, 0.55) == (0.25, 0.25)
    # Accept rule is score >= tau.
    assert rates_at(GENUINE, IMPOSTOR, 0.6) == (0.25, 0.25)
    assert rates_at(GENUINE, IMPOSTOR, 0.61) == (0.0, 0.25)


def test_attack_success_rate_hand_example() -> None:
    assert attack_success_rate(np.array([0.6, 0.5, 0.95]), 0.55) == pytest.approx(2 / 3)
    assert attack_success_rate(np.array([0.1, 0.2]), 0.55) == 0.0


def test_empty_or_nan_scores_raise() -> None:
    with pytest.raises(ValueError):
        compute_eer(np.array([]), IMPOSTOR)
    with pytest.raises(ValueError):
        rates_at(GENUINE, np.array([0.1, np.nan]), 0.5)
    with pytest.raises(ValueError):
        attack_success_rate(np.array([]), 0.5)


def test_per_user_eer() -> None:
    rows = []
    for g in (0.9, 0.8):
        rows.append(("s002", "genuine", "s002", g))
    for z in (0.1, 0.2):
        rows.append(("s002", "zero_effort", "s003", z))
    for g, z in zip(GENUINE, IMPOSTOR, strict=True):
        rows.append(("s003", "genuine", "s003", g))
        rows.append(("s003", "zero_effort", "s002", z))
    rows.append(("s003", "forgery_stat", "synthetic", 0.99))  # ignored by per-user EER
    scores = pd.DataFrame(rows, columns=["target", "probe_source", "probe_subject", "score"])

    result = per_user_eer(scores)
    assert result["target"].tolist() == ["s002", "s003"]
    assert result["eer"].tolist() == pytest.approx([0.0, 0.25])
    assert result["n_genuine"].tolist() == [2, 4]
    assert result["n_zero_effort"].tolist() == [2, 4]


def test_per_user_eer_needs_both_sources() -> None:
    scores = pd.DataFrame(
        [("s002", "genuine", "s002", 0.9)],
        columns=["target", "probe_source", "probe_subject", "score"],
    )
    with pytest.raises(ValueError):
        per_user_eer(scores)
