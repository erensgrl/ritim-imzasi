"""Tests for src.attacks (contract 5.6, 8)."""

from __future__ import annotations

import numpy as np
import pytest

from src.attacks.make_attacks import build_forgeries
from src.attacks.statistical import MIN_INTERVAL_S, generate


def _fake_user(rng: np.random.Generator, m: int, h_mu: float, dd_mu: float) -> np.ndarray:
    """(m, 11, 3) float32 consistent raw sequences, seconds."""
    h = rng.normal(h_mu, 0.01, size=(m, 11)).clip(0.03)
    dd = rng.normal(dd_mu, 0.03, size=(m, 10)).clip(0.03)
    X = np.zeros((m, 11, 3))
    X[:, :, 0] = h
    X[:, 1:, 1] = dd
    X[:, 1:, 2] = dd - h[:, :-1]
    return X.astype(np.float32)


@pytest.fixture
def leaked() -> np.ndarray:
    return _fake_user(np.random.default_rng(0), 10, 0.10, 0.25)


def test_shape_and_dtype(leaked: np.ndarray) -> None:
    out = generate(leaked, 50, seed=1)
    assert out.shape == (50, 11, 3)
    assert out.dtype == np.float32


def test_lower_bounds(leaked: np.ndarray) -> None:
    noisy = leaked.copy()
    noisy[:, :, 0] = 0.012  # tiny mean -> many samples would fall below the bound
    out = generate(noisy, 500, seed=2)
    assert (out[:, :, 0] >= MIN_INTERVAL_S - 1e-7).all()
    assert (out[:, 1:, 1] >= MIN_INTERVAL_S - 1e-7).all()


def test_ud_consistency_and_first_row(leaked: np.ndarray) -> None:
    out = generate(leaked, 100, seed=3)
    np.testing.assert_allclose(out[:, 1:, 2], out[:, 1:, 1] - out[:, :-1, 0], atol=1e-6)
    assert (out[:, 0, 1] == 0).all() and (out[:, 0, 2] == 0).all()


def test_same_seed_same_output(leaked: np.ndarray) -> None:
    np.testing.assert_array_equal(generate(leaked, 20, seed=7), generate(leaked, 20, seed=7))
    assert not np.array_equal(generate(leaked, 20, seed=7), generate(leaked, 20, seed=8))


def test_mean_close_to_target(leaked: np.ndarray) -> None:
    out = generate(leaked, 2000, seed=4)
    np.testing.assert_allclose(out[:, :, 0].mean(0), leaked[:, :, 0].mean(0), atol=0.005)
    np.testing.assert_allclose(out[:, 1:, 1].mean(0), leaked[:, 1:, 1].mean(0), atol=0.01)


def test_bad_input_raises() -> None:
    with pytest.raises(ValueError):
        generate(np.zeros((10, 31), dtype=np.float32), 5, seed=0)
    with pytest.raises(ValueError):
        generate(np.zeros((0, 11, 3), dtype=np.float32), 5, seed=0)


def _fake_cmu() -> tuple[dict, dict]:
    rng = np.random.default_rng(5)
    users = ["s002", "s003", "s004"]
    xs, subj, sess, rep = [], [], [], []
    for i, u in enumerate(users):
        for s in range(1, 9):
            xs.append(_fake_user(rng, 50, 0.08 + 0.02 * i, 0.2 + 0.05 * i))
            subj += [u] * 50
            sess += [s] * 50
            rep += list(range(1, 51))
    X = np.concatenate(xs)
    cmu = {
        "X": X,
        "subject": np.array(subj),
        "session": np.array(sess, dtype=np.int16),
        "rep": np.array(rep, dtype=np.int16),
        "source": np.array(["cmu"] * len(subj)),
        "target": np.array(subj),
    }
    splits = {
        "cmu": {"train_users": ["s002", "s003"], "val_users": ["s004"], "test_users": []},
        "cmu_protocol": {"leaked": {"session": 2, "reps": [1, 10]}, "forgeries_per_target": 50},
    }
    return cmu, splits


def test_build_forgeries_val_schema_and_leak_only() -> None:
    cmu, splits = _fake_cmu()
    out = build_forgeries(cmu, splits, "stat", "val", seed=42)
    assert out["X"].shape == (50, 11, 3)
    assert set(out["target"].tolist()) == {"s004"}
    assert set(out["subject"].tolist()) == {"synthetic"}
    assert set(out["source"].tolist()) == {"forgery_stat"}
    assert (out["session"] == 0).all()
    assert out["rep"].tolist() == list(range(1, 51))

    # Changing non-leaked samples must not change the forgeries.
    cmu2 = {k: v.copy() for k, v in cmu.items()}
    not_leaked = ~((cmu2["session"] == 2) & (cmu2["rep"] <= 10))
    cmu2["X"][not_leaked] *= 3.0
    np.testing.assert_array_equal(build_forgeries(cmu2, splits, "stat", "val", 42)["X"], out["X"])


def test_build_forgeries_train_only_train_users_and_leak_only() -> None:
    """Contract 9.4: 100 per train user, from session 2 reps 1-10 only."""
    cmu, splits = _fake_cmu()
    out = build_forgeries(cmu, splits, "stat", "train", seed=42)
    assert out["X"].shape == (200, 11, 3)
    assert set(out["target"].tolist()) == {"s002", "s003"}

    cmu2 = {k: v.copy() for k, v in cmu.items()}
    not_leaked = ~((cmu2["session"] == 2) & (cmu2["rep"] <= 10))
    cmu2["X"][not_leaked] *= 3.0
    np.testing.assert_array_equal(build_forgeries(cmu2, splits, "stat", "train", 42)["X"], out["X"])
