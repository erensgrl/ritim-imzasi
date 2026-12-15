"""Unit tests for classical baseline verifiers (B3)."""

from __future__ import annotations

import pickle

import numpy as np
import pytest

import src.baselines.manhattan as manhattan_mod
import src.baselines.ocsvm as ocsvm_mod
import src.data.sequence as seq_mod
from src.baselines.mahalanobis import MahalanobisVerifier
from src.baselines.manhattan import ManhattanScaledVerifier
from src.baselines.ocsvm import OCSVMVerifier


def _fallback_to_flat31(seq: np.ndarray) -> np.ndarray:
    flat = np.empty(31, dtype=np.float32)
    flat[0] = seq[0, 0]
    for t in range(1, 11):
        base = 1 + (t - 1) * 3
        flat[base] = seq[t, 1]
        flat[base + 1] = seq[t, 2]
        flat[base + 2] = seq[t, 0]
    return flat


def _fallback_normalize(X: np.ndarray, stats: dict) -> np.ndarray:
    mean = np.asarray(stats["mean"], dtype=np.float32)
    std = np.asarray(stats["std"], dtype=np.float32)
    clip = float(stats.get("clip", 5.0))
    return np.clip((X - mean) / std, -clip, clip).astype(np.float32)


@pytest.fixture(autouse=True)
def _ensure_sequence_ops(monkeypatch: pytest.MonkeyPatch) -> None:
    """Uses real src.data.sequence functions when implemented, or fallback before B1 merges."""
    probe = np.zeros((11, 3), dtype=np.float32)
    try:
        seq_mod.to_flat31(probe)
    except NotImplementedError:
        monkeypatch.setattr(manhattan_mod, "to_flat31", _fallback_to_flat31)

    dummy_stats = {"mean": [0.0, 0.0, 0.0], "std": [1.0, 1.0, 1.0], "clip": 5.0}
    try:
        seq_mod.normalize(probe[None, ...], dummy_stats)
    except NotImplementedError:
        monkeypatch.setattr(ocsvm_mod, "normalize", _fallback_normalize)


def _make_synthetic_users(
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Creates separable synthetic (N, 11, 3) keystroke sequences for 2 users."""
    rng = np.random.default_rng(seed)
    base_a = rng.uniform(0.08, 0.18, size=(1, 11, 3)).astype(np.float32)
    base_b = rng.uniform(0.25, 0.45, size=(1, 11, 3)).astype(np.float32)

    enroll_a = base_a + rng.normal(0.0, 0.01, size=(40, 11, 3)).astype(np.float32)
    genuine_a = base_a + rng.normal(0.0, 0.01, size=(15, 11, 3)).astype(np.float32)
    impostor_b = base_b + rng.normal(0.0, 0.01, size=(15, 11, 3)).astype(np.float32)

    for arr in (enroll_a, genuine_a, impostor_b):
        arr[:, 0, 1] = 0.0
        arr[:, 0, 2] = 0.0

    return enroll_a, genuine_a, impostor_b


@pytest.mark.parametrize("verifier_kind", ["manhattan", "mahalanobis", "ocsvm"])
def test_baseline_verifier_separates_genuine_from_impostor(verifier_kind: str) -> None:
    enroll_a, genuine_a, impostor_b = _make_synthetic_users()

    if verifier_kind == "manhattan":
        verifier = ManhattanScaledVerifier()
    elif verifier_kind == "mahalanobis":
        verifier = MahalanobisVerifier()
    else:
        combined = np.concatenate([enroll_a, impostor_b], axis=0)
        norm_stats = {
            "mean": combined.mean(axis=(0, 1)).tolist(),
            "std": np.maximum(combined.std(axis=(0, 1)), 1e-6).tolist(),
            "clip": 5.0,
        }
        verifier = OCSVMVerifier(nu=0.1, norm_stats=norm_stats)

    template = verifier.enroll(enroll_a)
    restored = pickle.loads(pickle.dumps(template))

    genuine_scores = verifier.score(restored, genuine_a)
    impostor_scores = verifier.score(restored, impostor_b)

    assert genuine_scores.shape == (genuine_a.shape[0],)
    assert impostor_scores.shape == (impostor_b.shape[0],)
    assert genuine_scores.dtype == np.float64
    assert impostor_scores.dtype == np.float64
    assert np.all(np.isfinite(genuine_scores))
    assert np.all(np.isfinite(impostor_scores))
    assert float(np.mean(genuine_scores)) > float(np.mean(impostor_scores))
