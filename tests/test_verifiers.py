"""Unit tests for classical baseline verifiers (B3, contract 5.2 and 8)."""

import json
import pickle
from pathlib import Path

import numpy as np
import pytest

import src.eval.verifier as verifier_mod
from src.baselines.mahalanobis import MahalanobisVerifier
from src.baselines.manhattan import ManhattanScaledVerifier
from src.baselines.ocsvm import OCSVMVerifier
from src.eval.verifier import Verifier, build_verifier
from src.utils.config import load_config
from src.utils.paths import CONFIGS

BASELINE_CONFIGS = ["manhattan", "mahalanobis", "ocsvm", "manhattan_killourhy"]


def _make_synthetic_users(seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Creates separable synthetic (N, 11, 3) raw sequences for 2 users."""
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


def _norm_stats(X: np.ndarray) -> dict:
    std = X.std(axis=0)
    return {
        "mean": X.mean(axis=0).tolist(),
        "std": np.where(std == 0.0, 1.0, std).tolist(),
        "clip": 5.0,
    }


def _make_verifier(kind: str, X_for_stats: np.ndarray) -> Verifier:
    if kind == "manhattan":
        return ManhattanScaledVerifier()
    if kind == "mahalanobis":
        return MahalanobisVerifier()
    return OCSVMVerifier(nu=0.1, norm_stats=_norm_stats(X_for_stats))


@pytest.mark.parametrize("kind", ["manhattan", "mahalanobis", "ocsvm"])
def test_baseline_verifier_separates_genuine_from_impostor(kind: str) -> None:
    enroll_a, genuine_a, impostor_b = _make_synthetic_users()
    verifier = _make_verifier(kind, np.concatenate([enroll_a, impostor_b]))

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
    assert genuine_scores.min() > impostor_scores.max()


@pytest.mark.parametrize("kind", ["manhattan", "mahalanobis", "ocsvm"])
def test_enroll_with_k5_and_single_probe(kind: str) -> None:
    enroll_a, genuine_a, _ = _make_synthetic_users()
    verifier = _make_verifier(kind, enroll_a)
    template = verifier.enroll(enroll_a[:5])
    assert verifier.score(template, genuine_a[:1]).shape == (1,)


def test_manhattan_score_matches_contract_formula() -> None:
    enroll_a, genuine_a, _ = _make_synthetic_users()
    verifier = ManhattanScaledVerifier()
    template = verifier.enroll(enroll_a)
    flat_enroll = enroll_a.reshape(len(enroll_a), -1)
    flat_probe = genuine_a.reshape(len(genuine_a), -1)
    mu = flat_enroll.mean(axis=0)
    mad = np.abs(flat_enroll - mu).mean(axis=0)
    expected = -(np.abs(flat_probe - mu) / (mad + 1e-6)).sum(axis=1)
    np.testing.assert_allclose(verifier.score(template, genuine_a), expected, rtol=1e-4)


@pytest.mark.parametrize("name", BASELINE_CONFIGS)
def test_baseline_configs_load_and_build(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stats_file = tmp_path / "norm_stats.json"
    stats_file.write_text(json.dumps(_norm_stats(_make_synthetic_users()[0])), encoding="utf-8")
    monkeypatch.setattr(verifier_mod, "NORM_STATS_FILE", stats_file)

    cfg = load_config(CONFIGS / "baselines" / f"{name}.yaml")
    verifier = build_verifier(cfg)
    assert verifier.name == cfg["kind"]
