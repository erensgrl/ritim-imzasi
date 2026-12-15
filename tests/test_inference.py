"""Tests for src/inference.py DemoModel (B7, contract 5.8).

A tiny untrained LSTM stands in for ``lstm_best``; no CMU data or GPU is needed.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from src.data.events import EXPECTED_KEYS
from src.inference import ENROLL_ATTEMPTS, DemoModel
from src.models.encoders import build_encoder
from src.models.siamese import SiameseVerifier

MODEL_CFG: dict = {"encoder": "lstm", "hidden": 8, "layers": 1, "dropout": 0.0, "emb_dim": 8}
NORM_STATS: dict = {
    "mean": np.full((11, 3), 0.1).tolist(),
    "std": np.full((11, 3), 0.05).tolist(),
    "clip": 5.0,
}


def _events(rng: np.random.Generator, speed: float = 1.0) -> list[dict]:
    """One valid browser attempt; ``speed`` scales every interval."""
    events, down_ms = [], 0.0
    for t, key in enumerate(EXPECTED_KEYS):
        browser_key = "R" if key == "r" else key
        if t > 0:
            down_ms += rng.uniform(150, 250) * speed
        hold = rng.uniform(70, 120) * speed
        events.append({"key": browser_key, "code": "", "type": "down", "t_ms": down_ms})
        events.append({"key": browser_key, "code": "", "type": "up", "t_ms": down_ms + hold})
    return events


@pytest.fixture
def model(tmp_path: Path) -> DemoModel:
    run_dir = tmp_path / "lstm_best"
    verifier = SiameseVerifier(build_encoder(MODEL_CFG), MODEL_CFG, NORM_STATS)
    verifier.save(run_dir)
    threshold = {"threshold": 0.5, "run_id": "lstm_best", "source": "cmu_val", "created": "x"}
    path = tmp_path / "threshold.json"
    path.write_text(json.dumps(threshold), encoding="utf-8")
    return DemoModel(run_dir=run_dir, threshold_path=path)


def test_loads_threshold(model: DemoModel) -> None:
    assert model.threshold == 0.5
    assert model.threshold_info["source"] == "cmu_val"


def test_enroll_and_verify_return_contract_dict(model: DemoModel) -> None:
    rng = np.random.default_rng(0)
    template = model.enroll([_events(rng) for _ in range(ENROLL_ATTEMPTS)])
    result = model.verify(template, _events(rng))
    assert set(result) == {"score", "threshold", "accept"}
    assert isinstance(result["score"], float) and -1.0 <= result["score"] <= 1.0
    assert result["threshold"] == 0.5
    assert result["accept"] == (result["score"] >= 0.5)


def test_verify_is_deterministic(model: DemoModel) -> None:
    rng = np.random.default_rng(1)
    template = model.enroll([_events(rng) for _ in range(ENROLL_ATTEMPTS)])
    probe = _events(rng)
    assert model.verify(template, probe) == model.verify(template, probe)


def test_enroll_needs_ten_attempts(model: DemoModel) -> None:
    rng = np.random.default_rng(2)
    with pytest.raises(ValueError, match="10 attempts"):
        model.enroll([_events(rng) for _ in range(ENROLL_ATTEMPTS - 1)])


def test_invalid_attempt_raises(model: DemoModel) -> None:
    rng = np.random.default_rng(3)
    template = model.enroll([_events(rng) for _ in range(ENROLL_ATTEMPTS)])
    bad = _events(rng)
    bad.append({"key": "Backspace", "code": "Backspace", "type": "down", "t_ms": 5.0})
    with pytest.raises(ValueError, match="Backspace"):
        model.verify(template, bad)


def test_missing_files_raise(tmp_path: Path, model: DemoModel) -> None:
    with pytest.raises(FileNotFoundError):
        DemoModel(run_dir=tmp_path / "nope", threshold_path=tmp_path / "threshold.json")
    with pytest.raises(FileNotFoundError):
        DemoModel(run_dir=tmp_path / "lstm_best", threshold_path=tmp_path / "missing.json")
