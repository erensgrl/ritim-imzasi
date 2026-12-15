"""Tests for scripts/make_demo_threshold.py (A6; contracts 7.2 and 9.17)."""

import json
from pathlib import Path

import pandas as pd
import pytest

from scripts.make_demo_threshold import demo_threshold, write_demo_threshold

SCHEMA: set[str] = {"threshold", "run_id", "source", "created"}


@pytest.fixture
def run_dir(tmp_path: Path) -> Path:
    path = tmp_path / "lstm_best"
    path.mkdir()
    return path


def test_demo_threshold_separates_scores() -> None:
    scores = pd.DataFrame(
        {
            "probe_source": ["genuine"] * 3 + ["zero_effort"] * 3 + ["mimic"],
            "score": [0.9, 0.8, 0.7, 0.3, 0.2, 0.1, 0.95],
        }
    )
    eer, threshold = demo_threshold(scores)
    assert eer == 0.0
    assert 0.3 <= threshold <= 0.7


def test_cmu_val_source_copies_val_threshold(run_dir: Path, tmp_path: Path) -> None:
    metrics = {"run_id": "lstm_best", "split": "val", "eer": 0.113, "threshold": 0.6477}
    (run_dir / "metrics_val.json").write_text(json.dumps(metrics), encoding="utf-8")
    out = tmp_path / "demo" / "threshold.json"
    write_demo_threshold(run_dir, out)
    record = json.loads(out.read_text(encoding="utf-8"))
    assert set(record) == SCHEMA
    assert record == {**record, "threshold": 0.6477, "run_id": "lstm_best", "source": "cmu_val"}


def test_collected_source_uses_collected_scores(run_dir: Path, tmp_path: Path) -> None:
    scores = pd.DataFrame(
        {"probe_source": ["genuine", "genuine", "zero_effort"], "score": [0.9, 0.8, 0.1]}
    )
    scores.to_csv(run_dir / "scores_collected.csv", index=False)
    out = tmp_path / "threshold.json"
    record = write_demo_threshold(run_dir, out, source="collected")
    assert set(record) == SCHEMA
    assert record["source"] == "collected" and 0.1 <= record["threshold"] <= 0.8


@pytest.mark.parametrize("source", ["cmu_val", "collected"])
def test_missing_input_raises(run_dir: Path, tmp_path: Path, source: str) -> None:
    with pytest.raises(FileNotFoundError):
        write_demo_threshold(run_dir, tmp_path / "threshold.json", source=source)


def test_unknown_source_raises(run_dir: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        write_demo_threshold(run_dir, tmp_path / "threshold.json", source="test")
