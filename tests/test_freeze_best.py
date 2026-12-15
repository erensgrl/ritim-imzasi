"""Tests for scripts/freeze_best.py (A5; contract 9.2 and 9.10)."""

import json
from pathlib import Path

import pytest
import yaml

from scripts.freeze_best import (
    GridResult,
    collect_results,
    count_parameters,
    freeze,
    select_best,
)
from scripts.make_grid import make_grid_configs, write_grid
from src.utils.config import load_config
from src.utils.paths import CONFIGS


def test_select_best_lowest_eer_without_ties() -> None:
    results = [GridResult("grid_a", 0.20, 100), GridResult("grid_b", 0.15, 900)]
    assert select_best(results).run_id == "grid_b"


def test_select_best_tie_goes_to_smaller_model() -> None:
    results = [
        GridResult("grid_big", 0.150, 900),
        GridResult("grid_small", 0.159, 100),
        GridResult("grid_out", 0.161, 10),
    ]
    assert select_best(results).run_id == "grid_small"


def test_select_best_empty_raises() -> None:
    with pytest.raises(ValueError):
        select_best([])


def test_count_parameters_grows_with_hidden() -> None:
    small = {"encoder": "lstm", "hidden": 32, "layers": 1, "dropout": 0.0, "emb_dim": 32}
    big = dict(small, hidden=128)
    assert 0 < count_parameters(small) < count_parameters(big)


@pytest.fixture
def grid_env(tmp_path: Path) -> tuple[Path, Path]:
    """Fake configs/ and results/runs/ with two finished grid runs."""
    configs_dir = tmp_path / "configs"
    runs_dir = tmp_path / "runs"
    base = load_config(CONFIGS / "lstm_base.yaml")
    write_grid(make_grid_configs(base), configs_dir / "grid")
    for run_id, eer in (("grid_h32_l1_m02", 0.165), ("grid_h128_l2_m05", 0.160)):
        run_dir = runs_dir / run_id
        run_dir.mkdir(parents=True)
        (run_dir / "model.pt").write_bytes(b"fake")
        metrics = {"run_id": run_id, "split": "val", "k_enroll": 10, "eer": eer}
        (run_dir / "metrics_val.json").write_text(json.dumps(metrics), encoding="utf-8")
    return configs_dir, runs_dir


def test_collect_and_select_only_finished_runs(grid_env: tuple[Path, Path]) -> None:
    configs_dir, runs_dir = grid_env
    results = collect_results(runs_dir, configs_dir)
    assert [r.run_id for r in results] == ["grid_h128_l2_m05", "grid_h32_l1_m02"]
    assert select_best(results).run_id == "grid_h32_l1_m02"  # 0.005 apart: smaller wins


def test_freeze_copies_run_and_writes_config(grid_env: tuple[Path, Path]) -> None:
    configs_dir, runs_dir = grid_env
    path = freeze("grid_h32_l1_m02", runs_dir, configs_dir)

    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert path == configs_dir / "lstm_best.yaml"
    assert cfg["run_id"] == "lstm_best"
    assert cfg["selected_from"] == "grid_h32_l1_m02"
    assert cfg["model"]["hidden"] == 32
    load_config(path)  # passes schema validation, file name matches run_id

    best_dir = runs_dir / "lstm_best"
    assert (best_dir / "model.pt").read_bytes() == b"fake"
    assert yaml.safe_load((best_dir / "config.yaml").read_text(encoding="utf-8")) == cfg
    metrics = json.loads((best_dir / "metrics_val.json").read_text(encoding="utf-8"))
    assert metrics["run_id"] == "lstm_best"
    assert (runs_dir / "grid_h32_l1_m02" / "model.pt").exists()  # source untouched

    with pytest.raises(FileExistsError):
        freeze("grid_h32_l1_m02", runs_dir, configs_dir)
    freeze("grid_h128_l2_m05", runs_dir, configs_dir, overwrite=True)


def test_freeze_rejects_tested_or_unknown_runs(grid_env: tuple[Path, Path]) -> None:
    configs_dir, runs_dir = grid_env
    (runs_dir / "grid_h32_l1_m02" / "metrics_test.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError):
        freeze("grid_h32_l1_m02", runs_dir, configs_dir)
    with pytest.raises(ValueError):
        freeze("lstm_base", runs_dir, configs_dir)
    with pytest.raises(FileNotFoundError):
        freeze("grid_h64_l1_m02", runs_dir, configs_dir)
