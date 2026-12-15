"""Tests for scripts/make_ablation.py (A5)."""

import copy
from pathlib import Path

import pytest

from scripts.make_ablation import ABLATIONS, make_ablation_configs, write_configs
from src.utils.config import load_config
from src.utils.paths import CONFIGS


@pytest.fixture
def best() -> dict:
    cfg = copy.deepcopy(load_config(CONFIGS / "lstm_base.yaml"))
    cfg["run_id"] = "lstm_best"
    cfg["selected_from"] = "grid_h32_l1_m05"
    return cfg


def test_each_ablation_changes_exactly_one_value(best: dict) -> None:
    configs = make_ablation_configs(best)
    assert [c["run_id"] for c in configs] == list(ABLATIONS)
    for cfg in configs:
        block, key, value = ABLATIONS[cfg["run_id"]]
        assert cfg[block][key] == value
        assert "selected_from" not in cfg
        restored = copy.deepcopy(cfg)
        restored[block][key] = best[block][key]
        restored["run_id"] = "lstm_best"
        restored["selected_from"] = best["selected_from"]
        assert restored == best


def test_requires_frozen_best(best: dict) -> None:
    del best["selected_from"]
    with pytest.raises(ValueError):
        make_ablation_configs(best)


def test_written_configs_load(best: dict, tmp_path: Path) -> None:
    paths = write_configs(make_ablation_configs(best), tmp_path / "ablation")
    assert [p.stem for p in paths] == list(ABLATIONS)
    for path in paths:
        load_config(path)  # schema + file name == run_id
