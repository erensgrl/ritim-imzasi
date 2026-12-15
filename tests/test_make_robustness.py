"""Tests for scripts/make_robustness.py (A6)."""

from pathlib import Path

import pytest

from scripts.make_robustness import make_robustness_configs, write_configs
from src.utils.config import load_config
from src.utils.paths import CONFIGS


@pytest.fixture
def sources() -> list[dict]:
    return [
        load_config(CONFIGS / "baselines" / "manhattan.yaml"),
        load_config(CONFIGS / "lstm_base.yaml"),
    ]


def test_only_eval_attacks_change(sources: list[dict]) -> None:
    out = make_robustness_configs(sources, ["forgery_stat", "mimic"])
    for before, after in zip(sources, out, strict=True):
        assert after["eval"]["attacks"] == ["forgery_stat", "mimic"]
        after_rest = {k: v for k, v in after.items() if k != "eval"}
        before_rest = {k: v for k, v in before.items() if k != "eval"}
        assert after_rest == before_rest
        assert after["eval"]["protocol"] == before["eval"]["protocol"]
    assert sources[0]["eval"]["attacks"] == []  # sources untouched


def test_unknown_attack_raises(sources: list[dict]) -> None:
    with pytest.raises(ValueError):
        make_robustness_configs(sources, ["forgery_magic"])


def test_written_configs_load(sources: list[dict], tmp_path: Path) -> None:
    paths = write_configs(make_robustness_configs(sources, ["forgery_stat"]), tmp_path)
    assert [p.stem for p in paths] == ["manhattan", "lstm_base"]
    for path in paths:
        load_config(path)
