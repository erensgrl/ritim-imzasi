"""Owner: A1 (Ahmet). Checks config schema validation (section 6.1)."""

import pytest
import yaml

from src.utils.config import load_config, validate_config
from src.utils.paths import CONFIGS


def test_lstm_base_is_valid():
    cfg = load_config(CONFIGS / "lstm_base.yaml")
    assert cfg["kind"] == "siamese"
    assert cfg["model"]["encoder"] == "lstm"


def test_unknown_key_rejected():
    cfg = load_config(CONFIGS / "lstm_base.yaml")
    cfg["train"]["learning_rate"] = 0.01
    with pytest.raises(ValueError):
        validate_config(cfg)


def test_unknown_section_rejected():
    cfg = load_config(CONFIGS / "lstm_base.yaml")
    cfg["optimizer"] = {"name": "adam"}
    with pytest.raises(ValueError):
        validate_config(cfg)


def test_baseline_must_not_have_model_block():
    cfg = {"run_id": "m", "seed": 42, "kind": "manhattan", "data": {"k_enroll": 10}, "eval": {}}
    validate_config(cfg)
    cfg["model"] = {"encoder": "lstm"}
    with pytest.raises(ValueError):
        validate_config(cfg)


def test_run_id_must_match_file_name(tmp_path):
    cfg = {"run_id": "other", "seed": 42, "kind": "manhattan", "data": {"k_enroll": 10}, "eval": {}}
    path = tmp_path / "manhattan.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(path)
