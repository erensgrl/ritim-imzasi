"""Tests for the strict YAML config loader (A1, contract 6.1 and 9)."""

import copy
from pathlib import Path

import pytest
import yaml

from src.utils.config import load_config, validate_config

# Contract 6.1: configs/lstm_base.yaml, verbatim.
LSTM_BASE = """
run_id: lstm_base
seed: 42
kind: siamese              # siamese | manhattan | mahalanobis | ocsvm

data:
  k_enroll: 10             # enrollment samples per target (max 50)

model:                     # siamese only
  encoder: lstm            # lstm | gru | mlp
  hidden: 64
  layers: 2
  dropout: 0.2
  emb_dim: 32
  bidirectional: false
  pooling: last            # last | mean

loss:                      # siamese only
  type: triplet            # triplet | contrastive
  margin: 0.2

train:                     # siamese only
  device: auto             # auto | cpu | cuda
  lr: 0.001
  weight_decay: 0.00001
  P: 16
  K: 8
  steps_per_epoch: 200
  max_epochs: 100
  patience: 10

defense:                   # siamese only
  enabled: false
  forgery_file: forgery_stat_train.npz   # under data/attacks/
  ratio: 0.25
  lambda: 1.0
  margin: 0.2

eval:
  protocol: ours           # ours | killourhy
  attacks: []
"""

OCSVM = {
    "run_id": "ocsvm",
    "seed": 42,
    "kind": "ocsvm",
    "data": {"k_enroll": 10},
    "baseline": {"nu": 0.1},
    "eval": {"protocol": "ours", "attacks": []},
}


def _base() -> dict:
    return yaml.safe_load(LSTM_BASE)


def test_contract_example_loads(tmp_path: Path) -> None:
    path = tmp_path / "lstm_base.yaml"
    path.write_text(LSTM_BASE, encoding="utf-8")
    cfg = load_config(path)
    assert cfg["train"]["weight_decay"] == pytest.approx(1e-5)
    assert cfg["eval"]["attacks"] == []


def test_selected_from_is_optional_top_level_key() -> None:
    cfg = _base()
    cfg["run_id"] = "lstm_best"
    cfg["selected_from"] = "grid_03"
    validate_config(cfg, expected_run_id="lstm_best")


def test_baseline_config_is_valid() -> None:
    validate_config(copy.deepcopy(OCSVM))
    manhattan = {k: v for k, v in OCSVM.items() if k != "baseline"}
    validate_config({**manhattan, "run_id": "manhattan", "kind": "manhattan"})


def test_run_id_must_match_file_name(tmp_path: Path) -> None:
    path = tmp_path / "other_name.yaml"
    path.write_text(LSTM_BASE, encoding="utf-8")
    with pytest.raises(ValueError, match="run_id"):
        load_config(path)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda c: c.update(learning_rate=0.1),  # unknown top-level key
        lambda c: c["train"].update(epochs=5),  # unknown nested key
        lambda c: c["model"].pop("pooling"),  # missing nested key
        lambda c: c.pop("loss"),  # missing siamese block
        lambda c: c.pop("eval"),  # missing required block
        lambda c: c.update(baseline={"nu": 0.1}),  # block of another kind
        lambda c: c.update(kind="knn"),
        lambda c: c["model"].update(encoder="transformer"),
        lambda c: c["eval"].update(attacks=["zero_effort"]),
        lambda c: c["data"].update(k_enroll=51),
        lambda c: c["train"].update(P="16"),  # wrong type
        lambda c: c["train"].update(lr=True),  # bool is not a number
        lambda c: c["model"].update(bidirectional="no"),
    ],
)
def test_invalid_siamese_config_raises(mutate) -> None:
    cfg = _base()
    mutate(cfg)
    with pytest.raises(ValueError):
        validate_config(cfg)


def test_baseline_with_siamese_block_raises() -> None:
    cfg = copy.deepcopy(OCSVM)
    cfg["model"] = _base()["model"]
    with pytest.raises(ValueError, match="siamese"):
        validate_config(cfg)


def test_ocsvm_without_baseline_block_raises() -> None:
    cfg = copy.deepcopy(OCSVM)
    del cfg["baseline"]
    with pytest.raises(ValueError, match="baseline"):
        validate_config(cfg)
