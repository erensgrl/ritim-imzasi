"""Tests for the training loop and grid script (A5). CPU only, tiny fake data, no network."""

import copy
import csv
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.make_grid import grid_run_id, make_grid_configs, write_grid
from src import train
from src.data.load_cmu import compute_norm_stats
from src.models.siamese import SiameseVerifier
from src.utils.config import load_config, validate_config
from src.utils.io import save_npz
from src.utils.paths import CONFIGS

TRAIN = ["s002", "s003", "s004", "s005"]
VAL = ["s007", "s008"]
TEST = ["s010"]


@pytest.fixture
def tiny_cfg() -> dict:
    cfg = copy.deepcopy(load_config(CONFIGS / "lstm_base.yaml"))
    cfg["run_id"] = "tiny"
    cfg["model"].update({"hidden": 8, "layers": 1, "emb_dim": 4})
    cfg["train"].update(
        {"device": "cpu", "P": 4, "K": 4, "steps_per_epoch": 3, "max_epochs": 4, "patience": 2}
    )
    validate_config(cfg)
    return cfg


@pytest.fixture
def fake_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Writes fake CMU data, splits and train-only norm stats; points train.py at them."""
    rng = np.random.default_rng(0)
    users = TRAIN + VAL + TEST
    rows = [(u, s, r) for u in users for s in range(1, 9) for r in range(1, 51)]
    subject = np.array([r[0] for r in rows])
    offset = np.array([0.02 * users.index(u) for u in subject], dtype=np.float32)
    X = (0.1 + offset[:, None, None] + rng.normal(0, 0.01, (len(rows), 11, 3))).astype(np.float32)
    X[:, 0, 1:] = 0.0
    data = {
        "X": X,
        "subject": subject,
        "session": np.array([r[1] for r in rows], dtype=np.int16),
        "rep": np.array([r[2] for r in rows], dtype=np.int16),
        "source": np.full(len(rows), "cmu"),
        "target": subject.copy(),
    }
    cmu_npz = tmp_path / "cmu.npz"
    save_npz(cmu_npz, data)
    splits = {
        "cmu": {"train_users": TRAIN, "val_users": VAL, "test_users": TEST},
        "cmu_protocol": {
            "enroll": {"session": 1, "reps": [41, 50]},
            "genuine_probe": {"sessions": [5, 8]},
            "zero_effort": {"session": 1, "reps_val": [1, 50], "reps_test": [1, 5]},
        },
    }
    splits_file = tmp_path / "splits.json"
    splits_file.write_text(json.dumps(splits), encoding="utf-8")
    stats_file = tmp_path / "norm_stats.json"
    stats_file.write_text(json.dumps(compute_norm_stats(X, subject, TRAIN)), encoding="utf-8")

    monkeypatch.setattr(train, "CMU_NPZ", cmu_npz)
    monkeypatch.setattr(train, "SPLITS_FILE", splits_file)
    monkeypatch.setattr(train, "NORM_STATS_FILE", stats_file)
    return tmp_path


def test_train_siamese_writes_log_and_best_model(tiny_cfg: dict, fake_data: Path) -> None:
    run_dir = fake_data / "runs" / "tiny"
    verifier = train.train_siamese(tiny_cfg, run_dir)

    assert isinstance(verifier, SiameseVerifier)
    assert (run_dir / "model.pt").exists()
    with (run_dir / "train_log.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0]) == ["epoch", "train_loss", "val_eer", "lr", "seconds"]
    assert 1 <= len(rows) <= tiny_cfg["train"]["max_epochs"]
    val_eers = [float(r["val_eer"]) for r in rows]
    assert all(0.0 <= e <= 1.0 for e in val_eers)
    assert all(np.isfinite(float(r["train_loss"])) for r in rows)

    # The saved model is the best epoch: re-scoring it reproduces the best val EER.
    sets = train.build_cmu_sets(*train.load_inputs()[:2], "val", 10)
    assert train.validation_eer(verifier, sets) == pytest.approx(min(val_eers), abs=1e-6)


def test_early_stopping(tiny_cfg: dict, fake_data: Path) -> None:
    tiny_cfg["train"].update({"max_epochs": 50, "patience": 1, "lr": 0.0})  # lr 0: no progress
    train.train_siamese(tiny_cfg, fake_data / "runs" / "tiny")
    with (fake_data / "runs" / "tiny" / "train_log.csv").open(encoding="utf-8") as f:
        assert len(list(csv.DictReader(f))) == 2  # epoch 1 is best, epoch 2 is stale -> stop


def test_stale_norm_stats_are_rejected(tiny_cfg: dict, fake_data: Path) -> None:
    stats_file = fake_data / "norm_stats.json"
    stats = json.loads(stats_file.read_text(encoding="utf-8"))
    stats["n_samples"] += 1
    stats_file.write_text(json.dumps(stats), encoding="utf-8")
    with pytest.raises(ValueError):
        train.train_siamese(tiny_cfg, fake_data / "runs" / "tiny")


def _write_forgeries(
    folder: Path, monkeypatch: pytest.MonkeyPatch, targets: list[str], source: str = "forgery_stat"
) -> None:
    """Writes a fake forgery_stat_train.npz (20 per target) and points train.py at it."""
    rng = np.random.default_rng(1)
    n = 20 * len(targets)
    X = (0.1 + rng.normal(0, 0.01, (n, 11, 3))).astype(np.float32)
    X[:, 0, 1:] = 0.0
    attacks = folder / "attacks"
    save_npz(
        attacks / "forgery_stat_train.npz",
        {
            "X": X,
            "subject": np.full(n, "synthetic"),
            "session": np.zeros(n, dtype=np.int16),
            "rep": np.tile(np.arange(1, 21), len(targets)).astype(np.int16),
            "source": np.full(n, source),
            "target": np.repeat(targets, 20),
        },
    )
    monkeypatch.setattr(train, "DATA_ATTACKS", attacks)


def test_defense_training_runs_and_changes_the_loss(
    tiny_cfg: dict, fake_data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_forgeries(fake_data, monkeypatch, TRAIN)
    plain = copy.deepcopy(tiny_cfg)
    plain["train"]["max_epochs"] = 1
    train.train_siamese(plain, fake_data / "runs" / "plain")

    defended = copy.deepcopy(plain)
    defended["defense"]["enabled"] = True
    verifier = train.train_siamese(defended, fake_data / "runs" / "defended")

    assert isinstance(verifier, SiameseVerifier)
    assert (fake_data / "runs" / "defended" / "model.pt").exists()
    losses = []
    for name in ("plain", "defended"):
        with (fake_data / "runs" / name / "train_log.csv").open(encoding="utf-8") as f:
            losses.append(float(next(csv.DictReader(f))["train_loss"]))
    assert losses[0] != losses[1]


def test_defense_rejects_forgeries_of_val_users(
    tiny_cfg: dict, fake_data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_forgeries(fake_data, monkeypatch, TRAIN + [VAL[0]])
    tiny_cfg["defense"]["enabled"] = True
    with pytest.raises(ValueError, match="non-training users"):
        train.train_siamese(tiny_cfg, fake_data / "runs" / "tiny")


def test_defense_rejects_other_sources_and_missing_file(
    tiny_cfg: dict, fake_data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tiny_cfg["defense"]["enabled"] = True
    monkeypatch.setattr(train, "DATA_ATTACKS", fake_data / "no_attacks")
    with pytest.raises(FileNotFoundError):
        train.train_siamese(tiny_cfg, fake_data / "runs" / "tiny")
    _write_forgeries(fake_data, monkeypatch, TRAIN, source="forgery_gan")
    with pytest.raises(ValueError, match="forgery_stat"):
        train.train_siamese(tiny_cfg, fake_data / "runs" / "tiny")


def test_resolve_device() -> None:
    assert train.resolve_device("cpu") == "cpu"
    assert train.resolve_device("auto") in ("cpu", "cuda")


def test_lstm_base_config_is_valid() -> None:
    cfg = load_config(CONFIGS / "lstm_base.yaml")
    assert cfg["kind"] == "siamese"
    assert cfg["eval"]["attacks"] == []


def test_make_grid_writes_12_valid_configs(tmp_path: Path) -> None:
    base = load_config(CONFIGS / "lstm_base.yaml")
    paths = write_grid(make_grid_configs(base), tmp_path)
    assert len(paths) == 12
    run_ids = set()
    for path in paths:
        cfg = load_config(path)  # file stem must equal run_id
        run_ids.add(cfg["run_id"])
        assert cfg["model"]["hidden"] in (32, 64, 128)
        assert cfg["model"]["layers"] in (1, 2)
        assert cfg["loss"]["margin"] in (0.2, 0.5)
        assert cfg["train"] == base["train"]
    assert len(run_ids) == 12
    assert grid_run_id(64, 2, 0.2) == "grid_h64_l2_m02"
