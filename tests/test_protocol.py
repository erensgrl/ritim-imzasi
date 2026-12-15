"""Tests for src/eval/protocol.py (A3, contract 8) with a fake verifier and tiny fake data."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.eval import protocol
from src.eval.verifier import Verifier
from src.utils.io import save_npz

TRAIN = ["s002", "s003"]
VAL = ["s004", "s005", "s007"]
TEST = ["s008", "s010", "s011", "s012"]
ALL_USERS = TRAIN + VAL + TEST

SPLITS = {
    "version": 1,
    "seed": 42,
    "cmu": {"train_users": TRAIN, "val_users": VAL, "test_users": TEST},
    "cmu_protocol": {
        "enroll": {"session": 1, "reps": [41, 50]},
        "leaked": {"session": 2, "reps": [1, 10]},
        "genuine_probe": {"sessions": [5, 8]},
        "zero_effort": {"session": 1, "reps_val": [1, 50], "reps_test": [1, 5]},
        "forgeries_per_target": 50,
    },
    "collected_protocol": {
        "targets": ["u01", "u02", "u03"],
        "enroll_reps": [1, 10],
        "leaked_reps": [11, 20],
        "genuine_probe_reps": [21, 30],
        "zero_effort_reps": [1, 5],
    },
}


class MeanVerifier(Verifier):
    """Fake verifier: template = mean sample, score = minus mean absolute difference."""

    name = "fake"

    def __init__(self) -> None:
        self.enroll_sizes: list[int] = []

    def enroll(self, X_enroll: np.ndarray) -> object:
        self.enroll_sizes.append(X_enroll.shape[0])
        return X_enroll.mean(axis=0)

    def score(self, template: object, X_probe: np.ndarray) -> np.ndarray:
        return -np.abs(X_probe - template).mean(axis=(1, 2)).astype(np.float64)


def _records(
    subjects: list[str], sessions: list[int], reps: int, source: str, rng: np.random.Generator
) -> dict[str, np.ndarray]:
    rows = [(s, sess, r) for s in subjects for sess in sessions for r in range(1, reps + 1)]
    subject = np.array([r[0] for r in rows])
    offsets = {s: 0.05 * i for i, s in enumerate(sorted(set(subjects)))}
    base = np.array([offsets[s] for s in subject], dtype=np.float32)[:, None, None]
    X = (0.1 + base + rng.normal(0.0, 0.01, size=(len(rows), 11, 3))).astype(np.float32)
    return {
        "X": X,
        "subject": subject,
        "session": np.array([r[1] for r in rows], dtype=np.int16),
        "rep": np.array([r[2] for r in rows], dtype=np.int16),
        "source": np.full(len(rows), source),
        "target": subject.copy(),
    }


def _concat(parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    return {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}


def _forgeries(targets: list[str], n: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    total = len(targets) * n
    return {
        "X": rng.uniform(0.05, 0.3, size=(total, 11, 3)).astype(np.float32),
        "subject": np.full(total, "synthetic"),
        "session": np.zeros(total, dtype=np.int16),
        "rep": np.tile(np.arange(1, n + 1, dtype=np.int16), len(targets)),
        "source": np.full(total, "forgery_stat"),
        "target": np.repeat(np.array(targets), n),
    }


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Writes fake splits, CMU and collected data and points the protocol module at them."""
    rng = np.random.default_rng(0)
    splits_file = tmp_path / "splits" / "splits.json"
    splits_file.parent.mkdir()
    splits_file.write_text(json.dumps(SPLITS), encoding="utf-8")

    cmu_npz = tmp_path / "data" / "processed" / "cmu.npz"
    save_npz(cmu_npz, _records(ALL_USERS, list(range(1, 9)), 50, "cmu", rng))

    team = _records(["u01", "u02", "u03"], [1], 30, "collected", rng)
    volunteer = _records(["u04"], [1], 10, "collected", rng)
    mimic = _records(["u01", "u02", "u03"], [1], 10, "mimic", rng)
    mimic["target"] = np.array(
        [{"u01": "u02", "u02": "u03", "u03": "u01"}[s] for s in mimic["subject"]]
    )
    collected_npz = tmp_path / "data" / "collected" / "collected.npz"
    save_npz(collected_npz, _concat([team, volunteer, mimic]))

    monkeypatch.setattr(protocol, "SPLITS_FILE", splits_file)
    monkeypatch.setattr(protocol, "CMU_NPZ", cmu_npz)
    monkeypatch.setattr(protocol, "COLLECTED_NPZ", collected_npz)
    monkeypatch.setattr(protocol, "DATA_ATTACKS", tmp_path / "data" / "attacks")
    return tmp_path


def _cfg(
    attacks: list[str] | None = None, kind: str = "manhattan", eval_protocol: str = "ours"
) -> dict:
    return {
        "run_id": "fake_run",
        "seed": 42,
        "kind": kind,
        "data": {"k_enroll": 10},
        "eval": {"protocol": eval_protocol, "attacks": attacks or []},
    }


def test_val_counts_and_files(env: Path) -> None:
    run_dir = env / "runs" / "fake_run"
    verifier = MeanVerifier()
    metrics = protocol.evaluate(verifier, "val", _cfg(), run_dir)

    assert metrics["n_genuine"] == 3 * 200  # sessions 5-8 x 50 reps
    assert metrics["n_zero_effort"] == 3 * 2 * 50  # other val users, session 1, reps 1-50
    assert verifier.enroll_sizes == [10, 10, 10]
    assert metrics["eer"] < 0.05
    assert metrics["attacks"] == {}
    expected_keys = {
        "run_id", "split", "k_enroll", "eer", "threshold", "far", "frr", "auc",
        "eer_per_user_mean", "eer_per_user_std", "n_genuine", "n_zero_effort", "attacks",
        "created",
    }  # fmt: skip
    assert set(metrics) == expected_keys

    scores = pd.read_csv(run_dir / "scores_val.csv")
    assert list(scores.columns) == ["target", "probe_source", "probe_subject", "score"]
    assert len(scores) == 600 + 300
    assert set(scores["target"]) == set(VAL)
    assert not set(scores["probe_subject"]) & set(TRAIN + TEST)
    assert json.loads((run_dir / "metrics_val.json").read_text()) == metrics
    assert (run_dir / "config.yaml").exists()


def test_test_split_needs_val_threshold(env: Path) -> None:
    with pytest.raises(FileNotFoundError):
        protocol.evaluate(MeanVerifier(), "test", _cfg(), env / "runs" / "fake_run")


def test_test_split_uses_val_threshold(env: Path) -> None:
    run_dir = env / "runs" / "fake_run"
    val = protocol.evaluate(MeanVerifier(), "val", _cfg(), run_dir)
    test = protocol.evaluate(MeanVerifier(), "test", _cfg(), run_dir)
    assert test["threshold"] == val["threshold"]
    assert test["n_genuine"] == 4 * 200
    assert test["n_zero_effort"] == 4 * 3 * 5  # other test users, session 1, reps 1-5


def test_k_override_writes_suffixed_files(env: Path) -> None:
    run_dir = env / "runs" / "fake_run"
    verifier = MeanVerifier()
    metrics = protocol.evaluate(verifier, "val", _cfg(), run_dir, k=5)
    assert metrics["k_enroll"] == 5
    assert verifier.enroll_sizes == [5, 5, 5]
    assert (run_dir / "metrics_val_k5.json").exists()
    assert (run_dir / "scores_val_k5.csv").exists()
    assert not (run_dir / "metrics_val.json").exists()


def test_k_equal_to_config_has_no_suffix(env: Path) -> None:
    run_dir = env / "runs" / "fake_run"
    protocol.evaluate(MeanVerifier(), "val", _cfg(), run_dir, k=10)
    assert (run_dir / "metrics_val.json").exists()


def test_k_limits(env: Path) -> None:
    run_dir = env / "runs" / "fake_run"
    with pytest.raises(ValueError):
        protocol.evaluate(MeanVerifier(), "val", _cfg(), run_dir, k=51)
    with pytest.raises(ValueError):
        protocol.evaluate(MeanVerifier(), "collected", _cfg(), run_dir, k=11)


def test_forgery_attack(env: Path) -> None:
    rng = np.random.default_rng(1)
    save_npz(env / "data" / "attacks" / "forgery_stat_val.npz", _forgeries(VAL, 50, rng))
    metrics = protocol.evaluate(
        MeanVerifier(), "val", _cfg(["forgery_stat"]), env / "runs" / "fake_run"
    )
    stat = metrics["attacks"]["forgery_stat"]
    assert stat["n"] == 3 * 50
    assert 0.0 <= stat["asr"] <= 1.0


def test_missing_attack_file_raises(env: Path) -> None:
    with pytest.raises(FileNotFoundError):
        protocol.evaluate(MeanVerifier(), "val", _cfg(["forgery_stat"]), env / "runs" / "fake_run")


def test_forgery_targets_outside_split_raise(env: Path) -> None:
    rng = np.random.default_rng(1)
    save_npz(env / "data" / "attacks" / "forgery_stat_val.npz", _forgeries(VAL + TEST[:1], 5, rng))
    with pytest.raises(ValueError):
        protocol.evaluate(MeanVerifier(), "val", _cfg(["forgery_stat"]), env / "runs" / "fake_run")


def test_collected_split_with_mimic(env: Path) -> None:
    run_dir = env / "runs" / "fake_run"
    verifier = MeanVerifier()
    metrics = protocol.evaluate(verifier, "collected", _cfg(["forgery_stat", "mimic"]), run_dir)
    assert verifier.enroll_sizes == [10, 10, 10]
    assert metrics["n_genuine"] == 3 * 10  # reps 21-30
    assert metrics["n_zero_effort"] == 3 * 3 * 5  # other team members and the volunteer
    assert metrics["attacks"]["mimic"]["n"] == 3 * 10
    assert "forgery_stat" not in metrics["attacks"]  # not defined for collected data


def test_killourhy_protocol(env: Path) -> None:
    run_dir = env / "runs" / "fake_run"
    verifier = MeanVerifier()
    metrics = protocol.evaluate(verifier, "val", _cfg(eval_protocol="killourhy"), run_dir, k=5)
    n_users = len(ALL_USERS)
    assert verifier.enroll_sizes == [200] * n_users
    assert metrics["split"] == "killourhy"
    assert metrics["n_genuine"] == n_users * 200
    assert metrics["n_zero_effort"] == n_users * (n_users - 1) * 5
    assert (run_dir / "metrics_killourhy.json").exists()


def test_killourhy_only_for_manhattan(env: Path) -> None:
    with pytest.raises(ValueError):
        protocol.evaluate(
            MeanVerifier(),
            "val",
            _cfg(kind="ocsvm", eval_protocol="killourhy"),
            env / "runs" / "fake_run",
        )


def test_wrong_score_shape_raises(env: Path) -> None:
    class BadVerifier(MeanVerifier):
        def score(self, template: object, X_probe: np.ndarray) -> np.ndarray:
            return np.zeros((X_probe.shape[0], 1))

    with pytest.raises(ValueError):
        protocol.evaluate(BadVerifier(), "val", _cfg(), env / "runs" / "fake_run")


@pytest.mark.parametrize(
    ("k", "expected_reps"), [(10, list(range(41, 51))), (5, [46, 47, 48, 49, 50])]
)
def test_cmu_enrollment_is_last_k_reps_of_session_1(k: int, expected_reps: list[int]) -> None:
    """Contract 9.16: enrollment = session 1, reps 51-k..50; X stores the rep number."""
    users = ["s001", "s002"]
    rows = [(u, s, r) for u in users for s in range(1, 9) for r in range(1, 51)]
    rep = np.array([r[2] for r in rows], dtype=np.int16)
    session = np.array([r[1] for r in rows], dtype=np.int16)
    X = np.zeros((len(rows), 11, 3), dtype=np.float32)
    X[:, 0, 0] = rep + 100 * session
    data = {
        "X": X,
        "subject": np.array([r[0] for r in rows]),
        "session": session,
        "rep": rep,
        "source": np.full(len(rows), "cmu"),
    }
    splits = {"cmu": {"val_users": users}, "cmu_protocol": SPLITS["cmu_protocol"]}

    sets = protocol.build_cmu_sets(data, splits, "val", k)

    for s in sets:
        assert s.X_enroll[:, 0, 0].tolist() == [100 + r for r in expected_reps]
