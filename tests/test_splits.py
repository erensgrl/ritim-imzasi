"""Tests for scripts/make_splits.py (A2). No CMU data or network needed."""

import json
from pathlib import Path

import pandas as pd
import pytest

from scripts.make_splits import (
    build_splits,
    load_cmu_subjects,
    split_users,
    write_splits,
)

# 51 fake ids with gaps, like the real CMU ids (s002 ... s057).
FAKE_SUBJECTS = [f"s{i:03d}" for i in range(2, 60) if i not in (6, 9, 14, 23, 45, 46, 59)]


def test_fake_subjects_has_51_ids() -> None:
    assert len(FAKE_SUBJECTS) == 51


def test_split_sizes_disjoint_and_complete() -> None:
    groups = split_users(FAKE_SUBJECTS, 35, 5, 11, seed=42)
    train, val, test = (set(groups[k]) for k in ("train_users", "val_users", "test_users"))
    assert (len(train), len(val), len(test)) == (35, 5, 11)
    assert not (train & val or train & test or val & test)
    assert train | val | test == set(FAKE_SUBJECTS)


def test_lists_are_sorted() -> None:
    groups = split_users(FAKE_SUBJECTS, 35, 5, 11, seed=42)
    for users in groups.values():
        assert users == sorted(users)


def test_same_seed_same_split_regardless_of_input_order() -> None:
    a = split_users(FAKE_SUBJECTS, 35, 5, 11, seed=42)
    b = split_users(list(reversed(FAKE_SUBJECTS)), 35, 5, 11, seed=42)
    assert a == b


def test_different_seed_changes_split() -> None:
    a = split_users(FAKE_SUBJECTS, 35, 5, 11, seed=42)
    b = split_users(FAKE_SUBJECTS, 35, 5, 11, seed=7)
    assert a != b


def test_wrong_count_raises() -> None:
    with pytest.raises(ValueError):
        split_users(FAKE_SUBJECTS[:50], 35, 5, 11, seed=42)


def test_duplicate_ids_raise() -> None:
    with pytest.raises(ValueError):
        split_users(FAKE_SUBJECTS[:50] + ["s002"], 35, 5, 11, seed=42)


def test_build_splits_schema() -> None:
    splits = build_splits(FAKE_SUBJECTS)
    assert set(splits) == {"version", "seed", "cmu", "cmu_protocol", "collected_protocol"}
    assert splits["version"] == 2
    assert splits["seed"] == 42
    proto = splits["cmu_protocol"]
    assert proto["enroll"] == {"session": 1, "reps": [41, 50]}
    assert proto["leaked"] == {"session": 2, "reps": [1, 10]}
    assert proto["genuine_probe"] == {"sessions": [5, 8]}
    assert proto["zero_effort"] == {"session": 1, "reps_val": [1, 50], "reps_test": [1, 5]}
    assert proto["forgeries_per_target"] == 50
    assert splits["collected_protocol"] == {
        "targets": ["u01", "u02", "u03"],
        "enroll_reps": [1, 10],
        "leaked_reps": [11, 20],
        "genuine_probe_reps": [21, 30],
        "zero_effort_reps": [1, 5],
    }


def test_build_splits_returns_independent_protocol_copies() -> None:
    first = build_splits(FAKE_SUBJECTS)
    first["cmu_protocol"]["enroll"]["reps"][1] = 99
    assert build_splits(FAKE_SUBJECTS)["cmu_protocol"]["enroll"]["reps"] == [41, 50]


def test_write_and_read_roundtrip(tmp_path: Path) -> None:
    splits = build_splits(FAKE_SUBJECTS)
    path = tmp_path / "splits" / "splits.json"
    write_splits(splits, path)
    assert json.loads(path.read_text(encoding="utf-8")) == splits
    assert path.read_text(encoding="utf-8").endswith("\n")


def test_load_cmu_subjects_from_small_csv(tmp_path: Path) -> None:
    csv = tmp_path / "cmu.csv"
    pd.DataFrame(
        {
            "subject": ["s003", "s002", "s003", "s010"],
            "sessionIndex": [1, 1, 2, 1],
            "rep": [1, 1, 1, 1],
            "H.period": [0.1, 0.1, 0.1, 0.1],
        }
    ).to_csv(csv, index=False)
    assert load_cmu_subjects(csv) == ["s002", "s003", "s010"]


def test_load_cmu_subjects_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_cmu_subjects(tmp_path / "missing.csv")
