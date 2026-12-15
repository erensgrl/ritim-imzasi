"""Unit tests for standard sequence helpers and CMU preprocessing (B1, contracts 4.1-4.3)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.load_cmu import cmu_to_arrays, compute_norm_stats, load_cmu_csv
from src.data.sequence import CMU_TIMING_COLUMNS, KEYS, normalize, to_flat31, to_sequence
from src.utils.io import validate_npz


def _consistent_flat31(rng: np.random.Generator) -> np.ndarray:
    """A random flat31 row that satisfies UD(t) = DD(t) - H(t-1)."""
    H = rng.uniform(0.05, 0.15, size=11)
    DD = rng.uniform(0.1, 0.4, size=11)
    seq = np.zeros((11, 3), dtype=np.float32)
    seq[:, 0] = H
    seq[1:, 1] = DD[1:]
    seq[1:, 2] = DD[1:] - H[:-1]
    return to_flat31(seq)


def test_constants_match_cmu_contract() -> None:
    assert len(KEYS) == 11
    assert len(CMU_TIMING_COLUMNS) == 31
    assert CMU_TIMING_COLUMNS[0] == "H.period"
    assert CMU_TIMING_COLUMNS[-1] == "H.Return"


def test_to_sequence_and_to_flat31_roundtrip() -> None:
    rng = np.random.default_rng(42)
    flat_in = rng.uniform(0.05, 0.45, size=(31,)).astype(np.float32)
    row = {col: float(val) for col, val in zip(CMU_TIMING_COLUMNS, flat_in, strict=True)}

    seq = to_sequence(row)
    assert seq.shape == (11, 3)
    assert seq.dtype == np.float32
    assert seq[0, 1] == 0.0
    assert seq[0, 2] == 0.0

    flat_single = to_flat31(seq)
    assert flat_single.shape == (31,)
    assert flat_single.dtype == np.float32
    np.testing.assert_allclose(flat_single, flat_in, rtol=1e-6, atol=1e-6)

    batch = np.stack([seq, seq * 2.0], axis=0)
    flat_batch = to_flat31(batch)
    assert flat_batch.shape == (2, 31)
    assert flat_batch.dtype == np.float32
    np.testing.assert_allclose(flat_batch[0], flat_in, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(flat_batch[1], flat_in * 2.0, rtol=1e-6, atol=1e-6)


def test_ud_consistency_rule() -> None:
    flat = _consistent_flat31(np.random.default_rng(0))
    seq = to_sequence(dict(zip(CMU_TIMING_COLUMNS, flat.tolist(), strict=True)))
    np.testing.assert_allclose(seq[1:, 2], seq[1:, 1] - seq[:-1, 0], atol=1e-6)


def test_normalize_handles_zero_std_and_clipping() -> None:
    X = np.ones((2, 11, 3), dtype=np.float32) * 10.0
    X[0, 0, 0] = -20.0

    mean = np.zeros((11, 3), dtype=np.float32)
    std = np.ones((11, 3), dtype=np.float32) * 2.0
    std[1, 0] = 0.0  # std == 0 cells must use divisor 1

    stats = {"mean": mean.tolist(), "std": std.tolist(), "clip": 5.0}
    out = normalize(X, stats)

    assert out.shape == (2, 11, 3)
    assert out.dtype == np.float32
    assert np.all(out <= 5.0)
    assert np.all(out >= -5.0)
    assert out[0, 0, 0] == -5.0
    assert out[1, 1, 0] == 5.0


def test_normalize_zero_std_row_stays_zero() -> None:
    X = np.zeros((3, 11, 3), dtype=np.float32)
    X[:, :, 0] = 0.1
    stats = {"mean": np.zeros((11, 3)).tolist(), "std": np.zeros((11, 3)).tolist(), "clip": 5.0}
    out = normalize(X, stats)
    assert np.all(out[:, 0, 1:] == 0.0)  # DD and UD of row t = 0
    np.testing.assert_allclose(out[:, :, 0], 0.1, atol=1e-6)  # divisor 1, not inf


def _fake_cmu_csv(path: Path) -> None:
    rng = np.random.default_rng(1)
    rows = []
    for subject in ("s003", "s002", "s004"):
        for session in (1, 2):
            for rep in (1, 2, 3):
                flat = _consistent_flat31(rng)
                if subject == "s004":
                    flat = flat + 10.0  # far from the others; must not reach the train stats
                rows.append([subject, session, rep, *flat.tolist()])
    pd.DataFrame(rows, columns=["subject", "sessionIndex", "rep", *CMU_TIMING_COLUMNS]).to_csv(
        path, index=False
    )


def test_cmu_to_arrays_follows_npz_schema(tmp_path: Path) -> None:
    csv = tmp_path / "cmu.csv"
    _fake_cmu_csv(csv)
    data = cmu_to_arrays(load_cmu_csv(csv))
    validate_npz(data)
    assert data["X"].shape == (18, 11, 3)
    assert data["subject"][:6].tolist() == ["s002"] * 6  # sorted by subject, session, rep
    assert data["session"][:4].tolist() == [1, 1, 1, 2]
    assert set(data["source"].tolist()) == {"cmu"}
    assert (data["target"] == data["subject"]).all()


def test_load_cmu_csv_missing_column(tmp_path: Path) -> None:
    csv = tmp_path / "bad.csv"
    pd.DataFrame({"subject": ["s002"], "sessionIndex": [1], "rep": [1]}).to_csv(csv, index=False)
    with pytest.raises(ValueError):
        load_cmu_csv(csv)


def test_norm_stats_use_train_users_only(tmp_path: Path) -> None:
    csv = tmp_path / "cmu.csv"
    _fake_cmu_csv(csv)
    data = cmu_to_arrays(load_cmu_csv(csv))
    stats = compute_norm_stats(data["X"], data["subject"], ["s002", "s003"])
    train = data["X"][np.isin(data["subject"], ["s002", "s003"])]
    np.testing.assert_allclose(stats["mean"], train.mean(axis=0), atol=1e-6)
    assert stats["n_samples"] == 12
    assert stats["clip"] == 5.0
    assert stats["computed_on"] == "cmu_train_users"
    assert np.asarray(stats["std"])[0, 1:].tolist() == [1.0, 1.0]  # zero-std cells stored as 1
    assert np.asarray(stats["mean"]).shape == (11, 3)
