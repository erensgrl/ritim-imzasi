"""Unit tests for standard sequence helpers (B1, contracts 4.1 and 4.2)."""

from __future__ import annotations

import numpy as np

from src.data.sequence import CMU_TIMING_COLUMNS, KEYS, normalize, to_flat31, to_sequence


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
