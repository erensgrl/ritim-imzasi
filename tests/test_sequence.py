"""Unit tests for src/data/sequence.py."""

from __future__ import annotations

import numpy as np
import pytest

from src.data.sequence import (
    CMU_TIMING_COLUMNS,
    KEYS,
    fit_norm_stats,
    normalize,
    to_flat31,
    to_sequence,
)


def _make_synthetic_row31(seed: int = 42) -> np.ndarray:
    """Create a physically consistent 31-element CMU timing vector."""
    rng = np.random.default_rng(seed)
    h = rng.uniform(0.05, 0.20, size=11).astype(np.float32)
    dd = rng.uniform(0.08, 0.35, size=10).astype(np.float32)
    ud = (dd - h[:-1]).astype(np.float32)

    row = np.empty((31,), dtype=np.float32)
    row[0] = h[0]
    for idx in range(10):
        base = 1 + idx * 3
        row[base] = dd[idx]
        row[base + 1] = ud[idx]
        row[base + 2] = h[idx + 1]
    return row


def test_column_constants() -> None:
    """KEYS and CMU_TIMING_COLUMNS have expected lengths and endpoints."""
    assert len(KEYS) == 11
    assert len(CMU_TIMING_COLUMNS) == 31
    assert CMU_TIMING_COLUMNS[0] == "H.period"
    assert CMU_TIMING_COLUMNS[-1] == "H.Return"


def test_roundtrip_flat31_and_sequence() -> None:
    """to_flat31(to_sequence(row)) reproduces the original 31 values exactly."""
    row = _make_synthetic_row31(seed=7)
    seq = to_sequence(row)

    assert seq.shape == (11, 3)
    assert seq.dtype == np.float32
    assert seq[0, 1] == 0.0
    assert seq[0, 2] == 0.0

    reconstructed = to_flat31(seq)
    assert reconstructed.shape == (31,)
    assert reconstructed.dtype == np.float32
    np.testing.assert_allclose(reconstructed, row, rtol=0.0, atol=1e-7)


def test_ud_consistency_rule() -> None:
    """UD(t) == DD(t) - H(t-1) holds within 1e-4 for t = 1..10."""
    row = _make_synthetic_row31(seed=123)
    seq = to_sequence(row)

    h_prev = seq[:-1, 0]
    dd = seq[1:, 1]
    ud = seq[1:, 2]
    np.testing.assert_allclose(ud, dd - h_prev, atol=1e-4)


def test_normalize_clipping_and_zero_std() -> None:
    """normalize clips extreme values to [-clip, clip] and keeps zero-std cells at 0."""
    X_train = np.stack([to_sequence(_make_synthetic_row31(seed=i)) for i in range(20)], axis=0)
    stats = fit_norm_stats(X_train, clip=5.0)

    assert stats["computed_on"] == "cmu_train_users"
    assert stats["n_samples"] == 20
    assert stats["std"][0][1] == 0.0
    assert stats["std"][0][2] == 0.0

    X_extreme = X_train[:2].copy()
    X_extreme[0, 3, 0] = 100.0
    X_extreme[1, 5, 2] = -100.0

    X_norm = normalize(X_extreme, stats)
    assert X_norm.shape == X_extreme.shape
    assert X_norm.dtype == np.float32
    assert np.all(np.isfinite(X_norm))
    assert float(X_norm.max()) <= 5.0
    assert float(X_norm.min()) >= -5.0
    assert X_norm[0, 3, 0] == pytest.approx(5.0)
    assert X_norm[1, 5, 2] == pytest.approx(-5.0)
    # Zero-std cells at t=0 (DD, UD) remain 0.0.
    np.testing.assert_array_equal(X_norm[:, 0, 1:], np.zeros((2, 2), dtype=np.float32))
