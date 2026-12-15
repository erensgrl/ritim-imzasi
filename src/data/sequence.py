"""Standard sequence format and normalization. Owner: B1 (Ayberk). Contract sections 4.1-4.2.

The constants below are part of the contract and are already complete; the functions are B1's.
A sequence is float32 (11, 3) in seconds, raw. Rows are the 11 keys; channels are [H, DD, UD].
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# The 11 keys of ".tie5Roanl" + Enter, as named in the CMU CSV.
KEYS = ["period", "t", "i", "e", "five", "Shift.r", "o", "a", "n", "l", "Return"]
CHANNELS = ["H", "DD", "UD"]
N_KEYS = 11
N_CHANNELS = 3


def _cmu_timing_columns() -> list[str]:
    cols: list[str] = []
    for i, key in enumerate(KEYS):
        if i > 0:
            prev = KEYS[i - 1]
            cols += [f"DD.{prev}.{key}", f"UD.{prev}.{key}"]
        cols.append(f"H.{key}")
    return cols


# The 31 timing columns in the original CMU CSV order (= flat31 order).
CMU_TIMING_COLUMNS = _cmu_timing_columns()


def to_sequence(row31: np.ndarray) -> np.ndarray:
    """Converts one flat31 vector (CMU column order) to a (11, 3) sequence.

    Args:
        row31: (31,) timings in CMU_TIMING_COLUMNS order, seconds, raw (not normalized).

    Returns:
        (11, 3) float32; row t = key t, channels [H, DD, UD]; DD and UD of row 0 are 0.

    Raises:
        ValueError: If ``row31`` does not have shape (31,).
    """
    arr = np.asarray(row31, dtype=np.float32)
    if arr.shape != (31,):
        raise ValueError(f"Expected row31 with shape (31,), got {arr.shape}.")

    seq = np.zeros((N_KEYS, N_CHANNELS), dtype=np.float32)
    seq[0, 0] = arr[0]
    for t in range(1, N_KEYS):
        base = 1 + (t - 1) * 3
        seq[t, 1] = arr[base]  # DD
        seq[t, 2] = arr[base + 1]  # UD
        seq[t, 0] = arr[base + 2]  # H
    return seq


def to_flat31(seq: np.ndarray) -> np.ndarray:
    """Inverse of `to_sequence`: (11, 3) -> (31,) in CMU_TIMING_COLUMNS order.

    Args:
        seq: (11, 3) float32 array, seconds, raw or normalized, channels [H, DD, UD].

    Returns:
        (31,) float32 array in CMU_TIMING_COLUMNS order.

    Raises:
        ValueError: If ``seq`` does not have shape (11, 3).
    """
    arr = np.asarray(seq, dtype=np.float32)
    if arr.shape != (N_KEYS, N_CHANNELS):
        raise ValueError(f"Expected seq with shape ({N_KEYS}, {N_CHANNELS}), got {arr.shape}.")

    flat = np.empty((31,), dtype=np.float32)
    flat[0] = arr[0, 0]
    for t in range(1, N_KEYS):
        base = 1 + (t - 1) * 3
        flat[base] = arr[t, 1]  # DD
        flat[base + 1] = arr[t, 2]  # UD
        flat[base + 2] = arr[t, 0]  # H
    return flat


def fit_norm_stats(X_train: np.ndarray, clip: float = 5.0) -> dict[str, Any]:
    """Computes per-(t, channel) mean and std from CMU TRAIN users only.

    Args:
        X_train: (N, 11, 3) float32 array, seconds, raw (not normalized).
        clip: Symmetric z-score clipping bound (default 5.0).

    Returns:
        Dictionary with keys ``mean``, ``std``, ``clip``, ``computed_on``, and
        ``n_samples`` matching the norm_stats.json schema.

    Raises:
        ValueError: If ``X_train`` is not 3D with trailing shape (11, 3) or is empty.
    """
    arr = np.asarray(X_train, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[1:] != (N_KEYS, N_CHANNELS) or arr.shape[0] == 0:
        raise ValueError(
            f"Expected non-empty X_train with shape (N, {N_KEYS}, {N_CHANNELS}), got {arr.shape}."
        )

    mean = arr.mean(axis=0, dtype=np.float64)
    std = arr.std(axis=0, dtype=np.float64)

    logger.info("Fitted normalization stats on %d training samples.", arr.shape[0])
    return {
        "mean": mean.tolist(),
        "std": std.tolist(),
        "clip": float(clip),
        "computed_on": "cmu_train_users",
        "n_samples": int(arr.shape[0]),
    }


def normalize(X: np.ndarray, stats: dict[str, Any]) -> np.ndarray:
    """Applies cell-wise z-score normalization and clipping to raw sequences.

    Cells with zero std (DD and UD at t=0) use divisor 1.0 so they remain 0.0.

    Args:
        X: (N, 11, 3) or (11, 3) float32 array, seconds, raw (not normalized).
        stats: Normalization statistics dictionary produced by ``fit_norm_stats``.

    Returns:
        Normalized float32 array with the same shape as ``X``, clipped to
        ``[-clip, clip]`` (unitless z-scores).

    Raises:
        ValueError: If ``X`` does not end with shape (11, 3).
    """
    arr = np.asarray(X, dtype=np.float32)
    if arr.shape[-2:] != (N_KEYS, N_CHANNELS):
        raise ValueError(
            f"Expected X with trailing shape ({N_KEYS}, {N_CHANNELS}), got {arr.shape}."
        )

    mean = np.asarray(stats["mean"], dtype=np.float32)
    std = np.asarray(stats["std"], dtype=np.float32)
    clip = float(stats["clip"])

    safe_std = np.where(std == 0.0, np.float32(1.0), std)
    z = (arr - mean) / safe_std
    return np.clip(z, -clip, clip).astype(np.float32)
