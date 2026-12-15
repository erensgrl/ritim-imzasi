"""Standard sequence helpers (B1, contracts 4.1 and 4.2).

``KEYS`` and ``CMU_TIMING_COLUMNS`` are shared constants fixed by the repo skeleton; do not
change them. Function bodies are written by the owner (B1).
"""

from collections.abc import Mapping

import numpy as np

# Key names as used in the CMU column names, in typing order (t = 0..10).
KEYS: list[str] = ["period", "t", "i", "e", "five", "Shift.r", "o", "a", "n", "l", "Return"]

# The 31 timing columns of the CMU CSV, in their original order (flat31).
CMU_TIMING_COLUMNS: list[str] = [
    "H.period",
    "DD.period.t",
    "UD.period.t",
    "H.t",
    "DD.t.i",
    "UD.t.i",
    "H.i",
    "DD.i.e",
    "UD.i.e",
    "H.e",
    "DD.e.five",
    "UD.e.five",
    "H.five",
    "DD.five.Shift.r",
    "UD.five.Shift.r",
    "H.Shift.r",
    "DD.Shift.r.o",
    "UD.Shift.r.o",
    "H.o",
    "DD.o.a",
    "UD.o.a",
    "H.a",
    "DD.a.n",
    "UD.a.n",
    "H.n",
    "DD.n.l",
    "UD.n.l",
    "H.l",
    "DD.l.Return",
    "UD.l.Return",
    "H.Return",
]


def to_sequence(row: Mapping[str, float]) -> np.ndarray:
    """Converts one CMU CSV row to the standard sequence.

    Args:
        row: Mapping holding at least the 31 ``CMU_TIMING_COLUMNS`` (e.g. a pandas row).

    Returns:
        (11, 3) float32, seconds, raw; channels H, DD, UD; row t = 0 has DD = UD = 0.
    """
    seq = np.zeros((11, 3), dtype=np.float32)
    for t, key in enumerate(KEYS):
        seq[t, 0] = float(row[f"H.{key}"])
        if t > 0:
            prev_key = KEYS[t - 1]
            seq[t, 1] = float(row[f"DD.{prev_key}.{key}"])
            seq[t, 2] = float(row[f"UD.{prev_key}.{key}"])
    return seq


def to_flat31(X: np.ndarray) -> np.ndarray:
    """Converts standard sequences back to the CMU flat31 order.

    Args:
        X: (11, 3) or (N, 11, 3) float32, seconds, raw.

    Returns:
        (31,) or (N, 31) float32, seconds, in ``CMU_TIMING_COLUMNS`` order.
    """
    arr = np.asarray(X, dtype=np.float32)
    if arr.ndim == 2:
        if arr.shape != (11, 3):
            raise ValueError(f"Expected shape (11, 3), got {arr.shape}")
        out = np.empty(31, dtype=np.float32)
        out[0] = arr[0, 0]
        for t in range(1, 11):
            base = 1 + (t - 1) * 3
            out[base] = arr[t, 1]
            out[base + 1] = arr[t, 2]
            out[base + 2] = arr[t, 0]
        return out

    if arr.ndim == 3:
        if arr.shape[1:] != (11, 3):
            raise ValueError(f"Expected shape (N, 11, 3), got {arr.shape}")
        out = np.empty((arr.shape[0], 31), dtype=np.float32)
        out[:, 0] = arr[:, 0, 0]
        for t in range(1, 11):
            base = 1 + (t - 1) * 3
            out[:, base] = arr[:, t, 1]
            out[:, base + 1] = arr[:, t, 2]
            out[:, base + 2] = arr[:, t, 0]
        return out

    raise ValueError(f"Expected 2D or 3D array, got shape {arr.shape}")


def normalize(X: np.ndarray, stats: dict) -> np.ndarray:
    """Applies (x - mean) / std per (t, channel) cell, then clips to [-clip, clip].

    Cells with std == 0 use a divisor of 1.

    Args:
        X: (N, 11, 3) float32, seconds, raw.
        stats: Contents of ``norm_stats.json`` (keys ``mean``, ``std``, ``clip``, ...).

    Returns:
        (N, 11, 3) float32, normalized (unitless).
    """
    arr = np.asarray(X, dtype=np.float32)
    mean = np.asarray(stats["mean"], dtype=np.float32)
    std = np.asarray(stats["std"], dtype=np.float32)
    clip = float(stats["clip"])
    safe_std = np.where(std == 0, np.float32(1.0), std)
    normed = (arr - mean) / safe_std
    return np.clip(normed, -clip, clip).astype(np.float32)
