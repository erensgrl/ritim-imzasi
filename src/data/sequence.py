"""Standard sequence helpers (B1, contracts 4.1 and 4.2). Skeleton.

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
    raise NotImplementedError


def to_flat31(X: np.ndarray) -> np.ndarray:
    """Converts standard sequences back to the CMU flat31 order.

    Args:
        X: (11, 3) or (N, 11, 3) float32, seconds, raw.

    Returns:
        (31,) or (N, 31) float32, seconds, in ``CMU_TIMING_COLUMNS`` order.
    """
    raise NotImplementedError


def normalize(X: np.ndarray, stats: dict) -> np.ndarray:
    """Applies (x - mean) / std per (t, channel) cell, then clips to [-clip, clip].

    Cells with std == 0 use a divisor of 1.

    Args:
        X: (N, 11, 3) float32, seconds, raw.
        stats: Contents of ``norm_stats.json`` (keys ``mean``, ``std``, ``clip``, ...).

    Returns:
        (N, 11, 3) float32, normalized (unitless).
    """
    raise NotImplementedError
