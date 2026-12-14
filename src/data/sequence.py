"""Standard sequence format and normalization. Owner: B1 (Ayberk). Contract sections 4.1–4.2.

The constants below are part of the contract and are already complete; the functions are B1's.
A sequence is float32 (11, 3) in seconds, raw. Rows are the 11 keys; channels are [H, DD, UD].
"""

import numpy as np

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
        row31: (31,) timings in CMU_TIMING_COLUMNS order, seconds.

    Returns:
        (11, 3) float32; row t = key t, channels [H, DD, UD]; DD and UD of row 0 are 0.
    """
    raise NotImplementedError("B1")


def to_flat31(seq: np.ndarray) -> np.ndarray:
    """Inverse of `to_sequence`: (11, 3) -> (31,) in CMU_TIMING_COLUMNS order."""
    raise NotImplementedError("B1")


def fit_norm_stats(X_train: np.ndarray, clip: float = 5.0) -> dict:
    """Computes per-(t, channel) mean and std from CMU TRAIN users only.

    Args:
        X_train: (N, 11, 3) raw sequences of the train users.
        clip: z-score clip value stored with the stats.

    Returns:
        {"mean": 11x3 list, "std": 11x3 list, "clip": clip, "computed_on": "cmu_train_users",
         "n_samples": N}
    """
    raise NotImplementedError("B1")


def normalize(X: np.ndarray, stats: dict) -> np.ndarray:
    """The only normalization in the project: z-score per (t, channel), then clip.

    Cells with std == 0 (row 0 DD and UD) use a divisor of 1.

    Args:
        X: (..., 11, 3) raw sequences.
        stats: Output of `fit_norm_stats`.

    Returns:
        Array of the same shape, float32, values in [-clip, clip].
    """
    raise NotImplementedError("B1")
