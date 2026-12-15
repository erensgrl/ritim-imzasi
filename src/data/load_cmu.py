"""CMU Keystroke Dynamics Benchmark loading and preprocessing helpers (B1, contract 4).

The CSV has one row per typed password: ``subject, sessionIndex, rep`` and the 31 timing
columns in ``CMU_TIMING_COLUMNS`` order. These helpers turn it into the standard ``.npz``
arrays (contract 4.3) and compute normalization statistics on training users only (4.2).
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.sequence import CMU_TIMING_COLUMNS, to_sequence

logger = logging.getLogger(__name__)

META_COLUMNS: list[str] = ["subject", "sessionIndex", "rep"]
NORM_CLIP: float = 5.0  # contract 4.2
NORM_COMPUTED_ON: str = "cmu_train_users"  # contract 4.2
UD_TOLERANCE: float = 1e-3  # seconds; CMU values are rounded to 4 decimals


def load_cmu_csv(path: Path) -> pd.DataFrame:
    """Reads the CMU CSV and checks that all required columns are present.

    Args:
        path: Path to ``DSL-StrongPasswordData.csv`` (``CMU_CSV``).

    Returns:
        DataFrame with ``subject`` (str), ``sessionIndex``, ``rep`` (int) and the 31 timing
        columns (float, seconds).

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If a required column is missing.
    """
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run 'python -m scripts.download_cmu' first")
    df = pd.read_csv(path, dtype={"subject": str})
    missing = [c for c in META_COLUMNS + CMU_TIMING_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"CMU CSV is missing column(s): {missing}")
    logger.info("Read %d rows, %d subjects from %s", len(df), df["subject"].nunique(), path.name)
    return df


def cmu_to_arrays(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Converts CMU rows to the standard ``.npz`` arrays (contract 4.3).

    Rows are sorted by subject, session and rep so the output order is stable.

    Args:
        df: Output of :func:`load_cmu_csv`.

    Returns:
        Mapping with ``X`` (N, 11, 3) float32 raw seconds, ``subject`` (N,) str,
        ``session`` (N,) int16, ``rep`` (N,) int16, ``source`` (N,) str = "cmu" and
        ``target`` (N,) str equal to ``subject``.
    """
    df = df.sort_values(META_COLUMNS, kind="stable").reset_index(drop=True)
    records = df[CMU_TIMING_COLUMNS].to_dict("records")
    X = np.stack([to_sequence(row) for row in records]).astype(np.float32)
    subject = df["subject"].to_numpy(dtype=str)
    n = len(df)

    # Contract 4.1: UD(t) = DD(t) - H(t-1). CMU stores rounded values, so allow a tolerance.
    deviation = np.abs(X[:, 1:, 2] - (X[:, 1:, 1] - X[:, :-1, 0]))
    n_bad = int((deviation > UD_TOLERANCE).any(axis=1).sum())
    if n_bad:
        logger.warning(
            "%d samples violate UD = DD - H(prev) by more than %g s", n_bad, UD_TOLERANCE
        )

    return {
        "X": X,
        "subject": subject,
        "session": df["sessionIndex"].to_numpy(dtype=np.int16),
        "rep": df["rep"].to_numpy(dtype=np.int16),
        "source": np.full(n, "cmu"),
        "target": subject.copy(),
    }


def compute_norm_stats(X: np.ndarray, subjects: np.ndarray, train_users: list[str]) -> dict:
    """Per-cell mean and std on CMU training users only (contract 4.2).

    Cells whose std is 0 (DD and UD of row t = 0) are stored as 1.0, so ``normalize`` leaves
    them at 0 whichever way it handles zero std.

    Args:
        X: (N, 11, 3) float32, seconds, raw.
        subjects: (N,) str subject ids.
        train_users: ``splits["cmu"]["train_users"]``.

    Returns:
        ``{"mean": 11x3 list, "std": 11x3 list, "clip": 5.0, "computed_on": "cmu_train_users",
        "n_samples": int}``.

    Raises:
        ValueError: If no sample belongs to a training user.
    """
    mask = np.isin(subjects, train_users)
    if not mask.any():
        raise ValueError("no samples from training users")
    X_train = X[mask].astype(np.float64)
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std = np.where(std == 0.0, 1.0, std)
    return {
        "mean": mean.tolist(),
        "std": std.tolist(),
        "clip": NORM_CLIP,
        "computed_on": NORM_COMPUTED_ON,
        "n_samples": int(mask.sum()),
    }
