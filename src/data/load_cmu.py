"""CMU CSV loading. Owner: B1 (Ayberk). Contract section 4.1.

The CSV has columns subject, sessionIndex, rep and the 31 timing columns in
src.data.sequence.CMU_TIMING_COLUMNS.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.sequence import CMU_TIMING_COLUMNS, to_sequence

logger = logging.getLogger(__name__)


def load_cmu_csv(path: str | Path) -> dict[str, np.ndarray]:
    """Reads the CMU CSV into the contract data dict.

    Args:
        path: Path to ``DSL-StrongPasswordData.csv``.

    Returns:
        Dict with X (N, 11, 3) float32 raw seconds, subject, session, rep,
        source ("cmu"), target (= subject); ready for src.utils.io.save_npz.

    Raises:
        FileNotFoundError: If the CSV file does not exist.
        ValueError: If required metadata or timing columns are missing.
    """
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"CMU CSV file not found: {csv_path}")

    df = pd.read_csv(csv_path)
    required_cols = ["subject", "sessionIndex", "rep", *CMU_TIMING_COLUMNS]
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in CMU CSV: {missing}")

    raw_matrix = df[CMU_TIMING_COLUMNS].to_numpy(dtype=np.float32)
    X = np.stack([to_sequence(row) for row in raw_matrix], axis=0).astype(np.float32)

    subject = df["subject"].astype(str).to_numpy()
    session = df["sessionIndex"].to_numpy(dtype=np.int16)
    rep = df["rep"].to_numpy(dtype=np.int16)
    source = np.full(len(df), "cmu")
    target = subject.copy()

    logger.info(
        "Loaded CMU CSV from %s: %d samples, %d unique subjects.",
        csv_path,
        len(df),
        len(np.unique(subject)),
    )
    return {
        "X": X,
        "subject": subject,
        "session": session,
        "rep": rep,
        "source": source,
        "target": target,
    }
