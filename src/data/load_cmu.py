"""CMU CSV loading. Owner: B1 (Ayberk). Contract section 4.1.

The CSV has columns subject, sessionIndex, rep and the 31 timing columns listed in
src.data.sequence.CMU_TIMING_COLUMNS.
"""

from pathlib import Path

import numpy as np


def load_cmu_csv(path: str | Path) -> dict[str, np.ndarray]:
    """Reads the CMU CSV into the contract data dict.

    Returns:
        Dict with X (N, 11, 3) float32 raw seconds, subject, session, rep, source ("cmu"),
        target (= subject); ready for src.utils.io.save_npz.
    """
    raise NotImplementedError("B1")
