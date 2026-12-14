"""Scaled Manhattan verifier. Owner: B3 (Ayberk). Contract section 5.2.

Input: raw flat31. Template: per-feature mean and mean absolute deviation (MAD).
Score: -sum(|x - mean| / (MAD + 1e-6)).
"""

from typing import Any

import numpy as np

from src.eval.verifier import Verifier


class ManhattanScaledVerifier(Verifier):
    name = "manhattan"

    def enroll(self, X_enroll: np.ndarray) -> Any:
        raise NotImplementedError("B3")

    def score(self, template: Any, X_probe: np.ndarray) -> np.ndarray:
        raise NotImplementedError("B3")
