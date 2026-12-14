"""Mahalanobis verifier. Owner: B3 (Ayberk). Contract section 5.2.

Input: raw flat31. Template: mean and sklearn.covariance.LedoitWolf shrunk covariance
(k = 10 < 31 features makes the plain covariance singular). Score: -Mahalanobis distance.
"""

from typing import Any

import numpy as np

from src.eval.verifier import Verifier


class MahalanobisVerifier(Verifier):
    name = "mahalanobis"

    def enroll(self, X_enroll: np.ndarray) -> Any:
        raise NotImplementedError("B3")

    def score(self, template: Any, X_probe: np.ndarray) -> np.ndarray:
        raise NotImplementedError("B3")
