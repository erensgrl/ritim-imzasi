"""One-Class SVM verifier. Owner: B3 (Ayberk). Contract section 5.2.

Input: normalized flat31 (src.data.sequence.normalize, then flatten).
Model: OneClassSVM(kernel="rbf", gamma="scale", nu=nu). Score: decision_function.
"""

from typing import Any

import numpy as np

from src.eval.verifier import Verifier


class OCSVMVerifier(Verifier):
    name = "ocsvm"

    def __init__(self, nu: float, norm_stats: dict) -> None:
        raise NotImplementedError("B3")

    def enroll(self, X_enroll: np.ndarray) -> Any:
        raise NotImplementedError("B3")

    def score(self, template: Any, X_probe: np.ndarray) -> np.ndarray:
        raise NotImplementedError("B3")
