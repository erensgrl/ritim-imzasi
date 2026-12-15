"""One-class SVM verifier (B3, contract 5.2). Skeleton: bodies are written by the owner."""

import numpy as np

from src.eval.verifier import Verifier


class OCSVMVerifier(Verifier):
    """One-class SVM verifier.

    Input: normalized flat31. Template: OneClassSVM(kernel="rbf", gamma="scale", nu=cfg).
    Score: decision_function.
    """

    name = "ocsvm"

    def __init__(self, nu: float, norm_stats: dict) -> None:
        """Creates the verifier.

        Args:
            nu: OneClassSVM nu, from config `baseline.nu`.
            norm_stats: Contents of `norm_stats.json` (contract 4.2).
        """
        raise NotImplementedError

    def enroll(self, X_enroll: np.ndarray) -> object:
        """Builds the template.

        Args:
            X_enroll: (k, 11, 3) float32, seconds, raw (not normalized).

        Returns:
            Template (any picklable object).
        """
        raise NotImplementedError

    def score(self, template: object, X_probe: np.ndarray) -> np.ndarray:
        """Scores probes against the template.

        Args:
            template: Object returned by :meth:`enroll`.
            X_probe: (M, 11, 3) float32, seconds, raw (not normalized).

        Returns:
            (M,) float64 scores. HIGHER = more likely the genuine user.
        """
        raise NotImplementedError
