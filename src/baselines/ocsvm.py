"""One-class SVM verifier (B3, contract 5.2)."""

from __future__ import annotations

import numpy as np
from sklearn.svm import OneClassSVM

from src.baselines.manhattan import _batch_to_flat31
from src.data.sequence import normalize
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
        self.nu = float(nu)
        self.norm_stats = norm_stats

    def _prepare(self, X: np.ndarray) -> np.ndarray:
        X_norm = normalize(X, self.norm_stats)
        return _batch_to_flat31(X_norm)

    def enroll(self, X_enroll: np.ndarray) -> object:
        """Builds the template.

        Args:
            X_enroll: (k, 11, 3) float32, seconds, raw (not normalized).

        Returns:
            Template (any picklable object).
        """
        flat = self._prepare(X_enroll)
        if flat.shape[0] < 2:
            raise ValueError("At least 2 enrollment samples are required.")
        model = OneClassSVM(kernel="rbf", gamma="scale", nu=self.nu)
        model.fit(flat)
        return model

    def score(self, template: object, X_probe: np.ndarray) -> np.ndarray:
        """Scores probes against the template.

        Args:
            template: Object returned by :meth:`enroll`.
            X_probe: (M, 11, 3) float32, seconds, raw (not normalized).

        Returns:
            (M,) float64 scores. HIGHER = more likely the genuine user.
        """
        if not isinstance(template, OneClassSVM):
            raise ValueError("Invalid template for OCSVMVerifier.")
        flat = self._prepare(X_probe)
        scores = template.decision_function(flat)
        return np.asarray(scores, dtype=np.float64).reshape(-1)
