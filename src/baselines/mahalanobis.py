"""Mahalanobis verifier (B3, contract 5.2). Skeleton: bodies are written by the owner."""

import numpy as np

from src.eval.verifier import Verifier


class MahalanobisVerifier(Verifier):
    """Mahalanobis verifier.

    Input: raw flat31. Template: mu and a covariance shrunk with sklearn LedoitWolf.
    Score: negative Mahalanobis distance.
    """

    name = "mahalanobis"

    def __init__(self) -> None:
        """Creates the verifier."""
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
