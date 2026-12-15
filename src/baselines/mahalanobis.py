"""Shrinkage Mahalanobis verifier (B3, contract 5.2)."""

from __future__ import annotations

import numpy as np
from sklearn.covariance import LedoitWolf

from src.baselines.manhattan import _batch_to_flat31
from src.eval.verifier import Verifier


class MahalanobisVerifier(Verifier):
    """Mahalanobis verifier with Ledoit-Wolf shrinkage covariance.

    Input: raw flat31. Template: mean vector and Ledoit-Wolf precision matrix.
    Score: negative Mahalanobis distance.
    """

    name = "mahalanobis"

    def __init__(self) -> None:
        """Creates the verifier."""
        pass

    def enroll(self, X_enroll: np.ndarray) -> object:
        """Builds the template.

        Args:
            X_enroll: (k, 11, 3) float32, seconds, raw (not normalized); k >= 2.

        Returns:
            Template dict: ``mu`` (31,) float64 seconds and ``precision`` (31, 31) float64.
        """
        flat = _batch_to_flat31(X_enroll)
        if flat.shape[0] < 2:
            raise ValueError("At least 2 enrollment samples are required.")
        lw = LedoitWolf().fit(flat)
        return {
            "mu": lw.location_.astype(np.float64),
            "precision": lw.precision_.astype(np.float64),
        }

    def score(self, template: object, X_probe: np.ndarray) -> np.ndarray:
        """Scores probes against the template.

        Args:
            template: Object returned by :meth:`enroll`.
            X_probe: (M, 11, 3) float32, seconds, raw (not normalized).

        Returns:
            (M,) float64 scores. HIGHER = more likely the genuine user.
        """
        if not isinstance(template, dict) or "mu" not in template or "precision" not in template:
            raise ValueError("Invalid template for MahalanobisVerifier.")
        flat = _batch_to_flat31(X_probe)
        diff = flat - template["mu"]
        sq_dist = np.einsum("ij,jk,ik->i", diff, template["precision"], diff)
        dist = np.sqrt(np.maximum(sq_dist, 0.0))
        return (-dist).astype(np.float64)
