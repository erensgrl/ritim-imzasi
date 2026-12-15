"""Scaled Manhattan verifier (B3, contract 5.2)."""

from __future__ import annotations

import numpy as np

from src.data.sequence import to_flat31
from src.eval.verifier import Verifier

_EPS = 1e-6


def _batch_to_flat31(X: np.ndarray) -> np.ndarray:
    """Converts (N, 11, 3) raw sequences to (N, 31) float64 feature vectors."""
    if X.ndim != 3 or X.shape[1:] != (11, 3):
        raise ValueError(f"Expected X with shape (N, 11, 3), got {X.shape}")
    return np.stack([to_flat31(sample) for sample in X], axis=0).astype(np.float64)


class ManhattanScaledVerifier(Verifier):
    """Scaled Manhattan verifier.

    Input: raw flat31. Template: per-feature mean mu and mean absolute deviation MAD.
    Score: -sum(|x - mu| / (MAD + 1e-6)).
    """

    name = "manhattan"

    def __init__(self) -> None:
        """Creates the verifier."""
        pass

    def enroll(self, X_enroll: np.ndarray) -> object:
        """Builds the template.

        Args:
            X_enroll: (k, 11, 3) float32, seconds, raw (not normalized).

        Returns:
            Template (picklable dict with mu and mad arrays).
        """
        flat = _batch_to_flat31(X_enroll)
        if flat.shape[0] < 2:
            raise ValueError("At least 2 enrollment samples are required.")
        mu = np.mean(flat, axis=0)
        mad = np.mean(np.abs(flat - mu), axis=0)
        return {"mu": mu, "mad": mad}

    def score(self, template: object, X_probe: np.ndarray) -> np.ndarray:
        """Scores probes against the template.

        Args:
            template: Object returned by :meth:`enroll`.
            X_probe: (M, 11, 3) float32, seconds, raw (not normalized).

        Returns:
            (M,) float64 scores. HIGHER = more likely the genuine user.
        """
        if not isinstance(template, dict) or "mu" not in template or "mad" not in template:
            raise ValueError("Invalid template for ManhattanScaledVerifier.")
        flat = _batch_to_flat31(X_probe)
        mu = template["mu"]
        mad = template["mad"]
        dist = np.sum(np.abs(flat - mu) / (mad + _EPS), axis=1)
        return (-dist).astype(np.float64)
