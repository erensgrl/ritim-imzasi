"""Verification metrics. Owner: A3 (Ahmet). Contract sections 5.5 and 7.2."""

import numpy as np
import pandas as pd


def compute_eer(genuine: np.ndarray, impostor: np.ndarray) -> tuple[float, float]:
    """Equal error rate and its threshold (linear interpolation on the ROC curve).

    Args:
        genuine: Scores of genuine probes (higher = genuine).
        impostor: Scores of impostor probes.

    Returns:
        (eer, threshold)
    """
    raise NotImplementedError("A3")


def rates_at(genuine: np.ndarray, impostor: np.ndarray, tau: float) -> tuple[float, float]:
    """(FAR, FRR) at threshold tau; accept if score >= tau."""
    raise NotImplementedError("A3")


def attack_success_rate(attack_scores: np.ndarray, tau: float) -> float:
    """Fraction of attack samples with score >= tau."""
    raise NotImplementedError("A3")


def per_user_eer(scores: pd.DataFrame) -> pd.DataFrame:
    """EER per target from a scores_<split>.csv frame (genuine vs zero_effort)."""
    raise NotImplementedError("A3")
