"""Verification metrics (A3, contract 5.5 and 7.2). Skeleton: bodies come in A3."""

import numpy as np
import pandas as pd


def compute_eer(genuine: np.ndarray, impostor: np.ndarray) -> tuple[float, float]:
    """Equal error rate by linear interpolation on the ROC curve.

    Args:
        genuine: (G,) float64 genuine scores.
        impostor: (I,) float64 impostor scores.

    Returns:
        (eer, threshold); accept if ``score >= threshold``.
    """
    raise NotImplementedError


def rates_at(genuine: np.ndarray, impostor: np.ndarray, tau: float) -> tuple[float, float]:
    """False accept and false reject rates at a threshold.

    Args:
        genuine: (G,) float64 genuine scores.
        impostor: (I,) float64 impostor scores.
        tau: Threshold; accept if ``score >= tau``.

    Returns:
        (far, frr), each in [0, 1].
    """
    raise NotImplementedError


def attack_success_rate(attack_scores: np.ndarray, tau: float) -> float:
    """Share of attack samples accepted at ``tau``.

    Args:
        attack_scores: (A,) float64 scores of forgeries or mimic attempts.
        tau: Threshold; accept if ``score >= tau``.

    Returns:
        ASR in [0, 1].
    """
    raise NotImplementedError


def per_user_eer(scores: pd.DataFrame) -> pd.DataFrame:
    """EER per target user.

    Args:
        scores: Rows of ``scores_<split>.csv`` with columns
            ``target, probe_source, probe_subject, score``.

    Returns:
        One row per target with its EER.
    """
    raise NotImplementedError
