"""Verification metrics (A3, contract 5.5 and 7.2).

Convention everywhere: a probe is accepted if ``score >= threshold``. Genuine scores should be
high, impostor and attack scores low.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve


def _as_scores(values: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64).ravel()
    if arr.size == 0:
        raise ValueError(f"{name} scores are empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} scores contain NaN or inf")
    return arr


def compute_eer(genuine: np.ndarray, impostor: np.ndarray) -> tuple[float, float]:
    """Equal error rate by linear interpolation on the ROC curve.

    FAR (false accept rate) is the ROC false positive rate and FRR (false reject rate) is
    ``1 - TPR``. The EER is the point where the two curves cross; between the two ROC points
    that bracket the crossing, both rates and the threshold are interpolated linearly.

    Args:
        genuine: (G,) float64 genuine scores.
        impostor: (I,) float64 impostor scores.

    Returns:
        (eer, threshold); eer in [0, 1], accept if ``score >= threshold``.

    Raises:
        ValueError: If either array is empty or contains NaN or inf.
    """
    genuine = _as_scores(genuine, "genuine")
    impostor = _as_scores(impostor, "impostor")
    labels = np.concatenate([np.ones(genuine.size), np.zeros(impostor.size)])
    scores = np.concatenate([genuine, impostor])
    far, tpr, thresholds = roc_curve(labels, scores, drop_intermediate=False)
    frr = 1.0 - tpr

    # Thresholds decrease along the curve, so FAR rises and FRR falls; find the first point
    # where FAR has caught up with FRR.
    diff = far - frr
    i = int(np.argmax(diff >= 0.0))
    if i == 0 or diff[i] == 0.0:
        threshold = thresholds[i] if np.isfinite(thresholds[i]) else thresholds[i + 1]
        return float((far[i] + frr[i]) / 2.0), float(threshold)

    w = -diff[i - 1] / (diff[i] - diff[i - 1])  # in (0, 1]
    eer = far[i - 1] + w * (far[i] - far[i - 1])
    if np.isfinite(thresholds[i - 1]):
        threshold = thresholds[i - 1] + w * (thresholds[i] - thresholds[i - 1])
    else:
        threshold = thresholds[i]
    return float(eer), float(threshold)


def rates_at(genuine: np.ndarray, impostor: np.ndarray, tau: float) -> tuple[float, float]:
    """False accept and false reject rates at a threshold.

    Args:
        genuine: (G,) float64 genuine scores.
        impostor: (I,) float64 impostor scores.
        tau: Threshold; accept if ``score >= tau``.

    Returns:
        (far, frr), each in [0, 1].
    """
    genuine = _as_scores(genuine, "genuine")
    impostor = _as_scores(impostor, "impostor")
    far = float(np.mean(impostor >= tau))
    frr = float(np.mean(genuine < tau))
    return far, frr


def attack_success_rate(attack_scores: np.ndarray, tau: float) -> float:
    """Share of attack samples accepted at ``tau``.

    Args:
        attack_scores: (A,) float64 scores of forgeries or mimic attempts.
        tau: Threshold; accept if ``score >= tau``.

    Returns:
        ASR in [0, 1].
    """
    attack_scores = _as_scores(attack_scores, "attack")
    return float(np.mean(attack_scores >= tau))


def per_user_eer(scores: pd.DataFrame) -> pd.DataFrame:
    """EER per target user, from that target's genuine and zero-effort scores.

    Args:
        scores: Rows of ``scores_<split>.csv`` with columns
            ``target, probe_source, probe_subject, score``.

    Returns:
        One row per target, sorted by target, with columns
        ``target, eer, threshold, n_genuine, n_zero_effort``.

    Raises:
        ValueError: If a target has no genuine or no zero-effort scores.
    """
    rows = []
    for target, group in scores.groupby("target", sort=True):
        genuine = group.loc[group["probe_source"] == "genuine", "score"].to_numpy()
        impostor = group.loc[group["probe_source"] == "zero_effort", "score"].to_numpy()
        if genuine.size == 0 or impostor.size == 0:
            raise ValueError(f"target {target!r} needs genuine and zero_effort scores")
        eer, threshold = compute_eer(genuine, impostor)
        rows.append(
            {
                "target": target,
                "eer": eer,
                "threshold": threshold,
                "n_genuine": int(genuine.size),
                "n_zero_effort": int(impostor.size),
            }
        )
    return pd.DataFrame(rows, columns=["target", "eer", "threshold", "n_genuine", "n_zero_effort"])
