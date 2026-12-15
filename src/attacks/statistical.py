"""Level-2 attack: statistical forgeries from a target's leaked samples (contract 5.6)."""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)

MIN_INTERVAL_S = 0.01  # lower bound for H and DD guaranteed by the contract (5.6)


def generate(X_observed: np.ndarray, n: int, seed: int) -> np.ndarray:
    """X_observed: (m, 11, 3) raw leaked samples of ONE target -> (n, 11, 3) raw forgeries.
    Guarantees: H >= 0.01 s, DD >= 0.01 s, UD(t) = DD(t) - H(t-1), row t=0 has DD = UD = 0.

    Every H(t) (t = 0..10) and DD(t) (t = 1..10) is drawn from an independent Gaussian
    whose mean and standard deviation are estimated from the leaked samples.

    Args:
        X_observed: (m, 11, 3) float32, seconds, raw (not normalized). Leaked samples only.
        n: Number of forgeries to generate.
        seed: Seed for ``np.random.default_rng``.

    Returns:
        (n, 11, 3) float32, seconds, raw forgeries.

    Raises:
        ValueError: If ``X_observed`` has the wrong shape or is empty, or ``n`` < 1.
    """
    X = np.asarray(X_observed, dtype=np.float64)
    if X.ndim != 3 or X.shape[1:] != (11, 3) or X.shape[0] < 1:
        raise ValueError(f"X_observed must be (m, 11, 3) with m >= 1, got {X.shape}.")
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}.")

    ddof = 1 if X.shape[0] > 1 else 0
    h_mean, h_std = X[:, :, 0].mean(axis=0), X[:, :, 0].std(axis=0, ddof=ddof)
    dd_mean, dd_std = X[:, 1:, 1].mean(axis=0), X[:, 1:, 1].std(axis=0, ddof=ddof)

    rng = np.random.default_rng(seed)
    h = np.maximum(rng.normal(h_mean, h_std, size=(n, 11)), MIN_INTERVAL_S)
    dd = np.maximum(rng.normal(dd_mean, dd_std, size=(n, 10)), MIN_INTERVAL_S)

    out = np.zeros((n, 11, 3), dtype=np.float64)
    out[:, :, 0] = h
    out[:, 1:, 1] = dd
    out[:, 1:, 2] = dd - h[:, :-1]
    logger.debug("Generated %d statistical forgeries from %d leaked samples.", n, X.shape[0])
    return out.astype(np.float32)
