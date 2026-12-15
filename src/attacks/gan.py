"""GAN forgery generator (C5, bonus, contract 5.6). Skeleton: body is written by the owner.

Trained weights are loaded from ``RESULTS_ATTACKS_GAN``.
"""

import numpy as np


def generate(X_observed: np.ndarray, n: int, seed: int) -> np.ndarray:
    """Generates GAN forgeries of one target from its leaked samples.

    Guarantees: H >= 0.01 s, DD >= 0.01 s, UD(t) = DD(t) - H(t-1), row t=0 has DD = UD = 0.

    Args:
        X_observed: (m, 11, 3) float32, seconds, raw leaked samples of ONE target.
        n: Number of forgeries.
        seed: Seed for a local ``np.random.Generator`` / torch generator.

    Returns:
        (n, 11, 3) float32, seconds, raw forgeries.
    """
    raise NotImplementedError
