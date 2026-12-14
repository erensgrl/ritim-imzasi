"""Conditional GAN forgery generator (Bonus). Owner: C5 (Eren). Contract section 5.6.

Trained on CMU train users only; weights in results/attacks/gan/. Same `generate` signature and
guarantees as src.attacks.statistical.
"""

import numpy as np


def generate(X_observed: np.ndarray, n: int, seed: int) -> np.ndarray:
    """X_observed: (m, 11, 3) raw leaked samples of ONE target -> (n, 11, 3) raw forgeries."""
    raise NotImplementedError("C5")
