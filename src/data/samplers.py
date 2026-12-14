"""Batch samplers for metric learning. Owner: B4 (PKSampler), B6 (ForgeryMixSampler), Ayberk.

Contract section 5.3.
"""

from collections.abc import Iterator

import numpy as np


class PKSampler:
    """Yields batches of P users x K samples, forever.

    Args:
        subjects: (N,) subject id of every training sample.
        P: Users per batch.
        K: Samples per user.
        seed: Random seed.
    """

    def __init__(self, subjects: np.ndarray, P: int, K: int, seed: int) -> None:
        raise NotImplementedError("B4")

    def __iter__(self) -> Iterator[np.ndarray]:
        """Yields (P*K,) index arrays into the training arrays."""
        raise NotImplementedError("B4")


class ForgeryMixSampler:
    """Picks forgeries of the users present in a batch (adversarial training).

    Args:
        forgery_targets: (F,) target user of every forgery in forgery_stat_train.npz.
        ratio: Number of forgeries as a fraction of the batch size.
        seed: Random seed.
    """

    def __init__(self, forgery_targets: np.ndarray, ratio: float, seed: int) -> None:
        raise NotImplementedError("B6")

    def sample(self, batch_subjects: np.ndarray) -> np.ndarray:
        """Returns indices into the forgery arrays for users in `batch_subjects`."""
        raise NotImplementedError("B6")
