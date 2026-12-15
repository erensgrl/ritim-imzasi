"""Batch samplers (B4; ForgeryMixSampler B6; contract 5.3). Skeleton."""

from collections.abc import Iterator

import numpy as np


class PKSampler:
    """Yields batches of P users x K samples each, forever."""

    def __init__(self, subjects: np.ndarray, P: int, K: int, seed: int) -> None:
        """Creates the sampler.

        Args:
            subjects: (N,) str, subject of every training sample.
            P: Users per batch (config `train.P`).
            K: Samples per user (config `train.K`).
            seed: Seed for the sampler's own ``np.random.Generator``.
        """
        raise NotImplementedError

    def __iter__(self) -> Iterator[np.ndarray]:
        """Yields (P*K,) int64 index arrays into the training set, forever."""
        raise NotImplementedError


class ForgeryMixSampler:
    """Picks forgeries of the users present in a batch."""

    def __init__(self, forgery_targets: np.ndarray, ratio: float, seed: int) -> None:
        """Creates the sampler.

        Args:
            forgery_targets: (F,) str, target user of every forgery sample.
            ratio: Forgeries per genuine sample in a batch (config `defense.ratio`).
            seed: Seed for the sampler's own ``np.random.Generator``.
        """
        raise NotImplementedError

    def sample(self, batch_subjects: np.ndarray) -> np.ndarray:
        """Selects forgeries for a batch.

        Args:
            batch_subjects: (B,) str, subjects of the genuine samples in the batch.

        Returns:
            (F_b,) int64 indices of forgeries whose target is a user in the batch.
        """
        raise NotImplementedError
