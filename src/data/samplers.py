"""Batch samplers (B4; ForgeryMixSampler B6; contract 5.3)."""

from collections.abc import Iterator

import numpy as np


class PKSampler:
    """Yields batches of P users x K samples each, forever."""

    def __init__(self, subjects: np.ndarray, P: int, K: int, seed: int) -> None:
        """Creates the sampler.

        Args:
            subjects: (N,) str, subject of every training sample.
            P: Users per batch (config ``train.P``).
            K: Samples per user (config ``train.K``).
            seed: Seed for the sampler's own ``np.random.Generator``.
        """
        subj_arr = np.asarray(subjects)
        if subj_arr.ndim != 1:
            raise ValueError(f"Expected 1D subjects array, got shape {subj_arr.shape}")
        if P <= 0 or K <= 0:
            raise ValueError(f"P and K must be positive, got P={P}, K={K}")

        unique_users = sorted(set(subj_arr.tolist()))
        if len(unique_users) < P:
            raise ValueError(
                f"Requested P={P} users per batch, but only {len(unique_users)} unique users exist"
            )

        self.P = int(P)
        self.K = int(K)
        self._rng = np.random.default_rng(seed)
        self._user_indices: list[np.ndarray] = [
            np.flatnonzero(subj_arr == user).astype(np.int64) for user in unique_users
        ]

    def __iter__(self) -> Iterator[np.ndarray]:
        """Yields (P*K,) int64 index arrays into the training set, forever."""
        num_users = len(self._user_indices)
        while True:
            chosen_users = self._rng.choice(num_users, size=self.P, replace=False)
            chunks: list[np.ndarray] = []
            for user_idx in chosen_users:
                pool = self._user_indices[int(user_idx)]
                replace = pool.shape[0] < self.K
                picked = self._rng.choice(pool, size=self.K, replace=replace)
                chunks.append(picked)
            yield np.concatenate(chunks, axis=0).astype(np.int64)


class ForgeryMixSampler:
    """Picks forgeries of the users present in a batch."""

    def __init__(self, forgery_targets: np.ndarray, ratio: float, seed: int) -> None:
        """Creates the sampler.

        Args:
            forgery_targets: (F,) str, target user of every forgery sample.
            ratio: Forgeries per genuine sample in a batch (config ``defense.ratio``).
            seed: Seed for the sampler's own ``np.random.Generator``.
        """
        targets_arr = np.asarray(forgery_targets)
        if targets_arr.ndim != 1:
            raise ValueError(f"Expected 1D forgery_targets array, got shape {targets_arr.shape}")
        if ratio < 0:
            raise ValueError(f"ratio must be non-negative, got {ratio}")

        self.ratio = float(ratio)
        self._rng = np.random.default_rng(seed)
        self._user_pools: dict[str, np.ndarray] = {
            str(user): np.flatnonzero(targets_arr == user).astype(np.int64)
            for user in np.unique(targets_arr)
        }

    def sample(self, batch_subjects: np.ndarray) -> np.ndarray:
        """Selects forgeries for a batch.

        Args:
            batch_subjects: (B,) str, subjects of the genuine samples in the batch.

        Returns:
            (F_b,) int64 indices of forgeries whose target is a user in the batch.
        """
        subj_arr = np.asarray(batch_subjects)
        if subj_arr.ndim != 1:
            raise ValueError(f"Expected 1D batch_subjects array, got shape {subj_arr.shape}")

        batch_size = int(subj_arr.shape[0])
        target_count = int(round(batch_size * self.ratio))
        if batch_size == 0 or target_count <= 0:
            return np.empty((0,), dtype=np.int64)

        # np.unique gives a fixed order, so a seed always yields the same forgeries.
        candidate_pools = [
            self._user_pools[str(u)] for u in np.unique(subj_arr) if str(u) in self._user_pools
        ]
        if not candidate_pools:
            return np.empty((0,), dtype=np.int64)

        all_candidates = np.concatenate(candidate_pools, axis=0)
        replace = all_candidates.shape[0] < target_count
        picked = self._rng.choice(all_candidates, size=target_count, replace=replace)
        return np.asarray(picked, dtype=np.int64)
