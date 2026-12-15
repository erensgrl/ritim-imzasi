"""Siamese verifier (B4, contract 5.3 and 9.8). Skeleton: bodies are written by the owner."""

from pathlib import Path

import numpy as np
from torch import nn

from src.eval.verifier import Verifier


class SiameseVerifier(Verifier):
    """Verifier built on a trained encoder.

    enroll: normalize -> embed -> mean -> L2-normalize -> template Tensor (emb_dim,).
    score: cosine similarity between the template and each probe embedding.
    """

    name = "siamese"

    def __init__(
        self,
        encoder: nn.Module,
        model_cfg: dict,
        norm_stats: dict,
        device: str = "cpu",
    ) -> None:
        """Creates the verifier.

        Args:
            encoder: Encoder from ``build_encoder(model_cfg)``.
            model_cfg: The config's `model` block.
            norm_stats: Contents of `norm_stats.json` (contract 4.2).
            device: 'cpu' or 'cuda'.
        """
        raise NotImplementedError

    def enroll(self, X_enroll: np.ndarray) -> object:
        """Builds the template.

        Args:
            X_enroll: (k, 11, 3) float32, seconds, raw (not normalized).

        Returns:
            (emb_dim,) float32 Tensor, L2-normalized mean embedding.
        """
        raise NotImplementedError

    def score(self, template: object, X_probe: np.ndarray) -> np.ndarray:
        """Scores probes by cosine similarity.

        Args:
            template: Tensor returned by :meth:`enroll`.
            X_probe: (M, 11, 3) float32, seconds, raw (not normalized).

        Returns:
            (M,) float64 cosine similarities. HIGHER = more likely the genuine user.
        """
        raise NotImplementedError

    def save(self, run_dir: Path) -> None:
        """Writes ``run_dir/model.pt`` = {"state_dict", "model_cfg", "norm_stats"}.

        Args:
            run_dir: Run folder, ``RESULTS_RUNS / run_id``.
        """
        raise NotImplementedError

    @classmethod
    def load(cls, run_dir: Path) -> "SiameseVerifier":
        """Loads ``run_dir/model.pt`` with ``map_location="cpu"``.

        The encoder is rebuilt with ``build_encoder(model_cfg)`` from the stored ``model_cfg``.

        Args:
            run_dir: Run folder, ``RESULTS_RUNS / run_id``.

        Returns:
            The loaded verifier on CPU.
        """
        raise NotImplementedError
