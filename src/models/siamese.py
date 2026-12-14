"""Siamese verifier. Owner: B4 (Ayberk). Contract section 5.3.

enroll: normalize -> embed -> mean -> L2-normalize -> template Tensor (emb_dim,)
score:  cosine similarity between template and each probe embedding
save:   run_dir/model.pt = {"state_dict": ..., "model_cfg": ..., "norm_stats": ...}
load:   reads run_dir/config.yaml + model.pt with map_location="cpu"
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from torch import nn

from src.eval.verifier import Verifier


class SiameseVerifier(Verifier):
    name = "siamese"

    def __init__(self, encoder: nn.Module, norm_stats: dict, device: str = "cpu") -> None:
        raise NotImplementedError("B4")

    def enroll(self, X_enroll: np.ndarray) -> Any:
        raise NotImplementedError("B4")

    def score(self, template: Any, X_probe: np.ndarray) -> np.ndarray:
        raise NotImplementedError("B4")

    def save(self, run_dir: Path) -> None:
        raise NotImplementedError("B4")

    @classmethod
    def load(cls, run_dir: Path) -> SiameseVerifier:
        raise NotImplementedError("B4")
