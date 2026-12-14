"""Common verifier interface. Owner: A1 (Ahmet). Contract section 5.1.

Every method (baselines and Siamese) implements `Verifier`. The evaluation protocol only talks to
this interface. All inputs are RAW sequences (not normalized); a verifier that needs normalized
input normalizes internally. The acceptance rule everywhere is: accept if score >= threshold.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np


class Verifier(ABC):
    """Base class for all verification methods."""

    name: str = "verifier"

    @abstractmethod
    def enroll(self, X_enroll: np.ndarray) -> Any:
        """Builds a user template.

        Args:
            X_enroll: (k, 11, 3) float32 raw sequences of one user, seconds.

        Returns:
            A template (any picklable object) passed back to `score`.
        """

    @abstractmethod
    def score(self, template: Any, X_probe: np.ndarray) -> np.ndarray:
        """Scores probe samples against a template.

        Args:
            template: Output of `enroll`.
            X_probe: (M, 11, 3) float32 raw sequences, seconds.

        Returns:
            (M,) float64 scores. HIGHER means more likely the genuine user.
        """

    def save(self, run_dir: Path) -> None:
        """Saves whatever is needed to rebuild this verifier. Baselines: nothing to save."""

    @classmethod
    def load(cls, run_dir: Path) -> Verifier:
        """Rebuilds a verifier saved with `save`. Baselines do not need this."""
        raise NotImplementedError(f"{cls.__name__} cannot be loaded from a run directory")


def build_verifier(cfg: dict, run_dir: Path | None = None) -> Verifier:
    """Returns the verifier named by cfg["kind"].

    Args:
        cfg: A validated config (see src.utils.config).
        run_dir: Run directory holding model.pt; required for kind "siamese".

    Returns:
        A ready-to-use verifier.
    """
    kind = cfg["kind"]
    if kind == "manhattan":
        from src.baselines.manhattan import ManhattanScaledVerifier

        return ManhattanScaledVerifier()
    if kind == "mahalanobis":
        from src.baselines.mahalanobis import MahalanobisVerifier

        return MahalanobisVerifier()
    if kind == "ocsvm":
        from src.baselines.ocsvm import OCSVMVerifier
        from src.utils.io import read_json
        from src.utils.paths import NORM_STATS_FILE

        nu = cfg.get("baseline", {}).get("nu", 0.1)
        return OCSVMVerifier(nu=nu, norm_stats=read_json(NORM_STATS_FILE))
    if kind == "siamese":
        if run_dir is None:
            raise ValueError("kind 'siamese' needs run_dir with a trained model.pt")
        from src.models.siamese import SiameseVerifier

        return SiameseVerifier.load(Path(run_dir))
    raise ValueError(f"unknown kind: {kind!r}")
