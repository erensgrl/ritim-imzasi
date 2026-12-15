"""Common verifier interface shared by baselines and the Siamese model (contract 5.1)."""

import json
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from src.utils.paths import NORM_STATS_FILE


class Verifier(ABC):
    """Common interface for every method (baselines and Siamese).

    All inputs are RAW sequences (not normalized); each verifier normalizes internally if it
    needs to. Acceptance rule everywhere: accept if ``score >= threshold``.

    Attributes:
        name: Method name, equal to the config ``kind``.
    """

    name: str

    @abstractmethod
    def enroll(self, X_enroll: np.ndarray) -> object:
        """Builds a user template from enrollment samples.

        Args:
            X_enroll: (k, 11, 3) float32, seconds, raw (not normalized).

        Returns:
            Template (any picklable object).
        """

    @abstractmethod
    def score(self, template: object, X_probe: np.ndarray) -> np.ndarray:
        """Scores probe samples against a template.

        Args:
            template: Object returned by :meth:`enroll`.
            X_probe: (M, 11, 3) float32, seconds, raw (not normalized).

        Returns:
            (M,) float64 scores. HIGHER = more likely the genuine user.
        """

    def save(self, run_dir: Path) -> None:  # noqa: B027 - intentional no-op default
        """Saves the verifier to ``run_dir``; a no-op for baselines.

        Args:
            run_dir: Run folder, ``RESULTS_RUNS / run_id``.
        """

    @classmethod
    def load(cls, run_dir: Path) -> "Verifier":
        """Loads a saved verifier from ``run_dir`` (only the Siamese verifier overrides this).

        Args:
            run_dir: Run folder, ``RESULTS_RUNS / run_id``.

        Returns:
            The loaded verifier.
        """
        raise NotImplementedError(f"{cls.__name__} cannot be loaded from a run folder")


def build_verifier(cfg: dict, run_dir: Path | None = None) -> Verifier:
    """Returns the verifier named by ``cfg['kind']``; for 'siamese' loads ``run_dir/model.pt``.

    Args:
        cfg: Validated config (see ``src.utils.config.load_config``).
        run_dir: Run folder; required for ``kind == 'siamese'``.

    Returns:
        A ready-to-use verifier.

    Raises:
        ValueError: On an unknown kind, or a missing ``run_dir`` for 'siamese'.
    """
    kind = cfg["kind"]
    # Imports are local to avoid an import cycle (implementations import Verifier).
    if kind == "manhattan":
        from src.baselines.manhattan import ManhattanScaledVerifier

        return ManhattanScaledVerifier()
    if kind == "mahalanobis":
        from src.baselines.mahalanobis import MahalanobisVerifier

        return MahalanobisVerifier()
    if kind == "ocsvm":
        from src.baselines.ocsvm import OCSVMVerifier

        with NORM_STATS_FILE.open(encoding="utf-8") as f:
            norm_stats = json.load(f)
        return OCSVMVerifier(nu=cfg["baseline"]["nu"], norm_stats=norm_stats)
    if kind == "siamese":
        if run_dir is None:
            raise ValueError("run_dir is required for kind 'siamese'")
        from src.models.siamese import SiameseVerifier

        return SiameseVerifier.load(run_dir)
    raise ValueError(f"unknown verifier kind: {kind!r}")
