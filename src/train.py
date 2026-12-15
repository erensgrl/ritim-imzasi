"""Siamese training loop (A5, contract 5.4). Skeleton: body comes in A5."""

from pathlib import Path

from src.models.siamese import SiameseVerifier


def train_siamese(cfg: dict, run_dir: Path) -> SiameseVerifier:
    """Trains on CMU train users, early-stops on val pooled EER.

    Saves the best model.pt + train_log.csv.

    Args:
        cfg: Validated siamese config.
        run_dir: Run folder, ``RESULTS_RUNS / cfg["run_id"]``.

    Returns:
        The verifier with the best validation EER.
    """
    raise NotImplementedError
