"""Siamese training. Owner: A5 (Ahmet). Contract section 5.4.

    python -m src.train --config configs/lstm_base.yaml

Trains on CMU train users, early-stops on val pooled EER, writes results/runs/<run_id>/
(config.yaml, train_log.csv, model.pt, scores_val.csv, metrics_val.json).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.models.siamese import SiameseVerifier


def train_siamese(cfg: dict, run_dir: Path) -> SiameseVerifier:
    """Trains one Siamese model and returns the best (lowest val EER) verifier."""
    raise NotImplementedError("A5")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a Siamese verifier.")
    parser.add_argument("--config", required=True, help="Path to a YAML config")
    parser.parse_args()
    raise NotImplementedError("A5")


if __name__ == "__main__":
    main()
