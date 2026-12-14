"""Figures for the report and slides. Owner: B5 (Ayberk). Contract section 7.3.

Inputs come only from files under results/runs/. Output: 300 dpi PNG, Turkish axis labels,
one fixed color per method across all figures.
"""

from pathlib import Path

import pandas as pd


def plot_det(run_ids: list[str], split: str, out_path: Path) -> None:
    """DET curves of several runs on one split."""
    raise NotImplementedError("B5")


def plot_score_hist(run_id: str, split: str, out_path: Path) -> None:
    """Score distributions of one run by probe_source."""
    raise NotImplementedError("B5")


def plot_training_curves(run_id: str, out_path: Path) -> None:
    """Training loss and validation EER from train_log.csv."""
    raise NotImplementedError("B5")


def plot_robustness(table: pd.DataFrame, out_path: Path) -> None:
    """ASR bars: methods x attack types."""
    raise NotImplementedError("B5")
