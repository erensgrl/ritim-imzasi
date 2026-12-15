"""Build the report figures from ``results/runs/`` (B5, contract 7.3).

Writes ``report/figures/{training_curves,det_main,score_hist,robustness}.png``. Figures whose
runs are missing are skipped with a log line. The EDA figures (B2) and ``forgery_example.png``
(C4) come from their own scripts.

Usage (from the repository root)::

    python -m scripts.make_figures
"""

import json
import logging
from pathlib import Path

import pandas as pd

from scripts.collect_results import ATTACKS, ROBUSTNESS, read_metrics
from src.eval.plots import plot_det, plot_robustness, plot_score_hist, plot_training_curves
from src.utils.paths import REPORT_FIGURES, RESULTS_RUNS

logger = logging.getLogger(__name__)

MAIN_RUN: str = "lstm_best"
DET_RUNS: tuple[str, ...] = ("manhattan", "mahalanobis", "ocsvm", "lstm_best")


def _scores(runs_dir: Path, run_id: str, split: str) -> pd.DataFrame | None:
    path = runs_dir / run_id / f"scores_{split}.csv"
    if not path.exists():
        logger.info("Missing %s; skipped", path)
        return None
    return pd.read_csv(path)


def make_figures(runs_dir: Path, out_dir: Path) -> list[str]:
    """Draws every figure that has data.

    Args:
        runs_dir: ``RESULTS_RUNS``.
        out_dir: ``REPORT_FIGURES``.

    Returns:
        File names written.
    """
    written = []

    log_path = runs_dir / MAIN_RUN / "train_log.csv"
    if log_path.exists():
        plot_training_curves(pd.read_csv(log_path), MAIN_RUN, out_dir / "training_curves.png")
        written.append("training_curves.png")

    curves = {}
    for run_id in DET_RUNS:
        scores = _scores(runs_dir, run_id, "test")
        if scores is not None:
            genuine = scores.loc[scores["probe_source"] == "genuine", "score"].to_numpy()
            impostor = scores.loc[scores["probe_source"] == "zero_effort", "score"].to_numpy()
            curves[run_id] = (genuine, impostor)
    if curves:
        plot_det(curves, out_dir / "det_main.png")
        written.append("det_main.png")

    scores = _scores(runs_dir, MAIN_RUN, "test")
    metrics_path = runs_dir / MAIN_RUN / "metrics_test.json"
    if scores is not None and metrics_path.exists():
        tau = float(json.loads(metrics_path.read_text(encoding="utf-8"))["threshold"])
        plot_score_hist(scores, tau, MAIN_RUN, out_dir / "score_hist.png")
        written.append("score_hist.png")

    rows = []
    for run_id in ROBUSTNESS:
        for name in ("metrics_test.json", "metrics_collected.json"):
            metrics = read_metrics(runs_dir, run_id, name)
            for attack, values in (metrics or {}).get("attacks", {}).items():
                if attack in ATTACKS:
                    rows.append({"run_id": run_id, "attack": attack, "asr": values["asr"]})
    if rows:
        plot_robustness(pd.DataFrame(rows), out_dir / "robustness.png")
        written.append("robustness.png")
    return written


def main() -> None:
    """Command-line entry point."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    written = make_figures(RESULTS_RUNS, REPORT_FIGURES)
    print(f"Figures written to {REPORT_FIGURES}: {', '.join(written) or 'none'}")  # noqa: T201


if __name__ == "__main__":
    main()
