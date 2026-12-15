"""Write the demo threshold from the collected data (A6, contract 7.2).

The threshold is the EER threshold of genuine vs zero-effort scores of the team targets in
``results/runs/<run_id>/scores_collected.csv``. Run the collected evaluation first::

    python -m src.eval.protocol --config configs/lstm_best.yaml --split collected
    python -m scripts.make_demo_threshold

Writes ``demo/threshold.json``:
``{"threshold": 0.61, "run_id": "lstm_best", "source": "collected", "created": "..."}``.
"""

import argparse
import json
import logging
from datetime import datetime
from pathlib import Path

import pandas as pd

from src.eval.metrics import compute_eer
from src.utils.paths import DEMO_THRESHOLD_FILE, RESULTS_RUNS

logger = logging.getLogger(__name__)

DEFAULT_RUN: str = "lstm_best"
SOURCE: str = "collected"


def demo_threshold(scores: pd.DataFrame) -> tuple[float, float]:
    """EER and its threshold from genuine and zero-effort scores (attacks are ignored).

    Args:
        scores: Rows of ``scores_collected.csv``.

    Returns:
        (eer, threshold); accept if ``score >= threshold``.

    Raises:
        ValueError: If genuine or zero-effort scores are missing.
    """
    genuine = scores.loc[scores["probe_source"] == "genuine", "score"].to_numpy(float)
    impostor = scores.loc[scores["probe_source"] == "zero_effort", "score"].to_numpy(float)
    if genuine.size == 0 or impostor.size == 0:
        raise ValueError("scores_collected.csv needs genuine and zero_effort scores")
    return compute_eer(genuine, impostor)


def write_demo_threshold(run_dir: Path, out_path: Path) -> dict:
    """Computes the demo threshold of one run and writes it as JSON.

    Args:
        run_dir: ``results/runs/<run_id>`` with ``scores_collected.csv``.
        out_path: ``DEMO_THRESHOLD_FILE``.

    Returns:
        The written dictionary (contract 7.2 schema).

    Raises:
        FileNotFoundError: If ``scores_collected.csv`` is missing.
    """
    path = run_dir / f"scores_{SOURCE}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run the collected evaluation first")
    eer, threshold = demo_threshold(pd.read_csv(path))
    record = {
        "threshold": threshold,
        "run_id": run_dir.name,
        "source": SOURCE,
        "created": datetime.now().isoformat(timespec="seconds"),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    logger.info("Collected EER %.4f, threshold %.4f -> %s", eer, threshold, out_path)
    return record


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-id", default=DEFAULT_RUN, help="run folder under results/runs")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    record = write_demo_threshold(RESULTS_RUNS / args.run_id, DEMO_THRESHOLD_FILE)
    print(f"{DEMO_THRESHOLD_FILE}: threshold {record['threshold']:.4f}")  # noqa: T201


if __name__ == "__main__":
    main()