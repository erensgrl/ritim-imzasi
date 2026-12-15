"""Write the demo threshold ``demo/threshold.json`` (A6, contracts 7.2 and 9.17).

Since v1.4 (contract 9.17) the default source is ``cmu_val``: the τ that
``results/runs/<run_id>/metrics_val.json`` holds, i.e. the EER threshold on the CMU
validation users. The ``collected`` source (EER threshold of genuine vs zero-effort scores
in ``scores_collected.csv``) is kept for when the collected data exists.

Usage (from the repository root)::

    python -m scripts.make_demo_threshold
    python -m scripts.make_demo_threshold --source collected   # after --split collected

Writes ``{"threshold": 0.65, "run_id": "lstm_best", "source": "cmu_val", "created": "..."}``.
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
SOURCES: tuple[str, ...] = ("cmu_val", "collected")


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


def threshold_from_source(run_dir: Path, source: str) -> float:
    """Reads or computes the threshold of one run.

    Args:
        run_dir: ``results/runs/<run_id>``.
        source: ``"cmu_val"`` (τ of ``metrics_val.json``) or ``"collected"`` (EER threshold
            of ``scores_collected.csv``).

    Returns:
        τ; accept if ``score >= τ``.

    Raises:
        FileNotFoundError: If the needed file is missing.
        ValueError: On an unknown source.
    """
    if source == "cmu_val":
        path = run_dir / "metrics_val.json"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found; run the val evaluation first")
        metrics = json.loads(path.read_text(encoding="utf-8"))
        logger.info("Val EER %.4f, threshold %.4f", metrics["eer"], metrics["threshold"])
        return float(metrics["threshold"])
    if source == "collected":
        path = run_dir / "scores_collected.csv"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found; run the collected evaluation first")
        eer, threshold = demo_threshold(pd.read_csv(path))
        logger.info("Collected EER %.4f, threshold %.4f", eer, threshold)
        return threshold
    raise ValueError(f"unknown source {source!r}; expected one of {SOURCES}")


def write_demo_threshold(run_dir: Path, out_path: Path, source: str = "cmu_val") -> dict:
    """Writes the demo threshold of one run as JSON (contract 7.2 schema).

    Args:
        run_dir: ``results/runs/<run_id>``.
        out_path: ``DEMO_THRESHOLD_FILE``.
        source: One of ``SOURCES``.

    Returns:
        The written dictionary.
    """
    record = {
        "threshold": threshold_from_source(Path(run_dir), source),
        "run_id": Path(run_dir).name,
        "source": source,
        "created": datetime.now().isoformat(timespec="seconds"),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    logger.info("Wrote %s", out_path)
    return record


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-id", default=DEFAULT_RUN, help="run folder under results/runs")
    parser.add_argument("--source", choices=SOURCES, default="cmu_val")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    record = write_demo_threshold(RESULTS_RUNS / args.run_id, DEMO_THRESHOLD_FILE, args.source)
    print(f"{DEMO_THRESHOLD_FILE}: threshold {record['threshold']:.4f} ({args.source})")  # noqa: T201


if __name__ == "__main__":
    main()
