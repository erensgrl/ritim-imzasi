"""Evaluation protocol. Owner: A3 (Ahmet). Contract sections 4.4, 5.5, 7.

Command line:
    python -m src.eval.protocol --config configs/baselines/manhattan.yaml --split val
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.eval.verifier import Verifier


def evaluate(verifier: Verifier, split: str, cfg: dict, run_dir: Path) -> dict:
    """Runs the protocol on one split and writes scores_<split>.csv and metrics_<split>.json.

    Args:
        verifier: Any Verifier.
        split: "val", "test" or "collected". "test" reuses tau from metrics_val.json and stops if
            that file is missing.
        cfg: Validated config.
        run_dir: results/runs/<run_id>/.

    Returns:
        The metrics dict (contract section 7.2).
    """
    raise NotImplementedError("A3")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a verifier with the project protocol.")
    parser.add_argument("--config", required=True, help="Path to a YAML config")
    parser.add_argument("--split", default="val", choices=["val", "test", "collected"])
    parser.parse_args()
    raise NotImplementedError("A3")


if __name__ == "__main__":
    main()
