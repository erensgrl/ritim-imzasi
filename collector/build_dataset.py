"""Builds data/collected/collected.npz from raw JSON attempts (task C2, contract 4.3/4.5).

Run: python -m collector.build_dataset
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

from src.data.events import events_to_sequence
from src.utils.io import load_npz, save_npz
from src.utils.paths import DATA_COLLECTED

logger = logging.getLogger(__name__)

RAW_DIR = DATA_COLLECTED / "raw"
OUT_FILE = DATA_COLLECTED / "collected.npz"
COLLECTED_SESSION = 1


def build(raw_dir: Path = RAW_DIR) -> dict[str, np.ndarray]:
    """Reads every raw attempt and returns the contract 4.3 arrays.

    Args:
        raw_dir: Folder with ``<uid>/<mode>_<nn>.json`` files.

    Returns:
        Dict with ``X`` (N, 11, 3) float32 seconds raw, and ``subject``, ``session``,
        ``rep``, ``source``, ``target`` arrays of length N.

    Raises:
        ValueError: If no attempt files exist or a file does not convert.
    """
    files = sorted(raw_dir.glob("u[0-9][0-9]/*_[0-9][0-9].json"))
    if not files:
        raise ValueError(f"No attempt files under {raw_dir}.")
    X, subject, rep, source, target = [], [], [], [], []
    for path in files:
        record = json.loads(path.read_text(encoding="utf-8"))
        try:
            X.append(events_to_sequence(record["events"]))
        except ValueError as exc:
            raise ValueError(f"{path.name}: {exc}") from exc
        mimic = record["mode"] == "mimic"
        subject.append(record["uid"])
        target.append(record["target"] if mimic else record["uid"])
        source.append("mimic" if mimic else "collected")
        rep.append(int(record["attempt"]))
    n = len(files)
    return {
        "X": np.stack(X).astype(np.float32),
        "subject": np.array(subject),
        "session": np.full(n, COLLECTED_SESSION, dtype=np.int16),
        "rep": np.array(rep, dtype=np.int16),
        "source": np.array(source),
        "target": np.array(target),
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    data = build()
    save_npz(OUT_FILE, data)
    load_npz(OUT_FILE)  # schema check
    n_real = int((data["source"] == "collected").sum())
    n_mimic = int((data["source"] == "mimic").sum())
    n_people = len(set(data["subject"].tolist()))
    logger.info(
        "collected.npz: %d genuine + %d mimic attempts, %d participants", n_real, n_mimic, n_people
    )


if __name__ == "__main__":
    main()
