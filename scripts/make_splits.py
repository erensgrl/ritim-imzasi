"""Create ``splits/splits.json``: the shared user split and evaluation protocol (A2).

The 51 CMU subjects are shuffled with a fixed seed and split into 35 train, 5 validation and
11 test users (contract sections 4.4 and 9.10). Each user list is written sorted. The protocol
blocks are copied verbatim from the contract so every experiment reads them from one file.

Usage (from the repository root)::

    python -m scripts.make_splits
"""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.paths import CMU_CSV, SPLITS_FILE

logger = logging.getLogger(__name__)

SPLITS_VERSION = 2  # 2: enrollment = last k reps of session 1 (contract 9.16)
N_CMU_USERS = 51
DEFAULT_SEED = 42
DEFAULT_N_TRAIN = 35
DEFAULT_N_VAL = 5
DEFAULT_N_TEST = 11

# Contract 4.4 with the 9.10 change to "zero_effort" and the 9.16 change to "enroll".
# Ranges are inclusive [first, last]. "enroll" is the default k = 10; for another k the
# enrollment is the last k reps of the session, i.e. [reps[1] - k + 1, reps[1]].
CMU_PROTOCOL: dict = {
    "enroll": {"session": 1, "reps": [41, 50]},
    "leaked": {"session": 2, "reps": [1, 10]},
    "genuine_probe": {"sessions": [5, 8]},
    "zero_effort": {"session": 1, "reps_val": [1, 50], "reps_test": [1, 5]},
    "forgeries_per_target": 50,
}

# Contract 4.4 and 9.12. u01-u03 are the team members and the only mimicry targets.
COLLECTED_PROTOCOL: dict = {
    "targets": ["u01", "u02", "u03"],
    "enroll_reps": [1, 10],
    "leaked_reps": [11, 20],
    "genuine_probe_reps": [21, 30],
    "zero_effort_reps": [1, 5],
}


def load_cmu_subjects(csv_path: Path) -> list[str]:
    """Reads the unique subject ids from the CMU CSV.

    Args:
        csv_path: Path to ``DSL-StrongPasswordData.csv``.

    Returns:
        Sorted list of unique subject ids, e.g. ``["s002", "s003", ...]``.

    Raises:
        FileNotFoundError: If the CSV does not exist.
        ValueError: If the CSV has no ``subject`` column.
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"{csv_path} not found; run 'python -m scripts.download_cmu' first")
    df = pd.read_csv(csv_path, usecols=lambda c: c == "subject", dtype=str)
    if "subject" not in df.columns:
        raise ValueError(f"{csv_path} has no 'subject' column")
    subjects = sorted(df["subject"].unique().tolist())
    logger.info("Read %d unique subjects from %s", len(subjects), csv_path)
    return subjects


def split_users(
    subjects: list[str], n_train: int, n_val: int, n_test: int, seed: int
) -> dict[str, list[str]]:
    """Shuffles subjects with a fixed seed and splits them into disjoint user groups.

    The input is sorted before shuffling, so the result does not depend on input order.

    Args:
        subjects: Unique subject ids; length must equal ``n_train + n_val + n_test``.
        n_train: Number of training users.
        n_val: Number of validation users.
        n_test: Number of test users.
        seed: Seed for ``np.random.default_rng``.

    Returns:
        ``{"train_users": [...], "val_users": [...], "test_users": [...]}``; each list sorted.

    Raises:
        ValueError: If ids are duplicated or the counts do not add up.
    """
    if len(set(subjects)) != len(subjects):
        raise ValueError("subject ids must be unique")
    n_total = n_train + n_val + n_test
    if len(subjects) != n_total:
        raise ValueError(f"expected {n_total} subjects, got {len(subjects)}")

    rng = np.random.default_rng(seed)
    shuffled = [str(s) for s in rng.permutation(sorted(subjects))]
    return {
        "train_users": sorted(shuffled[:n_train]),
        "val_users": sorted(shuffled[n_train : n_train + n_val]),
        "test_users": sorted(shuffled[n_train + n_val :]),
    }


def build_splits(
    subjects: list[str],
    seed: int = DEFAULT_SEED,
    n_train: int = DEFAULT_N_TRAIN,
    n_val: int = DEFAULT_N_VAL,
    n_test: int = DEFAULT_N_TEST,
) -> dict:
    """Builds the full ``splits.json`` content (contract 4.4, 9.10).

    Args:
        subjects: The 51 CMU subject ids.
        seed: Shuffle seed.
        n_train: Number of training users.
        n_val: Number of validation users.
        n_test: Number of test users.

    Returns:
        Dict with keys ``version``, ``seed``, ``cmu``, ``cmu_protocol``, ``collected_protocol``.
    """
    return {
        "version": SPLITS_VERSION,
        "seed": seed,
        "cmu": split_users(subjects, n_train, n_val, n_test, seed),
        "cmu_protocol": json.loads(json.dumps(CMU_PROTOCOL)),
        "collected_protocol": json.loads(json.dumps(COLLECTED_PROTOCOL)),
    }


def write_splits(splits: dict, path: Path) -> None:
    """Writes splits as UTF-8 JSON with a stable layout (2-space indent, trailing newline).

    Args:
        splits: Output of ``build_splits``.
        path: Destination file; parent folders are created if needed.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(splits, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    logger.info("Wrote %s", path)


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Create splits/splits.json (A2).")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    subjects = load_cmu_subjects(CMU_CSV)
    if len(subjects) != N_CMU_USERS:
        raise ValueError(f"expected {N_CMU_USERS} CMU subjects, got {len(subjects)}")

    splits = build_splits(subjects, seed=args.seed)
    write_splits(splits, SPLITS_FILE)

    cmu = splits["cmu"]
    print(
        f"splits.json written: {len(cmu['train_users'])} train / "
        f"{len(cmu['val_users'])} val / {len(cmu['test_users'])} test users (seed {args.seed})"
    )
    print(f"val:  {', '.join(cmu['val_users'])}")
    print(f"test: {', '.join(cmu['test_users'])}")


if __name__ == "__main__":
    main()
