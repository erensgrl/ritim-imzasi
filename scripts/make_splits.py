"""Builds splits/splits.json. Owner: A2 (Ahmet). Contract section 4.4.

    python -m scripts.make_splits

51 CMU users are shuffled with seed 42 and split 35 train / 5 val / 11 test.
"""

import logging

import numpy as np
import pandas as pd

from src.utils.io import write_json
from src.utils.paths import CMU_CSV, SPLITS_FILE

SEED = 42
N_TRAIN, N_VAL, N_TEST = 35, 5, 11

CMU_PROTOCOL = {
    "enroll": {"session": 1, "reps": [1, 10]},
    "leaked": {"session": 2, "reps": [1, 10]},
    "genuine_probe": {"sessions": [5, 8]},
    "zero_effort": {"session": 1, "reps": [1, 5]},
    "forgeries_per_target": 50,
}

COLLECTED_PROTOCOL = {
    "targets": ["u01", "u02", "u03"],
    "enroll_reps": [1, 10],
    "leaked_reps": [11, 20],
    "genuine_probe_reps": [21, 30],
    "zero_effort_reps": [1, 5],
}

log = logging.getLogger(__name__)


def make_splits(subjects: list[str], seed: int = SEED) -> dict:
    """Returns the splits.json content for the given CMU subject ids.

    Args:
        subjects: The 51 unique CMU subject ids (any order).
        seed: Shuffle seed.
    """
    unique = sorted(set(subjects))
    if len(unique) != N_TRAIN + N_VAL + N_TEST:
        raise ValueError(f"expected {N_TRAIN + N_VAL + N_TEST} subjects, got {len(unique)}")
    order = np.random.default_rng(seed).permutation(len(unique))
    shuffled = [unique[i] for i in order]
    train = sorted(shuffled[:N_TRAIN])
    val = sorted(shuffled[N_TRAIN : N_TRAIN + N_VAL])
    test = sorted(shuffled[N_TRAIN + N_VAL :])
    return {
        "version": 1,
        "seed": seed,
        "cmu": {"train_users": train, "val_users": val, "test_users": test},
        "cmu_protocol": CMU_PROTOCOL,
        "collected_protocol": COLLECTED_PROTOCOL,
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if not CMU_CSV.exists():
        raise SystemExit("CMU CSV not found; run: python -m scripts.download_cmu")
    subjects = pd.read_csv(CMU_CSV, usecols=["subject"])["subject"].astype(str).tolist()
    splits = make_splits(subjects)
    write_json(splits, SPLITS_FILE)
    c = splits["cmu"]
    log.info(
        "Wrote %s: %d train, %d val, %d test users",
        SPLITS_FILE,
        len(c["train_users"]),
        len(c["val_users"]),
        len(c["test_users"]),
    )


if __name__ == "__main__":
    main()
