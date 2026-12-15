"""CMU CSV -> data/processed/cmu.npz and norm_stats.json. Owner: B1 (Ayberk).

python -m scripts.preprocess
"""

from __future__ import annotations

import json
import logging

import numpy as np

from src.data.load_cmu import load_cmu_csv
from src.data.sequence import fit_norm_stats, normalize
from src.utils.io import load_npz, save_npz
from src.utils.paths import DATA_PROCESSED, DATA_RAW, SPLITS_FILE

logger = logging.getLogger(__name__)

CMU_CSV_FILENAME = "DSL-StrongPasswordData.csv"


def main() -> None:
    """Build data/processed/cmu.npz and norm_stats.json from raw CMU CSV."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")

    if not SPLITS_FILE.exists():
        raise FileNotFoundError(f"Splits file not found: {SPLITS_FILE}")

    with SPLITS_FILE.open("r", encoding="utf-8") as f:
        splits = json.load(f)

    train_users = set(splits["cmu"]["train_users"])
    csv_path = DATA_RAW / CMU_CSV_FILENAME
    data = load_cmu_csv(csv_path)

    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    npz_path = DATA_PROCESSED / "cmu.npz"
    save_npz(
        npz_path,
        X=data["X"],
        subject=data["subject"],
        session=data["session"],
        rep=data["rep"],
        source=data["source"],
        target=data["target"],
    )
    # Validate saved file against project schema.
    load_npz(npz_path)

    train_mask = np.isin(data["subject"], list(train_users))
    X_train = data["X"][train_mask]
    stats = fit_norm_stats(X_train, clip=5.0)

    stats_path = DATA_PROCESSED / "norm_stats.json"
    with stats_path.open("w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    X_norm = normalize(data["X"], stats)
    clip_bound = float(stats["clip"])
    clipped_ratio = float(np.mean(np.abs(X_norm) >= clip_bound))

    n_users = len(np.unique(data["subject"]))
    n_samples = int(data["X"].shape[0])
    print(
        f"Preprocess complete: {n_users} users, {n_samples} samples -> {npz_path}\n"
        f"Norm stats (train users={len(train_users)}, n_train={X_train.shape[0]}) -> {stats_path}\n"
        f"Clipped value ratio (|z| >= {clip_bound}): {clipped_ratio:.4%}"
    )


if __name__ == "__main__":
    main()
