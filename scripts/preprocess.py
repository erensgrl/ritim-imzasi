"""Build ``data/processed/cmu.npz`` and ``norm_stats.json`` from the CMU CSV (B1).

Needs ``splits/splits.json`` because normalization statistics come from training users only
(contract 4.2).

Usage (from the repository root)::

    python -m scripts.preprocess
"""

import json
import logging

from src.data.load_cmu import cmu_to_arrays, compute_norm_stats, load_cmu_csv
from src.utils.io import save_npz
from src.utils.paths import CMU_CSV, CMU_NPZ, NORM_STATS_FILE, SPLITS_FILE


def main() -> None:
    """Command-line entry point."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    if not SPLITS_FILE.exists():
        raise FileNotFoundError(f"{SPLITS_FILE} not found; run 'python -m scripts.make_splits'")
    splits = json.loads(SPLITS_FILE.read_text(encoding="utf-8"))

    data = cmu_to_arrays(load_cmu_csv(CMU_CSV))
    save_npz(CMU_NPZ, data)

    stats = compute_norm_stats(data["X"], data["subject"], splits["cmu"]["train_users"])
    NORM_STATS_FILE.parent.mkdir(parents=True, exist_ok=True)
    NORM_STATS_FILE.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")

    print(
        f"cmu.npz: {data['X'].shape[0]} samples, {len(set(data['subject'].tolist()))} subjects; "
        f"norm_stats.json: {stats['n_samples']} training samples"
    )


if __name__ == "__main__":
    main()
