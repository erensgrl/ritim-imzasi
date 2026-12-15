"""Builds forgery files under data/attacks/ (contract 4.3, 6.2).

Usage (from the repo root):
    python -m src.attacks.make_attacks --attack stat --split val
    python -m src.attacks.make_attacks --attack stat --split val --figure
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Callable

import numpy as np

from src.utils.io import load_npz, save_npz
from src.utils.paths import DATA_ATTACKS, DATA_PROCESSED, REPORT_FIGURES, SPLITS_FILE
from src.utils.seed import set_seed

logger = logging.getLogger(__name__)

ATTACK_SOURCES = {"stat": "forgery_stat", "gan": "forgery_gan"}
TRAIN_FORGERIES_PER_USER = 100  # task C4: 100 forgeries per CMU train user
TRAIN_OBSERVED = 10  # task C4: built from 10 random samples of the user
FIGURE_NAME = "forgery_example.png"
CMU_FILE = "cmu.npz"


def _load_generator(attack: str) -> Callable[[np.ndarray, int, int], np.ndarray]:
    """Returns the ``generate`` function of the requested attack."""
    if attack == "stat":
        from src.attacks.statistical import generate

        return generate
    from src.attacks.gan import generate  # C5 (bonus)

    return generate


def _child_seeds(seed: int, count: int) -> list[int]:
    """Derives ``count`` independent integer seeds from one seed."""
    children = np.random.SeedSequence(seed).spawn(count)
    return [int(c.generate_state(1)[0]) for c in children]


def _leaked_mask(cmu: dict, protocol: dict) -> np.ndarray:
    """(N,) bool mask of the leaked CMU samples (session and reps from splits.json)."""
    leaked = protocol["leaked"]
    first, last = leaked["reps"]
    return (cmu["session"] == leaked["session"]) & (cmu["rep"] >= first) & (cmu["rep"] <= last)


def build_forgeries(
    cmu: dict, splits: dict, attack: str, split: str, seed: int
) -> dict[str, np.ndarray]:
    """Generates the forgery arrays for one split.

    Args:
        cmu: Arrays of ``cmu.npz`` (contract 4.3); ``X`` is (N, 11, 3) float32, seconds, raw.
        splits: Parsed ``splits.json``.
        attack: ``"stat"`` or ``"gan"``.
        split: ``"train"``, ``"val"`` or ``"test"``.
        seed: Base seed; one child seed per target is derived from it.

    Returns:
        Dict with the contract 4.3 keys; ``X`` is (n_total, 11, 3) float32, seconds, raw.
    """
    generate = _load_generator(attack)
    users = splits["cmu"][f"{split}_users"]
    protocol = splits["cmu_protocol"]
    seeds = _child_seeds(seed, len(users))
    leaked = _leaked_mask(cmu, protocol)

    xs: list[np.ndarray] = []
    targets: list[str] = []
    for user, user_seed in zip(users, seeds, strict=True):
        own = cmu["subject"] == user
        if split == "train":
            # Defense training only: any 10 samples of a train user (never val/test users).
            idx = np.flatnonzero(own)
            rng = np.random.default_rng(user_seed)
            observed = cmu["X"][rng.choice(idx, size=TRAIN_OBSERVED, replace=False)]
            n = TRAIN_FORGERIES_PER_USER
        else:
            # Attacker sees ONLY the leaked samples; enroll and probe samples are never read.
            observed = cmu["X"][own & leaked]
            n = int(protocol["forgeries_per_target"])
        if observed.shape[0] == 0:
            raise ValueError(f"No observed samples for user {user!r}.")
        xs.append(generate(observed, n, user_seed))
        targets.extend([user] * n)

    X = np.concatenate(xs).astype(np.float32)
    n_total = X.shape[0]
    reps = np.concatenate([np.arange(1, x.shape[0] + 1) for x in xs]).astype(np.int16)
    return {
        "X": X,
        "subject": np.array(["synthetic"] * n_total),
        "session": np.zeros(n_total, dtype=np.int16),
        "rep": reps,
        "source": np.array([ATTACK_SOURCES[attack]] * n_total),
        "target": np.array(targets),
    }


def save_figure(cmu: dict, forgeries: dict) -> None:
    """Writes report/figures/forgery_example.png: real vs forged H and DD of one target."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    target = str(forgeries["target"][0])
    real = cmu["X"][cmu["subject"] == target]
    fake = forgeries["X"][forgeries["target"] == target]
    labels = [".", "t", "i", "e", "5", "R", "o", "a", "n", "l", "Enter"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, ch, title, start in (
        (axes[0], 0, "Basılı kalma süresi (H)", 0),
        (axes[1], 1, "Basıştan basışa süre (DD)", 1),
    ):
        pos = np.arange(start, 11)
        ax.boxplot(
            real[:, start:, ch],
            positions=pos - 0.18,
            widths=0.3,
            patch_artist=True,
            boxprops={"facecolor": "#4C78A8"},
            showfliers=False,
        )
        ax.boxplot(
            fake[:, start:, ch],
            positions=pos + 0.18,
            widths=0.3,
            patch_artist=True,
            boxprops={"facecolor": "#F58518"},
            showfliers=False,
        )
        ax.set_xticks(pos, [labels[i] for i in pos])
        ax.set_title(title)
        ax.set_xlabel("Tuş")
        ax.set_ylabel("Süre (s)")
    axes[0].legend(
        [plt.Rectangle((0, 0), 1, 1, fc="#4C78A8"), plt.Rectangle((0, 0), 1, 1, fc="#F58518")],
        ["Gerçek örnekler", "Sahte örnekler"],
    )
    fig.suptitle(f"Hedef {target}: gerçek ve istatistiksel sahte örnekler")
    fig.tight_layout()
    REPORT_FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(REPORT_FIGURES / FIGURE_NAME, dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate forgery files.")
    parser.add_argument("--attack", choices=sorted(ATTACK_SOURCES), required=True)
    parser.add_argument("--split", choices=["train", "val", "test"], required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--figure", action="store_true", help="also write forgery_example.png")
    args = parser.parse_args()

    set_seed(args.seed)
    logging.basicConfig(level=logging.INFO)
    if args.attack == "gan" and args.split == "train":
        parser.error("--attack gan supports only --split val/test.")

    splits = json.loads(SPLITS_FILE.read_text(encoding="utf-8"))
    cmu = load_npz(DATA_PROCESSED / CMU_FILE)
    forgeries = build_forgeries(cmu, splits, args.attack, args.split, args.seed)

    out = DATA_ATTACKS / f"forgery_{args.attack}_{args.split}.npz"
    DATA_ATTACKS.mkdir(parents=True, exist_ok=True)
    save_npz(out, forgeries)
    load_npz(out)  # schema check
    if args.figure:
        save_figure(cmu, forgeries)
    n_targets = len(set(forgeries["target"].tolist()))
    logger.info("%s: %d forgeries for %d targets", out.name, forgeries["X"].shape[0], n_targets)


if __name__ == "__main__":
    main()
