"""Siamese training loop (A5, contract 5.4, 6 and 9).

The whole training set (35 CMU users x 400 samples) is normalized once and placed on the device
as a single tensor; ``PKSampler`` indices select each batch, so no ``DataLoader`` is needed.
After every epoch the model is scored on the validation users with the A3 protocol (genuine vs
zero-effort only, contract 9.5); the best epoch is saved as ``model.pt``.

With ``defense.enabled`` (phase 5), every batch also gets ``defense.ratio`` statistical
forgeries of its users from ``data/attacks/<defense.forgery_file>`` (train users only), and the
loss becomes ``loss.type`` loss + ``defense.lambda`` * ``adversarial_triplet_loss``.

Usage (from the repository root)::

    python -m src.train --config configs/lstm_base.yaml
"""

import argparse
import csv
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import Tensor

from src.data.samplers import ForgeryMixSampler, PKSampler
from src.data.sequence import normalize
from src.eval.metrics import compute_eer
from src.eval.protocol import TargetSet, build_cmu_sets, evaluate, score_sets
from src.models.encoders import build_encoder
from src.models.losses import (
    adversarial_triplet_loss,
    batch_all_triplet_loss,
    batch_hard_triplet_loss,
    contrastive_loss,
)
from src.models.siamese import SiameseVerifier
from src.utils.config import load_config
from src.utils.io import load_npz
from src.utils.paths import CMU_NPZ, DATA_ATTACKS, NORM_STATS_FILE, RESULTS_RUNS, SPLITS_FILE
from src.utils.seed import set_seed

logger = logging.getLogger(__name__)

LOG_COLUMNS: list[str] = ["epoch", "train_loss", "val_eer", "lr", "seconds"]
LOSSES = {
    "triplet": batch_hard_triplet_loss,
    "triplet_all": batch_all_triplet_loss,
    "contrastive": contrastive_loss,
}


def resolve_device(name: str) -> str:
    """Maps ``train.device`` to a torch device string.

    Args:
        name: 'auto', 'cpu' or 'cuda'.

    Returns:
        'cuda' if requested (or 'auto' and CUDA is available), else 'cpu'.

    Raises:
        RuntimeError: If 'cuda' is requested but not available.
    """
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("train.device is 'cuda' but CUDA is not available")
    return name


def load_inputs() -> tuple[dict[str, np.ndarray], dict, dict]:
    """Loads CMU data, the split file and the normalization statistics.

    Returns:
        (cmu data from ``load_npz``, parsed ``splits.json``, parsed ``norm_stats.json``).

    Raises:
        FileNotFoundError: If a file is missing.
        ValueError: If ``norm_stats.json`` was not computed on the current training users.
    """
    for path in (SPLITS_FILE, CMU_NPZ, NORM_STATS_FILE):
        if not path.exists():
            raise FileNotFoundError(f"{path} not found; run make_splits and preprocess first")
    data = load_npz(CMU_NPZ)
    splits = json.loads(SPLITS_FILE.read_text(encoding="utf-8"))
    norm_stats = json.loads(NORM_STATS_FILE.read_text(encoding="utf-8"))

    n_train = int(np.isin(data["subject"], splits["cmu"]["train_users"]).sum())
    if norm_stats.get("computed_on") != "cmu_train_users" or norm_stats.get("n_samples") != n_train:
        raise ValueError("norm_stats.json does not match the training users; rerun preprocess")
    return data, splits, norm_stats


def training_tensors(
    data: dict[str, np.ndarray], train_users: list[str], norm_stats: dict, device: str
) -> tuple[Tensor, Tensor, np.ndarray]:
    """Normalizes all training samples and moves them to the device once.

    Args:
        data: CMU data from ``load_npz``.
        train_users: ``splits["cmu"]["train_users"]``.
        norm_stats: Parsed ``norm_stats.json``.
        device: Torch device string.

    Returns:
        X: (N, 11, 3) float32 normalized tensor on ``device``; labels: (N,) int64 user index
        tensor on ``device``; subjects: (N,) str array for ``PKSampler``.
    """
    mask = (data["source"] == "cmu") & np.isin(data["subject"], train_users)
    subjects = data["subject"][mask]
    user_index = {user: i for i, user in enumerate(sorted(train_users))}
    labels = np.array([user_index[s] for s in subjects], dtype=np.int64)
    X = normalize(data["X"][mask], norm_stats)
    return (
        torch.from_numpy(X).to(device),
        torch.from_numpy(labels).to(device),
        subjects,
    )


def defense_tensors(
    defense_cfg: dict, train_users: list[str], norm_stats: dict, device: str
) -> tuple[Tensor, Tensor, np.ndarray]:
    """Loads the training forgeries for the defense and moves them to the device once.

    Args:
        defense_cfg: The config's ``defense`` block.
        train_users: ``splits["cmu"]["train_users"]``.
        norm_stats: Parsed ``norm_stats.json``.
        device: Torch device string.

    Returns:
        Xf: (F, 11, 3) float32 normalized forgeries on ``device``; labels: (F,) int64 target user
        index tensor (same indices as :func:`training_tensors`); targets: (F,) str array.

    Raises:
        FileNotFoundError: If the forgery file is missing.
        ValueError: If the file holds anything but statistical forgeries of training users
            (val/test forgeries must never enter training).
    """
    path = DATA_ATTACKS / defense_cfg["forgery_file"]
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found; run "
            "'python -m src.attacks.make_attacks --attack stat --split train'"
        )
    forgeries = load_npz(path)
    targets = forgeries["target"]
    if not np.all(forgeries["source"] == "forgery_stat"):
        raise ValueError(f"{path.name} must contain only forgery_stat samples")
    outside = sorted(set(targets.tolist()) - set(train_users))
    if outside:
        raise ValueError(f"{path.name} has forgeries of non-training users: {outside[:5]}")
    user_index = {user: i for i, user in enumerate(sorted(train_users))}
    labels = np.array([user_index[t] for t in targets], dtype=np.int64)
    Xf = normalize(forgeries["X"], norm_stats)
    return torch.from_numpy(Xf).to(device), torch.from_numpy(labels).to(device), targets


def validation_eer(verifier: SiameseVerifier, val_sets: list[TargetSet]) -> float:
    """Pooled EER on the validation users: genuine vs zero-effort only (contract 9.5).

    Args:
        verifier: Current model wrapped as a verifier.
        val_sets: Output of ``build_cmu_sets(..., "val", k)``.

    Returns:
        Pooled EER in [0, 1].
    """
    scores = score_sets(verifier, val_sets)
    genuine = scores.loc[scores["probe_source"] == "genuine", "score"].to_numpy()
    impostor = scores.loc[scores["probe_source"] == "zero_effort", "score"].to_numpy()
    return compute_eer(genuine, impostor)[0]


def train_siamese(cfg: dict, run_dir: Path) -> SiameseVerifier:
    """Trains on CMU train users, early-stops on val pooled EER.

    Saves the best ``model.pt`` and writes one ``train_log.csv`` row per epoch
    (``epoch, train_loss, val_eer, lr, seconds``). Validation and test users never enter
    training; normalization statistics come from training users only.

    Args:
        cfg: Validated siamese config.
        run_dir: Run folder, ``RESULTS_RUNS / cfg["run_id"]``.

    Returns:
        The verifier with the best validation EER, loaded on CPU.
    """
    train_cfg, model_cfg = cfg["train"], cfg["model"]
    device = resolve_device(train_cfg["device"])
    logger.info("Training %s on %s", cfg["run_id"], device)

    data, splits, norm_stats = load_inputs()
    X, labels, subjects = training_tensors(data, splits["cmu"]["train_users"], norm_stats, device)
    val_sets = build_cmu_sets(data, splits, "val", cfg["data"]["k_enroll"])
    logger.info("Train samples: %d, val targets: %d", X.shape[0], len(val_sets))

    encoder = build_encoder(model_cfg).to(device)
    optimizer = torch.optim.Adam(
        encoder.parameters(), lr=train_cfg["lr"], weight_decay=train_cfg["weight_decay"]
    )
    loss_fn = LOSSES[cfg["loss"]["type"]]
    margin = cfg["loss"]["margin"]
    batches = iter(PKSampler(subjects, train_cfg["P"], train_cfg["K"], seed=cfg["seed"]))

    defense_cfg = cfg["defense"]
    if defense_cfg["enabled"]:
        Xf, labels_f, targets_f = defense_tensors(
            defense_cfg, splits["cmu"]["train_users"], norm_stats, device
        )
        forgery_sampler = ForgeryMixSampler(targets_f, defense_cfg["ratio"], seed=cfg["seed"])
        logger.info("Defense on: %d training forgeries, lambda %.2f", Xf.shape[0],
                    defense_cfg["lambda"])  # fmt: skip

    run_dir.mkdir(parents=True, exist_ok=True)
    best_eer, best_epoch, stale = float("inf"), 0, 0
    with (run_dir / "train_log.csv").open("w", newline="", encoding="utf-8") as log_file:
        writer = csv.writer(log_file)
        writer.writerow(LOG_COLUMNS)
        for epoch in range(1, train_cfg["max_epochs"] + 1):
            start = time.perf_counter()
            encoder.train()
            total = 0.0
            for _ in range(train_cfg["steps_per_epoch"]):
                idx_np = next(batches)
                idx = torch.from_numpy(idx_np).to(device)
                emb = encoder(X[idx])
                loss = loss_fn(emb, labels[idx], margin)
                if defense_cfg["enabled"]:
                    fidx = torch.from_numpy(forgery_sampler.sample(subjects[idx_np])).to(device)
                    if fidx.numel() > 0:
                        adv = adversarial_triplet_loss(
                            emb, labels[idx], encoder(Xf[fidx]), labels_f[fidx],
                            defense_cfg["margin"],
                        )  # fmt: skip
                        loss = loss + defense_cfg["lambda"] * adv
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                total += float(loss.detach())
            train_loss = total / train_cfg["steps_per_epoch"]

            verifier = SiameseVerifier(encoder, model_cfg, norm_stats, device=device)
            val_eer = validation_eer(verifier, val_sets)
            if val_eer < best_eer:
                best_eer, best_epoch, stale = val_eer, epoch, 0
                verifier.save(run_dir)
            else:
                stale += 1

            seconds = time.perf_counter() - start
            lr = optimizer.param_groups[0]["lr"]
            writer.writerow([epoch, f"{train_loss:.6f}", f"{val_eer:.6f}", lr, f"{seconds:.2f}"])
            log_file.flush()
            logger.info(
                "epoch %3d  loss %.4f  val_eer %.4f  best %.4f (epoch %d)  %.1fs",
                epoch, train_loss, val_eer, best_eer, best_epoch, seconds,
            )  # fmt: skip
            if stale >= train_cfg["patience"]:
                logger.info("Early stopping: no improvement for %d epochs", stale)
                break

    logger.info("Best val EER %.4f at epoch %d", best_eer, best_epoch)
    return SiameseVerifier.load(run_dir)


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point: train, then evaluate on the validation split."""
    parser = argparse.ArgumentParser(description="Train a Siamese verifier (A5).")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument(
        "--overwrite", action="store_true", help="replace an existing run folder's model"
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    if cfg["kind"] != "siamese":
        parser.error(f"kind must be 'siamese', got {cfg['kind']!r}")

    run_dir = RESULTS_RUNS / cfg["run_id"]
    if (run_dir / "model.pt").exists() and not args.overwrite:
        parser.error(f"{run_dir / 'model.pt'} exists; pass --overwrite to retrain")
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    verifier = train_siamese(cfg, run_dir)
    metrics = evaluate(verifier, "val", cfg, run_dir)
    print(  # noqa: T201 - command-line summary is allowed (contract 2)
        f"{cfg['run_id']}: val EER {metrics['eer']:.4f}, per-user EER "
        f"{metrics['eer_per_user_mean']:.4f} ± {metrics['eer_per_user_std']:.4f}, "
        f"AUC {metrics['auc']:.4f}"
    )


if __name__ == "__main__":
    main()
