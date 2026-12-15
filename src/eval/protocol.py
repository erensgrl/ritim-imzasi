"""Evaluation protocol (A3, contract 4.4, 5.5, 7 and 9).

Every method is evaluated the same way: for each target user, enroll on that user's enrollment
samples, then score genuine probes, zero-effort impostors and the configured attacks.

Usage (from the repository root)::

    python -m src.eval.protocol --config configs/baselines/manhattan.yaml --split val
    python -m src.eval.protocol --config configs/lstm_best.yaml --split test --k 5
"""

import argparse
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import roc_auc_score

from src.eval.metrics import attack_success_rate, compute_eer, per_user_eer, rates_at
from src.eval.verifier import Verifier, build_verifier
from src.utils.config import MAX_K_ENROLL, load_config
from src.utils.io import load_npz
from src.utils.paths import CMU_NPZ, COLLECTED_NPZ, DATA_ATTACKS, RESULTS_RUNS, SPLITS_FILE
from src.utils.seed import set_seed

logger = logging.getLogger(__name__)

SPLITS: tuple[str, ...] = ("val", "test", "collected")
MAX_K_COLLECTED: int = 10  # contract 9.3 and 9.12
KILLOURHY_ENROLL: int = 200  # contract 9.9: first 200 reps enroll, the rest are genuine probes
KILLOURHY_IMPOSTOR_REPS: int = 5  # contract 9.9: first 5 reps of every other user
SCORE_COLUMNS: list[str] = ["target", "probe_source", "probe_subject", "score"]

# Attacks that exist for each kind of split (contract 4.3). Mimicry is only in collected data.
CMU_ATTACKS: tuple[str, ...] = ("forgery_stat", "forgery_gan")
COLLECTED_ATTACKS: tuple[str, ...] = ("mimic",)


@dataclass
class TargetSet:
    """Enrollment samples and probe sets of one target user.

    Attributes:
        target: Target user id, e.g. ``"s002"`` or ``"u01"``.
        X_enroll: (k, 11, 3) float32, seconds, raw.
        probes: ``probe_source -> (X (M, 11, 3) float32 raw seconds, subjects (M,) str)``.
    """

    target: str
    X_enroll: np.ndarray
    probes: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)


def _in_range(values: np.ndarray, bounds: list[int]) -> np.ndarray:
    """Boolean mask for an inclusive ``[first, last]`` range."""
    first, last = bounds
    return (values >= first) & (values <= last)


def _load_splits() -> dict:
    if not SPLITS_FILE.exists():
        raise FileNotFoundError(f"{SPLITS_FILE} not found; run 'python -m scripts.make_splits'")
    with SPLITS_FILE.open(encoding="utf-8") as f:
        return json.load(f)


def _output_names(split: str, suffix: str) -> tuple[str, str]:
    return f"scores_{split}{suffix}.csv", f"metrics_{split}{suffix}.json"


def resolve_k(cfg: dict, split: str, k: int | None) -> tuple[int, str]:
    """Returns the enrollment size and the output file suffix (contract 9.3).

    Files without a suffix always belong to the config's ``data.k_enroll``.

    Args:
        cfg: Validated config.
        split: One of ``SPLITS``.
        k: Override from ``--k``, or None.

    Returns:
        (k, suffix), where suffix is ``""`` or ``"_k<k>"``.

    Raises:
        ValueError: If k is out of range for the split.
    """
    k_cfg = cfg["data"]["k_enroll"]
    k_used = k_cfg if k is None else k
    k_max = MAX_K_COLLECTED if split == "collected" else MAX_K_ENROLL
    if not 1 <= k_used <= k_max:
        raise ValueError(f"k must be in [1, {k_max}] on split {split!r}, got {k_used}")
    suffix = "" if k_used == k_cfg else f"_k{k_used}"
    return k_used, suffix


def build_cmu_sets(
    data: dict[str, np.ndarray], splits: dict, split: str, k: int
) -> list[TargetSet]:
    """Builds enrollment, genuine and zero-effort sets for CMU val or test users (contract 4.4).

    Args:
        data: Output of ``load_npz(CMU_NPZ)``.
        splits: Parsed ``splits.json``.
        split: ``"val"`` or ``"test"``.
                k: Enrollment reps per target: the last k reps of the enrollment session, i.e.
            reps ``last - k + 1 .. last`` with ``last = cmu_protocol.enroll.reps[1]``
            (contract 9.16; default k = 10 gives session 1, reps 41-50).

    Returns:
        One ``TargetSet`` per target, in the order of ``splits["cmu"][f"{split}_users"]``.
    """
    users = splits["cmu"][f"{split}_users"]
    proto = splits["cmu_protocol"]
    subject, session, rep = data["subject"], data["session"], data["rep"]
    cmu = data["source"] == "cmu"
    ze = proto["zero_effort"]
    ze_mask = cmu & (session == ze["session"]) & _in_range(rep, ze[f"reps_{split}"])
    enroll_session = proto["enroll"]["session"]
    enroll_last = proto["enroll"]["reps"][1]
    enroll_reps = [enroll_last - k + 1, enroll_last]

    sets = []
    for user in users:
        own = cmu & (subject == user)
        enroll = own & (session == enroll_session) & _in_range(rep, enroll_reps)
        genuine = own & _in_range(session, proto["genuine_probe"]["sessions"])
        others = ze_mask & np.isin(subject, users) & (subject != user)
        if not enroll.any() or not genuine.any():
            raise ValueError(f"no CMU samples for user {user!r}")
        sets.append(
            TargetSet(
                target=user,
                X_enroll=data["X"][enroll],
                probes={
                    "genuine": (data["X"][genuine], subject[genuine]),
                    "zero_effort": (data["X"][others], subject[others]),
                },
            )
        )
    return sets


def build_collected_sets(data: dict[str, np.ndarray], splits: dict, k: int) -> list[TargetSet]:
    """Builds the sets for the team targets of the collected data (contract 4.4, 9.12).

    Zero-effort impostors of a target are reps 1-5 of every other participant, team members
    and volunteers alike.

    Args:
        data: Output of ``load_npz(COLLECTED_NPZ)``.
        splits: Parsed ``splits.json``.
        k: Enrollment reps per target (reps 1..k, at most 10).

    Returns:
        One ``TargetSet`` per target in ``collected_protocol.targets``.
    """
    proto = splits["collected_protocol"]
    subject, rep = data["subject"], data["rep"]
    real = data["source"] == "collected"
    ze_mask = real & _in_range(rep, proto["zero_effort_reps"])

    sets = []
    for user in proto["targets"]:
        own = real & (subject == user)
        enroll = own & _in_range(rep, [proto["enroll_reps"][0], proto["enroll_reps"][0] + k - 1])
        genuine = own & _in_range(rep, proto["genuine_probe_reps"])
        others = ze_mask & (subject != user)
        if not enroll.any() or not genuine.any():
            raise ValueError(f"no collected samples for target {user!r}")
        sets.append(
            TargetSet(
                target=user,
                X_enroll=data["X"][enroll],
                probes={
                    "genuine": (data["X"][genuine], subject[genuine]),
                    "zero_effort": (data["X"][others], subject[others]),
                },
            )
        )
    return sets


def attach_attacks(
    sets: list[TargetSet], attacks: list[str], split: str, collected: dict | None
) -> None:
    """Adds the configured attack probes to every target set, in place.

    A listed attack whose file is missing is an error (contract 9.5). Attacks that do not
    exist for the split (mimicry on CMU, forgeries on collected data) are skipped with a log
    line.

    Args:
        sets: Target sets of the split.
        attacks: ``cfg["eval"]["attacks"]``.
        split: One of ``SPLITS``.
        collected: Collected data when ``split == "collected"``, else None.

    Raises:
        FileNotFoundError: If a forgery file is missing.
        ValueError: If a forgery file targets users outside the split, or a target has no
            attack samples.
    """
    allowed = COLLECTED_ATTACKS if split == "collected" else CMU_ATTACKS
    targets = [s.target for s in sets]
    for attack in attacks:
        if attack not in allowed:
            logger.info("Attack %r does not apply to split %r; skipped", attack, split)
            continue
        if attack == "mimic":
            if collected is None:
                raise ValueError("mimic probes need the collected data")
            pool = {key: arr[collected["source"] == "mimic"] for key, arr in collected.items()}
        else:
            path = DATA_ATTACKS / f"{attack}_{split}.npz"
            if not path.exists():
                raise FileNotFoundError(f"{path} not found but '{attack}' is in eval.attacks")
            pool = load_npz(path)
            outside = sorted(set(pool["target"].tolist()) - set(targets))
            if outside:
                raise ValueError(f"{path.name} has targets outside split {split!r}: {outside}")
        for s in sets:
            mask = pool["target"] == s.target
            if not mask.any():
                raise ValueError(f"no '{attack}' samples for target {s.target!r}")
            s.probes[attack] = (pool["X"][mask], pool["subject"][mask])


def score_sets(verifier: Verifier, sets: list[TargetSet]) -> pd.DataFrame:
    """Enrolls every target and scores all of its probes.

    Args:
        verifier: Verifier under test.
        sets: Target sets.

    Returns:
        DataFrame with columns ``target, probe_source, probe_subject, score``.
    """
    frames = []
    for s in sets:
        template = verifier.enroll(s.X_enroll)
        for source, (X, subjects) in s.probes.items():
            scores = np.asarray(verifier.score(template, X), dtype=np.float64)
            if scores.shape != (X.shape[0],):
                raise ValueError(
                    f"{verifier.name}.score returned shape {scores.shape}, expected ({X.shape[0]},)"
                )
            frames.append(
                pd.DataFrame(
                    {
                        "target": s.target,
                        "probe_source": source,
                        "probe_subject": subjects.astype(str),
                        "score": scores,
                    }
                )
            )
    return pd.concat(frames, ignore_index=True)[SCORE_COLUMNS]


def compute_metrics(scores: pd.DataFrame, tau: float | None) -> dict:
    """Computes the contract 7.2 metrics from a scores table.

    Args:
        scores: Output of :func:`score_sets`.
        tau: Fixed threshold (test split), or None to use this table's own EER threshold.

    Returns:
        Metrics dict without the ``run_id``, ``split``, ``k_enroll`` and ``created`` fields.
    """
    genuine = scores.loc[scores["probe_source"] == "genuine", "score"].to_numpy()
    zero_effort = scores.loc[scores["probe_source"] == "zero_effort", "score"].to_numpy()
    eer, own_tau = compute_eer(genuine, zero_effort)
    threshold = own_tau if tau is None else float(tau)
    far, frr = rates_at(genuine, zero_effort, threshold)
    labels = np.concatenate([np.ones(genuine.size), np.zeros(zero_effort.size)])
    auc = float(roc_auc_score(labels, np.concatenate([genuine, zero_effort])))
    users = per_user_eer(scores)

    attacks = {}
    for source in scores["probe_source"].unique():
        if source in ("genuine", "zero_effort"):
            continue
        attack = scores.loc[scores["probe_source"] == source, "score"].to_numpy()
        attacks[str(source)] = {
            "asr": attack_success_rate(attack, threshold),
            "eer": compute_eer(genuine, attack)[0],
            "n": int(attack.size),
        }

    return {
        "eer": eer,
        "threshold": threshold,
        "far": far,
        "frr": frr,
        "auc": auc,
        "eer_per_user_mean": float(users["eer"].mean()),
        "eer_per_user_std": float(users["eer"].std(ddof=0)),
        "n_genuine": int(genuine.size),
        "n_zero_effort": int(zero_effort.size),
        "attacks": attacks,
    }


def _write_outputs(
    scores: pd.DataFrame, metrics: dict, cfg: dict, run_dir: Path, split: str, suffix: str
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    config_copy = run_dir / "config.yaml"
    if not config_copy.exists():
        config_copy.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    scores_name, metrics_name = _output_names(split, suffix)
    scores.to_csv(run_dir / scores_name, index=False)
    (run_dir / metrics_name).write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    logger.info("Wrote %s and %s to %s", scores_name, metrics_name, run_dir)


def _metrics_header(cfg: dict, split: str, k: int) -> dict:
    return {"run_id": cfg["run_id"], "split": split, "k_enroll": k}


def evaluate_killourhy(verifier: Verifier, cfg: dict, run_dir: Path) -> dict:
    """Literature sanity check (contract 9.9), scaled Manhattan only.

    For every CMU user: enroll on the first 200 reps, score the remaining 200 reps and the
    first 5 reps of every other user. ``k_enroll`` and the split are ignored. Writes
    ``scores_killourhy.csv`` and ``metrics_killourhy.json``. Killourhy and Maxion (2009) report
    the mean of the per-user EERs, which is ``eer_per_user_mean`` here.

    Args:
        verifier: Scaled Manhattan verifier.
        cfg: Validated config with ``kind: manhattan`` and ``eval.protocol: killourhy``.
        run_dir: Run folder.

    Returns:
        The metrics dict.
    """
    if cfg["kind"] != "manhattan":
        raise ValueError("the killourhy protocol is only for kind 'manhattan' (contract 9.9)")
    data = load_npz(CMU_NPZ)
    cmu = data["source"] == "cmu"
    X, subject = data["X"][cmu], data["subject"][cmu]
    order = np.lexsort((data["rep"][cmu], data["session"][cmu], subject))
    X, subject = X[order], subject[order]

    users = sorted(set(subject.tolist()))
    sets = []
    for user in users:
        idx = np.flatnonzero(subject == user)
        impostor_idx = np.concatenate(
            [
                np.flatnonzero(subject == other)[:KILLOURHY_IMPOSTOR_REPS]
                for other in users
                if other != user
            ]
        )
        sets.append(
            TargetSet(
                target=user,
                X_enroll=X[idx[:KILLOURHY_ENROLL]],
                probes={
                    "genuine": (X[idx[KILLOURHY_ENROLL:]], subject[idx[KILLOURHY_ENROLL:]]),
                    "zero_effort": (X[impostor_idx], subject[impostor_idx]),
                },
            )
        )
    scores = score_sets(verifier, sets)
    metrics = {
        **_metrics_header(cfg, "killourhy", KILLOURHY_ENROLL),
        **compute_metrics(scores, tau=None),
        "created": datetime.now().isoformat(timespec="seconds"),
    }
    _write_outputs(scores, metrics, cfg, run_dir, "killourhy", "")
    return metrics


def evaluate(
    verifier: Verifier,
    split: str,
    cfg: dict,
    run_dir: Path,
    k: int | None = None,
) -> dict:
    """Evaluates a verifier and writes scores and metrics to ``run_dir``.

    Writes ``scores_<split>.csv`` and ``metrics_<split>.json``; with a ``k`` different from
    ``data.k_enroll``, the files are ``scores_<split>_k<k>.csv`` and ``metrics_<split>_k<k>.json``
    (contract 9.3). On the test split the threshold is read from the matching
    ``metrics_val[_k<k>].json`` of the same run; the command stops if that file is missing.
    With ``eval.protocol: killourhy`` the split and k are ignored (contract 9.9).

    Args:
        verifier: Verifier under test.
        split: One of 'val', 'test', 'collected'.
        cfg: Validated config.
        run_dir: Run folder, ``RESULTS_RUNS / cfg["run_id"]``.
        k: Enrollment samples override (max 50; max 10 on collected data).

    Returns:
        The metrics dict (contract 7.2).
    """
    if cfg["eval"]["protocol"] == "killourhy":
        return evaluate_killourhy(verifier, cfg, run_dir)
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    k_used, suffix = resolve_k(cfg, split, k)

    tau = None
    if split == "test":
        logger.warning(
            "Evaluating on the TEST split. Run it once per run, only after K2 (contract 9.1)."
        )
        val_metrics = run_dir / _output_names("val", suffix)[1]
        if not val_metrics.exists():
            raise FileNotFoundError(f"{val_metrics} not found; evaluate on 'val' first")
        tau = json.loads(val_metrics.read_text(encoding="utf-8"))["threshold"]

    splits = _load_splits()
    if split == "collected":
        collected = load_npz(COLLECTED_NPZ)
        sets = build_collected_sets(collected, splits, k_used)
    else:
        collected = None
        sets = build_cmu_sets(load_npz(CMU_NPZ), splits, split, k_used)
    attach_attacks(sets, cfg["eval"]["attacks"], split, collected)

    scores = score_sets(verifier, sets)
    metrics = {
        **_metrics_header(cfg, split, k_used),
        **compute_metrics(scores, tau),
        "created": datetime.now().isoformat(timespec="seconds"),
    }
    _write_outputs(scores, metrics, cfg, run_dir, split, suffix)
    return metrics


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Evaluate a verifier with the common protocol.")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--k", type=int, default=None)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    if cfg["eval"]["protocol"] != "killourhy" and args.split is None:
        parser.error("--split is required unless eval.protocol is 'killourhy'")

    run_dir = RESULTS_RUNS / cfg["run_id"]
    verifier = build_verifier(cfg, run_dir)
    metrics = evaluate(verifier, args.split or "", cfg, run_dir, k=args.k)

    lines = [
        f"{cfg['run_id']} [{metrics['split']}, k={metrics['k_enroll']}]: "
        f"EER {metrics['eer']:.4f}, per-user EER {metrics['eer_per_user_mean']:.4f} "
        f"± {metrics['eer_per_user_std']:.4f}, AUC {metrics['auc']:.4f}, "
        f"threshold {metrics['threshold']:.4f}"
    ]
    for name, values in metrics["attacks"].items():
        lines.append(f"  {name}: ASR {values['asr']:.4f}, EER {values['eer']:.4f}, n={values['n']}")
    print("\n".join(lines))  # noqa: T201 - command-line summary is allowed (contract 2)


if __name__ == "__main__":
    main()
