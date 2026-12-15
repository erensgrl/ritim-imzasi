"""Reproduce the whole pipeline in order, from download to report figures (A7, contract 6.2).

Default plan (contract A7): download -> splits -> preprocess -> forgery files -> Killourhy
check -> ``lstm_best`` and ``lstm_defense`` training -> validation, then test evaluation of
the baselines and both models (with ``forgery_stat`` where ``configs/robustness/`` has a
config) and the k = 5 / 20 sweep -> A6 analysis, report tables, figures and demo threshold.
``--full`` also trains ``lstm_base``, the 12 grid runs and the 4 ablations and prints the
grid ranking of ``freeze_best --list``; the frozen ``configs/lstm_best.yaml`` is not changed.

Every step is skipped when its outputs already exist (a metrics file must also list its
attack). The test split therefore never runs twice for the same run (contract 9.1); to
reproduce a run from scratch, delete its ``results/runs/<run_id>/`` folder first. Analysis,
tables and figures are always rebuilt. The EDA figures come from ``notebooks/eda.ipynb``
and are not part of this script.

Usage (from the repository root)::

    python -m scripts.run_all             # default plan
    python -m scripts.run_all --full      # also lstm_base, grid and ablations
    python -m scripts.run_all --dry-run   # only print which steps would run or be skipped
"""

import argparse
import json
import logging
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from src.utils.paths import (
    CMU_CSV,
    CMU_NPZ,
    CONFIGS,
    DATA_ATTACKS,
    DEMO_THRESHOLD_FILE,
    NORM_STATS_FILE,
    RESULTS_RUNS,
    ROOT,
    SPLITS_FILE,
)

logger = logging.getLogger(__name__)

BASELINES: tuple[str, ...] = ("manhattan", "mahalanobis", "ocsvm")
TRACKED_MODELS: tuple[str, ...] = ("lstm_best", "lstm_defense")  # model.pt is in git
K_SWEEP: tuple[int, ...] = (5, 20)
K_SWEEP_RUNS: tuple[str, ...] = ("manhattan", "lstm_best")
ATTACK_SPLITS: tuple[str, ...] = ("train", "val", "test")
FIGURE_SPLIT = "val"  # forgery_example.png shows the first validation target
ROBUSTNESS_ATTACK = "forgery_stat"


@dataclass(frozen=True)
class Step:
    """One command of the pipeline.

    Attributes:
        name: Short label for the log.
        args: Arguments after ``python -m``: the module, then its options.
        outputs: Files that mark the step as done; empty means the step always runs.
        attack: If set, every output is a metrics JSON that must list this attack.
    """

    name: str
    args: tuple[str, ...]
    outputs: tuple[Path, ...] = ()
    attack: str | None = None


def is_done(step: Step) -> bool:
    """True when every output exists (and lists ``step.attack`` if one is required)."""
    if not step.outputs:
        return False
    for path in step.outputs:
        if not path.exists():
            return False
        if step.attack is not None:
            try:
                metrics = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return False
            if step.attack not in metrics.get("attacks", {}):
                return False
    return True


def _rel(path: Path) -> str:
    """Path relative to the repository root, as the command-line tools expect it."""
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def _eval_config(run_id: str, base: Path, configs_dir: Path) -> tuple[Path, str | None]:
    """Robustness config of the run if there is one (adds forgery_stat), else ``base``."""
    robust = configs_dir / "robustness" / f"{run_id}.yaml"
    if robust.exists():
        return robust, ROBUSTNESS_ATTACK
    return base, None


def _train_step(run_id: str, config: Path, runs_dir: Path) -> Step:
    """Training step; train.py also evaluates on the validation split."""
    run_dir = runs_dir / run_id
    outputs = (run_dir / "metrics_val.json",)
    if run_id in TRACKED_MODELS:  # the demo and the A6 runs need the weights
        outputs = (run_dir / "model.pt", *outputs)
    return Step(f"train {run_id}", ("src.train", "--config", _rel(config)), outputs)


def _eval_step(run_id: str, base: Path, split: str, configs_dir: Path, runs_dir: Path) -> Step:
    """Evaluation of one run on one split with the common protocol."""
    config, attack = _eval_config(run_id, base, configs_dir)
    return Step(
        f"eval {run_id} [{split}]",
        ("src.eval.protocol", "--config", _rel(config), "--split", split),
        (runs_dir / run_id / f"metrics_{split}.json",),
        attack,
    )


def _k_step(run_id: str, base: Path, split: str, k: int, runs_dir: Path) -> Step:
    """Evaluation with a different enrollment size (files with the ``_k<k>`` suffix)."""
    return Step(
        f"eval {run_id} [{split}, k={k}]",
        ("src.eval.protocol", "--config", _rel(base), "--split", split, "--k", str(k)),
        (runs_dir / run_id / f"metrics_{split}_k{k}.json",),
    )


def build_plan(
    full: bool = False, configs_dir: Path = CONFIGS, runs_dir: Path = RESULTS_RUNS
) -> list[Step]:
    """Ordered list of steps.

    Args:
        full: Also train ``lstm_base``, the grid and the ablations.
        configs_dir: Config folder (``configs/``).
        runs_dir: Run folder (``results/runs/``).

    Returns:
        Steps in execution order: every validation step comes before any test step.
    """
    baselines = {name: configs_dir / "baselines" / f"{name}.yaml" for name in BASELINES}
    best = configs_dir / "lstm_best.yaml"
    defense = configs_dir / "lstm_defense.yaml"
    grid = sorted((configs_dir / "grid").glob("*.yaml")) if full else []
    ablations = sorted((configs_dir / "ablation").glob("*.yaml")) if full else []

    plan: list[Step] = [
        Step("download CMU", ("scripts.download_cmu",), (CMU_CSV,)),
        Step("splits", ("scripts.make_splits",), (SPLITS_FILE,)),
        Step("preprocess", ("scripts.preprocess",), (CMU_NPZ, NORM_STATS_FILE)),
    ]
    for split in ATTACK_SPLITS:
        args = ["src.attacks.make_attacks", "--attack", "stat", "--split", split]
        if split == FIGURE_SPLIT:
            args.append("--figure")
        plan.append(
            Step(
                f"forgery_stat [{split}]",
                tuple(args),
                (DATA_ATTACKS / f"forgery_stat_{split}.npz",),
            )
        )
    plan.append(
        Step(
            "Killourhy check",
            (
                "src.eval.protocol",
                "--config",
                _rel(configs_dir / "baselines" / "manhattan_killourhy.yaml"),
            ),
            (runs_dir / "manhattan_killourhy" / "metrics_killourhy.json",),
        )
    )

    # Training (each run is also evaluated on val by train.py).
    if full:
        plan.append(_train_step("lstm_base", configs_dir / "lstm_base.yaml", runs_dir))
        plan += [_train_step(cfg.stem, cfg, runs_dir) for cfg in grid]
        plan.append(Step("grid ranking", ("scripts.freeze_best", "--list")))
    plan.append(_train_step("lstm_best", best, runs_dir))
    plan += [_train_step(cfg.stem, cfg, runs_dir) for cfg in ablations]
    plan.append(_train_step("lstm_defense", defense, runs_dir))

    evaluated = {**baselines, "lstm_best": best, "lstm_defense": defense}
    evaluated.update({cfg.stem: cfg for cfg in ablations})
    sweep = [(run_id, k) for run_id in K_SWEEP_RUNS for k in K_SWEEP]

    for split in ("val", "test"):
        plan += [
            _eval_step(run_id, cfg, split, configs_dir, runs_dir)
            for run_id, cfg in evaluated.items()
        ]
        plan += [_k_step(run_id, evaluated[run_id], split, k, runs_dir) for run_id, k in sweep]

    plan += [
        Step("A6 analysis", ("scripts.analyze_users",)),
        Step("report tables", ("scripts.collect_results",)),
        Step("report figures", ("scripts.make_figures",)),
        Step("demo threshold", ("scripts.make_demo_threshold",), (DEMO_THRESHOLD_FILE,)),
    ]
    return plan


def run_plan(plan: list[Step], dry_run: bool = False) -> int:
    """Runs the steps in order and stops at the first failure.

    Args:
        plan: Output of :func:`build_plan`.
        dry_run: Only log which steps would run or be skipped.

    Returns:
        0 on success, else the exit code of the failed step.
    """
    total = len(plan)
    for i, step in enumerate(plan, start=1):
        tag = f"[{i}/{total}] {step.name}"
        if is_done(step):
            logger.info("%s: skipped, outputs exist", tag)
            continue
        if dry_run:
            logger.info("%s: would run: python -m %s", tag, " ".join(step.args))
            continue
        logger.info("%s: python -m %s", tag, " ".join(step.args))
        start = time.monotonic()
        result = subprocess.run([sys.executable, "-m", *step.args], cwd=ROOT, check=False)
        if result.returncode != 0:
            logger.error("%s failed with exit code %d; stopping", tag, result.returncode)
            return result.returncode
        logger.info("%s: done in %.1f s", tag, time.monotonic() - start)
    return 0


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point; returns the process exit code."""
    parser = argparse.ArgumentParser(description="Reproduce the whole pipeline (A7).")
    parser.add_argument("--full", action="store_true", help="also lstm_base, grid, ablations")
    parser.add_argument("--dry-run", action="store_true", help="only print the plan")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    plan = build_plan(full=args.full)
    code = run_plan(plan, dry_run=args.dry_run)
    if code == 0 and not args.dry_run:
        print(f"run_all: {len(plan)} steps finished")
    return code


if __name__ == "__main__":
    sys.exit(main())
