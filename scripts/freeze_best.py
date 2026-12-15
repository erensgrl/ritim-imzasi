"""Select and freeze the best grid run as ``lstm_best`` (A5, K2; contract 9.2 and 9.10).

Selection uses validation results only: the lowest pooled val EER wins, but every run within
0.01 EER of it counts as tied, and among tied runs the model with the fewest encoder
parameters is chosen. The chosen run is not retrained: its folder is copied to
``results/runs/lstm_best/`` and ``configs/lstm_best.yaml`` is written with
``run_id: lstm_best`` and ``selected_from: <grid_run_id>``.

Usage (from the repository root)::

    python -m scripts.freeze_best --list              # ranking and the rule's choice
    python -m scripts.freeze_best grid_h64_l1_m02     # freeze that run
"""

import argparse
import copy
import json
import logging
import shutil
from dataclasses import dataclass
from pathlib import Path

import yaml

from src.models.encoders import build_encoder
from src.utils.config import load_config, validate_config
from src.utils.paths import CONFIGS, RESULTS_RUNS

logger = logging.getLogger(__name__)

BEST_RUN_ID: str = "lstm_best"
TIE_EER: float = 0.01  # contract 9.10: val EER differences below 1 percentage point are ties
GRID_PREFIX: str = "grid_"


@dataclass(frozen=True)
class GridResult:
    """Validation result of one finished grid run.

    Attributes:
        run_id: Grid run id, e.g. ``grid_h64_l2_m02``.
        eer: Pooled validation EER from ``metrics_val.json``.
        n_params: Number of encoder parameters.
    """

    run_id: str
    eer: float
    n_params: int


def count_parameters(model_cfg: dict) -> int:
    """Counts the parameters of the encoder described by ``model_cfg``."""
    return sum(p.numel() for p in build_encoder(model_cfg).parameters())


def collect_results(runs_dir: Path, configs_dir: Path) -> list[GridResult]:
    """Reads every grid run that has finished training and validation.

    Args:
        runs_dir: ``RESULTS_RUNS``.
        configs_dir: ``CONFIGS``; grid configs are read from ``configs_dir / "grid"``.

    Returns:
        One ``GridResult`` per grid config whose run folder has ``model.pt`` and
        ``metrics_val.json``, sorted by run id.

    Raises:
        FileNotFoundError: If no grid config exists.
    """
    config_paths = sorted((configs_dir / "grid").glob(f"{GRID_PREFIX}*.yaml"))
    if not config_paths:
        raise FileNotFoundError(f"no grid configs in {configs_dir / 'grid'}")
    results = []
    for path in config_paths:
        cfg = load_config(path)
        run_dir = runs_dir / cfg["run_id"]
        metrics_file = run_dir / "metrics_val.json"
        if not (run_dir / "model.pt").exists() or not metrics_file.exists():
            logger.warning("Skipping %s: run not finished", cfg["run_id"])
            continue
        metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
        if metrics.get("k_enroll") != cfg["data"]["k_enroll"]:
            raise ValueError(f"{metrics_file} is not for k_enroll={cfg['data']['k_enroll']}")
        results.append(
            GridResult(cfg["run_id"], float(metrics["eer"]), count_parameters(cfg["model"]))
        )
    return results


def select_best(results: list[GridResult], tie: float = TIE_EER) -> GridResult:
    """Applies the contract 9.10 rule: lowest val EER, ties (< ``tie``) go to the smaller model.

    Args:
        results: Finished grid runs.
        tie: EER difference below which two runs count as tied.

    Returns:
        The selected run. Among tied runs: fewest parameters, then lowest EER, then run id.

    Raises:
        ValueError: If ``results`` is empty.
    """
    if not results:
        raise ValueError("no finished grid runs")
    best_eer = min(r.eer for r in results)
    tied = [r for r in results if r.eer - best_eer < tie]
    return min(tied, key=lambda r: (r.n_params, r.eer, r.run_id))


def freeze(run_id: str, runs_dir: Path, configs_dir: Path, overwrite: bool = False) -> Path:
    """Copies a grid run to ``lstm_best`` and writes ``configs/lstm_best.yaml``.

    Args:
        run_id: Selected grid run id.
        runs_dir: ``RESULTS_RUNS``.
        configs_dir: ``CONFIGS``.
        overwrite: Replace an existing ``lstm_best`` folder and config.

    Returns:
        Path of the written ``lstm_best.yaml``.

    Raises:
        ValueError: If ``run_id`` is not a grid run, or the source run was already tested.
        FileNotFoundError: If the grid config or the finished run is missing.
        FileExistsError: If ``lstm_best`` exists and ``overwrite`` is false.
    """
    if not run_id.startswith(GRID_PREFIX):
        raise ValueError(f"{run_id!r} is not a grid run")
    src_cfg = load_config(configs_dir / "grid" / f"{run_id}.yaml")
    src_dir = runs_dir / run_id
    for name in ("model.pt", "metrics_val.json"):
        if not (src_dir / name).exists():
            raise FileNotFoundError(f"{src_dir / name} not found; train {run_id} first")
    if any(src_dir.glob("metrics_test*.json")):
        raise ValueError(f"{run_id} was already evaluated on test; selection must precede test")

    dst_dir = runs_dir / BEST_RUN_ID
    dst_cfg_path = configs_dir / f"{BEST_RUN_ID}.yaml"
    if (dst_dir.exists() or dst_cfg_path.exists()) and not overwrite:
        raise FileExistsError(f"{dst_dir} or {dst_cfg_path} exists; pass --overwrite")

    cfg = copy.deepcopy(src_cfg)
    cfg["run_id"] = BEST_RUN_ID
    cfg["selected_from"] = run_id
    validate_config(cfg, expected_run_id=BEST_RUN_ID)
    text = yaml.safe_dump(cfg, sort_keys=False)

    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    shutil.copytree(src_dir, dst_dir)
    (dst_dir / "config.yaml").write_text(text, encoding="utf-8")
    for metrics_file in dst_dir.glob("metrics_*.json"):
        metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
        metrics["run_id"] = BEST_RUN_ID
        metrics_file.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    dst_cfg_path.write_text(text, encoding="utf-8")
    logger.info("Froze %s as %s", run_id, BEST_RUN_ID)
    return dst_cfg_path


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Freeze the selected grid run as lstm_best.")
    parser.add_argument("run_id", nargs="?", help="grid run id to freeze")
    parser.add_argument("--list", action="store_true", help="rank finished grid runs")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    if args.list:
        results = collect_results(RESULTS_RUNS, CONFIGS)
        if not results:
            parser.error("no finished grid runs; train configs/grid/*.yaml first")
        chosen = select_best(results)
        for r in sorted(results, key=lambda r: (r.eer, r.n_params)):
            mark = "  <- rule" if r == chosen else ""
            print(f"{r.run_id:20s} val EER {r.eer:.4f}  params {r.n_params:7d}{mark}")  # noqa: T201
        print(f"{len(results)} finished runs; selected by contract 9.10: {chosen.run_id}")  # noqa: T201
        return
    if not args.run_id:
        parser.error("give a grid run id or --list")
    path = freeze(args.run_id, RESULTS_RUNS, CONFIGS, overwrite=args.overwrite)
    print(f"{args.run_id} frozen as {BEST_RUN_ID}: {path.relative_to(CONFIGS.parent)}")  # noqa: T201


if __name__ == "__main__":
    main()
