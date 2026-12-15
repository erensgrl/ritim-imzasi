"""Write the ablation configs to ``configs/ablation/`` from ``configs/lstm_best.yaml`` (A5).

Each ablation changes exactly one thing in the frozen best config (A5, contract 9.15):

- ``abl_gru``: ``model.encoder: gru``
- ``abl_mlp``: ``model.encoder: mlp`` (``hidden``/``layers`` are ignored by the MLP)
- ``abl_contrastive``: ``loss.type: contrastive``
- ``abl_triplet_hard``: ``loss.type: triplet`` (batch-hard)

The k ablation needs no config: it is ``--k`` on the evaluation command (contract 9.3).

Usage (from the repository root, after ``scripts.freeze_best``)::

    python -m scripts.make_ablation
"""

import copy
import logging
from pathlib import Path

import yaml

from src.utils.config import load_config, validate_config
from src.utils.paths import CONFIGS

logger = logging.getLogger(__name__)

# run_id -> (block, key, value) changed relative to lstm_best.
ABLATIONS: dict[str, tuple[str, str, str]] = {
    "abl_gru": ("model", "encoder", "gru"),
    "abl_mlp": ("model", "encoder", "mlp"),
    "abl_contrastive": ("loss", "type", "contrastive"),
    "abl_triplet_hard": ("loss", "type", "triplet"),
}


def make_ablation_configs(best: dict) -> list[dict]:
    """Builds one validated config per ablation from the frozen best config.

    Args:
        best: Validated ``lstm_best`` config (has ``selected_from``).

    Returns:
        Configs in ``ABLATIONS`` order; ``selected_from`` is dropped.

    Raises:
        ValueError: If ``best`` is not the frozen ``lstm_best`` config.
    """
    if best.get("run_id") != "lstm_best" or "selected_from" not in best:
        raise ValueError("expected the frozen lstm_best config; run scripts.freeze_best first")
    configs = []
    for run_id, (block, key, value) in ABLATIONS.items():
        cfg = copy.deepcopy(best)
        cfg.pop("selected_from")
        cfg["run_id"] = run_id
        cfg[block][key] = value
        validate_config(cfg)
        configs.append(cfg)
    return configs


def write_configs(configs: list[dict], out_dir: Path) -> list[Path]:
    """Writes one YAML file per config, named ``<run_id>.yaml``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for cfg in configs:
        path = out_dir / f"{cfg['run_id']}.yaml"
        path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        paths.append(path)
    logger.info("Wrote %d configs to %s", len(paths), out_dir)
    return paths


def main() -> None:
    """Command-line entry point."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    best = load_config(CONFIGS / "lstm_best.yaml")
    paths = write_configs(make_ablation_configs(best), CONFIGS / "ablation")
    print("\n".join(str(p.relative_to(CONFIGS.parent)) for p in paths))  # noqa: T201


if __name__ == "__main__":
    main()
