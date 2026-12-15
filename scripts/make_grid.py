"""Write the 12 hyperparameter-grid configs to ``configs/grid/`` (A5).

Grid (A5): hidden {32, 64, 128} x layers {1, 2} x margin {0.2, 0.5}. Every other value is
copied from ``configs/lstm_base.yaml``. File name = ``run_id``, e.g. ``grid_h64_l2_m02``.

Usage (from the repository root)::

    python -m scripts.make_grid
"""

import copy
import itertools
import logging
from pathlib import Path

import yaml

from src.utils.config import load_config, validate_config
from src.utils.paths import CONFIGS

logger = logging.getLogger(__name__)

HIDDEN: tuple[int, ...] = (32, 64, 128)
LAYERS: tuple[int, ...] = (1, 2)
MARGINS: tuple[float, ...] = (0.2, 0.5)


def grid_run_id(hidden: int, layers: int, margin: float) -> str:
    """Run id of one grid point, e.g. ``grid_h64_l2_m02`` for margin 0.2."""
    return f"grid_h{hidden}_l{layers}_m{round(margin * 10):02d}"


def make_grid_configs(base: dict) -> list[dict]:
    """Builds the 12 grid configs from the base config.

    Args:
        base: Validated ``lstm_base`` config.

    Returns:
        12 validated configs, ordered by hidden, layers, margin.
    """
    configs = []
    for hidden, layers, margin in itertools.product(HIDDEN, LAYERS, MARGINS):
        cfg = copy.deepcopy(base)
        cfg["run_id"] = grid_run_id(hidden, layers, margin)
        cfg["model"]["hidden"] = hidden
        cfg["model"]["layers"] = layers
        cfg["loss"]["margin"] = margin
        validate_config(cfg)
        configs.append(cfg)
    return configs


def write_grid(configs: list[dict], out_dir: Path) -> list[Path]:
    """Writes one YAML file per config, named ``<run_id>.yaml``.

    Args:
        configs: Output of :func:`make_grid_configs`.
        out_dir: Target folder (``CONFIGS / "grid"``).

    Returns:
        The written paths.
    """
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
    base = load_config(CONFIGS / "lstm_base.yaml")
    paths = write_grid(make_grid_configs(base), CONFIGS / "grid")
    print("\n".join(str(p.relative_to(CONFIGS.parent)) for p in paths))


if __name__ == "__main__":
    main()
