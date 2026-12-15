"""Write the A6 robustness evaluation configs to ``configs/robustness/`` (A6, contract 9.5).

Each config is a copy of a frozen run's config with ``eval.attacks`` filled in; ``run_id`` is
unchanged, so evaluation reads the existing model and writes into the same run folder. Nothing
is retrained and no model setting changes (contract 9.1).

Rows (A6): Manhattan, Mahalanobis, OCSVM, Siamese MLP, Siamese GRU, Siamese LSTM, LSTM + defense.

Usage (from the repository root)::

    python -m scripts.make_robustness                      # attacks: forgery_stat
    python -m scripts.make_robustness --attacks forgery_stat mimic
"""

import argparse
import copy
import logging
from pathlib import Path

import yaml

from src.eval.protocol import CMU_ATTACKS, COLLECTED_ATTACKS
from src.utils.config import load_config, validate_config
from src.utils.paths import CONFIGS

logger = logging.getLogger(__name__)

# Source config of every robustness row, relative to configs/.
SOURCES: tuple[str, ...] = (
    "baselines/manhattan.yaml",
    "baselines/mahalanobis.yaml",
    "baselines/ocsvm.yaml",
    "ablation/abl_mlp.yaml",
    "ablation/abl_gru.yaml",
    "lstm_best.yaml",
    "lstm_defense.yaml",
)
DEFAULT_ATTACKS: tuple[str, ...] = ("forgery_stat",)


def make_robustness_configs(configs: list[dict], attacks: list[str]) -> list[dict]:
    """Copies each config and sets ``eval.attacks``; nothing else changes.

    Args:
        configs: Validated source configs.
        attacks: Attack names (``forgery_stat``, ``forgery_gan``, ``mimic``).

    Returns:
        Validated configs with the same ``run_id`` and ``eval.attacks == attacks``.

    Raises:
        ValueError: If an attack name is unknown.
    """
    unknown = sorted(set(attacks) - set(CMU_ATTACKS) - set(COLLECTED_ATTACKS))
    if unknown:
        raise ValueError(f"unknown attacks: {unknown}")
    out = []
    for cfg in configs:
        new = copy.deepcopy(cfg)
        new["eval"]["attacks"] = list(attacks)
        validate_config(new)
        out.append(new)
    return out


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


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Write the A6 robustness configs.")
    parser.add_argument("--attacks", nargs="+", default=list(DEFAULT_ATTACKS))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    sources = [load_config(CONFIGS / name) for name in SOURCES]
    paths = write_configs(make_robustness_configs(sources, args.attacks), CONFIGS / "robustness")
    print("\n".join(str(p.relative_to(CONFIGS.parent)) for p in paths))  # noqa: T201


if __name__ == "__main__":
    main()
