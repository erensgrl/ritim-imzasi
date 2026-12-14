"""YAML config loading with schema checks. Owner: A1 (Ahmet). Contract section 6.1.

Unknown sections or keys raise an error, so a typo never silently falls back to a default.
"""

from pathlib import Path
from typing import Any

import yaml

KINDS = {"siamese", "manhattan", "mahalanobis", "ocsvm"}

# Allowed keys per section (contract 6.1). Top-level scalars map to None.
SCHEMA: dict[str, set[str] | None] = {
    "run_id": None,
    "seed": None,
    "kind": None,
    "data": {"k_enroll"},
    "model": {"encoder", "hidden", "layers", "dropout", "emb_dim", "bidirectional", "pooling"},
    "loss": {"type", "margin"},
    "train": {
        "device",
        "lr",
        "weight_decay",
        "P",
        "K",
        "steps_per_epoch",
        "max_epochs",
        "patience",
    },
    "defense": {"enabled", "forgery_file", "ratio", "lambda", "margin"},
    "baseline": {"nu"},
    "eval": {"protocol", "attacks"},
}

SIAMESE_ONLY = {"model", "loss", "train", "defense"}
REQUIRED = {"run_id", "seed", "kind", "data", "eval"}


def validate_config(cfg: dict[str, Any], expected_run_id: str | None = None) -> None:
    """Checks a config dict against the contract schema.

    Args:
        cfg: Parsed YAML.
        expected_run_id: If given, cfg["run_id"] must equal it (the file name stem).

    Raises:
        ValueError: On a missing required key, unknown section or key, wrong kind, or a block
            that does not belong to the method (e.g. `model` in a baseline config).
    """
    missing = REQUIRED - cfg.keys()
    if missing:
        raise ValueError(f"config is missing required keys: {sorted(missing)}")
    for section, value in cfg.items():
        if section not in SCHEMA:
            raise ValueError(f"unknown config section: {section!r}")
        allowed = SCHEMA[section]
        if allowed is None:
            continue
        if not isinstance(value, dict):
            raise ValueError(f"config section {section!r} must be a mapping")
        unknown = set(value) - allowed
        if unknown:
            raise ValueError(f"unknown keys in {section!r}: {sorted(unknown)}")
    kind = cfg["kind"]
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {sorted(KINDS)}, got {kind!r}")
    if kind != "siamese":
        extra = SIAMESE_ONLY & cfg.keys()
        if extra:
            raise ValueError(f"baseline config must not contain {sorted(extra)}")
    if "baseline" in cfg and kind != "ocsvm":
        raise ValueError("the `baseline` block is only for kind: ocsvm")
    if expected_run_id is not None and cfg["run_id"] != expected_run_id:
        raise ValueError(
            f"run_id {cfg['run_id']!r} must equal the config file name {expected_run_id!r}"
        )


def load_config(path: str | Path) -> dict[str, Any]:
    """Loads and validates a YAML config; run_id must match the file name.

    Args:
        path: Path to the YAML file.

    Returns:
        The config as a dict.
    """
    path = Path(path)
    with path.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"{path} does not contain a YAML mapping")
    validate_config(cfg, expected_run_id=path.stem)
    return cfg


def save_config(cfg: dict[str, Any], path: str | Path) -> None:
    """Writes a config dict as YAML (used to copy the config into a run directory)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
