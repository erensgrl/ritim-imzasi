"""YAML config loader with strict schema validation (contract sections 6.1 and 9).

Any key that is not in the schema is an error, as is a block that does not belong to the
config's ``kind``. The loader never fills in default values: every value comes from the file.
"""

import logging
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

KINDS: tuple[str, ...] = ("siamese", "manhattan", "mahalanobis", "ocsvm")
SIAMESE_BLOCKS: tuple[str, ...] = ("model", "loss", "train", "defense")
ATTACK_NAMES: tuple[str, ...] = ("forgery_stat", "forgery_gan", "mimic")
MAX_K_ENROLL: int = 50

_NUMBER = (int, float)

# Allowed keys per block and their expected Python types after YAML parsing.
BLOCK_SCHEMA: dict[str, dict[str, Any]] = {
    "data": {"k_enroll": int},
    "model": {
        "encoder": str,
        "hidden": int,
        "layers": int,
        "dropout": _NUMBER,
        "emb_dim": int,
        "bidirectional": bool,
        "pooling": str,
    },
    "loss": {"type": str, "margin": _NUMBER},
    "train": {
        "device": str,
        "lr": _NUMBER,
        "weight_decay": _NUMBER,
        "P": int,
        "K": int,
        "steps_per_epoch": int,
        "max_epochs": int,
        "patience": int,
    },
    "defense": {
        "enabled": bool,
        "forgery_file": str,
        "ratio": _NUMBER,
        "lambda": _NUMBER,
        "margin": _NUMBER,
    },
    "baseline": {"nu": _NUMBER},
    "eval": {"protocol": str, "attacks": list},
}

TOP_LEVEL_SCALARS: dict[str, Any] = {"run_id": str, "seed": int, "kind": str}
OPTIONAL_TOP_LEVEL: dict[str, Any] = {"selected_from": str}  # contract 9.2
REQUIRED_TOP_LEVEL: tuple[str, ...] = ("run_id", "seed", "kind", "data", "eval")

ENUMS: dict[tuple[str, str], tuple[str, ...]] = {
    ("model", "encoder"): ("lstm", "gru", "mlp"),
    ("model", "pooling"): ("last", "mean"),
    ("loss", "type"): ("triplet", "triplet_all", "contrastive"),
    ("train", "device"): ("auto", "cpu", "cuda"),
    ("eval", "protocol"): ("ours", "killourhy"),
}


def _check_type(value: Any, expected: Any, where: str) -> None:
    # bool is a subclass of int; never accept it where a number is expected.
    if isinstance(value, bool) and expected is not bool:
        raise ValueError(f"{where}: expected {expected}, got bool")
    if not isinstance(value, expected):
        raise ValueError(f"{where}: expected {expected}, got {type(value).__name__}")


def validate_config(cfg: dict, expected_run_id: str | None = None) -> None:
    """Validates a parsed config against the contract schema.

    Args:
        cfg: Parsed YAML mapping.
        expected_run_id: If given, ``cfg["run_id"]`` must equal it (the YAML file stem).

    Raises:
        ValueError: On an unknown, missing or misplaced key, a wrong type or an invalid value.
    """
    if not isinstance(cfg, dict):
        raise ValueError("config must be a mapping")

    allowed = set(TOP_LEVEL_SCALARS) | set(OPTIONAL_TOP_LEVEL) | set(BLOCK_SCHEMA)
    unknown = sorted(set(cfg) - allowed)
    if unknown:
        raise ValueError(f"unknown top-level key(s): {unknown}")
    missing = [key for key in REQUIRED_TOP_LEVEL if key not in cfg]
    if missing:
        raise ValueError(f"missing top-level key(s): {missing}")

    for key, expected in {**TOP_LEVEL_SCALARS, **OPTIONAL_TOP_LEVEL}.items():
        if key in cfg:
            _check_type(cfg[key], expected, key)

    kind = cfg["kind"]
    if kind not in KINDS:
        raise ValueError(f"kind: {kind!r} not in {KINDS}")
    if expected_run_id is not None and cfg["run_id"] != expected_run_id:
        raise ValueError(f"run_id {cfg['run_id']!r} does not match file name {expected_run_id!r}")

    if kind == "siamese":
        missing_blocks = [block for block in SIAMESE_BLOCKS if block not in cfg]
        if missing_blocks:
            raise ValueError(f"siamese config is missing block(s): {missing_blocks}")
        if "baseline" in cfg:
            raise ValueError("'baseline' block is only allowed for kind 'ocsvm'")
    else:
        extra = [block for block in SIAMESE_BLOCKS if block in cfg]
        if extra:
            raise ValueError(f"block(s) {extra} are only allowed for kind 'siamese'")
        if kind == "ocsvm" and "baseline" not in cfg:
            raise ValueError("ocsvm config is missing block 'baseline'")
        if kind != "ocsvm" and "baseline" in cfg:
            raise ValueError("'baseline' block is only allowed for kind 'ocsvm'")

    for block, schema in BLOCK_SCHEMA.items():
        if block not in cfg:
            continue
        values = cfg[block]
        if not isinstance(values, dict):
            raise ValueError(f"{block}: must be a mapping")
        unknown = sorted(set(values) - set(schema))
        if unknown:
            raise ValueError(f"unknown key(s) in '{block}': {unknown}")
        missing = sorted(set(schema) - set(values))
        if missing:
            raise ValueError(f"missing key(s) in '{block}': {missing}")
        for key, expected in schema.items():
            _check_type(values[key], expected, f"{block}.{key}")
            allowed_values = ENUMS.get((block, key))
            if allowed_values is not None and values[key] not in allowed_values:
                raise ValueError(f"{block}.{key}: {values[key]!r} not in {allowed_values}")

    k_enroll = cfg["data"]["k_enroll"]
    if not 1 <= k_enroll <= MAX_K_ENROLL:
        raise ValueError(f"data.k_enroll must be in [1, {MAX_K_ENROLL}], got {k_enroll}")

    for attack in cfg["eval"]["attacks"]:
        if attack not in ATTACK_NAMES:
            raise ValueError(f"eval.attacks: {attack!r} not in {ATTACK_NAMES}")


def load_config(path: str | Path) -> dict:
    """Loads and validates a YAML experiment config.

    The file stem must equal ``run_id`` (contract 6.1).

    Args:
        path: Path to the YAML file, e.g. ``CONFIGS / "lstm_base.yaml"``.

    Returns:
        The parsed config as a nested dict.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the config does not match the schema.
    """
    path = Path(path)
    with path.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    validate_config(cfg, expected_run_id=path.stem)
    logger.info("Loaded config %s", path.name)
    return cfg
