"""Reading and writing the project's .npz data files. Owner: A1 (Ahmet). Contract section 4.3.

Every data file (CMU, collected, forgeries) has the same keys. `load_npz` validates them, so a
malformed file fails loudly at load time instead of deep inside training.
"""

import json
from pathlib import Path
from typing import Any

import numpy as np

REQUIRED_KEYS = ("X", "subject", "session", "rep", "source", "target")
SOURCES = {"cmu", "collected", "mimic", "forgery_stat", "forgery_gan"}
SEQ_SHAPE = (11, 3)


def validate_arrays(data: dict[str, np.ndarray]) -> None:
    """Checks keys, dtypes, shapes and allowed values of a data dict.

    Raises:
        ValueError: If anything differs from contract section 4.3.
    """
    missing = [k for k in REQUIRED_KEYS if k not in data]
    if missing:
        raise ValueError(f"missing keys: {missing}")
    extra = sorted(set(data) - set(REQUIRED_KEYS))
    if extra:
        raise ValueError(f"unexpected keys: {extra}")
    X = data["X"]
    if X.dtype != np.float32:
        raise ValueError(f"X must be float32, got {X.dtype}")
    if X.ndim != 3 or X.shape[1:] != SEQ_SHAPE:
        raise ValueError(f"X must have shape (N, 11, 3), got {X.shape}")
    if not np.isfinite(X).all():
        raise ValueError("X contains NaN or inf")
    n = X.shape[0]
    for key in ("subject", "session", "rep", "source", "target"):
        arr = data[key]
        if arr.shape != (n,):
            raise ValueError(f"{key} must have shape ({n},), got {arr.shape}")
    for key in ("subject", "source", "target"):
        if data[key].dtype.kind != "U":
            raise ValueError(f"{key} must be a unicode string array, got {data[key].dtype}")
    for key in ("session", "rep"):
        if data[key].dtype != np.int16:
            raise ValueError(f"{key} must be int16, got {data[key].dtype}")
    bad = set(np.unique(data["source"]).tolist()) - SOURCES
    if bad:
        raise ValueError(f"unknown source values: {sorted(bad)}")


def save_npz(
    path: str | Path,
    X: np.ndarray,
    subject: Any,
    session: Any,
    rep: Any,
    source: Any,
    target: Any,
) -> None:
    """Converts to contract dtypes, validates and writes an .npz data file.

    Args:
        path: Output file; parent folders are created.
        X: (N, 11, 3) raw sequences in seconds.
        subject, source, target: length-N sequences of strings.
        session, rep: length-N sequences of integers.
    """
    data = {
        "X": np.asarray(X, dtype=np.float32),
        "subject": np.asarray(subject, dtype=str),
        "session": np.asarray(session, dtype=np.int16),
        "rep": np.asarray(rep, dtype=np.int16),
        "source": np.asarray(source, dtype=str),
        "target": np.asarray(target, dtype=str),
    }
    validate_arrays(data)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **data)


def load_npz(path: str | Path) -> dict[str, np.ndarray]:
    """Loads and validates an .npz data file.

    Returns:
        Dict with keys X (N, 11, 3) float32, subject, session, rep, source, target.
    """
    with np.load(Path(path), allow_pickle=False) as f:
        data = {k: f[k] for k in f.files}
    validate_arrays(data)
    return data


def read_json(path: str | Path) -> Any:
    """Reads a UTF-8 JSON file."""
    with Path(path).open(encoding="utf-8") as f:
        return json.load(f)


def write_json(obj: Any, path: str | Path) -> None:
    """Writes a UTF-8 JSON file with indentation; parent folders are created."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
