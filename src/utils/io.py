"""Schema-checked ``.npz`` reading and writing (contract section 4.3).

All data files (CMU, collected data, forgeries) carry exactly the same keys and are written and
read only through :func:`save_npz` and :func:`load_npz`.
"""

import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

SEQ_LEN: int = 11
N_CHANNELS: int = 3
STRING_KEYS: tuple[str, ...] = ("subject", "source", "target")
INT_KEYS: tuple[str, ...] = ("session", "rep")
NPZ_KEYS: tuple[str, ...] = ("X", "subject", "session", "rep", "source", "target")
SOURCES: tuple[str, ...] = ("cmu", "collected", "mimic", "forgery_stat", "forgery_gan")


def validate_npz(data: dict[str, np.ndarray]) -> None:
    """Checks that a data mapping follows the contract schema.

    Args:
        data: Mapping with keys ``X`` (N, 11, 3) float32 raw seconds, ``subject`` (N,) str,
            ``session`` (N,) int16, ``rep`` (N,) int16, ``source`` (N,) str and
            ``target`` (N,) str.

    Raises:
        ValueError: On a missing or extra key, a wrong dtype, a wrong shape, mismatched lengths,
            non-finite values in ``X`` or an unknown ``source`` value.
    """
    keys = set(data)
    missing = [key for key in NPZ_KEYS if key not in keys]
    if missing:
        raise ValueError(f"missing key(s): {missing}")
    extra = sorted(keys - set(NPZ_KEYS))
    if extra:
        raise ValueError(f"unexpected key(s): {extra}")

    X = data["X"]
    if not isinstance(X, np.ndarray) or X.dtype != np.float32:
        raise ValueError(f"X must be a float32 array, got {getattr(X, 'dtype', type(X))}")
    if X.ndim != 3 or X.shape[1:] != (SEQ_LEN, N_CHANNELS):
        raise ValueError(f"X must have shape (N, {SEQ_LEN}, {N_CHANNELS}), got {X.shape}")
    if not np.all(np.isfinite(X)):
        raise ValueError("X contains NaN or inf")
    n = X.shape[0]

    for key in STRING_KEYS:
        arr = data[key]
        if not isinstance(arr, np.ndarray) or arr.dtype.kind != "U":
            raise ValueError(
                f"{key} must be a str (unicode) array, got {getattr(arr, 'dtype', None)}"
            )
    for key in INT_KEYS:
        arr = data[key]
        if not isinstance(arr, np.ndarray) or arr.dtype != np.int16:
            raise ValueError(f"{key} must be an int16 array, got {getattr(arr, 'dtype', None)}")
    for key in NPZ_KEYS[1:]:
        if data[key].shape != (n,):
            raise ValueError(f"{key} must have shape ({n},), got {data[key].shape}")

    bad_sources = sorted(set(data["source"].tolist()) - set(SOURCES))
    if bad_sources:
        raise ValueError(f"unknown source value(s): {bad_sources}")


def save_npz(path: str | Path, data: dict[str, np.ndarray]) -> None:
    """Validates ``data`` and writes it as a compressed ``.npz`` file.

    Parent folders are created if needed.

    Args:
        path: Target file, built from ``src.utils.paths`` constants.
        data: Mapping that passes :func:`validate_npz`.

    Raises:
        ValueError: If ``data`` does not follow the schema; nothing is written in that case.
    """
    validate_npz(data)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        np.savez_compressed(f, **{key: data[key] for key in NPZ_KEYS})
    logger.info("Wrote %s (%d samples)", path.name, data["X"].shape[0])


def load_npz(path: str | Path) -> dict[str, np.ndarray]:
    """Reads an ``.npz`` data file and validates its schema.

    Args:
        path: File written by :func:`save_npz`.

    Returns:
        Mapping with ``X`` (N, 11, 3) float32 raw seconds and the (N,) metadata arrays.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file does not follow the schema.
    """
    with np.load(Path(path), allow_pickle=False) as npz:
        data = {key: npz[key] for key in npz.files}
    validate_npz(data)
    return data
