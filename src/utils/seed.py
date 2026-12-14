"""Reproducibility helpers. Owner: A1 (Ahmet). Contract section 1."""

import os
import random

import numpy as np


def set_seed(seed: int = 42) -> None:
    """Fixes every random generator the project uses.

    Seeds Python's `random`, NumPy's legacy global generator and, if installed, PyTorch (CPU and
    CUDA). Also makes cuDNN deterministic. Every entry point calls this first.

    Args:
        seed: The seed value; the project default is 42.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_device(name: str = "auto") -> str:
    """Maps the config value `train.device` to a torch device string.

    Args:
        name: "auto", "cpu" or "cuda". "auto" picks "cuda" when available, else "cpu".

    Returns:
        "cuda" or "cpu".
    """
    if name not in {"auto", "cpu", "cuda"}:
        raise ValueError(f"train.device must be auto, cpu or cuda, got {name!r}")
    if name != "auto":
        return name
    try:
        import torch
    except ImportError:
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"
