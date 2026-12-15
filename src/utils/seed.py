"""Global seeding helper (contract section 1)."""

import logging
import random

import numpy as np
import torch

logger = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    """Seeds Python, NumPy, PyTorch and CUDA and makes cuDNN deterministic.

    Every command calls this first with ``cfg["seed"]``. Library code must still take an explicit
    ``seed`` or ``rng`` argument instead of relying on global random state.

    Args:
        seed: Seed value; the project default is 42.
    """
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 - seeding global state is the purpose of this function
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    logger.info("Seed set to %d", seed)
