"""Set deterministic random seeds across supported Python ML runtimes.

This module centralizes reproducibility setup so data, training, and evaluation
commands use the same seed. NumPy and PyTorch are optional because this utility
is also used in lightweight CPU and test environments.

Inputs:
    An integer random seed.

Outputs:
    The seed is logged after all available RNGs are configured.
"""

import importlib
import random

from shoptune.utils.logging import get_logger


def set_seed(seed: int, log_level: str | int = "INFO") -> None:
    """Seed Python, NumPy, and PyTorch when those libraries are available.

    Args:
        seed: Integer seed to apply to every available random number generator.
        log_level: Python logging level for the seed confirmation event.

    Returns:
        None.

    Raises:
        None.

    Example:
        >>> set_seed(42)
    """
    random.seed(seed)

    try:
        numpy = importlib.import_module("numpy")
        numpy.random.seed(seed)
    except ImportError:
        pass

    try:
        torch = importlib.import_module("torch")

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)

        # Deterministic operators reduce reproducibility surprises, with some
        # operators and GPU kernels requiring slower or separate implementations.
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass

    get_logger("shoptune.utils.seed", log_level).info("random_seed_set", seed=seed)
