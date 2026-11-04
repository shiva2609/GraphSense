"""Utility functions for GraphSense: seeding, paths, and helpers."""

import os
import random
from pathlib import Path
from typing import Optional

import numpy as np


def get_project_root() -> Path:
    """Return the absolute path to the project root directory.

    Infers root based on the location of this file (src/graphsense/utils.py -> root).
    """
    return Path(__file__).resolve().parent.parent.parent


def set_seed(seed: int = 42) -> None:
    """Set random seed across Python random, NumPy, and PyTorch (if installed).

    Args:
        seed: Integer random seed for reproducibility.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            # Apple Silicon MPS
            torch.mps.manual_seed(seed)
    except ImportError:
        pass

