"""Single seeding entry point.

Ref: Sec. 4.9, the five random runs are fixed before training begins.
"""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_seed(seed: int, deterministic: bool = True) -> int:
    """Seed every generator this project touches and return the seed used."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        if torch.backends.cudnn.is_available():  # type: ignore[no-untyped-call]
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    return seed


def derive_seed(base: int, run_index: int) -> int:
    """Deterministic per-run seed so the five runs are reproducible in order."""
    return int(base) + 1009 * int(run_index)
