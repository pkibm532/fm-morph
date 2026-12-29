from __future__ import annotations

import os
import random
from typing import Any, cast

import numpy as np
import torch


def set_seed(seed: int, deterministic: bool = True) -> int:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        cudnn = cast(Any, torch.backends.cudnn)
        if cudnn.is_available():
            cudnn.deterministic = True
            cudnn.benchmark = False
    return seed


def derive_seed(base: int, run_index: int) -> int:
    return int(base) + 1009 * int(run_index)
