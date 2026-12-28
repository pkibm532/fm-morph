"""Mixed-precision context and gradient scaling.

The precision is a configuration value; the context manager and the scaler are
no-ops when full precision is selected, so the training loop has one shape.

Ref: Sec. 4.14 (the implementation uses standard scientific Python and PyTorch).
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any

import torch


def precision_context(precision: str, device: torch.device) -> Any:
    """Autocast context for the configured precision."""
    if device.type != "cuda":
        return nullcontext()
    if precision == "bf16":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    if precision == "fp16":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    if precision == "tf32":
        torch.backends.cuda.matmul.allow_tf32 = True
        return nullcontext()
    if precision == "fp32":
        return nullcontext()
    raise KeyError(f"unknown precision {precision!r}")


def build_grad_scaler(precision: str, enabled: bool = True) -> torch.cuda.amp.GradScaler:
    """Gradient scaler, enabled only for fp16 on a CUDA device."""
    use_scaler = enabled and precision == "fp16" and torch.cuda.is_available()
    return torch.cuda.amp.GradScaler(enabled=use_scaler)
