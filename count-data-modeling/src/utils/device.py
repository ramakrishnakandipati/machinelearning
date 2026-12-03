"""CUDA detection, GPU memory reporting and deterministic seeding."""
from __future__ import annotations

import os
import random
from typing import Any

import numpy as np
import torch


def use_cuda() -> bool:
    """Return True when a CUDA GPU is available and ``FORCE_CPU`` is not set."""
    return os.environ.get("FORCE_CPU", "0") != "1" and torch.cuda.is_available()


def get_device() -> torch.device:
    """Return the torch device to train and serve on."""
    return torch.device("cuda" if use_cuda() else "cpu")


def gpu_info() -> dict[str, Any]:
    """Describe the active accelerator and its memory use (MB)."""
    info: dict[str, Any] = {"cuda_available": use_cuda(), "device": str(get_device())}
    if not use_cuda():
        return info
    try:
        free, total = torch.cuda.mem_get_info(0)
        info.update(
            name=torch.cuda.get_device_name(0),
            cuda_version=torch.version.cuda,
            vram_total_mb=round(total / 2**20),
            vram_used_mb=round((total - free) / 2**20),
            torch_allocated_mb=round(torch.cuda.memory_allocated(0) / 2**20, 1),
        )
    except RuntimeError as exc:  # driver hiccup: report it rather than fail health checks
        info["error"] = str(exc)
    return info


def log_gpu(logger: Any) -> None:
    """Write the accelerator description to ``logger``."""
    logger.info("Accelerator", extra={"fields": gpu_info()})


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and torch for repeatable runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if use_cuda():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
