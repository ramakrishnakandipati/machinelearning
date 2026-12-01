"""Hardware detection: CUDA availability, device names and memory reporting."""
from __future__ import annotations

from functools import lru_cache
from typing import Any


def cuda_available() -> bool:
    """Return True when PyTorch can see a CUDA device."""
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:  # pragma: no cover - torch missing / broken driver
        return False


@lru_cache(maxsize=1)
def _xgb_cuda_works() -> bool:
    """Probe XGBoost with a tiny GPU fit so we never crash on a CPU-only build."""
    if not cuda_available():
        return False
    try:
        import numpy as np
        import xgboost as xgb
        X = np.random.rand(64, 3)
        y = (X[:, 0] > 0.5).astype(int)
        xgb.XGBClassifier(n_estimators=2, tree_method="hist", device="cuda").fit(X, y)
        return True
    except Exception:
        return False


def xgb_device(prefer_gpu: bool = True) -> str:
    """Device string for XGBoost: ``"cuda"`` when usable, else ``"cpu"``."""
    return "cuda" if prefer_gpu and _xgb_cuda_works() else "cpu"


def torch_device(prefer_gpu: bool = True):
    """torch.device for the PyTorch models (CUDA with automatic CPU fallback)."""
    import torch
    return torch.device("cuda" if prefer_gpu and cuda_available() else "cpu")


def cuml_available() -> bool:
    """True when the optional RAPIDS cuML package can be imported."""
    try:
        import cuml  # noqa: F401
        return True
    except Exception:
        return False


def get_device_info() -> dict[str, Any]:
    """Snapshot of the hardware status exposed in logs, API /health and the UI."""
    info: dict[str, Any] = {
        "cuda_available": cuda_available(),
        "device": "cpu",
        "device_name": "CPU",
        "xgboost_device": xgb_device(),
        "cuml_available": cuml_available(),
        "lightgbm_device": "cpu",
    }
    try:
        import torch
        info["torch_version"] = torch.__version__
        if info["cuda_available"]:
            props = torch.cuda.get_device_properties(0)
            info.update(
                device="cuda",
                device_name=props.name,
                cuda_version=torch.version.cuda,
                memory_total_gb=round(props.total_memory / 1024 ** 3, 2),
                memory_allocated_mb=round(torch.cuda.memory_allocated(0) / 1024 ** 2, 1),
            )
    except Exception:  # pragma: no cover
        pass
    return info
