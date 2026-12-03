"""Configuration loading."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | os.PathLike | None = None) -> dict[str, Any]:
    """Load the YAML configuration and resolve the output directory.

    Args:
        path: Optional config path; defaults to ``config/config.yaml``.

    Returns:
        The configuration dictionary with ``output_dir`` as an absolute ``Path``.
    """
    cfg_path = Path(path) if path else PROJECT_ROOT / "config" / "config.yaml"
    with open(cfg_path, "r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    out = Path(os.environ.get("HCM_OUTPUT_DIR") or cfg["output_dir"])
    cfg["output_dir"] = out if out.is_absolute() else PROJECT_ROOT / out
    return cfg
