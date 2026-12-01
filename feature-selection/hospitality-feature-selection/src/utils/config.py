"""Configuration and path helpers shared across the platform."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "output"
ARTIFACT_DIR = OUTPUT_DIR / "artifacts"
LOG_DIR = OUTPUT_DIR / "logs"
SCREENSHOT_DIR = OUTPUT_DIR / "screenshots"


@lru_cache(maxsize=1)
def load_config(path: str | None = None) -> dict[str, Any]:
    """Load ``config.yaml`` (cached) and make sure the output folders exist."""
    cfg_path = Path(path) if path else ROOT / "config.yaml"
    with open(cfg_path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    for d in (ARTIFACT_DIR, LOG_DIR, SCREENSHOT_DIR):
        d.mkdir(parents=True, exist_ok=True)
    return cfg
