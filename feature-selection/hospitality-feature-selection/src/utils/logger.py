"""Structured JSON-lines logging to ``output/logs/``."""
from __future__ import annotations

import json
import logging
import time
from typing import Any

from .config import LOG_DIR


class JsonlFormatter(logging.Formatter):
    """Format each record as one JSON object per line."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(record.created)),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        extra = getattr(record, "fields", None)
        if isinstance(extra, dict):
            payload.update(extra)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def get_logger(name: str = "pipeline", filename: str = "pipeline.jsonl") -> logging.Logger:
    """Return a logger writing JSONL to ``output/logs/<filename>`` (idempotent)."""
    logger = logging.getLogger(name)
    if getattr(logger, "_jsonl_ready", False):
        return logger
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(LOG_DIR / filename, encoding="utf-8")
    handler.setFormatter(JsonlFormatter())
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger._jsonl_ready = True  # type: ignore[attr-defined]
    return logger


def log_event(logger: logging.Logger, message: str, **fields: Any) -> None:
    """Log ``message`` with structured key/value ``fields``."""
    logger.info(message, extra={"fields": fields})
