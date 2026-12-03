"""Collect every number used by the deck into ``data.json``.

Usage (from count-data-modeling/):
    python presentation/export_data.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from api.app import create_app  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.utils.device import gpu_info  # noqa: E402

HERE = Path(__file__).resolve().parent


def main() -> None:
    cfg = load_config()
    out = Path(cfg["output_dir"])
    read = lambda p: json.loads((out / p).read_text(encoding="utf-8"))  # noqa: E731
    board = read("metrics/leaderboard.json")
    flows = read("metrics/flow_metrics.json")
    manifest = read("models/manifest.json")
    if manifest["version"] != flows["model_version"]:
        raise RuntimeError("flow_metrics.json is stale; run `python -m src.flows`.")
    for flow in flows["flows"]:  # PMF arrays are not shown in the deck
        for model in [flow["serving"], *flow["models"]]:
            model.pop("pmf", None)

    pit = {}
    for name in board:
        preds = pd.read_csv(out / "data" / f"{name}_test_predictions.csv.gz")
        pit[name] = {m: (np.histogram(preds[f"pit_{m}"], bins=10, range=(0, 1))[0] / len(preds)).tolist()
                     for m in board[name]}

    request = {"use_case": "walkin_covers", "model_type": "pytorch_deep_nb",
               "record": {"outlet_id": "OUTLET_1", "service_date": "2025-12-20", "meal_period": "dinner",
                          "rate_ratio": 1.05, "weather_precip": 8, "is_event": 0}}
    response = create_app(out).test_client().post("/api/v1/predict", json=request).get_json()

    data = {
        "board": board, "diagnostics": read("metrics/diagnostics.json"), "flows": flows,
        "version": manifest["version"], "pit": pit,
        "deep": {n: {"zero_inflated": m["deep_zero_inflated"], "epochs": len(m["deep_history"])}
                 for n, m in manifest["use_cases"].items()},
        "config": {k: cfg[k] for k in ("seed", "data", "split", "models", "api", "ui")},
        "gpu": gpu_info().get("name", "CPU"),
        "api_example": {"request": request, "response": response},
        "captions": json.loads((HERE / "assets" / "captions.json").read_text(encoding="utf-8")),
    }
    (HERE / "data.json").write_text(json.dumps(data, indent=1, default=str), encoding="utf-8")
    print("data.json written for model version", data["version"])


if __name__ == "__main__":
    main()
