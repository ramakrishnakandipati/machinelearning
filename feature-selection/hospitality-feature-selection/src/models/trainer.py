"""Downstream production classifiers: persistence, loading and single-booking inference."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from ..data.preprocessor import HospitalityPreprocessor, source_feature
from ..utils.config import ARTIFACT_DIR, load_config

MODEL_DIR = ARTIFACT_DIR / "models"


@dataclass
class ModelBundle:
    """A trained downstream classifier plus the feature subset it was trained on."""
    method_name: str
    category: str
    features: list[str]
    model: xgb.XGBClassifier
    metrics: dict[str, float]


def save_bundle(bundle: ModelBundle) -> Path:
    """Persist a bundle to ``output/artifacts/models/<method>.joblib``."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    path = MODEL_DIR / f"{bundle.method_name}.joblib"
    joblib.dump(bundle, path)
    return path


def load_bundle(method_name: str) -> ModelBundle:
    """Load a persisted bundle by method name."""
    return joblib.load(MODEL_DIR / f"{method_name}.joblib")


def risk_tier(prob: float) -> str:
    """Map a cancellation probability to Low / Medium / High using ``config.yaml`` cut-offs."""
    cfg = load_config()["risk_tiers"]
    return "Low" if prob < cfg["low_below"] else ("High" if prob >= cfg["high_from"] else "Medium")


def predict_booking(bundle: ModelBundle, preprocessor: HospitalityPreprocessor,
                    payload: dict[str, Any], top_n: int = 5) -> dict[str, Any]:
    """Score one booking payload; returns probability, risk tier and top contributing features."""
    raw = preprocessor.complete_raw(payload)
    X = preprocessor.transform(raw)[bundle.features]
    prob = float(bundle.model.predict_proba(X)[0, 1])
    contrib = bundle.model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)[0][:-1]
    by_source: dict[str, float] = {}
    for name, v in zip(bundle.features, contrib):
        by_source[source_feature(name)] = by_source.get(source_feature(name), 0.0) + float(v)
    top = sorted(by_source.items(), key=lambda kv: abs(kv[1]), reverse=True)[:top_n]
    return {
        "cancellation_probability": round(prob, 4),
        "risk_tier": risk_tier(prob),
        "model": bundle.method_name,
        "n_features": len(bundle.features),
        "top_features": [{"feature": f, "contribution": round(v, 4),
                          "direction": "increases_risk" if v > 0 else "decreases_risk"} for f, v in top],
    }
