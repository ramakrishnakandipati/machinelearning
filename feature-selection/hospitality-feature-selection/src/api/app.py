"""Production Flask REST API (Swagger UI at /apidocs) for feature selection & cancellation scoring.

Run:  python -m src.api.app
"""
from __future__ import annotations

import json
import threading
import time
import uuid
from functools import lru_cache
from typing import Any, Literal, Optional

import joblib
import numpy as np
import pandas as pd
from flasgger import Swagger
from flask import Flask, g, jsonify, request
from flask_cors import CORS
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ..data.generator import DEPOSIT_TYPES, LOYALTY_TIERS, MARKET_SEGMENTS
from ..models.trainer import ModelBundle, load_bundle, predict_booking
from ..selectors.base import evaluate_subset
from ..selectors.orchestrator import (BASELINE, METHOD_CATALOG, build_selector, jaccard_matrix,
                                      method_hyperparameters)
from ..utils.config import ARTIFACT_DIR, load_config
from ..utils.hardware import get_device_info
from ..utils.logger import get_logger, log_event

ModelKind = Literal["baseline", "filter", "wrapper", "embedded", "hybrid", "consensus"]


# --------------------------------------------------------------------------- schemas
class SelectRequest(BaseModel):
    """Body of POST /api/v1/select."""
    model_config = ConfigDict(extra="forbid")
    method: str = Field(..., description="Method key from GET /api/v1/methods")
    params: dict[str, Any] = Field(default_factory=dict, description="Hyper-parameter overrides")
    n_samples: Optional[int] = Field(None, ge=500, description="Optional train-set subsample size")
    candidate_features: Optional[list[str]] = Field(None, description="Restrict search to these columns")


class BookingPayload(BaseModel):
    """A guest booking; only the headline drivers are required, the rest default to training medians."""
    model_config = ConfigDict(extra="forbid")
    lead_time_days: float = Field(..., ge=0, le=730)
    adr_usd: float = Field(..., gt=0, le=5000)
    loyalty_tier: Literal["None", "Silver", "Gold", "Platinum", "Titanium"]
    deposit_type: Literal["No_Deposit", "Non_Refundable", "Partial_Deposit"]
    market_segment: Literal["Direct_Web", "Mobile_App", "OTA_Expedia", "OTA_Booking", "Corporate", "Group"]
    past_cancellations: int = Field(0, ge=0, le=50)
    past_stays_12m: Optional[int] = Field(None, ge=0, le=100)
    length_of_stay_nights: Optional[int] = Field(None, ge=1, le=60)
    weekend_nights_ratio: Optional[float] = Field(None, ge=0, le=1)
    booking_changes_count: Optional[int] = Field(None, ge=0, le=30)
    special_requests_count: Optional[int] = Field(None, ge=0, le=10)
    days_in_waiting_list: Optional[int] = Field(None, ge=0, le=500)
    is_repeated_guest: Optional[int] = Field(None, ge=0, le=1)
    room_type_upgraded: Optional[int] = Field(None, ge=0, le=1)


class PredictRequest(BaseModel):
    """Body of POST /api/v1/predict."""
    model_config = ConfigDict(extra="forbid")
    model: ModelKind = "consensus"
    booking: BookingPayload


# --------------------------------------------------------------------------- state
class ArtifactStore:
    """Lazy loader for precomputed artifacts (benchmark table, registry, models, splits)."""

    def __init__(self) -> None:
        self._bundles: dict[str, ModelBundle] = {}
        self._splits = None
        self.lock = threading.Lock()

    @property
    def ready(self) -> bool:
        return all((ARTIFACT_DIR / f).exists() for f in
                   ("benchmark_results.csv", "model_registry.json", "splits.joblib"))

    def benchmark(self) -> pd.DataFrame:
        return pd.read_csv(ARTIFACT_DIR / "benchmark_results.csv")

    def registry(self) -> dict[str, str]:
        return json.loads((ARTIFACT_DIR / "model_registry.json").read_text())

    def selected(self) -> dict[str, list[str]]:
        return json.loads((ARTIFACT_DIR / "selected_features.json").read_text())

    def bundle(self, kind: str) -> ModelBundle:
        name = self.registry()[kind]
        if name not in self._bundles:
            self._bundles[name] = load_bundle(name)
        return self._bundles[name]

    @property
    def splits(self):
        if self._splits is None:
            self._splits = joblib.load(ARTIFACT_DIR / "splits.joblib")
        return self._splits


def _clean(obj: Any) -> Any:
    """Make numpy / NaN values JSON-safe."""
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def create_app() -> Flask:
    """Application factory."""
    app = Flask(__name__)
    app.config["JSON_SORT_KEYS"] = False
    CORS(app)
    store = ArtifactStore()
    req_log = get_logger("api", "api_requests.jsonl")
    started = time.time()
    counters = {"requests": 0, "errors": 0}

    Swagger(app, config={**Swagger.DEFAULT_CONFIG, "auth": "{}"}, template={
        "swagger": "2.0",
        "info": {"title": "Hospitality Feature Selection API", "version": "1.0.0",
                 "description": "Run feature-selection methods, read benchmarks and score booking cancellations."},
        "basePath": "/",
    })

    # ---- request logging & errors -------------------------------------------------
    @app.before_request
    def _start() -> None:
        g.t0 = time.perf_counter()
        g.rid = uuid.uuid4().hex[:12]

    @app.after_request
    def _log(resp):
        ms = (time.perf_counter() - g.t0) * 1000 if hasattr(g, "t0") else 0.0
        if not request.path.startswith(("/flasgger_static", "/apidocs", "/apispec")):
            counters["requests"] += 1
            counters["errors"] += resp.status_code >= 400
            log_event(req_log, "request", request_id=getattr(g, "rid", None), method=request.method,
                      path=request.path, status=resp.status_code, duration_ms=round(ms, 2))
        return resp

    @app.errorhandler(ValidationError)
    def _validation(err: ValidationError):
        return jsonify(error="validation_error",
                       details=json.loads(err.json(include_url=False, include_context=False))), 422

    @app.errorhandler(404)
    def _404(_):
        return jsonify(error="not_found", message=f"{request.path} does not exist"), 404

    @app.errorhandler(405)
    def _405(_):
        return jsonify(error="method_not_allowed"), 405

    @app.errorhandler(Exception)
    def _500(err: Exception):
        from werkzeug.exceptions import HTTPException
        if isinstance(err, HTTPException):
            return jsonify(error=err.name.lower().replace(" ", "_"), message=err.description), err.code
        log_event(req_log, "unhandled_error", error=repr(err), path=request.path)
        return jsonify(error="internal_error", message=str(err)), 500

    def _need_artifacts():
        if not store.ready:
            return jsonify(error="artifacts_missing",
                           message="Run `python -m src.selectors.orchestrator` first."), 503
        return None

    # ---- endpoints ----------------------------------------------------------------
    @app.get("/api/v1/health")
    def health():
        """Service health, GPU status and loaded model metadata.
        ---
        tags: [System]
        responses:
          200:
            description: Service status
            schema:
              type: object
              properties:
                status: {type: string, example: ok}
                cuda_available: {type: boolean}
                gpu_device_name: {type: string}
                hardware: {type: object}
                models: {type: object}
                telemetry: {type: object}
        """
        hw = get_device_info()
        models: dict[str, Any] = {"loaded": store.ready}
        if store.ready:
            reg = store.registry()
            bench = store.benchmark().set_index("method")
            models.update(registry=reg, n_methods=int(len(bench) - 1),
                          consensus_features=int(bench.loc[reg["consensus"], "n_features"]),
                          baseline_features=int(bench.loc[BASELINE, "n_features"]))
        return jsonify(status="ok" if store.ready else "degraded", cuda_available=hw["cuda_available"],
                       gpu_device_name=hw["device_name"], hardware=hw, models=models,
                       telemetry={"uptime_sec": round(time.time() - started, 1), **counters})

    @app.get("/api/v1/methods")
    def methods():
        """List feature selection methods with categories, hyper-parameters and pros/cons.
        ---
        tags: [Feature selection]
        responses:
          200:
            description: Catalogue of supported methods
        """
        items = [{"method": k, "label": v["label"], "category": v["category"],
                  "hyperparameters": method_hyperparameters(k), "pros": v["pros"], "cons": v["cons"]}
                 for k, v in METHOD_CATALOG.items()]
        cats: dict[str, int] = {}
        for it in items:
            cats[it["category"]] = cats.get(it["category"], 0) + 1
        return jsonify(count=len(items), categories=cats, methods=items)

    @app.post("/api/v1/select")
    def select():
        """Run a feature selection method live on the training split.
        ---
        tags: [Feature selection]
        consumes: [application/json]
        parameters:
          - in: body
            name: body
            required: true
            schema:
              type: object
              required: [method]
              properties:
                method: {type: string, example: boruta}
                params: {type: object, example: {n_trials: 15}}
                n_samples: {type: integer, example: 4000}
                candidate_features: {type: array, items: {type: string}}
        responses:
          200: {description: Selection result with downstream test metrics}
          400: {description: Unknown method / bad params}
          422: {description: Schema validation error}
        """
        if (miss := _need_artifacts()) is not None:
            return miss
        body = SelectRequest.model_validate(request.get_json(silent=True) or {})
        if body.method not in METHOD_CATALOG:
            return jsonify(error="unknown_method", message=f"{body.method!r} not in /api/v1/methods"), 400
        sp = store.splits
        X, y = sp.X_train, sp.y_train
        if body.candidate_features:
            bad = [c for c in body.candidate_features if c not in X.columns]
            if bad:
                return jsonify(error="unknown_features", message=f"not in feature space: {bad}"), 400
            X = X[body.candidate_features]
        if body.n_samples and body.n_samples < len(X):
            idx = X.sample(body.n_samples, random_state=load_config()["seed"]).index
            X, y = X.loc[idx], y.loc[idx]
        try:
            sel = build_selector(body.method, **body.params)
        except TypeError as exc:
            return jsonify(error="bad_params", message=str(exc)), 400
        with store.lock:
            sel.fit(X, y, sp.X_val[X.columns], sp.y_val)
            res = sel.get_report()
            _, metrics = evaluate_subset(res.selected_features, X, y, sp.X_test, sp.y_test)
        res.downstream_metrics = metrics
        out = res.to_dict()
        out["n_selected"] = len(res.selected_features)
        out["dimensionality_reduction_pct"] = round(100 * (1 - len(res.selected_features) / X.shape[1]), 1)
        return jsonify(_clean(out))

    @app.get("/api/v1/benchmark")
    def benchmark():
        """Cross-paradigm benchmark table (AUC, PR-AUC, features, reduction %, time, latency).
        ---
        tags: [Benchmark]
        parameters:
          - {in: query, name: include_jaccard, type: boolean, required: false}
        responses:
          200: {description: Benchmark rows for all methods and the full-feature baseline}
          503: {description: Artifacts missing}
        """
        if (miss := _need_artifacts()) is not None:
            return miss
        df = store.benchmark()
        out: dict[str, Any] = {"count": len(df), "registry": store.registry(),
                               "results": df.to_dict(orient="records"),
                               "by_category": (df[df.category != "baseline"].groupby("category")
                                               [["roc_auc", "pr_auc", "n_features", "execution_time_sec"]]
                                               .mean().round(4).to_dict(orient="index"))}
        if request.args.get("include_jaccard", "false").lower() == "true":
            sel = {k: v for k, v in store.selected().items() if k != BASELINE}
            out["jaccard"] = jaccard_matrix(sel).round(4).to_dict()
        return jsonify(_clean(out))

    @app.post("/api/v1/predict")
    def predict():
        """Score a booking's cancellation propensity with a feature-selected model.
        ---
        tags: [Inference]
        consumes: [application/json]
        parameters:
          - in: body
            name: body
            required: true
            schema:
              type: object
              required: [booking]
              properties:
                model: {type: string, enum: [baseline, filter, wrapper, embedded, hybrid, consensus], example: consensus}
                booking:
                  type: object
                  required: [lead_time_days, adr_usd, loyalty_tier, deposit_type, market_segment]
                  properties:
                    lead_time_days: {type: number, example: 120}
                    adr_usd: {type: number, example: 180}
                    loyalty_tier: {type: string, enum: ['None', Silver, Gold, Platinum, Titanium], example: Silver}
                    deposit_type: {type: string, enum: [No_Deposit, Non_Refundable, Partial_Deposit], example: Non_Refundable}
                    market_segment: {type: string, example: OTA_Booking}
                    past_cancellations: {type: integer, example: 2}
        responses:
          200: {description: Probability, risk tier (Low/Medium/High) and top contributing features}
          422: {description: Schema validation error}
        """
        if (miss := _need_artifacts()) is not None:
            return miss
        body = PredictRequest.model_validate(request.get_json(silent=True) or {})
        payload = body.booking.model_dump(exclude_none=True)
        out = predict_booking(store.bundle(body.model), store.splits.preprocessor, payload)
        out["model_kind"] = body.model
        return jsonify(_clean(out))

    return app


def main() -> None:
    """Entry point: ``python -m src.api.app``."""
    cfg = load_config()["api"]
    create_app().run(host=cfg["host"], port=cfg["port"], debug=False, threaded=True)


if __name__ == "__main__":
    main()
