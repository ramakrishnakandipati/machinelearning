"""Flask REST API with Swagger UI at ``/apidocs``.

Usage:
    python -m api.app
"""
from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from flasgger import Swagger
from flask import Flask, g, jsonify, redirect, request
from flask_cors import CORS
from werkzeug.exceptions import HTTPException

from src.data.diagnostics import diagnose
from src.inference import (API_MODELS, ModelNotAvailableError, ModelRegistry, ValidationError,
                           run_on_compute_thread)
from src.utils.config import load_config
from src.utils.device import gpu_info
from src.utils.logger import get_logger

MAX_DIAGNOSTIC_RECORDS = 200_000

_USE_CASE = {"type": "string", "enum": ["room_bookings", "walkin_covers", "group_cancellations"],
             "example": "room_bookings"}
_MODEL = {"type": "string", "enum": list(API_MODELS), "example": "pytorch_deep_nb"}
_RECORD = {
    "type": "object",
    "description": "room_bookings: property_id, stay_date, days_to_arrival, market_segment. "
                   "walkin_covers: outlet_id, service_date, meal_period. "
                   "group_cancellations: property_id, stay_date, lead_time_bucket. "
                   "Optional: exposure, rate_ratio, is_event, weather_precip, velocity_7, trend_28, stly_ratio.",
    "example": {"property_id": "PROP_1", "stay_date": "2025-12-20", "days_to_arrival": 7,
                "market_segment": "transient", "exposure": 120, "rate_ratio": 1.05,
                "is_event": 0, "weather_precip": 0.0},
}


def _body(schema: dict[str, Any]) -> list[dict[str, Any]]:
    return [{"in": "body", "name": "body", "required": True, "schema": schema}]


SPECS: dict[str, dict[str, Any]] = {
    "health": {"tags": ["service"], "summary": "Service, model and GPU status",
               "responses": {200: {"description": "Healthy"}, 503: {"description": "Models missing"}}},
    "diagnostics": {
        "tags": ["analytics"], "summary": "Dispersion and zero-inflation diagnostics",
        "parameters": _body({"type": "object", "required": ["records"], "properties": {"records": {
            "type": "array", "items": {"type": "object"},
            "example": [{"count": c, "exposure": 100} for c in (0, 2, 0, 7, 1, 0, 12, 3, 0, 4, 0, 9)]}}}),
        "responses": {200: {"description": "Diagnostics"}, 400: {"description": "Invalid input"}},
    },
    "predict": {
        "tags": ["inference"], "summary": "Single or batch count forecast",
        "parameters": _body({"type": "object", "required": ["use_case", "model_type"], "properties": {
            "use_case": _USE_CASE, "model_type": _MODEL, "record": _RECORD,
            "records": {"type": "array", "items": {"type": "object"}},
            "include_pmf": {"type": "boolean", "example": False}}}),
        "responses": {200: {"description": "Predictions"}, 400: {"description": "Invalid input"}},
    },
    "simulate_shock": {
        "tags": ["inference"], "summary": "Baseline versus what-if scenario",
        "parameters": _body({"type": "object", "required": ["use_case", "model_type", "record", "shock"],
                             "properties": {
                                 "use_case": _USE_CASE, "model_type": _MODEL, "record": _RECORD,
                                 "shock": {"type": "object", "example": {"rate_ratio": 0.9, "is_event": 1}},
                                 "horizon_days": {"type": "integer", "example": 14},
                                 "shock_days": {"type": "array", "items": {"type": "integer"},
                                                "example": [3, 4, 5]}}}),
        "responses": {200: {"description": "Scenario comparison"}, 400: {"description": "Invalid input"}},
    },
}


def create_app(output_dir: Path | str | None = None) -> Flask:
    """Application factory.

    Args:
        output_dir: Directory containing ``models/``; defaults to the configured one.
    """
    cfg = load_config()
    registry = ModelRegistry(output_dir or cfg["output_dir"])
    log = get_logger("hcm.api", registry.output_dir / "logs" / "api_requests.jsonl", console=False)
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024
    app.json.sort_keys = False
    app.extensions["registry"] = registry
    CORS(app)
    # "auth" must be present or Flasgger renders Python's None into the page script.
    Swagger(app, config={**Swagger.DEFAULT_CONFIG, "specs_route": "/apidocs/", "auth": {}},
            template={"info": {"title": "Hospitality Count Forecasting API", "version": "1.0.0",
                               "description": "GPU-accelerated count forecasting with uncertainty."}})

    def swag(name: str):
        def decorate(view):
            view.specs_dict = SPECS[name]
            return view
        return decorate

    def payload() -> dict[str, Any]:
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            raise ValidationError("Request body must be a JSON object.")
        return body

    @app.before_request
    def start_timer() -> None:
        g.start, g.request_id = time.perf_counter(), uuid.uuid4().hex[:12]

    @app.after_request
    def telemetry(response):
        if request.path.startswith(("/api/", "/health")):
            body = request.get_json(silent=True) if request.is_json else None
            body = body if isinstance(body, dict) else {}
            records = body.get("records")
            log.info("request", extra={"fields": {
                "request_id": g.get("request_id"), "method": request.method, "path": request.path,
                "status": response.status_code,
                "latency_ms": round((time.perf_counter() - g.get("start", time.perf_counter())) * 1000, 2),
                "use_case": body.get("use_case"), "model_type": body.get("model_type"),
                "n_records": len(records) if isinstance(records, list) else int("record" in body)}})
            response.headers["X-Request-ID"] = g.get("request_id", "")
        return response

    @app.errorhandler(ValidationError)
    def bad_request(exc: ValidationError):
        return jsonify(error=str(exc)), 400

    @app.errorhandler(ModelNotAvailableError)
    def unavailable(exc: ModelNotAvailableError):
        return jsonify(error=str(exc)), 503

    @app.errorhandler(Exception)
    def internal(exc: Exception):
        if isinstance(exc, HTTPException):
            return jsonify(error=exc.description), exc.code
        log.error("unhandled error", exc_info=exc, extra={"fields": {"path": request.path}})
        return jsonify(error="Internal server error.", request_id=g.get("request_id")), 500

    @app.get("/")
    def index():
        return redirect("/apidocs/")

    @app.get("/health")
    @swag("health")
    def health():
        try:
            loaded = registry.preload()
            return jsonify(status="healthy", model_version=registry.manifest["version"],
                           models=loaded, gpu=gpu_info())
        except ModelNotAvailableError as exc:
            return jsonify(status="degraded", error=str(exc), gpu=gpu_info()), 503

    @app.post("/api/v1/diagnostics")
    @swag("diagnostics")
    def diagnostics():
        records = payload().get("records")
        if not isinstance(records, list) or not records:
            raise ValidationError("'records' must be a non-empty list.")
        if len(records) > MAX_DIAGNOSTIC_RECORDS:
            raise ValidationError(f"At most {MAX_DIAGNOSTIC_RECORDS} records are accepted.")
        try:
            counts = np.array([float(r["count"]) for r in records])
            exposure = np.array([float(r.get("exposure", 1.0)) for r in records])
            return jsonify(run_on_compute_thread(diagnose, counts, exposure))
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValidationError("Each record needs a numeric 'count' and optional 'exposure'.") from exc
        except ValueError as exc:
            raise ValidationError(str(exc)) from exc

    @app.post("/api/v1/predict")
    @swag("predict")
    def predict():
        body = payload()
        records = body.get("records")
        if records is None and "record" in body:
            records = [body["record"]]
        if not isinstance(records, list) or not records:
            raise ValidationError("Provide 'record' (object) or 'records' (non-empty list).")
        if len(records) > cfg["api"]["max_batch"]:
            raise ValidationError(f"Batch size is limited to {cfg['api']['max_batch']}.")
        include_pmf = bool(body.get("include_pmf", False))
        if include_pmf and len(records) > 50:
            raise ValidationError("'include_pmf' is limited to 50 records.")
        use_case, model_type = str(body.get("use_case")), str(body.get("model_type"))
        predictions = registry.predict(use_case, model_type, records, include_pmf)
        return jsonify(use_case=use_case, model_type=model_type,
                       model_version=registry.manifest["version"], predictions=predictions)

    @app.post("/api/v1/simulate_shock")
    @swag("simulate_shock")
    def simulate_shock():
        body = payload()
        use_case, model_type = str(body.get("use_case")), str(body.get("model_type"))
        result = registry.simulate_shock(use_case, model_type, body.get("record"), body.get("shock"),
                                         body.get("horizon_days", 1), body.get("shock_days"))
        return jsonify(use_case=use_case, model_type=model_type, **result)

    return app


def main() -> None:
    """Run the development-grade threaded server."""
    cfg = load_config()
    app = create_app()
    try:
        app.extensions["registry"].preload()
    except ModelNotAvailableError as exc:
        print(f"WARNING: {exc}")
    print(f"Swagger UI: http://{cfg['api']['host']}:{cfg['api']['port']}/apidocs/")
    app.run(host=cfg["api"]["host"], port=cfg["api"]["port"], threaded=True, debug=False)


if __name__ == "__main__":
    main()
