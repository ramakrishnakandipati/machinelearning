"""Flask test-client integration tests (requires artifacts from the orchestrator)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.api.app import create_app  # noqa: E402
from src.utils.config import ARTIFACT_DIR  # noqa: E402

pytestmark = pytest.mark.skipif(not (ARTIFACT_DIR / "benchmark_results.csv").exists(),
                                reason="run `python -m src.selectors.orchestrator` first")

BOOKING = {"lead_time_days": 200, "adr_usd": 250, "loyalty_tier": "None",
           "deposit_type": "Non_Refundable", "market_segment": "OTA_Booking", "past_cancellations": 2}


@pytest.fixture(scope="module")
def client():
    app = create_app()
    app.testing = True
    return app.test_client()


def test_health(client):
    r = client.get("/api/v1/health")
    assert r.status_code == 200
    j = r.get_json()
    assert j["status"] == "ok" and isinstance(j["cuda_available"], bool)
    assert "gpu_device_name" in j and j["models"]["loaded"] is True


def test_methods(client):
    r = client.get("/api/v1/methods")
    assert r.status_code == 200
    j = r.get_json()
    assert j["count"] >= 15 and set(j["categories"]) == {"filter", "wrapper", "embedded", "hybrid"}
    assert {"method", "category", "hyperparameters", "pros", "cons"} <= set(j["methods"][0])


def test_benchmark(client):
    r = client.get("/api/v1/benchmark?include_jaccard=true")
    assert r.status_code == 200
    j = r.get_json()
    row = j["results"][0]
    for k in ("method", "roc_auc", "pr_auc", "n_features", "dimensionality_reduction_pct",
              "execution_time_sec", "inference_latency_ms"):
        assert k in row
    assert "jaccard" in j and {r["category"] for r in j["results"]} >= {"filter", "wrapper", "embedded", "hybrid"}


def test_select_runs_live(client):
    r = client.post("/api/v1/select", json={"method": "anova_f", "params": {"top_k": 8}})
    assert r.status_code == 200
    j = r.get_json()
    assert len(j["selected_features"]) == 8 and "roc_auc" in j["downstream_metrics"]
    assert j["execution_time_sec"] >= 0 and j["feature_scores"]


def test_select_errors(client):
    assert client.post("/api/v1/select", json={"method": "nope"}).status_code == 400
    assert client.post("/api/v1/select", json={}).status_code == 422
    assert client.post("/api/v1/select", json={"method": "anova_f", "params": {"bogus": 1}}).status_code == 400


@pytest.mark.parametrize("kind", ["baseline", "filter", "wrapper", "embedded", "hybrid", "consensus"])
def test_predict_all_models(client, kind):
    r = client.post("/api/v1/predict", json={"model": kind, "booking": BOOKING})
    assert r.status_code == 200
    j = r.get_json()
    assert 0 <= j["cancellation_probability"] <= 1
    assert j["risk_tier"] in {"Low", "Medium", "High"} and len(j["top_features"]) == 5


def test_predict_risk_ordering_and_validation(client):
    risky = client.post("/api/v1/predict", json={"booking": BOOKING}).get_json()
    safe = client.post("/api/v1/predict", json={"booking": {
        "lead_time_days": 3, "adr_usd": 90, "loyalty_tier": "Titanium", "deposit_type": "No_Deposit",
        "market_segment": "Corporate"}}).get_json()
    assert risky["cancellation_probability"] > safe["cancellation_probability"]
    assert client.post("/api/v1/predict", json={"booking": {"lead_time_days": -1}}).status_code == 422


def test_swagger_and_404(client):
    assert client.get("/apidocs/").status_code == 200
    spec = client.get("/apispec_1.json").get_json()
    assert "/api/v1/predict" in spec["paths"] and "/api/v1/health" in spec["paths"]
    assert client.get("/nope").status_code == 404
