"""Tests for the end-to-end flow metrics (requires orchestrator artifacts)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.flows import FLOWS, compute_flow_metrics  # noqa: E402
from src.utils.config import ARTIFACT_DIR  # noqa: E402

pytestmark = pytest.mark.skipif(not (ARTIFACT_DIR / "selection_results.json").exists(),
                                reason="run the orchestrator first")


@pytest.fixture(scope="module")
def report():
    return compute_flow_metrics()


def test_each_paradigm_has_at_least_two_flows(report):
    for paradigm, methods in FLOWS.items():
        assert len(methods) >= 2
        assert sum(f["paradigm"] == paradigm for f in report["flows"]) == len(methods)


def test_stage_and_overall_metrics_present(report):
    assert report["data"]["disjoint"] is True
    for f in report["flows"]:
        assert {"roc_auc", "pr_auc", "log_loss", "brier_score", "inference_latency_ms"} <= set(f["test"])
        assert {"roc_auc"} <= set(f["val"]) and len(f["substages"]) >= 2
        assert f["substages"][0]["n_features"] == report["data"]["encoded_features"]
        assert f["substages"][-1]["n_features"] == f["selection"]["n_selected"]
        assert len(f["examples"]) >= 2 and all(0 <= e["probability"] <= 1 for e in f["examples"])


def test_funnel_substages_shrink_and_risk_ordering(report):
    funnel = next(f for f in report["flows"] if f["method"] == "consensus_funnel")
    ns = [s["n_features"] for s in funnel["substages"]]
    assert ns == sorted(ns, reverse=True) and len(ns) == 4
    for f in report["flows"]:
        p = [e["probability"] for e in f["examples"]]
        assert p[0] > p[-1], f"{f['method']}: risky booking should score above the safe one"
