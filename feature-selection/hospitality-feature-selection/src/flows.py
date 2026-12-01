"""End-to-end flow metrics: per-stage and overall metrics for example methods of each paradigm.

Each flow = Data -> Split -> Preprocess -> Feature selection -> Validation model -> Test & serving.
Run standalone with ``python -m src.flows`` (also invoked at the end of the orchestrator).
"""
from __future__ import annotations

import json
import warnings
from typing import Any

import joblib

from .data.generator import TARGET, TRAP_COLLINEAR, TRAP_NOISE, TRAP_VARIANCE
from .data.preprocessor import DataSplits, source_feature
from .models.trainer import load_bundle, predict_booking
from .selectors.base import evaluate_subset
from .utils.config import ARTIFACT_DIR, load_config
from .utils.logger import get_logger, log_event

TRAPS = set(TRAP_COLLINEAR + TRAP_VARIANCE + TRAP_NOISE)
BASELINE = "full_baseline"

# paradigm -> example methods (>= 2 each)
FLOWS: dict[str, list[str]] = {
    "filter": ["variance_collinearity_pearson", "anova_f"],
    "wrapper": ["rfecv_xgb", "sfs_forward"],
    "embedded": ["lasso_l1", "group_lasso_mlp"],
    "hybrid": ["permutation_oof", "boruta", "consensus_funnel"],
}

# example guest bookings scored through every flow's final model
EXAMPLE_BOOKINGS: list[dict[str, Any]] = [
    {"name": "Risky: long-lead non-refundable OTA", "booking": {
        "lead_time_days": 220, "adr_usd": 260, "loyalty_tier": "None", "deposit_type": "Non_Refundable",
        "market_segment": "OTA_Booking", "past_cancellations": 2}},
    {"name": "Typical: mid-lead direct, Silver", "booking": {
        "lead_time_days": 60, "adr_usd": 150, "loyalty_tier": "Silver", "deposit_type": "Partial_Deposit",
        "market_segment": "Direct_Web", "past_cancellations": 1}},
    {"name": "Safe: short-lead corporate Platinum", "booking": {
        "lead_time_days": 7, "adr_usd": 120, "loyalty_tier": "Platinum", "deposit_type": "No_Deposit",
        "market_segment": "Corporate", "past_cancellations": 0}},
]


def _metrics(feats: list[str], sp: DataSplits, seed: int) -> dict[str, dict[str, float]]:
    """Validation and test metrics of the downstream model trained on ``feats`` (train only)."""
    _, val = evaluate_subset(feats, sp.X_train, sp.y_train, sp.X_val, sp.y_val, seed)
    _, test = evaluate_subset(feats, sp.X_train, sp.y_train, sp.X_test, sp.y_test, seed)
    return {"val": val, "test": test}


def _traps_in(feats: list[str]) -> list[str]:
    return sorted({source_feature(f) for f in feats} & TRAPS)


def _substages(method: str, res: dict, all_feats: list[str], sp: DataSplits, seed: int) -> list[dict]:
    """Intermediate selection steps with their own feature count and validation AUC."""
    ex, steps = res.get("extras", {}), []

    def add(name: str, feats: list[str]) -> None:
        _, m = evaluate_subset(feats, sp.X_train, sp.y_train, sp.X_val, sp.y_val, seed)
        steps.append({"name": name, "n_features": len(feats), "val_roc_auc": m["roc_auc"],
                      "traps_left": len(_traps_in(feats))})

    add("input (all encoded features)", all_feats)
    if method.startswith("variance_collinearity"):
        after_var = [f for f in all_feats if f not in ex["low_variance_dropped"]]
        add("after variance / near-constant filter", after_var)
        add(f"after collinearity pruning (|ρ|>{ex['corr_threshold']})", res["selected_features"])
    elif method == "consensus_funnel":
        cur = list(all_feats)
        labels = {"1_filter": "Stage 1 · variance + collinearity filter",
                  "2_embedded_gain": "Stage 2 · GPU XGBoost gain ranking",
                  "3_boruta": "Stage 3 · Boruta shadow verification"}
        for st in ex["stages"]:
            cur = [f for f in cur if f not in set(st["dropped"])]
            add(labels[st["stage"]], cur)
    elif method == "rfecv_xgb":
        add(f"RFECV optimum ({ex['optimal_n_features']} features, CV-chosen)", res["selected_features"])
    else:
        add("after selection", res["selected_features"])
    return steps


def compute_flow_metrics() -> dict[str, Any]:
    """Compute the full flow report and persist it to ``output/artifacts/flow_metrics.json``."""
    warnings.filterwarnings("ignore")
    cfg = load_config()
    seed = cfg["seed"]
    logger = get_logger("pipeline", "pipeline.jsonl")
    sp: DataSplits = joblib.load(ARTIFACT_DIR / "splits.joblib")
    results = json.loads((ARTIFACT_DIR / "selection_results.json").read_text())
    all_feats = list(sp.feature_names)
    n_total = len(all_feats)

    data = {
        "rows": len(sp.X_train) + len(sp.X_val) + len(sp.X_test),
        "raw_features": len(sp.raw_train.columns) - 1, "encoded_features": n_total,
        "cancel_rate": float(sp.raw_train[TARGET].mean()), "planted_traps": len(TRAPS),
        "train_rows": len(sp.X_train), "val_rows": len(sp.X_val), "test_rows": len(sp.X_test),
        "train_rate": float(sp.y_train.mean()), "val_rate": float(sp.y_val.mean()),
        "test_rate": float(sp.y_test.mean()),
        "disjoint": not (set(sp.X_train.index) & set(sp.X_val.index)
                         or set(sp.X_train.index) & set(sp.X_test.index)
                         or set(sp.X_val.index) & set(sp.X_test.index)),
    }
    base = _metrics(all_feats, sp, seed)
    flows: list[dict[str, Any]] = []
    for paradigm, methods in FLOWS.items():
        for method in methods:
            res = results[method]
            feats = res["selected_features"]
            m = _metrics(feats, sp, seed)
            bundle = load_bundle(method)
            examples = []
            for ex in EXAMPLE_BOOKINGS:
                p = predict_booking(bundle, sp.preprocessor, ex["booking"], top_n=3)
                examples.append({"name": ex["name"], "probability": p["cancellation_probability"],
                                 "risk_tier": p["risk_tier"],
                                 "top_features": [t["feature"] for t in p["top_features"]]})
            flows.append({
                "paradigm": paradigm, "method": method,
                "selection": {"n_selected": len(feats), "n_dropped": n_total - len(feats),
                              "reduction_pct": round(100 * (1 - len(feats) / n_total), 1),
                              "traps_kept": _traps_in(feats),
                              "traps_dropped": len(TRAPS) - len(_traps_in(feats)),
                              "runtime_sec": res["execution_time_sec"], "device": res["device_used"]},
                "substages": _substages(method, res, all_feats, sp, seed),
                "val": m["val"], "test": m["test"],
                "overall": {"test_roc_auc": m["test"]["roc_auc"],
                            "delta_auc_vs_baseline": m["test"]["roc_auc"] - base["test"]["roc_auc"],
                            "delta_logloss_vs_baseline": m["test"]["log_loss"] - base["test"]["log_loss"],
                            "latency_gain_pct": 100 * (1 - m["test"]["inference_latency_ms"]
                                                       / base["test"]["inference_latency_ms"]),
                            "val_test_gap": m["val"]["roc_auc"] - m["test"]["roc_auc"]},
                "examples": examples, "selected_features": feats,
            })
    out = {"data": data, "baseline": {"n_features": n_total, **base}, "examples": EXAMPLE_BOOKINGS,
           "flows": flows}
    (ARTIFACT_DIR / "flow_metrics.json").write_text(json.dumps(out, indent=1, default=float))
    log_event(logger, "flows_done", n_flows=len(flows))
    return out


if __name__ == "__main__":
    rep = compute_flow_metrics()
    for f in rep["flows"]:
        print(f"{f['paradigm']:9s} {f['method']:32s} n={f['selection']['n_selected']:2d} "
              f"test_auc={f['test']['roc_auc']:.4f} dAUC={f['overall']['delta_auc_vs_baseline']:+.4f} "
              f"traps_kept={len(f['selection']['traps_kept'])}")
