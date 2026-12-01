"""Run every selector, compute downstream metrics + Jaccard consensus, persist artifacts.

Usage:  python -m src.selectors.orchestrator
"""
from __future__ import annotations

import json
import time
import warnings
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from ..data.generator import (TARGET, TRAP_COLLINEAR, TRAP_NOISE, TRAP_VARIANCE,
                              generate_hospitality_data)
from ..data.preprocessor import DataSplits, make_splits
from ..models.trainer import ModelBundle, save_bundle
from ..utils.config import ARTIFACT_DIR, load_config
from ..utils.hardware import get_device_info
from ..utils.logger import get_logger, log_event
from .base import BaseSelector, SelectionResult, evaluate_subset
from .embedded_methods import LinearPenalizedSelector, PyTorchGroupLassoSelector, TreeEmbeddedSelector
from .filter_methods import StatisticalFilterSelector, VarianceAndCollinearityFilter
from .hybrid_permutation import (BorutaShadowSelector, ConsensusFunnelSelector,
                                 OOFValidationPermutationSelector, ShapRecursiveEliminationSelector)
from .wrapper_methods import RFECVSelector, SequentialWrapperSelector

BASELINE = "full_baseline"
TRAPS = set(TRAP_COLLINEAR + TRAP_VARIANCE + TRAP_NOISE)


def _cfg(section: str) -> dict[str, Any]:
    return load_config()["selectors"][section]


# name -> (category, label, factory(**overrides), default params, pros, cons)
METHOD_CATALOG: dict[str, dict[str, Any]] = {
    "variance_collinearity_pearson": {
        "category": "filter", "label": "Variance + Pearson collinearity filter",
        "factory": lambda **p: VarianceAndCollinearityFilter(**{**_cfg("variance_collinearity"), "corr_method": "pearson", **p}),
        "pros": "Instant, model-free; removes constants and near-duplicates.",
        "cons": "Blind to relevance and interactions; keeps noise that is merely uncorrelated."},
    "variance_collinearity_spearman": {
        "category": "filter", "label": "Variance + Spearman collinearity filter",
        "factory": lambda **p: VarianceAndCollinearityFilter(**{**_cfg("variance_collinearity"), "corr_method": "spearman", **p}),
        "pros": "Catches monotone (non-linear) redundancy.", "cons": "Same relevance blindness as Pearson."},
    "anova_f": {
        "category": "filter", "label": "ANOVA F-test (top-k)",
        "factory": lambda **p: StatisticalFilterSelector("anova_f", **{**_cfg("statistical"), **p}),
        "pros": "Fast univariate ranking.", "cons": "Linear, univariate; ignores redundancy and interactions."},
    "chi2": {
        "category": "filter", "label": "Chi-square (top-k, min-max scaled)",
        "factory": lambda **p: StatisticalFilterSelector("chi2", **{**_cfg("statistical"), **p}),
        "pros": "Good for non-negative / one-hot inputs.", "cons": "Requires scaling; univariate."},
    "mutual_info": {
        "category": "filter", "label": "Mutual information (top-k)",
        "factory": lambda **p: StatisticalFilterSelector("mutual_info", **{**_cfg("statistical"), **p}),
        "pros": "Captures non-linear marginal dependence.", "cons": "Noisy estimates; ignores redundancy."},
    "rfecv_xgb": {
        "category": "wrapper", "label": "RFECV (GPU XGBoost)",
        "factory": lambda **p: RFECVSelector("xgb", **{**_cfg("rfecv"), **p}),
        "pros": "Model-aware; CV-chosen subset size.", "cons": "Expensive; tends to keep weakly useful noise."},
    "sfs_forward": {
        "category": "wrapper", "label": "Sequential forward selection",
        "factory": lambda **p: SequentialWrapperSelector("forward", **{**_cfg("sequential"), **p}),
        "pros": "Finds compact subsets; honours the scoring metric.", "cons": "Greedy; O(p^2) fits; linear base model here."},
    "sfs_backward": {
        "category": "wrapper", "label": "Sequential backward elimination",
        "factory": lambda **p: SequentialWrapperSelector("backward", **{**_cfg("sequential"), **p}),
        "pros": "Sees feature interactions from the full set.", "cons": "Slowest wrapper; greedy."},
    "lasso_l1": {
        "category": "embedded", "label": "L1 logistic regression (LogisticRegressionCV)",
        "factory": lambda **p: LinearPenalizedSelector("l1", **{**_cfg("linear"), **p}),
        "pros": "Sparse and interpretable; CV-tuned strength.", "cons": "Linear: misses the lead x deposit interaction."},
    "elasticnet": {
        "category": "embedded", "label": "ElasticNet logistic regression",
        "factory": lambda **p: LinearPenalizedSelector("elasticnet", **{**_cfg("linear"), **p}),
        "pros": "Keeps correlated groups together.", "cons": "Keeps more features; linear only."},
    "xgb_gain": {
        "category": "embedded", "label": "GPU XGBoost gain importance",
        "factory": lambda **p: TreeEmbeddedSelector("xgboost", "gain", **{**_cfg("tree"), **p}),
        "pros": "Captures interactions on GPU; very fast.", "cons": "Impurity importance is biased toward high-cardinality noise."},
    "xgb_cover": {
        "category": "embedded", "label": "GPU XGBoost cover importance",
        "factory": lambda **p: TreeEmbeddedSelector("xgboost", "cover", **{**_cfg("tree"), **p}),
        "pros": "Different view of tree usage.", "cons": "Less aligned with predictive value than gain."},
    "lgbm_gain": {
        "category": "embedded", "label": "LightGBM gain importance",
        "factory": lambda **p: TreeEmbeddedSelector("lightgbm", "gain", **{**_cfg("tree"), **p}),
        "pros": "Fast CPU boosting.", "cons": "Impurity bias; CPU build."},
    "lgbm_split": {
        "category": "embedded", "label": "LightGBM split-count importance",
        "factory": lambda **p: TreeEmbeddedSelector("lightgbm", "split", **{**_cfg("tree"), **p}),
        "pros": "Cheap.", "cons": "Classic trap: rewards continuous noise with many split points."},
    "group_lasso_mlp": {
        "category": "embedded", "label": "PyTorch Group-Lasso MLP (CUDA)",
        "factory": lambda **p: PyTorchGroupLassoSelector(**{**_cfg("group_lasso"), **p}),
        "pros": "Non-linear, group-aware (one-hots kept together), GPU trained.", "cons": "Needs lambda tuning; scale sensitive."},
    "permutation_oof": {
        "category": "hybrid", "label": "OOF validation permutation importance",
        "factory": lambda **p: OOFValidationPermutationSelector(**{**_cfg("permutation"), **p}),
        "pros": "Unbiased, held-out; noise gets zero importance.", "cons": "Correlated features share/hide importance."},
    "boruta": {
        "category": "hybrid", "label": "Boruta shadow features (GPU XGBoost)",
        "factory": lambda **p: BorutaShadowSelector(**{**_cfg("boruta"), **p}),
        "pros": "Statistical test against random shadows; all-relevant selection.", "cons": "Many model fits; Tentative zone."},
    "shap_rfe": {
        "category": "hybrid", "label": "SHAP recursive elimination",
        "factory": lambda **p: ShapRecursiveEliminationSelector(**{**_cfg("shap_rfe") , **p}),
        "pros": "Attribution-driven pruning with validation guard.", "cons": "Can keep noise that validation cannot distinguish."},
    "consensus_funnel": {
        "category": "hybrid", "label": "Consensus funnel (Filter -> GPU gain -> Boruta)",
        "factory": lambda **p: ConsensusFunnelSelector(
            var_threshold=_cfg("variance_collinearity")["var_threshold"],
            corr_threshold=_cfg("variance_collinearity")["corr_threshold"],
            embedded_top_k=_cfg("consensus")["embedded_top_k"],
            boruta_trials=_cfg("consensus")["boruta_trials"], **p),
        "pros": "Cheap pruning first, rigorous verification last; lean and robust.", "cons": "Multi-stage; most moving parts."},
}


def build_selector(method: str, **params: Any) -> BaseSelector:
    """Instantiate a catalogued selector, overriding config defaults with ``params``."""
    if method not in METHOD_CATALOG:
        raise KeyError(f"unknown method {method!r}")
    seed = load_config()["seed"]
    sel: BaseSelector = METHOD_CATALOG[method]["factory"](**{"random_state": seed, **params})
    sel.name = method
    return sel


def method_hyperparameters(method: str) -> dict[str, Any]:
    """Default (config.yaml) hyper-parameters for a catalogued method."""
    s = load_config()["selectors"]
    if method.startswith("variance"):
        return dict(s["variance_collinearity"])
    if method in {"anova_f", "chi2", "mutual_info"}:
        return dict(s["statistical"])
    if method.startswith("rfecv"):
        return dict(s["rfecv"])
    if method.startswith("sfs"):
        return dict(s["sequential"])
    if method in {"lasso_l1", "elasticnet"}:
        return dict(s["linear"])
    if method.startswith(("xgb_", "lgbm_")):
        return dict(s["tree"])
    key = {"group_lasso_mlp": "group_lasso", "permutation_oof": "permutation", "boruta": "boruta",
           "shap_rfe": "shap_rfe", "consensus_funnel": "consensus"}[method]
    return dict(s[key])


def jaccard_matrix(selections: dict[str, list[str]]) -> pd.DataFrame:
    """Pairwise Jaccard similarity between selected-feature sets."""
    names = list(selections)
    mat = np.zeros((len(names), len(names)))
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            sa, sb = set(selections[a]), set(selections[b])
            mat[i, j] = len(sa & sb) / len(sa | sb) if sa | sb else 1.0
    return pd.DataFrame(mat, index=names, columns=names)


def evaluate_and_register(sel_result: SelectionResult, splits: DataSplits, seed: int) -> ModelBundle:
    """Train downstream XGB on the selected subset; store test + validation metrics on the result."""
    feats = sel_result.selected_features
    model, metrics = evaluate_subset(feats, splits.X_train, splits.y_train,
                                     splits.X_test, splits.y_test, seed)
    metrics["val_roc_auc"] = float(roc_auc_score(splits.y_val, model.predict_proba(splits.X_val[feats])[:, 1]))
    sel_result.downstream_metrics = metrics
    return ModelBundle(sel_result.method_name, sel_result.category, feats, model, metrics)


def benchmark_table(results: list[SelectionResult], n_total: int) -> pd.DataFrame:
    """Flatten results into the benchmark comparison table."""
    rows = []
    for r in results:
        m = r.downstream_metrics
        rows.append({
            "method": r.method_name, "category": r.category,
            "n_features": len(r.selected_features),
            "dimensionality_reduction_pct": round(100 * (1 - len(r.selected_features) / n_total), 1),
            "roc_auc": m.get("roc_auc"), "pr_auc": m.get("pr_auc"), "log_loss": m.get("log_loss"),
            "brier_score": m.get("brier_score"), "val_roc_auc": m.get("val_roc_auc"),
            "inference_latency_ms": m.get("inference_latency_ms"),
            "execution_time_sec": round(r.execution_time_sec, 3), "device_used": r.device_used,
            "traps_kept": len(TRAPS & set(r.selected_features)),
        })
    return pd.DataFrame(rows)


def build_registry(table: pd.DataFrame) -> dict[str, str]:
    """Canonical model per category = best validation ROC-AUC (test set never used to choose)."""
    reg = {"baseline": BASELINE, "consensus": "consensus_funnel"}
    sel_rows = table[table.method != BASELINE]
    for cat in ("filter", "wrapper", "embedded", "hybrid"):
        sub = sel_rows[(sel_rows.category == cat) & (sel_rows.method != "consensus_funnel")]
        if len(sub):
            reg[cat] = str(sub.sort_values("val_roc_auc", ascending=False).iloc[0]["method"])
    return reg


def run_pipeline(n_samples: int | None = None, methods: list[str] | None = None) -> pd.DataFrame:
    """Generate data, run all selectors, persist artifacts and return the benchmark table."""
    warnings.filterwarnings("ignore")
    cfg = load_config()
    seed = cfg["seed"]
    logger = get_logger("pipeline", "pipeline.jsonl")
    hw = get_device_info()
    log_event(logger, "pipeline_start", hardware=hw, n_samples=n_samples or cfg["data"]["n_samples"])

    df = generate_hospitality_data(n_samples or cfg["data"]["n_samples"], seed, cfg["data"]["target_positive_rate"])
    df.to_csv(ARTIFACT_DIR / "dataset.csv", index=False)
    splits = make_splits(df, cfg["data"]["val_size"], cfg["data"]["test_size"], seed)
    joblib.dump(splits, ARTIFACT_DIR / "splits.joblib")
    log_event(logger, "split_done", train=len(splits.X_train), val=len(splits.X_val),
              test=len(splits.X_test), n_encoded_features=len(splits.feature_names))
    n_total = len(splits.feature_names)

    results: list[SelectionResult] = []
    base = SelectionResult(BASELINE, "baseline", list(splits.feature_names), [], {c: 0.0 for c in splits.feature_names}, 0.0, hw["xgboost_device"])
    bundles = {BASELINE: evaluate_and_register(base, splits, seed)}
    results.append(base)

    for name in (methods or list(METHOD_CATALOG)):
        t0 = time.perf_counter()
        try:
            sel = build_selector(name)
            sel.fit(splits.X_train, splits.y_train, splits.X_val, splits.y_val)
            res = sel.get_report()
            bundles[name] = evaluate_and_register(res, splits, seed)
            results.append(res)
            if name == "group_lasso_mlp" and sel.model_ is not None:
                import torch
                torch.save(sel.model_.state_dict(), ARTIFACT_DIR / "group_lasso_mlp.pt")
            log_event(logger, "selector_done", method=name, category=res.category,
                      n_selected=len(res.selected_features), device=res.device_used,
                      seconds=round(time.perf_counter() - t0, 2), **{k: round(v, 4) for k, v in res.downstream_metrics.items()})
            print(f"[{name:30s}] n={len(res.selected_features):2d} auc={res.downstream_metrics['roc_auc']:.4f} "
                  f"t={time.perf_counter() - t0:6.1f}s ({res.device_used})")
        except Exception as exc:                       # keep the benchmark going; record the failure
            logger.exception("selector_failed", extra={"fields": {"method": name}})
            print(f"[{name}] FAILED: {exc}")

    for b in bundles.values():
        save_bundle(b)
    table = benchmark_table(results, n_total)
    table.to_csv(ARTIFACT_DIR / "benchmark_results.csv", index=False)
    json.dump({r.method_name: r.to_dict() for r in results}, open(ARTIFACT_DIR / "selection_results.json", "w"), default=str, indent=1)
    json.dump({r.method_name: r.selected_features for r in results}, open(ARTIFACT_DIR / "selected_features.json", "w"), indent=1)
    jaccard_matrix({r.method_name: r.selected_features for r in results if r.method_name != BASELINE}).to_csv(ARTIFACT_DIR / "jaccard_matrix.csv")
    registry = build_registry(table)
    json.dump(registry, open(ARTIFACT_DIR / "model_registry.json", "w"), indent=1)
    json.dump({"hardware": hw, "n_encoded_features": n_total, "n_samples": len(df),
               "positive_rate": float(df[TARGET].mean())}, open(ARTIFACT_DIR / "run_meta.json", "w"), indent=1)
    log_event(logger, "pipeline_done", registry=registry, n_methods=len(results))
    from ..flows import compute_flow_metrics    # per-stage / overall flow metrics for the UI
    compute_flow_metrics()
    return table


if __name__ == "__main__":
    out = run_pipeline()
    pd.set_option("display.width", 220, "display.max_columns", 30)
    print(out.drop(columns=["val_roc_auc"]).to_string(index=False))
