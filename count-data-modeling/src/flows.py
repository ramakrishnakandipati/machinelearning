"""End-to-end flows: per-stage and overall metrics for example forecasts.

Each flow follows one holdout row through Data -> Diagnostics -> Split -> Features ->
Cross-validation -> Holdout test -> Serving -> What-if. Examples are chosen by their
inputs only (never by the actual count), and the champion model is chosen by
rolling-origin cross-validation, not by holdout results.

Usage:
    python -m src.flows
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from src.data.features import HISTORY_FEATURES, add_features, lead_days
from src.data.schema import USE_CASES, UseCase
from src.inference import API_MODELS, ModelRegistry, run_on_compute_thread
from src.utils.config import load_config

BASELINE = "poisson_glm"


@dataclass(frozen=True)
class Example:
    """One illustrative flow: how to pick its holdout row and which shock to apply."""

    key: str
    title: str
    condition: Callable[[pd.DataFrame, pd.Series], pd.Series]  # (rows, weekday) -> mask
    fallback: Callable[[pd.DataFrame], pd.Series]
    shock_label: str
    shock: Callable[[pd.Series], dict[str, float]]


def _cheaper(row: pd.Series) -> dict[str, float]:
    return {"rate_ratio": round(float(row["rate_ratio"]) * 0.9, 3)}


EXAMPLES: dict[str, tuple[Example, ...]] = {
    "room_bookings": (
        Example("peak", "Weekend event night, transient, 3 days out",
                lambda d, w: (d.market_segment == "transient") & (d.days_to_arrival == 3)
                & w.isin([4, 5]) & (d.is_event == 1),
                lambda d: (d.market_segment == "transient") & (d.days_to_arrival == 3),
                "Cut rate ratio by 10%", _cheaper),
        Example("group", "Midweek group demand, 30 days out",
                lambda d, w: (d.market_segment == "group") & (d.days_to_arrival == 30)
                & w.isin([1, 2]) & (d.is_event == 0),
                lambda d: (d.market_segment == "group") & (d.days_to_arrival == 30),
                "Cut rate ratio by 10%", _cheaper),
    ),
    "walkin_covers": (
        Example("saturday", "Dry Saturday dinner",
                lambda d, w: (d.meal_period == "dinner") & (w == 5) & (d.weather_precip == 0),
                lambda d: d.meal_period == "dinner",
                "Add 20 mm of forecast rain",
                lambda r: {"weather_precip": float(r["weather_precip"]) + 20.0}),
        Example("rainy", "Rainy weekday lunch, weather-exposed outlet",
                lambda d, w: (d.meal_period == "lunch") & (w < 4) & (d.weather_precip >= 10)
                & d.outlet_id.isin(["OUTLET_1", "OUTLET_3", "OUTLET_5"]),
                lambda d: d.meal_period == "lunch",
                "Remove the rain", lambda r: {"weather_precip": 0.0}),
    ),
    "group_cancellations": (
        Example("near", "Within 7 days, priced above comp set",
                lambda d, w: (d.lead_time_bucket == "0-7") & (d.rate_ratio >= 1.08),
                lambda d: d.lead_time_bucket == "0-7",
                "Cut rate ratio by 10%", _cheaper),
        Example("far", "90+ days out, priced below comp set",
                lambda d, w: (d.lead_time_bucket == "90+") & (d.rate_ratio <= 0.92),
                lambda d: d.lead_time_bucket == "90+",
                "Cut rate ratio by 10%", _cheaper),
    ),
}


def _pick(test: pd.DataFrame, uc: UseCase, example: Example) -> pd.Series:
    """First holdout row (by date) matching the example's input conditions."""
    ordered = test.sort_values([uc.date_col, *uc.series_cols], kind="stable").reset_index(drop=True)
    mask = example.condition(ordered, ordered[uc.date_col].dt.dayofweek)
    if not mask.any():
        mask = example.fallback(ordered)
    return ordered[mask].iloc[0]


def _record(row: pd.Series, uc: UseCase) -> dict[str, Any]:
    record = {
        uc.entity_col: str(row[uc.entity_col]), uc.segment_col: str(row[uc.segment_col]),
        uc.date_col: str(row[uc.date_col].date()), "exposure": float(row[uc.exposure_col]),
        "rate_ratio": float(row["rate_ratio"]), "weather_precip": float(row["weather_precip"]),
        "is_event": int(row["is_event"]),
    }
    if "days_to_arrival" in uc.series_cols:
        record["days_to_arrival"] = int(row["days_to_arrival"])
    return record


def _champion(board: dict[str, Any]) -> tuple[str, str]:
    """Best servable model by cross-validated log-likelihood (holdout only if CV was skipped)."""
    if all("cv" in board[m] for m in API_MODELS):
        return max(API_MODELS, key=lambda m: board[m]["cv"]["nb_log_likelihood"]), "cross-validation"
    return max(API_MODELS, key=lambda m: board[m]["nb_log_likelihood"]), "holdout (CV skipped)"


def _score(registry: ModelRegistry, use_case: str, model: str, record: dict[str, Any],
           actual: int) -> dict[str, Any]:
    """Serve one record with one model and compare it with the observed count."""
    registry.predict(use_case, model, [record])  # warm-up so latency excludes first-call setup
    start = time.perf_counter()
    rows = [registry.build_row(use_case, record)]
    dist, _ = registry.predict_rows(use_case, model, rows)
    result = registry.describe(dist, include_pmf=True)[0]
    latency = (time.perf_counter() - start) * 1000
    return {
        **result, "model": model, "actual": actual, "abs_error": abs(result["mu"] - actual),
        "log_prob_actual": float(dist.logpmf(np.array([actual]))[0]),
        "in_80": bool(result["interval_80"][0] <= actual <= result["interval_80"][1]),
        "in_95": bool(result["interval_95"][0] <= actual <= result["interval_95"][1]),
        "latency_ms": latency,
    }


def compute_flow_metrics(output_dir: Path | str | None = None) -> dict[str, Any]:
    """Build every flow and persist ``metrics/flow_metrics.json``.

    Args:
        output_dir: Directory holding a completed training run.

    Returns:
        The flow report.
    """
    out = Path(output_dir or load_config()["output_dir"])
    registry = ModelRegistry(out)
    leaderboard = json.loads((out / "metrics" / "leaderboard.json").read_text(encoding="utf-8"))
    diagnostics = json.loads((out / "metrics" / "diagnostics.json").read_text(encoding="utf-8"))
    report: dict[str, Any] = {"model_version": registry.manifest["version"], "use_cases": {}, "flows": []}

    for use_case, meta in registry.manifest["use_cases"].items():
        uc = USE_CASES[use_case]
        raw = pd.read_csv(out / "data" / f"{use_case}.csv.gz", parse_dates=[uc.date_col])
        test = pd.read_csv(out / "data" / f"{use_case}_test_predictions.csv.gz", parse_dates=[uc.date_col])
        board, diag = leaderboard[use_case], diagnostics[use_case]
        champion, basis = _champion(board)
        builder = run_on_compute_thread(registry._load, use_case, "builder")
        history = run_on_compute_thread(registry._load, use_case, "history")
        keys = ("poisson_deviance", "nb_log_likelihood", "wmape", "mae", "rmse", "coverage_80", "coverage_95")
        holdout = {k: board[champion][k] for k in keys}
        baseline = {k: board[BASELINE][k] for k in keys}
        zero = diag["zero_inflation"]

        summary = {
            "label": uc.label, "champion": champion, "selection_basis": basis,
            "data": {"rows": int(len(raw)), "mean_count": float(raw[uc.target_col].mean()),
                     "variance": float(raw[uc.target_col].var()),
                     "zero_share": float((raw[uc.target_col] == 0).mean()),
                     "censored_share": float(raw["is_sold_out"].mean())},
            "diagnostics": {"phi": diag["pearson_dispersion_phi"],
                            "cameron_trivedi_p": diag["cameron_trivedi"]["p_value"],
                            "excess_zero_share": zero["excess"], "family": diag["recommended_family"]},
            "split": {k: meta[k] for k in ("train_rows", "val_rows", "test_rows", "test_start", "test_end")},
            "features": {"numeric": len(builder.numeric), "categorical": len(uc.categorical_cols),
                         "glm_design_columns": int(1 + builder.keep.sum())},
            "cv": board[champion].get("cv"),
            "training": {"seconds": board[champion]["train_seconds"], "device": board[champion]["device"]},
            "holdout": holdout, "baseline_holdout": baseline,
            "vs_poisson": {
                "log_likelihood_gain": holdout["nb_log_likelihood"] - baseline["nb_log_likelihood"],
                "deviance_change": holdout["poisson_deviance"] - baseline["poisson_deviance"],
                "wmape_change": holdout["wmape"] - baseline["wmape"]},
        }
        report["use_cases"][use_case] = summary

        for example in EXAMPLES[use_case]:
            row = _pick(test, uc, example)
            record, actual = _record(row, uc), int(row[uc.target_col])
            featured = add_features(pd.DataFrame([registry.build_row(use_case, record)]), history, uc)
            models = [_score(registry, use_case, m, record, actual) for m in API_MODELS]
            served = next(m for m in models if m["model"] == champion)
            shock = example.shock(row)
            scenario = registry.simulate_shock(use_case, champion, record, shock)
            report["flows"].append({
                "use_case": use_case, "key": example.key, "title": example.title, "input": record,
                "actual": actual,
                "features": {"as_of_date": str(featured["as_of_date"].iloc[0].date()),
                             "lead_days": int(lead_days(featured, uc)[0]),
                             "log_exposure": float(np.log(record["exposure"])),
                             **{k: float(featured[k].iloc[0]) for k in HISTORY_FEATURES}},
                "serving": served, "models": models,
                "what_if": {"label": example.shock_label, "shock": shock,
                            "baseline_mu": scenario["summary"]["baseline_total"],
                            "shock_mu": scenario["summary"]["shock_total"],
                            "delta_pct": scenario["summary"]["delta_pct"]},
            })

    flows = report["flows"]
    report["overall"] = {
        "rows": sum(s["data"]["rows"] for s in report["use_cases"].values()),
        "holdout_rows": sum(s["split"]["test_rows"] for s in report["use_cases"].values()),
        "flows": len(flows),
        "examples_in_80": sum(f["serving"]["in_80"] for f in flows),
        "examples_in_95": sum(f["serving"]["in_95"] for f in flows),
        "mean_latency_ms": float(np.mean([f["serving"]["latency_ms"] for f in flows])),
        "training_seconds_all_models": float(sum(
            m["train_seconds"] for board in leaderboard.values() for m in board.values())),
    }
    (out / "metrics" / "flow_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    """Command line entry point."""
    report = compute_flow_metrics()
    for flow in report["flows"]:
        served = flow["serving"]
        print(f"{flow['use_case']:20} {flow['title']:46} {served['model']:16} "
              f"pred {served['mu']:7.2f}  actual {flow['actual']:4d}  80% {served['interval_80']}")


if __name__ == "__main__":
    main()
