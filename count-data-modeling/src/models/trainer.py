"""Rolling-origin training, evaluation and artifact persistence.

Usage:
    python -m src.models.trainer [--quick] [--use-case room_bookings]
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import joblib
import numpy as np
import pandas as pd

from src.data.diagnostics import diagnose
from src.data.features import FeatureBuilder, add_features, build_history
from src.data.schema import USE_CASES, UseCase
from src.data.synthetic_generator import generate_all
from src.evaluation.metrics import evaluate, randomized_pit
from src.flows import compute_flow_metrics
from src.models.deep_count_net import DeepCountModel
from src.models.gbdt_count import LightGBMPoissonModel, XGBCountModel
from src.models.glm_baselines import CountModel, HurdleModel, NegativeBinomialGLM, PoissonGLM, ZINBModel
from src.utils.config import load_config
from src.utils.device import log_gpu, set_seed
from src.utils.logger import get_logger

ZINB_ZERO_SHARE = 0.4
Split = tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]


def quick_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Shrink data and training budgets for tests."""
    cfg = copy.deepcopy(cfg)
    cfg["data"]["n_days"] = 480
    cfg["split"].update(test_days=45, val_days=30, cv_folds=0)
    for name in ("xgboost", "lightgbm"):
        cfg["models"][name].update(num_boost_round=80, early_stopping_rounds=10)
    cfg["models"]["deep"].update(epochs=4, patience=3)
    return cfg


def time_split(df: pd.DataFrame, uc: UseCase, end: pd.Timestamp, test_days: int, val_days: int) -> Split:
    """Split strictly by service date: train < validation < test <= ``end``."""
    test_start = end - pd.Timedelta(days=test_days - 1)
    val_start = test_start - pd.Timedelta(days=val_days)
    date = df[uc.date_col]
    return (df[date < val_start], df[(date >= val_start) & (date < test_start)],
            df[(date >= test_start) & (date <= end)])


def rolling_origin_folds(df: pd.DataFrame, uc: UseCase, cfg: dict[str, Any]) -> Iterator[Split]:
    """Expanding-window folds that all end before the final holdout."""
    split = cfg["split"]
    holdout_start = df[uc.date_col].max() - pd.Timedelta(days=split["test_days"] - 1)
    for i in range(split["cv_folds"], 0, -1):
        end = holdout_start - pd.Timedelta(days=1 + (i - 1) * split["fold_days"])
        yield time_split(df, uc, end, split["fold_days"], split["val_days"])


def build_models(uc: UseCase, builder: FeatureBuilder, cfg: dict[str, Any],
                 zero_share: float) -> list[CountModel]:
    """Instantiate every model compared for one use case."""
    seed, models = cfg["seed"], cfg["models"]
    zero_inflated = zero_share >= ZINB_ZERO_SHARE
    built: list[CountModel] = [
        PoissonGLM(),
        NegativeBinomialGLM(),
        HurdleModel(),
        XGBCountModel("poisson", models["xgboost"], seed),
        XGBCountModel("nb", models["xgboost"], seed),
        LightGBMPoissonModel(models["lightgbm"], seed),
        DeepCountModel(builder.cardinalities, models["deep"], zero_inflated, seed),
    ]
    if zero_inflated:
        built.append(ZINBModel())
    return built


def fit_split(split: Split, uc: UseCase, cfg: dict[str, Any], logger) -> tuple[FeatureBuilder, dict]:
    """Fit all models on one train/validation split and score the test part."""
    train, val, test = split
    if min(len(train), len(val), len(test)) == 0:
        raise ValueError(f"Empty split for {uc.name}; check the split settings.")
    builder = FeatureBuilder(uc).fit(train)
    train_fs, val_fs, test_fs = (builder.transform(part) for part in split)
    zero_share = float((train_fs.y == 0).mean())
    results: dict[str, dict] = {}
    for model in build_models(uc, builder, cfg, zero_share):
        start = time.perf_counter()
        model.fit(train_fs, val_fs)
        seconds = time.perf_counter() - start
        dist = model.predict_dist(test_fs)
        metrics = evaluate(test_fs.y, dist)
        results[model.name] = {"model": model, "dist": dist, "metrics": metrics,
                               "train_seconds": seconds, "device": model.device}
        logger.info("Trained %s/%s", uc.name, model.name, extra={"fields": {
            "device": model.device, "seconds": round(seconds, 2),
            "deviance": round(metrics["poisson_deviance"], 4),
            "loglik": round(metrics["nb_log_likelihood"], 4), "wmape": round(metrics["wmape"], 4)}})
    return builder, results


def train_use_case(name: str, raw: pd.DataFrame, cfg: dict[str, Any], logger) -> dict[str, Any]:
    """Train, cross-validate and persist every model of one use case."""
    uc, out = USE_CASES[name], Path(cfg["output_dir"])
    history = build_history(raw, uc)
    data = add_features(raw, history, uc)

    # Diagnostics use only pre-holdout rows, as they would before choosing a model.
    holdout_start = data[uc.date_col].max() - pd.Timedelta(days=cfg["split"]["test_days"] - 1)
    past = data[data[uc.date_col] < holdout_start]
    past_fs = FeatureBuilder(uc).fit(past).transform(past)
    diagnostics = diagnose(past_fs.y, past[uc.exposure_col].to_numpy(), past_fs.design)
    logger.info("Diagnostics %s: %s", name, diagnostics["recommended_family"], extra={"fields": {
        "phi": round(diagnostics["pearson_dispersion_phi"], 2)}})

    cv_scores: dict[str, list[dict]] = {}
    for fold, split in enumerate(rolling_origin_folds(data, uc, cfg), start=1):
        logger.info("Rolling-origin fold %d for %s", fold, name)
        _, results = fit_split(split, uc, cfg, logger)
        for model_name, res in results.items():
            cv_scores.setdefault(model_name, []).append(res["metrics"])

    split = time_split(data, uc, data[uc.date_col].max(), cfg["split"]["test_days"], cfg["split"]["val_days"])
    builder, results = fit_split(split, uc, cfg, logger)
    test = split[2]

    model_dir = out / "models" / name
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(builder, model_dir / "builder.joblib")
    history.to_csv(model_dir / "history.csv.gz", index=False)

    raw_cols = list(raw.columns)
    predictions = test[raw_cols].copy()
    y = test[uc.target_col].to_numpy(dtype=float)
    censored = test["is_sold_out"].to_numpy().astype(bool)
    leaderboard: dict[str, Any] = {}
    for model_name, res in results.items():
        joblib.dump(res["model"], model_dir / f"{model_name}.joblib")
        dist = res["dist"]
        predictions[f"mean_{model_name}"] = dist.mean
        predictions[f"pit_{model_name}"] = randomized_pit(y, dist)
        entry = {**res["metrics"], "train_seconds": res["train_seconds"], "device": res["device"]}
        for label, mask in (("censored", censored), ("uncensored", ~censored)):
            if mask.sum() > 0 and censored.any():
                entry[label] = evaluate(y[mask], dist.subset(mask))
        if model_name in cv_scores:
            folds = cv_scores[model_name]
            entry["cv"] = {key: float(np.mean([f[key] for f in folds]))
                           for key in ("poisson_deviance", "nb_log_likelihood", "wmape", "mae", "rmse")}
            entry["cv"]["folds"] = len(folds)
        leaderboard[model_name] = entry

    data_dir = out / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    raw.to_csv(data_dir / f"{name}.csv.gz", index=False)
    predictions.to_csv(data_dir / f"{name}_test_predictions.csv.gz", index=False)

    deep = results["pytorch_deep_nb"]["model"]
    return {
        "leaderboard": leaderboard,
        "diagnostics": diagnostics,
        "meta": {
            "rows": len(raw), "train_rows": len(split[0]), "val_rows": len(split[1]), "test_rows": len(test),
            "test_start": str(test[uc.date_col].min().date()), "test_end": str(test[uc.date_col].max().date()),
            "models": list(results), "deep_zero_inflated": deep.zero_inflated,
            "deep_history": deep.history_,
            "exposure_median": raw.groupby(uc.entity_col)[uc.exposure_col].median().to_dict(),
        },
    }


def train_all(cfg: dict[str, Any] | None = None, use_cases: list[str] | None = None) -> dict[str, Any]:
    """Run the full pipeline and write artifacts, metrics and logs.

    Returns:
        The leaderboard dictionary keyed by use case.
    """
    cfg = cfg or load_config()
    out = Path(cfg["output_dir"])
    logger = get_logger("hcm.trainer", out / "logs" / "pipeline.jsonl")
    set_seed(cfg["seed"])
    log_gpu(logger)

    datasets = generate_all(cfg)
    names = use_cases or list(USE_CASES)
    metrics_dir, model_dir = out / "metrics", out / "models"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    def read(path: Path) -> dict:
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    leaderboard = read(metrics_dir / "leaderboard.json")
    diagnostics = read(metrics_dir / "diagnostics.json")
    manifest = read(model_dir / "manifest.json")
    manifest.setdefault("use_cases", {})
    for name in names:
        result = train_use_case(name, datasets[name], cfg, logger)
        leaderboard[name] = result["leaderboard"]
        diagnostics[name] = result["diagnostics"]
        manifest["use_cases"][name] = result["meta"]
    manifest["version"] = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")

    for path, payload in ((metrics_dir / "leaderboard.json", leaderboard),
                          (metrics_dir / "diagnostics.json", diagnostics),
                          (model_dir / "manifest.json", manifest)):
        path.write_text(json.dumps(payload, indent=2, default=float), encoding="utf-8")
    if set(manifest["use_cases"]) == set(USE_CASES):
        compute_flow_metrics(out)
    logger.info("Pipeline finished", extra={"fields": {"version": manifest["version"], "output": str(out)}})
    return leaderboard


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Train the hospitality count models.")
    parser.add_argument("--quick", action="store_true", help="small data and training budget")
    parser.add_argument("--use-case", choices=list(USE_CASES), action="append", help="train only these")
    args = parser.parse_args()
    cfg = load_config()
    train_all(quick_config(cfg) if args.quick else cfg, args.use_case)


if __name__ == "__main__":
    main()
