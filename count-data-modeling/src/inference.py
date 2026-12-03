"""Model registry, request validation and feature assembly for serving."""
from __future__ import annotations

import gc
import json
import math
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, TypeVar

import joblib
import numpy as np
import pandas as pd

from src.data.features import HISTORY_FEATURES, add_features
from src.data.schema import DAYS_TO_ARRIVAL, LEAD_BUCKETS, USE_CASES, UseCase
from src.models.distributions import CountDistribution
from src.utils.config import load_config

API_MODELS = ("poisson_glm", "nb_glm", "hurdle", "xgb_nb_gpu", "pytorch_deep_nb")
SHOCK_FIELDS = ("rate_ratio", "is_event", "weather_precip", "exposure", "exposure_multiplier")
NUMERIC_BOUNDS = {
    "rate_ratio": (0.3, 3.0), "weather_precip": (0.0, 300.0), "exposure": (1e-3, 1e6),
    "exposure_multiplier": (0.05, 20.0), "velocity_7": (-10.0, 10.0), "trend_28": (-10.0, 10.0),
    "stly_ratio": (0.0, 5.0),
}


T = TypeVar("T")

# All native compute runs on one long-lived thread. Calling XGBoost and then PyTorch from
# different short-lived request threads crashed the process on Windows with no traceback.
_COMPUTE = ThreadPoolExecutor(max_workers=1, thread_name_prefix="hcm-compute")


def run_on_compute_thread(function: Callable[..., T], *args: Any) -> T:
    """Run ``function`` on the dedicated compute thread and return its result."""
    return _COMPUTE.submit(function, *args).result()


_REGISTRIES: "weakref.WeakSet[ModelRegistry]" = weakref.WeakSet()


def _release_models() -> None:
    """Free cached models on the compute thread.

    An XGBoost CUDA booster used on a worker thread but freed from the main thread
    crashes the interpreter during shutdown (exit code 127 on Windows).
    """
    def clear() -> None:
        for registry in list(_REGISTRIES):
            registry._cache.clear()
        gc.collect()

    run_on_compute_thread(clear)


# ``atexit`` runs after executor threads are joined, which is too late. This hook runs
# before that, and in reverse registration order, so the executor is still usable.
threading._register_atexit(_release_models)


def _discard(cache: dict) -> None:
    """Finalizer of a collected registry: free its models on the compute thread."""
    try:
        _COMPUTE.submit(cache.clear)  # do not wait: GC may run on the compute thread itself
    except RuntimeError:  # interpreter shutting down; _release_models has already run
        pass


class ValidationError(ValueError):
    """Raised for malformed client input."""


class ModelNotAvailableError(RuntimeError):
    """Raised when artifacts are missing."""


def _number(record: dict, key: str, default: float | None) -> float | None:
    value = record.get(key, default)
    if value is None:
        return default
    if isinstance(value, bool) and key != "is_event":
        raise ValidationError(f"'{key}' must be a number.")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"'{key}' must be a number.") from exc
    low, high = NUMERIC_BOUNDS.get(key, (-math.inf, math.inf))
    if not math.isfinite(number) or not low <= number <= high:
        raise ValidationError(f"'{key}' must be between {low} and {high}.")
    return number


class ModelRegistry:
    """Lazily loads trained artifacts and serves predictions."""

    def __init__(self, output_dir: Path | str | None = None) -> None:
        self.output_dir = Path(output_dir or load_config()["output_dir"])
        self.model_dir = self.output_dir / "models"
        self._cache: dict[tuple[str, str], Any] = {}
        self._manifest: dict[str, Any] | None = None
        _REGISTRIES.add(self)
        weakref.finalize(self, _discard, self._cache).atexit = False

    @property
    def manifest(self) -> dict[str, Any]:
        """Training manifest.

        Raises:
            ModelNotAvailableError: If no pipeline run has completed.
        """
        if self._manifest is None:
            path = self.model_dir / "manifest.json"
            if not path.exists():
                raise ModelNotAvailableError(f"No trained models in {self.model_dir}. Run the trainer first.")
            self._manifest = json.loads(path.read_text(encoding="utf-8"))
        return self._manifest

    def _load(self, use_case: str, name: str) -> Any:
        key = (use_case, name)
        if key not in self._cache:
            folder = self.model_dir / use_case
            if name == "history":
                uc = USE_CASES[use_case]
                self._cache[key] = pd.read_csv(folder / "history.csv.gz",
                                               parse_dates=[uc.date_col, "observed_date"])
            else:
                path = folder / f"{name}.joblib"
                if not path.exists():
                    raise ModelNotAvailableError(f"Missing artifact: {path}")
                self._cache[key] = joblib.load(path)
        return self._cache[key]

    def preload(self) -> dict[str, list[str]]:
        """Load every API model and return what is available per use case."""
        def load_all() -> dict[str, list[str]]:
            loaded: dict[str, list[str]] = {}
            for use_case in self.manifest["use_cases"]:
                for name in ("builder", "history", *API_MODELS):
                    self._load(use_case, name)
                loaded[use_case] = list(API_MODELS)
            return loaded

        return run_on_compute_thread(load_all)

    def entities(self, use_case: str) -> dict[str, list[str]]:
        """Known category values for a use case."""
        return run_on_compute_thread(self._load, use_case, "builder").levels

    def _use_case(self, use_case: str) -> UseCase:
        if use_case not in USE_CASES:
            raise ValidationError(f"use_case must be one of {sorted(USE_CASES)}.")
        if use_case not in self.manifest["use_cases"]:
            raise ModelNotAvailableError(f"No trained models for {use_case}.")
        return USE_CASES[use_case]

    def build_row(self, use_case: str, record: dict[str, Any]) -> dict[str, Any]:
        """Validate one business record and convert it to a raw model row.

        Raises:
            ValidationError: If a field is missing or invalid.
        """
        uc = self._use_case(use_case)
        if not isinstance(record, dict):
            raise ValidationError("Each record must be a JSON object.")
        levels = self.entities(use_case)
        row: dict[str, Any] = {}
        for col in (uc.entity_col, uc.segment_col):
            value = record.get(col)
            if value not in levels[col]:
                raise ValidationError(f"'{col}' must be one of {levels[col]}.")
            row[col] = value
        try:
            date = pd.Timestamp(record[uc.date_col])
        except KeyError as exc:
            raise ValidationError(f"'{uc.date_col}' is required (YYYY-MM-DD).") from exc
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValidationError(f"'{uc.date_col}' is not a valid date.") from exc
        if pd.isna(date) or not 2000 <= date.year <= 2100:
            raise ValidationError(f"'{uc.date_col}' is not a valid date.")
        row[uc.date_col] = date.tz_localize(None).normalize() if date.tzinfo else date.normalize()

        if use_case == "room_bookings":
            dta = _number(record, "days_to_arrival", None)
            if dta is None or dta != int(dta) or not 0 <= dta <= max(DAYS_TO_ARRIVAL):
                raise ValidationError(f"'days_to_arrival' must be an integer in 0..{max(DAYS_TO_ARRIVAL)}.")
            # History is kept per trained lead time, so snap to the nearest one.
            row["days_to_arrival"] = min(DAYS_TO_ARRIVAL, key=lambda v: abs(v - dta))
        if use_case == "group_cancellations" and row["lead_time_bucket"] not in LEAD_BUCKETS:
            raise ValidationError(f"'lead_time_bucket' must be one of {list(LEAD_BUCKETS)}.")

        default_exposure = self.manifest["use_cases"][use_case]["exposure_median"][row[uc.entity_col]]
        exposure = record.get("exposure", record.get(uc.exposure_col))
        row[uc.exposure_col] = _number({"exposure": exposure}, "exposure", default_exposure)
        row["rate_ratio"] = _number(record, "rate_ratio", 1.0)
        row["weather_precip"] = _number(record, "weather_precip", 0.0)
        event = _number(record, "is_event", 0.0)
        if event not in (0.0, 1.0):
            raise ValidationError("'is_event' must be 0 or 1.")
        row["is_event"] = int(event)
        for col in HISTORY_FEATURES:
            value = _number(record, col, None)
            row[f"override_{col}"] = np.nan if value is None else value
        return row

    def predict_rows(self, use_case: str, model_type: str,
                     rows: list[dict[str, Any]]) -> tuple[CountDistribution, pd.DataFrame]:
        """Predict for rows produced by :meth:`build_row`."""
        uc = self._use_case(use_case)
        if model_type not in API_MODELS:
            raise ValidationError(f"model_type must be one of {list(API_MODELS)}.")
        def compute() -> tuple[CountDistribution, pd.DataFrame]:
            builder = self._load(use_case, "builder")
            model = self._load(use_case, model_type)
            history = self._load(use_case, "history")
            featured = add_features(pd.DataFrame(rows), history, uc)
            return model.predict_dist(builder.transform(featured)), featured

        return run_on_compute_thread(compute)

    def describe(self, dist: CountDistribution, include_pmf: bool = False) -> list[dict[str, Any]]:
        """Convert a predictive distribution to JSON-ready records."""
        quantiles = {q: dist.quantile(q) for q in (0.025, 0.10, 0.50, 0.90, 0.975)}
        mean, variance, p_zero = dist.mean, dist.variance, dist.p_zero
        results = []
        for i in range(mean.size):
            item = {
                "mu": float(mean[i]), "variance": float(variance[i]), "alpha": float(dist.alpha[i]),
                "p_zero": float(p_zero[i]), "distribution": dist.kind if dist.alpha[i] > 0 else "poisson",
                "p10": int(quantiles[0.10][i]), "p50": int(quantiles[0.50][i]), "p90": int(quantiles[0.90][i]),
                "interval_80": [int(quantiles[0.10][i]), int(quantiles[0.90][i])],
                "interval_95": [int(quantiles[0.025][i]), int(quantiles[0.975][i])],
            }
            if include_pmf:
                single = dist.subset(slice(i, i + 1))
                upper = int(min(max(single.quantile(0.995)[0], 5), 2000))
                item["pmf"] = [float(v) for v in single.pmf_grid(upper)]
            results.append(item)
        return results

    def predict(self, use_case: str, model_type: str, records: list[dict[str, Any]],
                include_pmf: bool = False) -> list[dict[str, Any]]:
        """Validate records and return one prediction per record."""
        rows = [self.build_row(use_case, record) for record in records]
        dist, _ = self.predict_rows(use_case, model_type, rows)
        return self.describe(dist, include_pmf)

    def simulate_shock(self, use_case: str, model_type: str, record: dict[str, Any],
                       shock: dict[str, Any], horizon_days: int = 1,
                       shock_days: list[int] | None = None) -> dict[str, Any]:
        """Compare baseline and perturbed forecasts over consecutive service dates.

        Args:
            record: Baseline business record; its date is day 0.
            shock: Overrides drawn from ``SHOCK_FIELDS``.
            horizon_days: Number of consecutive dates to forecast.
            shock_days: Day indices the shock applies to (default: all days).
        """
        if not isinstance(shock, dict) or not shock:
            raise ValidationError(f"'shock' must be an object with any of {list(SHOCK_FIELDS)}.")
        unknown = sorted(set(shock) - set(SHOCK_FIELDS))
        if unknown:
            raise ValidationError(f"Unknown shock fields: {unknown}.")
        if type(horizon_days) is not int or not 1 <= horizon_days <= 60:
            raise ValidationError("'horizon_days' must be an integer in 1..60.")
        if shock_days is None:
            shock_days = list(range(horizon_days))
        if not isinstance(shock_days, list) or any(type(d) is not int for d in shock_days):
            raise ValidationError("'shock_days' must be a list of integers.")

        uc = self._use_case(use_case)
        base = self.build_row(use_case, record)
        baseline, shocked = [], []
        for day in range(horizon_days):
            row = {**base, uc.date_col: base[uc.date_col] + pd.Timedelta(day, unit="D")}
            baseline.append(row)
            changed = dict(row)
            if day in shock_days:
                for key in ("rate_ratio", "weather_precip"):
                    if key in shock:
                        changed[key] = _number(shock, key, row[key])
                if "is_event" in shock:
                    event = _number(shock, "is_event", row["is_event"])
                    if event not in (0.0, 1.0):
                        raise ValidationError("'is_event' must be 0 or 1.")
                    changed["is_event"] = int(event)
                exposure = _number(shock, "exposure", row[uc.exposure_col])
                changed[uc.exposure_col] = exposure * _number(shock, "exposure_multiplier", 1.0)
            shocked.append(changed)

        dist, _ = self.predict_rows(use_case, model_type, baseline + shocked)
        described = self.describe(dist)
        # Full PMFs for the first shocked day, where the two distributions can differ.
        pmf_day = min((d for d in shock_days if 0 <= d < horizon_days), default=0)
        for index in (pmf_day, horizon_days + pmf_day):
            described[index] = self.describe(dist.subset(slice(index, index + 1)), include_pmf=True)[0]
        dates = [str(row[uc.date_col].date()) for row in baseline]
        before, after = described[:horizon_days], described[horizon_days:]
        total_before, total_after = sum(p["mu"] for p in before), sum(p["mu"] for p in after)
        return {
            "dates": dates, "baseline": before, "shock": after, "pmf_day": pmf_day,
            "summary": {
                "baseline_total": total_before, "shock_total": total_after,
                "delta": total_after - total_before,
                "delta_pct": (total_after / total_before - 1) * 100 if total_before > 0 else 0.0,
            },
        }
