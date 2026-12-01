"""Abstract selector base class, standardized result dataclass and downstream evaluation."""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from ..utils.config import load_config
from ..utils.hardware import xgb_device

METRIC_KEYS = ["roc_auc", "pr_auc", "log_loss", "brier_score", "inference_latency_ms"]


@dataclass
class SelectionResult:
    """Standardized output of every selector."""
    method_name: str
    category: str
    selected_features: list[str]
    dropped_features: list[str]
    feature_scores: dict[str, float]
    execution_time_sec: float
    device_used: str
    downstream_metrics: dict[str, float] = field(default_factory=dict)
    extras: dict[str, Any] = field(default_factory=dict)   # curves, stage reports, params

    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly dictionary."""
        return asdict(self)


def make_downstream_model(device: str | None = None, seed: int = 42) -> xgb.XGBClassifier:
    """The production classifier trained on each selected subset (GPU XGBoost, CPU fallback)."""
    cfg = load_config()
    d = cfg["downstream"]
    return xgb.XGBClassifier(
        n_estimators=d["n_estimators"], max_depth=d["max_depth"], learning_rate=d["learning_rate"],
        subsample=0.9, colsample_bytree=0.9, tree_method="hist",
        device=device or xgb_device(cfg["hardware"]["prefer_gpu"]),
        eval_metric="logloss", random_state=seed, n_jobs=4,
    )


def evaluate_subset(features: Sequence[str], X_train: pd.DataFrame, y_train: pd.Series,
                    X_eval: pd.DataFrame, y_eval: pd.Series, seed: int = 42,
                    ) -> tuple[xgb.XGBClassifier, dict[str, float]]:
    """Train the downstream classifier on ``features`` and score it on the eval partition."""
    feats = list(features)
    model = make_downstream_model(seed=seed)
    model.fit(X_train[feats], y_train)
    model.set_params(device="cpu")                    # single-row serving latency on CPU
    proba = model.predict_proba(X_eval[feats])[:, 1]
    row = X_eval[feats].iloc[[0]]
    reps = load_config()["downstream"]["latency_repeats"]
    model.predict_proba(row)                          # warm-up
    times = []
    for _ in range(reps):
        t = time.perf_counter()
        model.predict_proba(row)
        times.append((time.perf_counter() - t) * 1000)
    metrics = {
        "roc_auc": float(roc_auc_score(y_eval, proba)),
        "pr_auc": float(average_precision_score(y_eval, proba)),
        "log_loss": float(log_loss(y_eval, np.clip(proba, 1e-6, 1 - 1e-6))),
        "brier_score": float(brier_score_loss(y_eval, proba)),
        "inference_latency_ms": float(np.median(times)),
    }
    return model, metrics


class BaseSelector(ABC):
    """Abstract feature selector: ``fit`` / ``transform`` / ``get_report``.

    Subclasses implement :meth:`_fit` and set ``selected_``, ``scores_`` (and optionally
    ``extras_`` / ``device_used_``). Fitting must only ever see TRAIN data (validation
    data is optional and used for early stopping / diagnostics only).
    """

    category: str = "base"
    default_name: str = "base"

    def __init__(self, name: str | None = None, random_state: int = 42) -> None:
        self.name = name or self.default_name
        self.random_state = random_state
        self.selected_: list[str] = []
        self.scores_: dict[str, float] = {}
        self.extras_: dict[str, Any] = {}
        self.device_used_: str = "cpu"
        self.feature_names_: list[str] = []
        self.execution_time_: float = 0.0
        self.downstream_metrics_: dict[str, float] = {}

    @abstractmethod
    def _fit(self, X: pd.DataFrame, y: pd.Series, X_val: pd.DataFrame | None,
             y_val: pd.Series | None) -> None:
        """Run the selection algorithm."""

    def fit(self, X: pd.DataFrame, y: pd.Series, X_val: pd.DataFrame | None = None,
            y_val: pd.Series | None = None) -> "BaseSelector":
        """Fit on training data only and time the run."""
        self.feature_names_ = list(X.columns)
        t0 = time.perf_counter()
        self._fit(X, y, X_val, y_val)
        self.execution_time_ = time.perf_counter() - t0
        sel = set(self.selected_)
        self.selected_ = [c for c in self.feature_names_ if c in sel]   # stable order
        for c in self.feature_names_:
            self.scores_.setdefault(c, 0.0)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Restrict ``X`` to the selected columns."""
        return X[self.selected_]

    def get_report(self) -> SelectionResult:
        """Return the standardized :class:`SelectionResult`."""
        sel = set(self.selected_)
        return SelectionResult(
            method_name=self.name, category=self.category,
            selected_features=list(self.selected_),
            dropped_features=[c for c in self.feature_names_ if c not in sel],
            feature_scores={k: float(v) for k, v in self.scores_.items()},
            execution_time_sec=float(self.execution_time_), device_used=self.device_used_,
            downstream_metrics=dict(self.downstream_metrics_), extras=dict(self.extras_),
        )
