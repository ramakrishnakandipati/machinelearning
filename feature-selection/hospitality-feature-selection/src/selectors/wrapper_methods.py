"""Wrapper methods: RFECV and sequential forward / backward search."""
from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.feature_selection import RFECV, SequentialFeatureSelector, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from ..utils.config import load_config
from ..utils.hardware import xgb_device
from .base import BaseSelector


def _wrapper_estimator(kind: str, n_estimators: int, seed: int):
    """GPU XGBoost (``"xgb"``) or LogisticRegression (``"logreg"``) base estimator."""
    if kind == "xgb":
        return xgb.XGBClassifier(n_estimators=n_estimators, max_depth=4, learning_rate=0.1,
                                 tree_method="hist", device=xgb_device(), random_state=seed,
                                 n_jobs=4)
    if kind == "logreg":
        return LogisticRegression(max_iter=500)
    raise ValueError(f"unknown estimator {kind!r}")


class RFECVSelector(BaseSelector):
    """Recursive Feature Elimination with stratified K-fold CV; logs the CV score curve."""

    category = "wrapper"
    default_name = "rfecv"

    def __init__(self, estimator: str = "xgb", cv: int = 3, step: int = 2, min_features: int = 5,
                 n_estimators: int = 80, name: str | None = None, random_state: int = 42) -> None:
        super().__init__(name or f"rfecv_{estimator}", random_state)
        self.estimator, self.cv, self.step = estimator, cv, step
        self.min_features, self.n_estimators = min_features, n_estimators

    def _fit(self, X, y, X_val, y_val) -> None:
        est = _wrapper_estimator(self.estimator, self.n_estimators, self.random_state)
        rfecv = RFECV(est, step=self.step, min_features_to_select=self.min_features,
                      cv=StratifiedKFold(self.cv, shuffle=True, random_state=self.random_state),
                      scoring="roc_auc", n_jobs=1)
        rfecv.fit(X, y)
        self.selected_ = X.columns[rfecv.support_].tolist()
        self.scores_ = {c: 1.0 / r for c, r in zip(X.columns, rfecv.ranking_)}
        mean = rfecv.cv_results_["mean_test_score"]
        std = rfecv.cv_results_["std_test_score"]
        # sklearn reports scores from the fewest to the most features
        x_axis = list(range(len(mean)))
        x_axis = [min(self.min_features + i * self.step, len(X.columns)) for i in x_axis]
        self.extras_ = {"cv_curve": {"n_features": x_axis, "mean_auc": mean.tolist(),
                                     "std_auc": std.tolist()},
                        "optimal_n_features": int(rfecv.n_features_), "estimator": self.estimator}
        self.device_used_ = xgb_device() if self.estimator == "xgb" else "cpu"


class SequentialWrapperSelector(BaseSelector):
    """Forward selection / backward elimination scored by ROC-AUC.

    To keep the search tractable the candidate pool is pre-screened to the ``pool_size``
    features with highest mutual information (train data only).
    """

    category = "wrapper"
    default_name = "sequential"

    def __init__(self, direction: str = "forward", n_features: int = 12, pool_size: int = 25,
                 cv: int = 3, estimator: str = "logreg", name: str | None = None,
                 random_state: int = 42) -> None:
        super().__init__(name or f"sfs_{direction}", random_state)
        if direction not in {"forward", "backward"}:
            raise ValueError("direction must be 'forward' or 'backward'")
        self.direction, self.n_features, self.pool_size = direction, n_features, pool_size
        self.cv, self.estimator = cv, estimator

    def _fit(self, X, y, X_val, y_val) -> None:
        mi = pd.Series(mutual_info_classif(X, y, random_state=self.random_state), index=X.columns)
        pool = mi.sort_values(ascending=False).head(self.pool_size).index.tolist()
        est = _wrapper_estimator(self.estimator, 40, self.random_state)
        sfs = SequentialFeatureSelector(
            est, n_features_to_select=min(self.n_features, len(pool) - 1), direction=self.direction,
            scoring="roc_auc", cv=StratifiedKFold(self.cv, shuffle=True, random_state=self.random_state),
            n_jobs=1)
        sfs.fit(X[pool], y)
        self.selected_ = np.array(pool)[sfs.get_support()].tolist()
        self.scores_ = {c: (1.0 if c in self.selected_ else 0.0) + float(mi.get(c, 0)) for c in X.columns}
        self.extras_ = {"direction": self.direction, "candidate_pool": pool, "estimator": self.estimator}
        self.device_used_ = xgb_device() if self.estimator == "xgb" else "cpu"
