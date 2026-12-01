"""Filter methods: variance / collinearity pruning and univariate statistical scoring."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_selection import chi2, f_classif, mutual_info_classif
from sklearn.preprocessing import MinMaxScaler

from .base import BaseSelector


class VarianceAndCollinearityFilter(BaseSelector):
    """Drop (near-)constant features, then prune correlated pairs above ``corr_threshold``.

    From each correlated pair the feature with the LOWER absolute target correlation is dropped.
    """

    category = "filter"
    default_name = "variance_collinearity"

    def __init__(self, var_threshold: float = 0.01, corr_threshold: float = 0.90,
                 corr_method: str = "pearson", near_constant_freq: float = 0.995,
                 name: str | None = None, random_state: int = 42) -> None:
        super().__init__(name or f"variance_collinearity_{corr_method}", random_state)
        self.var_threshold = var_threshold
        self.corr_threshold = corr_threshold
        self.corr_method = corr_method
        self.near_constant_freq = near_constant_freq

    def _fit(self, X, y, X_val, y_val) -> None:
        var = X.var()
        top_freq = X.apply(lambda s: s.value_counts(normalize=True, dropna=False).iloc[0])
        low_var = var[(var < self.var_threshold) | (top_freq > self.near_constant_freq)].index.tolist()
        alive = [c for c in X.columns if c not in low_var]

        target_corr = X.apply(lambda s: abs(s.corr(y, method=self.corr_method))).fillna(0.0)
        corr = X[alive].corr(method=self.corr_method).abs()
        upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
        pairs = (upper.stack().loc[lambda s: s > self.corr_threshold].sort_values(ascending=False))
        collinear: list[tuple[str, str, float]] = []
        dropped: set[str] = set()
        for (a, b), r in pairs.items():
            if a in dropped or b in dropped:
                continue
            loser = a if target_corr[a] < target_corr[b] else b
            dropped.add(loser)
            collinear.append((a, b, float(r)))
        self.selected_ = [c for c in alive if c not in dropped]
        self.scores_ = {c: float(target_corr[c]) for c in X.columns}
        self.extras_ = {"low_variance_dropped": low_var, "collinear_dropped": sorted(dropped),
                        "collinear_pairs": [{"a": a, "b": b, "corr": r} for a, b, r in collinear],
                        "corr_threshold": self.corr_threshold, "corr_method": self.corr_method}


class StatisticalFilterSelector(BaseSelector):
    """Univariate scoring with ``anova_f``, ``chi2`` or ``mutual_info`` (top-k or percentile)."""

    category = "filter"
    default_name = "statistical_filter"

    def __init__(self, score_func: str = "anova_f", top_k: int | None = 15,
                 percentile: float | None = None, name: str | None = None,
                 random_state: int = 42) -> None:
        if score_func not in {"anova_f", "chi2", "mutual_info"}:
            raise ValueError(f"unknown score_func {score_func!r}")
        super().__init__(name or score_func, random_state)
        self.score_func = score_func
        self.top_k = top_k
        self.percentile = percentile

    def _fit(self, X, y, X_val, y_val) -> None:
        if self.score_func == "anova_f":
            raw = np.nan_to_num(f_classif(X, y)[0])
        elif self.score_func == "chi2":                      # chi2 needs non-negative inputs
            raw = np.nan_to_num(chi2(MinMaxScaler().fit_transform(X), y)[0])
        else:
            raw = mutual_info_classif(X, y, random_state=self.random_state)
        scores = pd.Series(raw, index=X.columns)
        k = (max(1, int(round(len(scores) * self.percentile / 100))) if self.percentile
             else min(self.top_k or len(scores), len(scores)))
        self.selected_ = scores.sort_values(ascending=False).head(k).index.tolist()
        self.scores_ = scores.to_dict()
        self.extras_ = {"score_func": self.score_func, "k": k}
