"""Hybrid & permutation techniques: OOF permutation importance, Boruta shadows, SHAP-RFE, funnel."""
from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import binom
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from ..utils.hardware import xgb_device
from .base import BaseSelector
from .embedded_methods import TreeEmbeddedSelector
from .filter_methods import VarianceAndCollinearityFilter


def _xgb(n_estimators: int, seed: int, max_depth: int = 4, **kw) -> xgb.XGBClassifier:
    return xgb.XGBClassifier(n_estimators=n_estimators, max_depth=max_depth, learning_rate=0.08,
                             subsample=0.85, colsample_bytree=0.85, tree_method="hist",
                             device=xgb_device(), random_state=seed, n_jobs=4, **kw)


class OOFValidationPermutationSelector(BaseSelector):
    """Out-of-fold validation permutation importance (``n_repeats`` shuffles per fold).

    Keeps a feature when ``mean(dAUC) - k_sigma * std(dAUC) > 0`` over all fold x repeat draws,
    i.e. shuffling it reliably hurts held-out AUC. Unbiased vs. impurity importances.
    """

    category = "hybrid"
    default_name = "permutation_oof"

    def __init__(self, n_splits: int = 5, n_repeats: int = 15, k_sigma: float = 1.5,
                 n_estimators: int = 120, name: str | None = None, random_state: int = 42) -> None:
        super().__init__(name, random_state)
        self.n_splits, self.n_repeats, self.k_sigma = n_splits, n_repeats, k_sigma
        self.n_estimators = n_estimators

    def _fit(self, X, y, X_val, y_val) -> None:
        rng = np.random.default_rng(self.random_state)
        skf = StratifiedKFold(self.n_splits, shuffle=True, random_state=self.random_state)
        deltas: dict[str, list[float]] = {c: [] for c in X.columns}
        for tr, va in skf.split(X, y):
            model = _xgb(self.n_estimators, self.random_state)
            model.fit(X.iloc[tr], y.iloc[tr])
            model.set_params(device="cpu")          # fast CPU scoring of many permuted copies
            Xva, yva = X.iloc[va].copy(), y.iloc[va].to_numpy()
            base = roc_auc_score(yva, model.predict_proba(Xva)[:, 1])
            for c in X.columns:
                orig = Xva[c].to_numpy().copy()
                for _ in range(self.n_repeats):
                    Xva[c] = rng.permutation(orig)
                    deltas[c].append(base - roc_auc_score(yva, model.predict_proba(Xva)[:, 1]))
                Xva[c] = orig
        mu = pd.Series({c: float(np.mean(v)) for c, v in deltas.items()})
        sd = pd.Series({c: float(np.std(v)) for c, v in deltas.items()})
        lower = mu - self.k_sigma * sd
        self.selected_ = lower[lower > 0].index.tolist()
        self.scores_ = mu.to_dict()
        self.extras_ = {"mean_delta_auc": mu.to_dict(), "std_delta_auc": sd.to_dict(),
                        "lower_bound": lower.to_dict(), "k_sigma": self.k_sigma,
                        "n_repeats": self.n_repeats}
        self.device_used_ = xgb_device()


class BorutaShadowSelector(BaseSelector):
    """Boruta-style shadow-feature benchmarking with a binomial significance test.

    Each trial shuffles every column to create shadows, trains GPU XGBoost on real+shadow
    columns and scores a *hit* for each real feature whose gain beats ``max(shadow gain)``.
    Over ``n_trials`` a feature is Confirmed (p_upper < alpha), Rejected (p_lower < alpha)
    or Tentative otherwise.
    """

    category = "hybrid"
    default_name = "boruta"

    def __init__(self, n_trials: int = 30, alpha: float = 0.05, n_estimators: int = 120,
                 include_tentative: bool = False, name: str | None = None,
                 random_state: int = 42) -> None:
        super().__init__(name, random_state)
        self.n_trials, self.alpha, self.n_estimators = n_trials, alpha, n_estimators
        self.include_tentative = include_tentative
        self.status_: dict[str, str] = {}

    def _fit(self, X, y, X_val, y_val) -> None:
        rng = np.random.default_rng(self.random_state)
        cols = list(X.columns)
        hits = pd.Series(0, index=cols, dtype=int)
        mean_gain = pd.Series(0.0, index=cols)
        shadow_cols = [f"shadow_{c}" for c in cols]
        for t in range(self.n_trials):
            shadows = pd.DataFrame({s: rng.permutation(X[c].to_numpy())
                                    for s, c in zip(shadow_cols, cols)}, index=X.index)
            Xa = pd.concat([X, shadows], axis=1)
            m = _xgb(self.n_estimators, self.random_state + t)
            m.fit(Xa, y)
            gain = m.get_booster().get_score(importance_type="gain")
            real = pd.Series({c: gain.get(c, 0.0) for c in cols})
            max_shadow = max(gain.get(s, 0.0) for s in shadow_cols)
            hits += (real > max_shadow).astype(int)
            mean_gain += real / self.n_trials
        n = self.n_trials
        p_upper = pd.Series({c: float(binom.sf(hits[c] - 1, n, 0.5)) for c in cols})   # P(X >= hits)
        p_lower = pd.Series({c: float(binom.cdf(hits[c], n, 0.5)) for c in cols})       # P(X <= hits)
        status = {c: ("Confirmed" if p_upper[c] < self.alpha else
                      "Rejected" if p_lower[c] < self.alpha else "Tentative") for c in cols}
        self.status_ = status
        keep = {"Confirmed", "Tentative"} if self.include_tentative else {"Confirmed"}
        self.selected_ = [c for c in cols if status[c] in keep]
        self.scores_ = (hits / n).astype(float).to_dict()
        self.extras_ = {"status": status, "hits": hits.astype(int).to_dict(), "n_trials": n,
                        "p_upper": p_upper.to_dict(), "mean_gain": mean_gain.to_dict(),
                        "alpha": self.alpha}
        self.device_used_ = xgb_device()


class ShapRecursiveEliminationSelector(BaseSelector):
    """Recursive elimination driven by mean |SHAP| (TreeSHAP via XGBoost ``pred_contribs``).

    Each round drops the lowest-SHAP ``drop_fraction`` of features; the smallest subset whose
    validation AUC is within ``tolerance`` of the best is returned.
    """

    category = "hybrid"
    default_name = "shap_rfe"

    def __init__(self, drop_fraction: float = 0.2, tolerance: float = 0.002, n_estimators: int = 120,
                 min_features: int = 5, name: str | None = None, random_state: int = 42) -> None:
        super().__init__(name, random_state)
        self.drop_fraction, self.tolerance = drop_fraction, tolerance
        self.n_estimators, self.min_features = n_estimators, min_features

    def _fit(self, X, y, X_val, y_val) -> None:
        if X_val is None or y_val is None:
            raise ValueError("ShapRecursiveEliminationSelector requires validation data")
        current = list(X.columns)
        rounds: list[dict] = []
        last_shap: dict[str, float] = {}
        while True:
            m = _xgb(self.n_estimators, self.random_state)
            m.fit(X[current], y)
            auc = float(roc_auc_score(y_val, m.predict_proba(X_val[current])[:, 1]))
            contrib = m.get_booster().predict(xgb.DMatrix(X_val[current]), pred_contribs=True)[:, :-1]
            shap_imp = pd.Series(np.abs(contrib).mean(axis=0), index=current)
            rounds.append({"features": list(current), "n_features": len(current), "val_auc": auc})
            for c, v in shap_imp.items():
                last_shap.setdefault(c, float(v))
            if len(current) <= self.min_features:
                break
            n_drop = max(1, int(len(current) * self.drop_fraction))
            n_drop = min(n_drop, len(current) - self.min_features)
            current = shap_imp.sort_values(ascending=False).index[: len(current) - n_drop].tolist()
        best = max(r["val_auc"] for r in rounds)
        ok = [r for r in rounds if r["val_auc"] >= best - self.tolerance]
        chosen = min(ok, key=lambda r: r["n_features"])
        self.selected_ = chosen["features"]
        self.scores_ = last_shap
        self.extras_ = {"curve": {"n_features": [r["n_features"] for r in rounds],
                                  "val_auc": [r["val_auc"] for r in rounds]},
                        "chosen_n_features": chosen["n_features"]}
        self.device_used_ = xgb_device()


class ConsensusFunnelSelector(BaseSelector):
    """Production hybrid funnel: Filter pruning -> GPU embedded ranking -> Boruta verification."""

    category = "hybrid"
    default_name = "consensus_funnel"

    def __init__(self, var_threshold: float = 0.01, corr_threshold: float = 0.90,
                 embedded_top_k: int = 20, boruta_trials: int = 30, name: str | None = None,
                 random_state: int = 42) -> None:
        super().__init__(name, random_state)
        self.var_threshold, self.corr_threshold = var_threshold, corr_threshold
        self.embedded_top_k, self.boruta_trials = embedded_top_k, boruta_trials

    def _fit(self, X, y, X_val, y_val) -> None:
        stages: list[dict] = []
        # Stage 1: variance + collinearity filter
        f1 = VarianceAndCollinearityFilter(self.var_threshold, self.corr_threshold,
                                           random_state=self.random_state).fit(X, y)
        stages.append({"stage": "1_filter", "kept": len(f1.selected_), "dropped": f1.get_report().dropped_features})
        X1 = X[f1.selected_]
        # Stage 2: GPU XGBoost gain ranking, keep top-k with non-zero gain
        f2 = TreeEmbeddedSelector("xgboost", "gain", cumulative_mass=1.0,
                                  random_state=self.random_state).fit(X1, y)
        ranked = sorted(f2.scores_, key=f2.scores_.get, reverse=True)
        keep2 = [c for c in ranked[: self.embedded_top_k] if f2.scores_[c] > 0]
        stages.append({"stage": "2_embedded_gain", "kept": len(keep2),
                       "dropped": [c for c in f1.selected_ if c not in keep2]})
        X2 = X1[keep2]
        # Stage 3: Boruta shadow verification (Confirmed + Tentative survive)
        f3 = BorutaShadowSelector(self.boruta_trials, include_tentative=True,
                                  random_state=self.random_state).fit(X2, y)
        stages.append({"stage": "3_boruta", "kept": len(f3.selected_), "status": f3.status_,
                       "dropped": [c for c in keep2 if c not in f3.selected_]})
        self.selected_ = f3.selected_
        self.scores_ = {c: f3.scores_.get(c, 0.0) for c in X.columns}
        self.extras_ = {"stages": stages}
        self.device_used_ = xgb_device()
