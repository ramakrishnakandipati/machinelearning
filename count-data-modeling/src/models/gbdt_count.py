"""Gradient boosted count models with exposure offsets (XGBoost and LightGBM)."""
from __future__ import annotations

import logging
from typing import Any

import lightgbm as lgb
import numpy as np
import xgboost as xgb
from scipy.special import gammaln

from src.data.features import FeatureSet
from src.models.distributions import CountDistribution, estimate_alpha
from src.models.glm_baselines import CountModel
from src.utils.device import use_cuda

LOG = logging.getLogger("hcm.gbdt")
HESSIAN_FLOOR = 1e-6


def nb_grad_hess(margin: np.ndarray, y: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """Gradient and hessian of the NB2 negative log-likelihood wrt the log mean."""
    mu = np.exp(np.clip(margin, -20, 16))
    denom = 1.0 + alpha * mu
    grad = (mu - y) / denom
    hess = np.maximum(mu * (1.0 + alpha * y) / denom**2, HESSIAN_FLOOR)
    return grad, hess


def nb_nll(margin: np.ndarray, y: np.ndarray, alpha: float) -> float:
    """Mean NB2 negative log-likelihood for log-mean predictions."""
    mu = np.exp(np.clip(margin, -20, 16))
    r = 1.0 / alpha
    ll = (gammaln(y + r) - gammaln(r) - gammaln(y + 1)
          + r * np.log(r / (r + mu)) + y * np.log(mu / (r + mu)))
    return float(-ll.mean())


def _matrix(data: FeatureSet) -> np.ndarray:
    return np.column_stack([data.x_num, data.x_cat]).astype(np.float32)


def _intercept(train: FeatureSet) -> float:
    """Global log rate, so boosting starts from the exposure-weighted average."""
    return float(np.log(max(train.y.sum(), 1.0) / np.exp(train.offset).sum()))


class XGBCountModel(CountModel):
    """XGBoost with ``count:poisson`` or a custom NB2 objective on the GPU."""

    def __init__(self, objective: str, cfg: dict[str, Any], seed: int = 42) -> None:
        if objective not in ("poisson", "nb"):
            raise ValueError("objective must be 'poisson' or 'nb'.")
        self.objective = objective
        self.name = "xgb_nb_gpu" if objective == "nb" else "xgb_poisson"
        self.cfg = cfg
        self.seed = seed
        self.device = "cuda" if use_cuda() else "cpu"
        self.alpha_ = 0.0

    def _dmatrix(self, data: FeatureSet, label: bool = True) -> xgb.DMatrix:
        return xgb.DMatrix(_matrix(data), label=data.y if label else None,
                           base_margin=data.offset + self.intercept_)

    def _train(self, params: dict[str, Any], dtrain: xgb.DMatrix, dval: xgb.DMatrix | None,
               **kwargs: Any) -> xgb.Booster:
        evals = [(dval, "val")] if dval is not None else []
        return xgb.train(
            params, dtrain, num_boost_round=self.cfg["num_boost_round"], evals=evals,
            early_stopping_rounds=self.cfg["early_stopping_rounds"] if evals else None,
            verbose_eval=False, **kwargs,
        )

    def fit(self, train: FeatureSet, val: FeatureSet | None = None) -> "XGBCountModel":
        self.intercept_ = _intercept(train)
        dtrain = self._dmatrix(train)
        dval = self._dmatrix(val) if val is not None else None
        params = {**self.cfg["params"], "tree_method": "hist", "device": self.device, "seed": self.seed}
        poisson = self._train({**params, "objective": "count:poisson"}, dtrain, dval)
        if self.objective == "poisson":
            self.booster_ = poisson
        else:
            # Dispersion comes from a first Poisson pass; the NB objective then holds it fixed.
            alpha = estimate_alpha(train.y, np.exp(self._margin(poisson, train)))

            def objective(margin: np.ndarray, matrix: xgb.DMatrix) -> tuple[np.ndarray, np.ndarray]:
                return nb_grad_hess(margin, matrix.get_label(), alpha)

            def metric(margin: np.ndarray, matrix: xgb.DMatrix) -> tuple[str, float]:
                return "nb_nll", nb_nll(margin, matrix.get_label(), alpha)

            params.pop("max_delta_step", None)
            self.booster_ = self._train({**params, "disable_default_eval_metric": 1, "base_score": 0.0},
                                        dtrain, dval, obj=objective, custom_metric=metric)
            self.alpha_ = estimate_alpha(train.y, np.exp(self._margin(self.booster_, train)))
        return self

    def _margin(self, booster: xgb.Booster, data: FeatureSet) -> np.ndarray:
        best = getattr(booster, "best_iteration", None) if booster.attr("best_iteration") else None
        rounds = (0, best + 1) if best is not None else (0, 0)
        return booster.predict(self._dmatrix(data, label=False), output_margin=True, iteration_range=rounds)

    def predict_dist(self, data: FeatureSet) -> CountDistribution:
        if self.device == "cuda" and not use_cuda():
            self.device = "cpu"
            self.booster_.set_param({"device": "cpu"})
        return CountDistribution(np.exp(np.clip(self._margin(self.booster_, data), -20, 16)), self.alpha_)


class LightGBMPoissonModel(CountModel):
    """LightGBM Poisson with ``init_score`` offset; GPU if the build supports it."""

    name = "lgbm_poisson"

    def __init__(self, cfg: dict[str, Any], seed: int = 42) -> None:
        self.cfg = cfg
        self.seed = seed

    def fit(self, train: FeatureSet, val: FeatureSet | None = None) -> "LightGBMPoissonModel":
        self.intercept_ = _intercept(train)
        categorical = [train.x_num.shape[1] + i for i in range(train.x_cat.shape[1])]

        def run(device: str) -> lgb.Booster:
            dtrain = lgb.Dataset(_matrix(train), label=train.y, init_score=train.offset + self.intercept_,
                                 categorical_feature=categorical, free_raw_data=False)
            valid, callbacks = [], []
            if val is not None:
                valid = [lgb.Dataset(_matrix(val), label=val.y, init_score=val.offset + self.intercept_,
                                     reference=dtrain)]
                callbacks = [lgb.early_stopping(self.cfg["early_stopping_rounds"], verbose=False)]
            params = {**self.cfg["params"], "objective": "poisson", "metric": "poisson",
                      "device": device, "seed": self.seed, "verbosity": -1}
            return lgb.train(params, dtrain, num_boost_round=self.cfg["num_boost_round"],
                             valid_sets=valid, callbacks=callbacks)

        self.device = "gpu" if use_cuda() else "cpu"
        try:
            self.booster_ = run(self.device)
        except lgb.basic.LightGBMError as exc:
            LOG.warning("LightGBM GPU unavailable (%s); falling back to CPU.", exc)
            self.device = "cpu"
            self.booster_ = run("cpu")
        return self

    def predict_dist(self, data: FeatureSet) -> CountDistribution:
        raw = self.booster_.predict(_matrix(data), raw_score=True)
        margin = raw + data.offset + self.intercept_
        return CountDistribution(np.exp(np.clip(margin, -20, 16)), 0.0)
