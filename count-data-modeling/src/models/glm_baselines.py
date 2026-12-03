"""Statistical count models: Poisson GLM, NB MLE, hurdle and ZINB."""
from __future__ import annotations

import warnings

import numpy as np
import statsmodels.api as sm
from scipy import optimize
from scipy.special import digamma, expit, gammaln

from src.data.features import FeatureSet
from src.models.distributions import CountDistribution, estimate_alpha

RIDGE = 1e-6


class CountModel:
    """Common interface of every model in the platform."""

    name = "base"
    device = "cpu"

    def fit(self, train: FeatureSet, val: FeatureSet | None = None) -> "CountModel":
        """Fit on ``train``; ``val`` is used by models with early stopping."""
        raise NotImplementedError

    def predict_dist(self, data: FeatureSet) -> CountDistribution:
        """Return the predictive distribution for ``data``."""
        raise NotImplementedError


def _poisson_coef(design: np.ndarray, y: np.ndarray, offset: np.ndarray) -> np.ndarray:
    return np.asarray(sm.GLM(y, design, family=sm.families.Poisson(), offset=offset).fit().params)


class PoissonGLM(CountModel):
    """Log-link Poisson regression with an exposure offset."""

    name = "poisson_glm"

    def fit(self, train: FeatureSet, val: FeatureSet | None = None) -> "PoissonGLM":
        self.coef_ = _poisson_coef(train.design, train.y, train.offset)
        return self

    def predict_dist(self, data: FeatureSet) -> CountDistribution:
        mu = np.exp(np.clip(data.design @ self.coef_ + data.offset, -20, 16))
        return CountDistribution(mu, 0.0)


class NegativeBinomialGLM(CountModel):
    """NB2 regression with dispersion estimated jointly by maximum likelihood."""

    name = "nb_glm"

    def fit(self, train: FeatureSet, val: FeatureSet | None = None) -> "NegativeBinomialGLM":
        start_coef = _poisson_coef(train.design, train.y, train.offset)
        start_mu = np.exp(train.design @ start_coef + train.offset)
        start = np.append(start_coef, estimate_alpha(train.y, start_mu))
        model = sm.NegativeBinomial(train.y, train.design, loglike_method="nb2", offset=train.offset)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # convergence is checked explicitly below
            result = model.fit(start_params=start, method="bfgs", maxiter=500, disp=0)
        params = np.asarray(result.params)
        if np.all(np.isfinite(params)) and params[-1] > 0:
            self.coef_, self.alpha_ = params[:-1], float(params[-1])
        else:  # numerical failure: fall back to Poisson means with an ML dispersion
            self.coef_, self.alpha_ = start_coef, float(start[-1])
        self.converged_ = bool(result.mle_retvals.get("converged", False))
        return self

    def predict_dist(self, data: FeatureSet) -> CountDistribution:
        mu = np.exp(np.clip(data.design @ self.coef_ + data.offset, -20, 16))
        return CountDistribution(mu, self.alpha_)


def _nb_terms(y: np.ndarray, eta: np.ndarray, alpha: float) -> tuple[np.ndarray, ...]:
    """NB2 log-likelihood, log P(0) and their derivatives wrt eta and log(alpha)."""
    mu = np.exp(eta)
    r = 1.0 / alpha
    log_frac = -np.log1p(alpha * mu)  # log(r / (r + mu))
    ll = (gammaln(y + r) - gammaln(r) - gammaln(y + 1) + r * log_frac
          + y * (np.log(alpha) + eta + log_frac))
    log_p0 = r * log_frac
    d_eta = (y - mu) / (1 + alpha * mu)
    d0_eta = -mu / (1 + alpha * mu)
    d_logalpha = -r * (digamma(y + r) - digamma(r) + log_frac + (mu - y) / (r + mu))
    d0_logalpha = -r * (log_frac + mu / (r + mu))
    return ll, log_p0, d_eta, d0_eta, d_logalpha, d0_logalpha


def _minimise(objective, start: np.ndarray, bounds: list) -> np.ndarray:
    result = optimize.minimize(objective, start, jac=True, method="L-BFGS-B", bounds=bounds,
                               options={"maxiter": 1000})
    if not np.all(np.isfinite(result.x)):
        raise RuntimeError(f"Count likelihood optimisation failed: {result.message}")
    return result.x


class HurdleModel(CountModel):
    """Logistic gate for P(Y>0) plus a zero-truncated NB for the positive counts."""

    name = "hurdle"

    def fit(self, train: FeatureSet, val: FeatureSet | None = None) -> "HurdleModel":
        gate_x = np.column_stack([train.design, train.offset])
        positive = (train.y > 0).astype(float)
        self.gate_ = None
        self.constant_gate_ = float(np.clip(positive.mean(), 1e-6, 1 - 1e-6))
        if 0.001 < positive.mean() < 0.999:
            self.gate_ = np.asarray(sm.GLM(positive, gate_x, family=sm.families.Binomial()).fit().params)

        mask = train.y > 0
        x, y, off = train.design[mask], train.y[mask], train.offset[mask]
        n = y.size

        def objective(params: np.ndarray) -> tuple[float, np.ndarray]:
            beta, alpha = params[:-1], np.exp(params[-1])
            eta = np.clip(x @ beta + off, -20, 16)
            ll, log_p0, d_eta, d0_eta, d_a, d0_a = _nb_terms(y, eta, alpha)
            p0 = np.clip(np.exp(log_p0), 0.0, 1 - 1e-10)
            odds = p0 / (1 - p0)
            value = -(ll - np.log1p(-p0)).sum() / n + RIDGE * beta @ beta
            grad_beta = -(x.T @ (d_eta + odds * d0_eta)) / n + 2 * RIDGE * beta
            grad_alpha = -(d_a + odds * d0_a).sum() / n
            return value, np.append(grad_beta, grad_alpha)

        start = np.append(_poisson_coef(x, y, off), np.log(0.3))
        params = _minimise(objective, start, [(None, None)] * x.shape[1] + [(-10.0, 3.0)])
        self.coef_, self.alpha_ = params[:-1], float(np.exp(params[-1]))
        return self

    def predict_dist(self, data: FeatureSet) -> CountDistribution:
        if self.gate_ is None:
            p_pos = np.full(len(data.offset), self.constant_gate_)
        else:
            p_pos = expit(np.column_stack([data.design, data.offset]) @ self.gate_)
        mu = np.exp(np.clip(data.design @ self.coef_ + data.offset, -20, 16))
        return CountDistribution(mu, self.alpha_, p_pos=p_pos, kind="hurdle")


class ZINBModel(CountModel):
    """Zero-inflated NB2 with a logistic inflation component."""

    name = "zinb_glm"

    def fit(self, train: FeatureSet, val: FeatureSet | None = None) -> "ZINBModel":
        x, y, off = train.design, train.y, train.offset
        gate_x = np.column_stack([x, off])
        n, k = y.size, x.shape[1]
        zero = y == 0

        def objective(params: np.ndarray) -> tuple[float, np.ndarray]:
            beta, gamma, alpha = params[:k], params[k:-1], np.exp(params[-1])
            eta = np.clip(x @ beta + off, -20, 16)
            pi = np.clip(expit(gate_x @ gamma), 1e-9, 1 - 1e-9)
            ll, log_p0, d_eta, d0_eta, d_a, d0_a = _nb_terms(y, eta, alpha)
            p0 = np.exp(log_p0)
            zero_prob = pi + (1 - pi) * p0
            weight = (1 - pi) * p0 / zero_prob
            total = np.where(zero, np.log(zero_prob), np.log1p(-pi) + ll)
            g_eta = np.where(zero, weight * d0_eta, d_eta)
            g_gate = np.where(zero, pi * (1 - pi) * (1 - p0) / zero_prob, -pi)
            g_alpha = np.where(zero, weight * d0_a, d_a)
            value = -total.sum() / n + RIDGE * params[:-1] @ params[:-1]
            grad = np.concatenate([-(x.T @ g_eta) / n, -(gate_x.T @ g_gate) / n, [-g_alpha.sum() / n]])
            grad[:-1] += 2 * RIDGE * params[:-1]
            return value, grad

        start = np.concatenate([_poisson_coef(x, y, off), np.zeros(k + 1), [np.log(0.5)]])
        bounds = [(-30.0, 30.0)] * (2 * k + 1) + [(-10.0, 3.0)]
        params = _minimise(objective, np.clip(start, -29, 29), bounds)
        self.coef_, self.gate_ = params[:k], params[k:-1]
        self.alpha_ = float(np.exp(params[-1]))
        return self

    def predict_dist(self, data: FeatureSet) -> CountDistribution:
        pi = expit(np.column_stack([data.design, data.offset]) @ self.gate_)
        mu = np.exp(np.clip(data.design @ self.coef_ + data.offset, -20, 16))
        return CountDistribution(mu, self.alpha_, pi=pi, kind="zinb")
