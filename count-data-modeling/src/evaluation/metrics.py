"""Point and probabilistic metrics for count forecasts."""
from __future__ import annotations

import numpy as np

from src.models.distributions import CountDistribution


def mean_poisson_deviance(y: np.ndarray, mu: np.ndarray) -> float:
    """Mean Poisson deviance of predicted means."""
    y = np.asarray(y, dtype=float)
    mu = np.clip(np.asarray(mu, dtype=float), 1e-8, None)
    term = np.where(y > 0, y * np.log(np.where(y > 0, y, 1.0) / mu), 0.0)
    return float(2.0 * np.mean(term - (y - mu)))


def deviance_residuals(y: np.ndarray, mu: np.ndarray) -> np.ndarray:
    """Signed square-root Poisson deviance residuals."""
    y = np.asarray(y, dtype=float)
    mu = np.clip(np.asarray(mu, dtype=float), 1e-8, None)
    term = np.where(y > 0, y * np.log(np.where(y > 0, y, 1.0) / mu), 0.0)
    return np.sign(y - mu) * np.sqrt(np.maximum(2.0 * (term - (y - mu)), 0.0))


def wmape(y: np.ndarray, mu: np.ndarray) -> float:
    """Weighted MAPE: total absolute error over total actuals."""
    total = float(np.sum(np.abs(y)))
    return float(np.sum(np.abs(y - mu)) / total) if total > 0 else float("nan")


def randomized_pit(y: np.ndarray, dist: CountDistribution, seed: int = 0) -> np.ndarray:
    """Randomised probability integral transform for discrete outcomes."""
    y = np.asarray(y, dtype=float)
    lower, upper = dist.cdf(y - 1), dist.cdf(y)
    return lower + np.random.default_rng(seed).random(y.size) * (upper - lower)


def evaluate(y: np.ndarray, dist: CountDistribution) -> dict[str, float]:
    """All leaderboard metrics for one split.

    ``nb_log_likelihood`` is the mean log probability under the model's own
    predictive distribution (Poisson, NB, hurdle or ZINB), so higher is better.
    """
    y = np.asarray(y, dtype=float)
    mean = dist.mean
    pit = randomized_pit(y, dist)
    hist = np.histogram(pit, bins=10, range=(0, 1))[0] / max(y.size, 1)
    result = {
        "n": int(y.size),
        "poisson_deviance": mean_poisson_deviance(y, mean),
        "nb_log_likelihood": float(np.mean(np.clip(dist.logpmf(y), -1e4, 0.0))),
        "wmape": wmape(y, mean),
        "mae": float(np.mean(np.abs(y - mean))),
        "rmse": float(np.sqrt(np.mean((y - mean) ** 2))),
        "pit_deviation": float(np.mean(np.abs(hist - 0.1))),
    }
    for level, low, high in ((80, 0.10, 0.90), (95, 0.025, 0.975)):
        inside = (y >= dist.quantile(low)) & (y <= dist.quantile(high))
        result[f"coverage_{level}"] = float(np.mean(inside))
    return result
