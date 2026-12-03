"""Predictive count distributions shared by training, evaluation and serving.

The base component is NB2(mu, alpha) with ``Var = mu + alpha * mu^2``; ``alpha = 0``
is Poisson. It can be zero-inflated (extra point mass ``pi`` at zero) or used as
the zero-truncated second stage of a hurdle model.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import optimize, stats

ALPHA_MIN = 1e-7


@dataclass
class CountDistribution:
    """Row-wise predictive distribution.

    Attributes:
        mu: Mean of the base Poisson/NB component.
        alpha: Dispersion of the base component (0 for Poisson).
        pi: Zero-inflation probability (``kind='zinb'``).
        p_pos: Probability of a positive count (``kind='hurdle'``).
        kind: ``'nb'``, ``'zinb'`` or ``'hurdle'``.
    """

    mu: np.ndarray
    alpha: np.ndarray
    pi: np.ndarray | None = None
    p_pos: np.ndarray | None = None
    kind: str = "nb"

    def __post_init__(self) -> None:
        self.mu = np.clip(np.atleast_1d(np.asarray(self.mu, dtype=float)), 1e-8, 1e7)
        self.alpha = np.broadcast_to(np.asarray(self.alpha, dtype=float), self.mu.shape).copy()
        for name in ("pi", "p_pos"):
            value = getattr(self, name)
            if value is not None:
                value = np.broadcast_to(np.asarray(value, dtype=float), self.mu.shape)
                setattr(self, name, np.clip(value, 0.0, 1.0 - 1e-9))

    # ---- base component -------------------------------------------------
    def _base(self, method: str, x: np.ndarray, mu: np.ndarray, alpha: np.ndarray) -> np.ndarray:
        poisson = alpha < ALPHA_MIN
        r = 1.0 / np.maximum(alpha, ALPHA_MIN)
        p = r / (r + mu)
        nb_value = getattr(stats.nbinom, method)(x, r, p)
        if not np.any(poisson):
            return nb_value
        return np.where(poisson, getattr(stats.poisson, method)(x, mu), nb_value)

    # ---- moments --------------------------------------------------------
    @property
    def mean(self) -> np.ndarray:
        """Predictive expected count."""
        if self.kind == "zinb":
            return (1 - self.pi) * self.mu
        if self.kind == "hurdle":
            return self.p_pos * self.mu / self._positive_mass()
        return self.mu

    @property
    def variance(self) -> np.ndarray:
        """Predictive variance."""
        base_var = self.mu + self.alpha * self.mu**2
        if self.kind == "zinb":
            return (1 - self.pi) * (base_var + self.mu**2) - self.mean**2
        if self.kind == "hurdle":
            second = self.p_pos * (base_var + self.mu**2) / self._positive_mass()
            return np.maximum(second - self.mean**2, 0.0)
        return base_var

    def _positive_mass(self) -> np.ndarray:
        return np.clip(1.0 - self._base("pmf", 0, self.mu, self.alpha), 1e-12, 1.0)

    @property
    def p_zero(self) -> np.ndarray:
        """Predictive probability of a zero count."""
        return self.pmf(np.zeros_like(self.mu))

    # ---- probabilities --------------------------------------------------
    def logpmf(self, y: np.ndarray) -> np.ndarray:
        """Log probability of ``y`` (one value per row)."""
        y = np.asarray(y, dtype=float)
        base = self._base("logpmf", y, self.mu, self.alpha)
        if self.kind == "zinb":
            zero = np.log(self.pi + (1 - self.pi) * np.exp(base))
            return np.where(y == 0, zero, np.log1p(-self.pi) + base)
        if self.kind == "hurdle":
            positive = np.log(np.maximum(self.p_pos, 1e-12)) + base - np.log(self._positive_mass())
            return np.where(y == 0, np.log1p(-self.p_pos), positive)
        return base

    def pmf(self, y: np.ndarray) -> np.ndarray:
        """Probability of ``y``."""
        return np.exp(self.logpmf(y))

    def cdf(self, y: np.ndarray) -> np.ndarray:
        """P(Y <= y)."""
        y = np.asarray(y, dtype=float)
        base = self._base("cdf", y, self.mu, self.alpha)
        if self.kind == "zinb":
            value = self.pi + (1 - self.pi) * base
        elif self.kind == "hurdle":
            zero = self._base("pmf", 0, self.mu, self.alpha)
            value = (1 - self.p_pos) + self.p_pos * (base - zero) / self._positive_mass()
        else:
            value = base
        return np.where(y < 0, 0.0, np.clip(value, 0.0, 1.0))

    def quantile(self, q: float) -> np.ndarray:
        """Smallest count ``k`` with ``P(Y <= k) >= q``."""
        target = np.full_like(self.mu, q)
        point_mass = np.zeros_like(self.mu)
        if self.kind == "zinb":
            target = (q - self.pi) / (1 - self.pi)
            point_mass = self.pi + (1 - self.pi) * self._base("pmf", 0, self.mu, self.alpha)
        elif self.kind == "hurdle":
            zero = self._base("pmf", 0, self.mu, self.alpha)
            target = zero + (q - (1 - self.p_pos)) / np.maximum(self.p_pos, 1e-12) * (1 - zero)
            point_mass = 1 - self.p_pos
        result = self._base("ppf", np.clip(target - 1e-10, 0.0, 1 - 1e-12), self.mu, self.alpha)
        result = np.maximum(np.nan_to_num(result), 0.0)
        if self.kind == "hurdle":
            result = np.maximum(result, 1.0)
        if self.kind != "nb":
            result = np.where(q <= point_mass + 1e-10, 0.0, result)
        return result.astype(int)

    def subset(self, index: np.ndarray | slice) -> "CountDistribution":
        """Return the distribution of the selected rows (mask, indices or slice)."""
        pick = lambda a: None if a is None else np.array(a[index])  # noqa: E731
        return CountDistribution(pick(self.mu), pick(self.alpha), pick(self.pi), pick(self.p_pos), self.kind)

    def pmf_grid(self, upper: int) -> np.ndarray:
        """PMF over ``0..upper`` for a single-row distribution."""
        if self.mu.size != 1:
            raise ValueError("pmf_grid expects a single-row distribution.")
        k = np.arange(upper + 1)
        expand = lambda a: None if a is None else np.repeat(a, k.size)  # noqa: E731
        repeated = CountDistribution(expand(self.mu), expand(self.alpha), expand(self.pi),
                                     expand(self.p_pos), self.kind)
        return repeated.pmf(k)


def estimate_alpha(y: np.ndarray, mu: np.ndarray) -> float:
    """Maximum-likelihood NB2 dispersion for fixed means."""
    y, mu = np.asarray(y, dtype=float), np.clip(np.asarray(mu, dtype=float), 1e-8, None)

    def negative_ll(log_alpha: float) -> float:
        r = np.exp(-log_alpha)
        return float(-np.sum(stats.nbinom.logpmf(y, r, r / (r + mu))))

    result = optimize.minimize_scalar(negative_ll, bounds=(-12.0, 4.0), method="bounded")
    return float(np.exp(result.x))
