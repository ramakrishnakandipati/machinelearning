"""Dispersion and zero-inflation diagnostics that run before model fitting."""
from __future__ import annotations

from typing import Any

import numpy as np
import statsmodels.api as sm
from scipy import stats

OVERDISPERSION_PHI = 1.2
ZERO_EXCESS = 0.10
ZERO_SHARE = 0.20


def diagnose(y: np.ndarray, exposure: np.ndarray | None = None,
             design: np.ndarray | None = None) -> dict[str, Any]:
    """Diagnose a count sample and recommend a model family.

    Args:
        y: Non-negative integer counts.
        exposure: Optional exposure per row (defaults to 1).
        design: Optional GLM design matrix with intercept for conditional tests.

    Returns:
        Dispersion, Cameron-Trivedi and zero-inflation statistics plus the
        recommended family.

    Raises:
        ValueError: On too few, negative or non-integer counts or bad exposure.
    """
    y = np.asarray(y, dtype=float)
    if y.size < 10:
        raise ValueError("At least 10 observations are required.")
    if np.any(~np.isfinite(y)) or np.any(y < 0) or np.any(y != np.round(y)):
        raise ValueError("Counts must be finite non-negative integers.")
    exposure = np.ones_like(y) if exposure is None else np.asarray(exposure, dtype=float)
    if exposure.shape != y.shape or np.any(~np.isfinite(exposure)) or np.any(exposure <= 0):
        raise ValueError("Exposure must be positive and match the number of counts.")

    mean, var = float(y.mean()), float(y.var(ddof=1))
    design = np.ones((y.size, 1)) if design is None else design
    mu = exposure * y.sum() / exposure.sum()
    if mean > 0 and design.shape[1] > 1:
        try:
            mu = sm.GLM(y, design, family=sm.families.Poisson(), offset=np.log(exposure)).fit().mu
        except (ValueError, np.linalg.LinAlgError):
            pass  # keep the exposure-only mean
    mu = np.clip(mu, 1e-9, None)
    df_resid = max(y.size - design.shape[1], 1)
    phi = float(np.sum((y - mu) ** 2 / mu) / df_resid)

    # Cameron-Trivedi auxiliary regression: ((y-mu)^2 - y)/mu = alpha * mu + e
    aux = ((y - mu) ** 2 - y) / mu
    ct = sm.OLS(aux, mu.reshape(-1, 1)).fit(cov_type="HC1")
    ct_alpha, ct_t = float(ct.params[0]), float(np.nan_to_num(ct.tvalues[0]))
    ct_p = float(stats.norm.sf(ct_t))

    zeros = float(np.mean(y == 0))
    poisson_zero = float(np.exp(-mean))
    conditional_zero = float(np.mean(np.exp(-mu)))
    # Zeros a fitted negative binomial would produce, reported so that readers can tell
    # structural zeros apart from zeros explained by overdispersion alone.
    alpha_hat = max(ct_alpha, 1e-6)
    nb_zero = float(np.mean(np.power(1.0 + alpha_hat * mu, -1.0 / alpha_hat)))
    se = np.sqrt(max(conditional_zero * (1 - conditional_zero), 1e-12) / y.size)
    zero_z = float((zeros - conditional_zero) / se)
    zero_inflated = zeros >= ZERO_SHARE and zeros - conditional_zero >= ZERO_EXCESS

    if zero_inflated:
        family, reason = "Hurdle / ZINB", "Observed zeros far exceed the Poisson expectation."
    elif phi > OVERDISPERSION_PHI and ct_p < 0.05:
        family, reason = "Negative Binomial / Deep NB", "Variance exceeds the Poisson mean."
    else:
        family, reason = "Poisson", "Conditional variance is close to the mean."

    return {
        "n": int(y.size), "mean": mean, "variance": var,
        "variance_mean_ratio": var / mean if mean > 0 else 0.0,
        "pearson_dispersion_phi": phi, "df_resid": int(df_resid),
        "cameron_trivedi": {"alpha": ct_alpha, "t_stat": ct_t, "p_value": ct_p},
        "zero_inflation": {
            "observed_zero_share": zeros, "poisson_zero_share": poisson_zero,
            "conditional_poisson_zero_share": conditional_zero, "nb_zero_share": nb_zero,
            "excess": zeros - conditional_zero, "z_score": zero_z, "is_zero_inflated": bool(zero_inflated),
        },
        "recommended_family": family, "reason": reason,
    }
