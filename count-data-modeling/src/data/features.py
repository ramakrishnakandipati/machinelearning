"""Point-in-time feature engineering.

Training and serving share this code path: history features are looked up with
``merge_asof`` against counts observed strictly before ``as_of_date``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.data.schema import LEAD_BUCKETS, UseCase

EXPOSURE_FLOOR = 1e-3
NUMERIC_FEATURES: list[str] = [
    "dow_sin", "dow_cos", "doy_sin1", "doy_cos1", "doy_sin2", "doy_cos2", "is_weekend",
    "log_lead", "lead_decay", "velocity_7", "trend_28", "stly_ratio",
    "rate_ratio", "log_rate_ratio", "weather_precip", "is_event",
]
HISTORY_FEATURES = ["velocity_7", "trend_28", "stly_ratio"]


def log_exposure(exposure: pd.Series | np.ndarray) -> np.ndarray:
    """Return ``log(exposure)`` with exposure clipped at ``EXPOSURE_FLOOR``."""
    return np.log(np.clip(np.asarray(exposure, dtype=float), EXPOSURE_FLOOR, None))


def lead_days(df: pd.DataFrame, uc: UseCase) -> np.ndarray:
    """Forecast horizon in days between ``as_of_date`` and the service date."""
    if uc.name == "room_bookings":
        return df["days_to_arrival"].to_numpy(dtype=int)
    if uc.name == "group_cancellations":
        return df["lead_time_bucket"].map(LEAD_BUCKETS).to_numpy(dtype=int)
    return np.ones(len(df), dtype=int)


def build_history(df: pd.DataFrame, uc: UseCase) -> pd.DataFrame:
    """Reduce raw rows to the columns needed to compute history features."""
    cols = [*uc.series_cols, uc.date_col, "observed_date", uc.target_col, uc.exposure_col]
    return df[cols].copy()


def add_features(df: pd.DataFrame, history: pd.DataFrame, uc: UseCase) -> pd.DataFrame:
    """Add calendar, lead-time, history, rate and weather features.

    Args:
        df: Rows to featurise. The target column is not required.
        history: Output of :func:`build_history`.
        uc: Use case definition.

    Returns:
        A copy of ``df`` (same row order) with ``as_of_date`` and every
        column of ``NUMERIC_FEATURES``.
    """
    out = df.copy().reset_index(drop=True)
    date = pd.to_datetime(out[uc.date_col]).astype("datetime64[ns]")
    out[uc.date_col] = date
    lead = lead_days(out, uc)
    out["as_of_date"] = (date - pd.to_timedelta(lead, unit="D")).astype("datetime64[ns]")

    dow, doy = date.dt.dayofweek.to_numpy(), date.dt.dayofyear.to_numpy()
    out["dow_sin"], out["dow_cos"] = np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7)
    for k in (1, 2):
        out[f"doy_sin{k}"] = np.sin(2 * np.pi * k * doy / 365.25)
        out[f"doy_cos{k}"] = np.cos(2 * np.pi * k * doy / 365.25)
    out["is_weekend"] = (dow >= 4).astype(float)
    out["log_lead"] = np.log1p(lead)
    out["lead_decay"] = np.exp(-lead / 14.0)
    out["log_rate_ratio"] = np.log(np.clip(out["rate_ratio"].astype(float), 0.05, None))

    keys = list(uc.series_cols)
    hist = history.copy()
    for col in (uc.date_col, "observed_date"):
        hist[col] = pd.to_datetime(hist[col]).astype("datetime64[ns]")
    hist = hist.sort_values(keys + ["observed_date"]).reset_index(drop=True)
    grouped = hist.groupby(keys, sort=False)
    for window, name in ((7, "rate7"), (28, "rate28"), (180, "rate180")):
        sums = grouped[[uc.target_col, uc.exposure_col]].rolling(window, min_periods=1).sum()
        sums = sums.reset_index(level=list(range(len(keys))), drop=True).sort_index()
        hist[name] = sums[uc.target_col] / np.clip(sums[uc.exposure_col], EXPOSURE_FLOOR, None)

    left = out[keys + ["as_of_date"]].assign(_row=np.arange(len(out))).sort_values("as_of_date")
    right = hist[keys + ["observed_date", "rate7", "rate28", "rate180"]].sort_values("observed_date")
    joined = pd.merge_asof(left, right, left_on="as_of_date", right_on="observed_date",
                           by=keys, allow_exact_matches=False, direction="backward").sort_values("_row")
    base = joined["rate180"].to_numpy()
    eps = 1e-3
    out["velocity_7"] = np.nan_to_num(np.log((joined["rate7"].to_numpy() + eps) / (base + eps)))
    out["trend_28"] = np.nan_to_num(np.log((joined["rate28"].to_numpy() + eps) / (base + eps)))

    # Same-Time-Last-Year: the matching weekday 364 days ago, only if already observed.
    stly = hist[keys + [uc.date_col, "observed_date", uc.target_col, uc.exposure_col]].copy()
    stly[uc.date_col] = stly[uc.date_col] + pd.Timedelta(days=364)
    stly = stly.rename(columns={"observed_date": "stly_observed", uc.target_col: "stly_y",
                                uc.exposure_col: "stly_exp"}).drop_duplicates(keys + [uc.date_col])
    match = out[keys + [uc.date_col, "as_of_date"]].merge(stly, on=keys + [uc.date_col], how="left")
    rate = (match["stly_y"] / np.clip(match["stly_exp"], EXPOSURE_FLOOR, None)).to_numpy()
    # Compare last year's rate with the series norm; damped so single zero counts stay bounded.
    known = (match["stly_observed"] < match["as_of_date"]).to_numpy() & ~np.isnan(base)
    damp = np.where(np.isnan(base), 1.0, base) + eps
    ratio = np.nan_to_num((rate + damp) / (2 * damp), nan=1.0)
    out["stly_ratio"] = np.clip(np.where(known, ratio, 1.0), 0.0, 5.0)

    # Explicit overrides supplied by an API caller win over history.
    for col in HISTORY_FEATURES:
        override = f"override_{col}"
        if override in out.columns:
            out[col] = out[override].astype(float).fillna(out[col])
    return out


@dataclass
class FeatureSet:
    """Model-ready arrays for one split."""

    x_num: np.ndarray       # standardised numeric features
    x_cat: np.ndarray       # integer category codes (0 = unknown)
    offset: np.ndarray      # log(exposure)
    y: np.ndarray | None    # observed counts
    design: np.ndarray      # GLM design: intercept, numeric, one-hot (first level dropped)


class FeatureBuilder:
    """Fits encoders and scaling on training rows and produces ``FeatureSet`` objects."""

    def __init__(self, uc: UseCase) -> None:
        self.uc = uc
        self.numeric = list(NUMERIC_FEATURES)
        self.levels: dict[str, list[str]] = {}
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None
        self.keep: np.ndarray | None = None

    @property
    def cardinalities(self) -> list[int]:
        """Number of codes per categorical column, including the unknown code."""
        return [len(self.levels[c]) + 1 for c in self.uc.categorical_cols]

    def fit(self, train: pd.DataFrame) -> "FeatureBuilder":
        """Learn category levels, scaling and which numeric columns are usable."""
        for col in self.uc.categorical_cols:
            self.levels[col] = sorted(train[col].astype(str).unique())
        values = train[self.numeric].to_numpy(dtype=float)
        self.mean, std = values.mean(axis=0), values.std(axis=0)
        self.std = np.where(std > 1e-8, std, 1.0)
        # The GLM design must have full rank. Greedily keep columns that add information,
        # dummies first, because lead terms duplicate the lead-bucket dummies.
        x_num, _, onehot = self._encode(train)
        candidates = np.column_stack([onehot, x_num])
        keep = np.zeros(candidates.shape[1], dtype=bool)
        basis = np.ones((len(train), 1))
        for j in range(candidates.shape[1]):
            column = candidates[:, j]
            coef = np.linalg.lstsq(basis, column, rcond=None)[0]
            if np.sqrt(np.mean((column - basis @ coef) ** 2)) > 1e-3:
                keep[j] = True
                basis = np.column_stack([basis, column])
        self.keep = keep
        return self

    def _encode(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return standardised numerics, category codes and drop-first dummies."""
        x_num = (df[self.numeric].to_numpy(dtype=float) - self.mean) / self.std
        codes, dummies = [], []
        for col in self.uc.categorical_cols:
            index = {v: i + 1 for i, v in enumerate(self.levels[col])}
            code = df[col].astype(str).map(index).fillna(0).to_numpy(dtype=int)
            codes.append(code)
            dummies.extend((code == i + 1).astype(float) for i in range(1, len(self.levels[col])))
        onehot = np.column_stack(dummies) if dummies else np.empty((len(df), 0))
        return x_num, np.column_stack(codes), onehot

    def transform(self, df: pd.DataFrame) -> FeatureSet:
        """Convert featurised rows to arrays.

        Raises:
            RuntimeError: If the builder has not been fitted.
        """
        if self.mean is None or self.keep is None:
            raise RuntimeError("FeatureBuilder.fit must be called before transform.")
        x_num, codes, onehot = self._encode(df)
        candidates = np.column_stack([onehot, x_num])
        design = np.column_stack([np.ones(len(df)), candidates[:, self.keep]])
        target = df[self.uc.target_col].to_numpy(dtype=float) if self.uc.target_col in df else None
        return FeatureSet(x_num.astype(np.float32), codes,
                          log_exposure(df[self.uc.exposure_col]), target, design)
