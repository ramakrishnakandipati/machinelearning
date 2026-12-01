"""Realistic hospitality booking & loyalty dataset generator.

Target: ``is_canceled``. The generator plants *true drivers* (including a non-linear
lead-time x deposit-type interaction) and *deliberate traps* that good feature
selectors must prune: collinear duplicates, zero/near-zero variance flags and
high-cardinality continuous noise.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TARGET = "is_canceled"
LOYALTY_TIERS = ["None", "Silver", "Gold", "Platinum", "Titanium"]
MARKET_SEGMENTS = ["Direct_Web", "Mobile_App", "OTA_Expedia", "OTA_Booking", "Corporate", "Group"]
DEPOSIT_TYPES = ["No_Deposit", "Non_Refundable", "Partial_Deposit"]

TRUE_DRIVERS = [
    "lead_time_days", "adr_usd", "loyalty_tier", "past_stays_12m", "past_cancellations",
    "cancellation_ratio", "length_of_stay_nights", "weekend_nights_ratio",
    "booking_changes_count", "special_requests_count", "days_in_waiting_list",
    "market_segment", "deposit_type", "is_repeated_guest", "room_type_upgraded",
]
TRAP_COLLINEAR = ["adr_with_resort_fee", "total_stay_revenue"]
TRAP_VARIANCE = ["legacy_pms_flag", "constant_region_code"]
TRAP_NOISE = ["session_hash_numeric", "random_uniform_noise", "random_gaussian_noise_1",
              "random_gaussian_noise_2"]
RFM_COLS = ["days_since_last_stay", "lifetime_spend_usd"]

SEGMENT_EFFECT = {"Direct_Web": -0.2, "Mobile_App": 0.0, "OTA_Expedia": 0.5,
                  "OTA_Booking": 0.7, "Corporate": -0.5, "Group": 0.3}
DEPOSIT_LEAD_COEF = {"No_Deposit": 0.35, "Partial_Deposit": 0.10, "Non_Refundable": 0.90}
TIER_EFFECT = {"None": 0.3, "Silver": 0.0, "Gold": -0.3, "Platinum": -0.5, "Titanium": -0.8}
SEGMENT_ADR_MULT = {"Direct_Web": 1.0, "Mobile_App": 0.97, "OTA_Expedia": 1.05,
                    "OTA_Booking": 1.03, "Corporate": 0.9, "Group": 0.8}


def derive_features(df: pd.DataFrame) -> pd.DataFrame:
    """(Re)compute deterministic derived columns from base columns (used at inference)."""
    out = df.copy()
    denom = (out["past_stays_12m"] + out["past_cancellations"]).clip(lower=1)
    out["cancellation_ratio"] = out["past_cancellations"] / denom
    out["adr_with_resort_fee"] = out["adr_usd"] * 1.03 + 22.0
    out["total_stay_revenue"] = out["adr_usd"] * out["length_of_stay_nights"]
    return out


def _logit(df: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    lead = df["lead_time_days"].to_numpy()
    dep = df["deposit_type"].map(DEPOSIT_LEAD_COEF).to_numpy()
    nonref = (df["deposit_type"] == "Non_Refundable").to_numpy()
    z = dep * np.log1p(lead / 30.0)                       # deposit-modulated lead-time effect
    z = z + 1.0 * (nonref & (lead > 150))                 # threshold interaction
    z = z + 2.0 * (np.log(df["adr_usd"].to_numpy()) - np.log(110.0))
    z = z + df["loyalty_tier"].map(TIER_EFFECT).to_numpy()
    z = z - 0.12 * df["past_stays_12m"].to_numpy() + 0.45 * df["past_cancellations"].to_numpy()
    z = z + 1.5 * df["cancellation_ratio"].to_numpy()
    z = z + 0.05 * (df["length_of_stay_nights"].to_numpy() - 3)
    z = z - 0.4 * (df["weekend_nights_ratio"].to_numpy() - 0.3)
    z = z - 0.35 * df["booking_changes_count"].to_numpy() - 0.30 * df["special_requests_count"].to_numpy()
    z = z + 0.02 * df["days_in_waiting_list"].to_numpy()
    z = z + df["market_segment"].map(SEGMENT_EFFECT).to_numpy()
    z = z - 0.6 * df["is_repeated_guest"].to_numpy() - 0.3 * df["room_type_upgraded"].to_numpy()
    z = z - 0.0006 * df["days_since_last_stay"].clip(upper=730).to_numpy()
    return z + rng.normal(0, 0.5, len(df))


def _calibrate_intercept(z: np.ndarray, target_rate: float) -> float:
    lo, hi = -15.0, 15.0
    for _ in range(60):
        mid = (lo + hi) / 2
        rate = float(np.mean(1 / (1 + np.exp(-(z + mid)))))
        lo, hi = (mid, hi) if rate < target_rate else (lo, mid)
    return (lo + hi) / 2


def generate_hospitality_data(n_samples: int = 15000, seed: int = 42,
                              target_rate: float = 0.36) -> pd.DataFrame:
    """Generate ``n_samples`` booking records with the traps described in the module doc."""
    rng = np.random.default_rng(seed)
    n = n_samples

    tier_idx = rng.choice(5, size=n, p=[0.55, 0.20, 0.13, 0.08, 0.04])
    loyalty = np.array(LOYALTY_TIERS)[tier_idx]
    segment = rng.choice(MARKET_SEGMENTS, size=n, p=[0.22, 0.14, 0.2, 0.2, 0.14, 0.10])
    deposit = rng.choice(DEPOSIT_TYPES, size=n, p=[0.68, 0.22, 0.10])

    past_stays = rng.poisson(0.4 + tier_idx * 1.1)
    past_canc = rng.poisson(0.12 + 0.05 * tier_idx + 0.1 * (segment == "OTA_Booking"))
    nights = np.clip(1 + rng.poisson(2.2, n), 1, 14)
    adr = np.clip(rng.lognormal(4.65 + 0.06 * tier_idx, 0.30, n)
                  * np.array([SEGMENT_ADR_MULT[s] for s in segment]), 40, 600)

    df = pd.DataFrame({
        "lead_time_days": np.clip(rng.exponential(70, n), 0, 400).round(0),
        "adr_usd": adr.round(2),
        "loyalty_tier": loyalty,
        "past_stays_12m": past_stays,
        "past_cancellations": past_canc,
        "length_of_stay_nights": nights,
        "weekend_nights_ratio": rng.beta(2, 4, n).round(3),
        "booking_changes_count": rng.poisson(0.4, n),
        "special_requests_count": np.clip(rng.poisson(0.9, n), 0, 5),
        "days_in_waiting_list": np.where(rng.random(n) < 0.10, rng.exponential(25, n), 0).round(0),
        "market_segment": segment,
        "deposit_type": deposit,
        "is_repeated_guest": (past_stays > 0).astype(int),
        "room_type_upgraded": (rng.random(n) < 0.10 + 0.05 * tier_idx).astype(int),
    })
    df["cancellation_ratio"] = (past_canc / np.clip(past_stays + past_canc, 1, None)).round(4)
    # RFM aggregations (recency / monetary; frequency is past_stays_12m)
    df["days_since_last_stay"] = np.where(past_stays > 0, rng.integers(10, 365, n), 730)
    df["lifetime_spend_usd"] = (past_stays * adr * nights * rng.uniform(0.8, 1.2, n)).round(2)

    z = _logit(df, rng)
    z = z + _calibrate_intercept(z, target_rate)
    df[TARGET] = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)

    # ---- deliberate traps -------------------------------------------------
    df["adr_with_resort_fee"] = (adr * 1.03 + 22.0 + rng.normal(0, 6.0, n)).round(2)   # rho ~ 0.99
    df["total_stay_revenue"] = (adr * nights).round(2)                                  # adr * LOS
    df["legacy_pms_flag"] = (rng.random(n) < 0.001).astype(int)                         # 99.9% zeros
    df["constant_region_code"] = 7                                                      # constant
    df["session_hash_numeric"] = rng.integers(1, 10 ** 9, n).astype(float)              # unique ids
    df["random_uniform_noise"] = rng.random(n)
    df["random_gaussian_noise_1"] = rng.normal(0, 1, n)
    df["random_gaussian_noise_2"] = rng.normal(5, 3, n)
    return df
