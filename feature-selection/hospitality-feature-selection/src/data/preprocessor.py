"""Leakage-safe splitting and preprocessing.

The train/val/test split happens FIRST on the raw frame; every transformer is then
fitted on the training partition only.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from .generator import (DEPOSIT_TYPES, LOYALTY_TIERS, MARKET_SEGMENTS, TARGET,
                        derive_features)

ORDINAL = ["loyalty_tier"]
ONEHOT = ["market_segment", "deposit_type"]
PASSTHROUGH = ["is_repeated_guest", "room_type_upgraded", "legacy_pms_flag"]  # binary: keep raw variance
RAW_FEATURES = [
    "lead_time_days", "adr_usd", "loyalty_tier", "past_stays_12m", "past_cancellations",
    "cancellation_ratio", "length_of_stay_nights", "weekend_nights_ratio",
    "booking_changes_count", "special_requests_count", "days_in_waiting_list",
    "market_segment", "deposit_type", "is_repeated_guest", "room_type_upgraded",
    "days_since_last_stay", "lifetime_spend_usd",
    "adr_with_resort_fee", "total_stay_revenue", "legacy_pms_flag", "constant_region_code",
    "session_hash_numeric", "random_uniform_noise", "random_gaussian_noise_1",
    "random_gaussian_noise_2",
]
CONTINUOUS = [c for c in RAW_FEATURES if c not in ORDINAL + ONEHOT + PASSTHROUGH]


def source_feature(encoded_name: str) -> str:
    """Map an encoded column (``market_segment__OTA_Booking``) to its raw source feature."""
    return encoded_name.split("__")[0]


def _combine_name(feature: str, category: str) -> str:
    """Picklable one-hot column namer: ``market_segment__Direct_Web``."""
    return f"{feature}__{category}"


class HospitalityPreprocessor:
    """ColumnTransformer wrapper that outputs named pandas frames."""

    def __init__(self) -> None:
        self.ct = ColumnTransformer([
            ("ord", Pipeline([("enc", OrdinalEncoder(categories=[LOYALTY_TIERS])),
                              ("sc", StandardScaler())]), ORDINAL),
            ("ohe", OneHotEncoder(categories=[MARKET_SEGMENTS, DEPOSIT_TYPES], sparse_output=False,
                                  feature_name_combiner=_combine_name), ONEHOT),
            ("num", StandardScaler(), CONTINUOUS),
            ("bin", "passthrough", PASSTHROUGH),
        ], verbose_feature_names_out=False)
        self.ct.set_output(transform="pandas")
        self.defaults_: dict[str, object] = {}
        self.feature_names_: list[str] = []

    def fit(self, raw: pd.DataFrame) -> "HospitalityPreprocessor":
        """Fit on the TRAIN partition only."""
        raw = raw[RAW_FEATURES]
        self.ct.fit(raw)
        self.feature_names_ = list(self.ct.get_feature_names_out())
        self.defaults_ = {c: float(raw[c].median()) for c in CONTINUOUS + PASSTHROUGH}
        self.defaults_.update({"loyalty_tier": "None", "market_segment": "Direct_Web",
                               "deposit_type": "No_Deposit"})
        return self

    def transform(self, raw: pd.DataFrame) -> pd.DataFrame:
        """Encode/scale raw rows into the model feature space."""
        out = self.ct.transform(raw[RAW_FEATURES])
        out.index = raw.index
        return out.astype(float)

    def complete_raw(self, partial: dict) -> pd.DataFrame:
        """Turn a partial booking payload into a full raw row (derived + default values)."""
        row = {**self.defaults_, **{k: v for k, v in partial.items() if v is not None}}
        return derive_features(pd.DataFrame([row]))


@dataclass
class DataSplits:
    """Container for the three leakage-safe partitions plus the fitted preprocessor."""
    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series
    raw_train: pd.DataFrame
    raw_val: pd.DataFrame
    raw_test: pd.DataFrame
    preprocessor: HospitalityPreprocessor
    feature_names: list[str] = field(default_factory=list)

    @property
    def groups(self) -> dict[str, list[str]]:
        """source feature -> list of encoded columns."""
        g: dict[str, list[str]] = {}
        for c in self.feature_names:
            g.setdefault(source_feature(c), []).append(c)
        return g


def make_splits(df: pd.DataFrame, val_size: float = 0.2, test_size: float = 0.2,
                seed: int = 42) -> DataSplits:
    """Stratified split FIRST, then fit the preprocessor on train only."""
    idx_trainval, idx_test = train_test_split(
        df.index, test_size=test_size, stratify=df[TARGET], random_state=seed)
    rel_val = val_size / (1 - test_size)
    idx_train, idx_val = train_test_split(
        idx_trainval, test_size=rel_val, stratify=df.loc[idx_trainval, TARGET], random_state=seed)
    raw_tr, raw_va, raw_te = df.loc[idx_train], df.loc[idx_val], df.loc[idx_test]
    pre = HospitalityPreprocessor().fit(raw_tr)
    return DataSplits(
        X_train=pre.transform(raw_tr), X_val=pre.transform(raw_va), X_test=pre.transform(raw_te),
        y_train=raw_tr[TARGET].astype(int), y_val=raw_va[TARGET].astype(int),
        y_test=raw_te[TARGET].astype(int),
        raw_train=raw_tr, raw_val=raw_va, raw_test=raw_te,
        preprocessor=pre, feature_names=pre.feature_names_,
    )
