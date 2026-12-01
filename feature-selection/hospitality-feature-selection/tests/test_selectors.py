"""Unit & leakage tests for the four selector families."""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

from src.data.generator import TRAP_NOISE, TRAP_VARIANCE, generate_hospitality_data  # noqa: E402
from src.data.preprocessor import make_splits  # noqa: E402
from src.selectors.base import BaseSelector, SelectionResult  # noqa: E402
from src.selectors.embedded_methods import (LinearPenalizedSelector, PyTorchGroupLassoSelector,  # noqa: E402
                                            TreeEmbeddedSelector)
from src.selectors.filter_methods import StatisticalFilterSelector, VarianceAndCollinearityFilter  # noqa: E402
from src.selectors.hybrid_permutation import (BorutaShadowSelector, ConsensusFunnelSelector,  # noqa: E402
                                              OOFValidationPermutationSelector)
from src.selectors.wrapper_methods import RFECVSelector, SequentialWrapperSelector  # noqa: E402


@pytest.fixture(scope="module")
def splits():
    return make_splits(generate_hospitality_data(8000, seed=7))


# ------------------------------------------------------------------ leakage
def test_splits_are_disjoint_and_stratified(splits):
    tr, va, te = set(splits.X_train.index), set(splits.X_val.index), set(splits.X_test.index)
    assert not (tr & va) and not (tr & te) and not (va & te)
    rates = [s.mean() for s in (splits.y_train, splits.y_val, splits.y_test)]
    assert max(rates) - min(rates) < 0.01


def test_preprocessor_fitted_on_train_only(splits):
    scaler = splits.preprocessor.ct.named_transformers_["num"]
    idx = list(splits.preprocessor.ct.named_transformers_["num"].feature_names_in_).index("lead_time_days")
    assert scaler.mean_[idx] == pytest.approx(splits.raw_train["lead_time_days"].mean())
    full_mean = np.concatenate([splits.raw_train["lead_time_days"], splits.raw_test["lead_time_days"]]).mean()
    assert scaler.mean_[idx] != pytest.approx(full_mean, abs=1e-9)
    assert abs(splits.X_train["lead_time_days"].mean()) < 1e-6      # train is exactly standardized
    assert abs(splits.X_test["lead_time_days"].mean()) > 1e-6       # test is not


# ------------------------------------------------------------------ filter
def test_filter_catches_zero_variance_and_collinear(splits):
    sel = VarianceAndCollinearityFilter(corr_threshold=0.90).fit(splits.X_train, splits.y_train)
    for c in TRAP_VARIANCE:
        assert c not in sel.selected_, f"{c} must be pruned"
    assert "constant_region_code" in sel.extras_["low_variance_dropped"]
    pair = {"adr_usd", "adr_with_resort_fee"}
    assert len(pair & set(sel.selected_)) == 1, "exactly one of the collinear ADR pair survives"
    assert any(p["a"] in pair and p["b"] in pair for p in sel.extras_["collinear_pairs"])


def test_filter_result_schema(splits):
    sel = StatisticalFilterSelector("anova_f", top_k=10).fit(splits.X_train, splits.y_train)
    res = sel.get_report()
    assert isinstance(res, SelectionResult) and len(res.selected_features) == 10
    assert set(res.selected_features) | set(res.dropped_features) == set(splits.feature_names)
    assert res.category == "filter" and res.device_used in {"cpu", "cuda"}


@pytest.mark.parametrize("fn", ["anova_f", "chi2", "mutual_info"])
def test_statistical_filters_rank_signal_above_constant(splits, fn):
    sel = StatisticalFilterSelector(fn, top_k=15).fit(splits.X_train, splits.y_train)
    assert "constant_region_code" not in sel.selected_


# ------------------------------------------------------------------ wrapper
def test_rfecv_returns_cv_curve_and_drops_constant(splits):
    sel = RFECVSelector("xgb", cv=3, step=4, n_estimators=40).fit(splits.X_train, splits.y_train)
    assert len(sel.extras_["cv_curve"]["mean_auc"]) == len(sel.extras_["cv_curve"]["n_features"]) > 3
    assert "constant_region_code" not in sel.selected_


def test_sequential_forward_selects_requested_count(splits):
    sel = SequentialWrapperSelector("forward", n_features=8, pool_size=15).fit(splits.X_train, splits.y_train)
    assert len(sel.selected_) == 8


# ------------------------------------------------------------------ embedded
def test_l1_zeroes_constant_feature(splits):
    sel = LinearPenalizedSelector("l1", n_cs=5).fit(splits.X_train, splits.y_train)
    assert "constant_region_code" not in sel.selected_ and len(sel.selected_) > 5


def test_tree_embedded_gain_finds_lead_time(splits):
    sel = TreeEmbeddedSelector("xgboost", "gain").fit(splits.X_train, splits.y_train)
    assert "lead_time_days" in sel.selected_


def test_group_lasso_ranks_signal_above_noise(splits):
    sel = PyTorchGroupLassoSelector(epochs=40).fit(splits.X_train, splits.y_train, splits.X_val, splits.y_val)
    norms = sel.extras_["group_norms"]
    signal = np.mean([norms[k] for k in ("deposit_type", "market_segment", "lead_time_days")])
    noise = np.mean([norms[k] for k in TRAP_NOISE + ["constant_region_code"]])
    assert signal > 3 * noise
    assert len(sel.extras_["loss_curve"]["train_loss"]) == 40


# ------------------------------------------------------------------ hybrid / permutation
def test_boruta_rejects_pure_noise(splits):
    sel = BorutaShadowSelector(n_trials=25).fit(splits.X_train, splits.y_train)
    assert sel.status_["random_uniform_noise"] == "Rejected"
    assert "random_uniform_noise" not in sel.selected_
    for c in ("random_gaussian_noise_1", "random_gaussian_noise_2", "session_hash_numeric"):
        assert sel.status_[c] != "Confirmed"
    assert sel.status_["lead_time_days"] == "Confirmed"


def test_permutation_rejects_pure_noise(splits):
    sel = OOFValidationPermutationSelector(n_splits=4, n_repeats=8).fit(splits.X_train, splits.y_train)
    for c in TRAP_NOISE:
        assert c not in sel.selected_, f"{c} should have no held-out importance"
    assert "lead_time_days" in sel.selected_


def test_consensus_funnel_is_lean_and_clean(splits):
    sel = ConsensusFunnelSelector(boruta_trials=20).fit(splits.X_train, splits.y_train)
    assert 5 <= len(sel.selected_) < len(splits.feature_names)
    for c in TRAP_NOISE + TRAP_VARIANCE:
        assert c not in sel.selected_
    assert [s["stage"] for s in sel.extras_["stages"]] == ["1_filter", "2_embedded_gain", "3_boruta"]


def test_all_selectors_inherit_base():
    for cls in (VarianceAndCollinearityFilter, StatisticalFilterSelector, RFECVSelector,
                SequentialWrapperSelector, LinearPenalizedSelector, TreeEmbeddedSelector,
                PyTorchGroupLassoSelector, OOFValidationPermutationSelector, BorutaShadowSelector,
                ConsensusFunnelSelector):
        assert issubclass(cls, BaseSelector)
