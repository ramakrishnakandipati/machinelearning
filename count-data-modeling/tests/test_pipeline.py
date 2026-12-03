"""Unit and integration tests for data, features, models and the API."""
from __future__ import annotations

import json
import sys
import threading
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from api.app import create_app  # noqa: E402
from src.data.diagnostics import diagnose  # noqa: E402
from src.data.features import (HISTORY_FEATURES, FeatureBuilder, add_features,  # noqa: E402
                               build_history, log_exposure)
from src.data.schema import USE_CASES  # noqa: E402
from src.data.synthetic_generator import generate_all  # noqa: E402
from src.inference import API_MODELS, ModelRegistry  # noqa: E402
from src.models.deep_count_net import DeepNBNet, nb_nll_loss, zinb_nll_loss  # noqa: E402
from src.models.distributions import CountDistribution  # noqa: E402
from src.models.gbdt_count import nb_grad_hess  # noqa: E402
from src.models.trainer import quick_config, train_all  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.utils.device import use_cuda  # noqa: E402

RECORDS = {
    "room_bookings": {"property_id": "PROP_1", "stay_date": "2024-11-01", "days_to_arrival": 7,
                      "market_segment": "transient"},
    "walkin_covers": {"outlet_id": "OUTLET_2", "service_date": "2024-11-01", "meal_period": "dinner"},
    "group_cancellations": {"property_id": "PROP_3", "stay_date": "2024-11-01", "lead_time_bucket": "8-30"},
}


@pytest.fixture(scope="session")
def cfg(tmp_path_factory):
    config = quick_config(load_config())
    config["output_dir"] = tmp_path_factory.mktemp("output")
    return config


@pytest.fixture(scope="session")
def datasets(cfg):
    return generate_all(cfg)


@pytest.fixture(scope="session")
def trained(cfg):
    return train_all(cfg)


@pytest.fixture(scope="session")
def client(cfg, trained):
    return create_app(cfg["output_dir"]).test_client()


# ---------------------------------------------------------------- data
def test_generator_full_size_and_validity():
    data = generate_all(load_config())
    assert sum(len(df) for df in data.values()) >= 50_000
    for name, df in data.items():
        uc = USE_CASES[name]
        assert (df[uc.target_col] >= 0).all()
        assert (df[uc.exposure_col] > 0).all()
        assert not df.isna().any().any()
    assert data["room_bookings"]["is_sold_out"].sum() > 0
    assert (data["group_cancellations"]["cancellations"] == 0).mean() > 0.4


def test_generator_is_deterministic(cfg, datasets):
    again = generate_all(cfg)
    for name in datasets:
        pd.testing.assert_frame_equal(datasets[name], again[name])


def test_exposure_offset_is_clipped():
    np.testing.assert_allclose(log_exposure(np.array([0.0, 1.0, 10.0])), np.log([1e-3, 1.0, 10.0]))


@pytest.mark.parametrize("name", list(USE_CASES))
def test_no_leakage_from_counts_observed_after_as_of_date(name, datasets):
    uc, df = USE_CASES[name], datasets[name]
    cutoff = df["observed_date"].quantile(0.6)
    tampered = df.copy()
    tampered.loc[tampered["observed_date"] >= cutoff, uc.target_col] += 1000
    original = add_features(df, build_history(df, uc), uc)
    changed = add_features(df, build_history(tampered, uc), uc)
    safe = (original["as_of_date"] <= cutoff).to_numpy()
    assert safe.sum() > 100
    pd.testing.assert_frame_equal(original.loc[safe, HISTORY_FEATURES], changed.loc[safe, HISTORY_FEATURES])
    assert not np.allclose(original.loc[~safe, "velocity_7"], changed.loc[~safe, "velocity_7"])


@pytest.mark.parametrize("name", list(USE_CASES))
def test_design_matrix_has_full_rank(name, datasets):
    uc, df = USE_CASES[name], datasets[name]
    data = add_features(df, build_history(df, uc), uc)
    design = FeatureBuilder(uc).fit(data).transform(data).design
    assert np.linalg.matrix_rank(design) == design.shape[1]


def test_diagnostics_recommendations():
    rng = np.random.default_rng(1)
    assert diagnose(rng.poisson(5, 5000))["recommended_family"] == "Poisson"
    over = rng.poisson(rng.gamma(3, 5, 5000))
    assert diagnose(over)["recommended_family"].startswith("Negative Binomial")
    inflated = np.where(rng.random(5000) < 0.6, 0, rng.poisson(6, 5000))
    assert diagnose(inflated)["recommended_family"] == "Hurdle / ZINB"
    with pytest.raises(ValueError):
        diagnose(np.array([1.5] * 20))


# ---------------------------------------------------------------- maths
@pytest.mark.parametrize("kind", ["nb", "zinb", "hurdle"])
def test_distribution_moments_and_quantiles_match_pmf(kind):
    dist = CountDistribution(np.array([4.0]), 0.5, pi=np.array([0.3]) if kind == "zinb" else None,
                             p_pos=np.array([0.6]) if kind == "hurdle" else None, kind=kind)
    k = np.arange(400)
    pmf = dist.pmf_grid(399)
    assert pmf.sum() == pytest.approx(1.0, abs=1e-6)
    assert dist.mean[0] == pytest.approx((k * pmf).sum(), rel=1e-5)
    assert dist.variance[0] == pytest.approx(((k - dist.mean[0]) ** 2 * pmf).sum(), rel=1e-4)
    cdf = np.cumsum(pmf)
    for q in (0.025, 0.1, 0.35, 0.5, 0.9, 0.975):
        assert dist.quantile(q)[0] == np.searchsorted(cdf, q - 1e-12)


def test_nb_gradient_and_hessian_match_finite_differences():
    margin, y, alpha, h = np.array([0.2, 1.5, -1.0, 3.0]), np.array([0.0, 7.0, 2.0, 15.0]), 0.4, 1e-5

    def nll(m):
        r = 1 / alpha
        return -stats.nbinom.logpmf(y, r, r / (r + np.exp(m)))

    grad, hess = nb_grad_hess(margin, y, alpha)
    np.testing.assert_allclose(grad, (nll(margin + h) - nll(margin - h)) / (2 * h), rtol=1e-5)
    # The objective returns the observed hessian, which is exact for NB2.
    up, _ = nb_grad_hess(margin + h, y, alpha)
    down, _ = nb_grad_hess(margin - h, y, alpha)
    np.testing.assert_allclose(hess, (up - down) / (2 * h), rtol=1e-5)


def test_torch_losses_match_scipy():
    y = torch.tensor([0.0, 3.0, 10.0])
    mu, alpha = torch.tensor([2.0, 2.0, 8.0]), torch.tensor([0.5, 0.5, 0.2])
    gate = torch.tensor([-0.4, 0.3, -2.0])
    dist = CountDistribution(mu.numpy(), alpha.numpy())
    assert float(nb_nll_loss(y, mu, alpha)) == pytest.approx(-dist.logpmf(y.numpy()).mean(), rel=1e-4)
    zinb = CountDistribution(mu.numpy(), alpha.numpy(), pi=torch.sigmoid(gate).numpy(), kind="zinb")
    assert float(zinb_nll_loss(y, mu, alpha, gate)) == pytest.approx(-zinb.logpmf(y.numpy()).mean(), rel=1e-4)


def test_deep_net_mean_scales_with_exposure():
    net = DeepNBNet(4, [3, 4]).eval()
    x_num, x_cat = torch.zeros(2, 4), torch.ones(2, 2, dtype=torch.long)
    mu, alpha, gate = net(x_num, x_cat, torch.log(torch.tensor([10.0, 20.0])))
    assert float((mu[1] / mu[0]).detach()) == pytest.approx(2.0, rel=1e-4)
    assert (alpha > 0).all() and gate is None


# ---------------------------------------------------------------- models
def test_all_models_train_and_nb_beats_poisson_likelihood(trained):
    expected = {"poisson_glm", "nb_glm", "hurdle", "xgb_poisson", "xgb_nb_gpu", "lgbm_poisson",
                "pytorch_deep_nb"}
    for board in trained.values():
        assert expected <= set(board)
        for entry in board.values():
            assert np.isfinite(entry["poisson_deviance"]) and np.isfinite(entry["nb_log_likelihood"])
    covers = trained["walkin_covers"]
    assert covers["nb_glm"]["nb_log_likelihood"] > covers["poisson_glm"]["nb_log_likelihood"]


@pytest.mark.skipif(not use_cuda(), reason="CUDA GPU not available")
def test_gpu_models_ran_on_cuda(trained):
    for board in trained.values():
        for name in ("xgb_poisson", "xgb_nb_gpu", "pytorch_deep_nb"):
            assert board[name]["device"] == "cuda"


@pytest.mark.parametrize("name", list(USE_CASES))
def test_saved_models_predict(name, cfg, trained):
    registry = ModelRegistry(cfg["output_dir"])
    for model in API_MODELS:
        result = registry.predict(name, model, [RECORDS[name]], include_pmf=True)[0]
        assert result["mu"] > 0 and result["variance"] > 0
        assert result["interval_95"][0] <= result["interval_80"][0] <= result["interval_80"][1]
        assert result["interval_80"][1] <= result["interval_95"][1]
        assert 0.98 < sum(result["pmf"]) <= 1.0001


# ---------------------------------------------------------------- flows
def test_flows_have_two_examples_per_use_case_matching_holdout_predictions(cfg, trained):
    out = cfg["output_dir"]
    report = json.loads((out / "metrics" / "flow_metrics.json").read_text(encoding="utf-8"))
    assert report["overall"]["flows"] == len(report["flows"]) >= 6
    for name, uc in USE_CASES.items():
        flows = [f for f in report["flows"] if f["use_case"] == name]
        assert len(flows) >= 2
        test = pd.read_csv(out / "data" / f"{name}_test_predictions.csv.gz", parse_dates=[uc.date_col])
        for flow in flows:
            mask = np.ones(len(test), dtype=bool)
            mask &= (test[uc.date_col] == flow["input"][uc.date_col]).to_numpy()
            for col in uc.series_cols:
                mask &= (test[col] == flow["input"][col]).to_numpy()
            row = test[mask].iloc[0]
            assert row[uc.target_col] == flow["actual"]
            # Serving one row must reproduce the batch holdout prediction (no train/serve skew).
            for model in flow["models"]:
                assert model["mu"] == pytest.approx(row[f"mean_{model['model']}"], rel=1e-3)


# ---------------------------------------------------------------- API
def test_health(client):
    body = client.get("/health").get_json()
    assert body["status"] == "healthy" and body["gpu"]["cuda_available"] == use_cuda()


def test_swagger_spec_lists_endpoints(client):
    paths = client.get("/apispec_1.json").get_json()["paths"]
    assert {"/health", "/api/v1/diagnostics", "/api/v1/predict", "/api/v1/simulate_shock"} <= set(paths)


def test_diagnostics_endpoint(client):
    records = [{"count": c, "exposure": 10} for c in [0, 0, 0, 5, 0, 9, 0, 1, 0, 12, 0, 0]]
    response = client.post("/api/v1/diagnostics", json={"records": records})
    assert response.status_code == 200
    assert response.get_json()["recommended_family"] == "Hurdle / ZINB"


def test_batch_predict_and_shock(client):
    record = RECORDS["room_bookings"]
    response = client.post("/api/v1/predict", json={
        "use_case": "room_bookings", "model_type": "xgb_nb_gpu",
        "records": [{**record, "exposure": 100}, {**record, "exposure": 200}]})
    small, large = response.get_json()["predictions"]
    assert large["mu"] == pytest.approx(2 * small["mu"], rel=1e-4)

    response = client.post("/api/v1/simulate_shock", json={
        "use_case": "room_bookings", "model_type": "poisson_glm", "record": record,
        "shock": {"exposure_multiplier": 1.5}, "horizon_days": 5, "shock_days": [2]})
    body = response.get_json()
    assert len(body["dates"]) == 5
    assert body["pmf_day"] == 2 and "pmf" in body["shock"][2] and "pmf" in body["baseline"][2]
    ratios = [s["mu"] / b["mu"] for s, b in zip(body["shock"], body["baseline"])]
    np.testing.assert_allclose(ratios, [1, 1, 1.5, 1, 1], rtol=1e-6)


@pytest.mark.parametrize("route,body", [
    ("/api/v1/predict", {}),
    ("/api/v1/predict", {"use_case": "nope", "model_type": "nb_glm", "record": {}}),
    ("/api/v1/predict", {"use_case": "walkin_covers", "model_type": "nope",
                         "record": RECORDS["walkin_covers"]}),
    ("/api/v1/predict", {"use_case": "walkin_covers", "model_type": "nb_glm",
                         "record": {**RECORDS["walkin_covers"], "rate_ratio": "cheap"}}),
    ("/api/v1/predict", {"use_case": "walkin_covers", "model_type": "nb_glm",
                         "record": {**RECORDS["walkin_covers"], "exposure": -5}}),
    ("/api/v1/diagnostics", {"records": [1, 2, 3]}),
    ("/api/v1/diagnostics", {"records": [{"count": -1}] * 20}),
    ("/api/v1/simulate_shock", {"use_case": "walkin_covers", "model_type": "nb_glm",
                                "record": RECORDS["walkin_covers"], "shock": {"unknown": 1}}),
])
def test_invalid_requests_return_400(client, route, body):
    response = client.post(route, json=body)
    assert response.status_code == 400, response.get_json()
    assert response.get_json()["error"]


def test_models_survive_requests_from_many_threads(client):
    """Regression: mixing XGBoost and PyTorch across request threads crashed the process."""
    statuses: list[int] = []

    def call(model: str) -> None:
        body = {"use_case": "room_bookings", "model_type": model, "record": RECORDS["room_bookings"]}
        statuses.append(client.application.test_client().post("/api/v1/predict", json=body).status_code)

    for model in API_MODELS * 3:
        thread = threading.Thread(target=call, args=(model,))
        thread.start()
        thread.join()
    assert statuses == [200] * (len(API_MODELS) * 3)


def test_requests_are_logged(client, cfg):
    client.get("/health")
    assert '"path": "/health"' in (cfg["output_dir"] / "logs" / "api_requests.jsonl").read_text()


def test_missing_artifacts_return_503(tmp_path):
    response = create_app(tmp_path).test_client().get("/health")
    assert response.status_code == 503
