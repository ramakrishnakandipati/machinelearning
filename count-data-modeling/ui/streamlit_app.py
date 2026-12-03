"""Six-tab executive and data science workbench.

Usage:
    streamlit run ui/streamlit_app.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.schema import DAYS_TO_ARRIVAL, USE_CASES, UseCase  # noqa: E402
from src.evaluation.metrics import deviance_residuals  # noqa: E402
from src.inference import API_MODELS  # noqa: E402
from src.utils.config import load_config  # noqa: E402

CFG = load_config()
OUT = Path(CFG["output_dir"])
API_URL = os.environ.get("API_URL", f"http://{CFG['api']['host']}:{CFG['api']['port']}")

st.set_page_config(page_title="Hospitality Count Forecasting", layout="wide")


def label(name: str) -> str:
    """Display name of a use case."""
    return USE_CASES[name].label


@st.cache_data(show_spinner=False)
def read_json(path: str, mtime: float) -> dict:
    """Cached JSON artifact, refreshed when the file changes."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def read_csv(path: str, mtime: float, date_col: str) -> pd.DataFrame:
    """Cached CSV artifact, refreshed when the file changes."""
    return pd.read_csv(path, parse_dates=[date_col])


def artifact_json(relative: str) -> dict:
    """Load a JSON artifact relative to the output directory."""
    path = OUT / relative
    return read_json(str(path), path.stat().st_mtime)


def dataset(name: str, suffix: str = "") -> pd.DataFrame:
    """Load the generated data or test predictions of a use case."""
    path = OUT / "data" / f"{name}{suffix}.csv.gz"
    return read_csv(str(path), path.stat().st_mtime, USE_CASES[name].date_col)


def api_post(route: str, body: dict) -> dict | None:
    """POST to the API; show a readable error and return None on failure."""
    try:
        response = requests.post(f"{API_URL}{route}", json=body, timeout=60)
        data = response.json()
    except (requests.RequestException, ValueError) as exc:
        st.error(f"Cannot reach the API at {API_URL}. Start it with `python -m api.app`. ({type(exc).__name__})")
        return None
    if not response.ok:
        st.error(f"API error {response.status_code}: {data.get('error', 'unknown error')}")
        return None
    return data


def plot(fig: go.Figure, title: str, height: int = 360) -> None:
    """Render a chart that follows the Streamlit light/dark theme."""
    fig.update_layout(title=title, height=height, margin=dict(l=10, r=10, t=50, b=10))
    st.plotly_chart(fig, width="stretch")


def use_case_picker(key: str) -> tuple[str, UseCase]:
    """Use case selector."""
    name = st.selectbox("Use case", list(USE_CASES), format_func=label, key=key)
    return name, USE_CASES[name]


# ---------------------------------------------------------------- Tab 1
def tab_diagnostics() -> None:
    name, uc = use_case_picker("t1_uc")
    df = dataset(name)
    diag = artifact_json("metrics/diagnostics.json")[name]
    y = df[uc.target_col]

    cols = st.columns(4)
    cols[0].metric("Rows", f"{len(df):,}")
    cols[1].metric("Variance / mean", f"{diag['variance_mean_ratio']:.2f}")
    cols[2].metric("Pearson dispersion φ", f"{diag['pearson_dispersion_phi']:.2f}")
    cols[3].metric("Observed zeros", f"{diag['zero_inflation']['observed_zero_share']:.1%}")
    st.success(f"Recommended family: **{diag['recommended_family']}** — {diag['reason']}")
    st.caption("Statistics use pre-holdout rows; φ is conditional on model features.")

    left, right = st.columns(2)
    with left:
        upper = int(max(y.quantile(0.99), 5))
        k = np.arange(upper + 1)
        mean, var = y.mean(), y.var()
        alpha = max((var - mean) / mean**2, 1e-6)
        share = np.bincount(y.clip(upper=upper + 1), minlength=upper + 2)[: upper + 1] / len(y)
        fig = go.Figure(go.Bar(x=k, y=share, name="Observed"))
        fig.add_scatter(x=k, y=stats.poisson.pmf(k, mean), name="Poisson")
        fig.add_scatter(x=k, y=stats.nbinom.pmf(k, 1 / alpha, 1 / (1 + alpha * mean)), name="Negative binomial")
        plot(fig, "Count distribution (marginal fit)")
    with right:
        keys = [*uc.series_cols]
        grouped = df.groupby(keys + [df[uc.date_col].dt.dayofweek.rename("dow")])[uc.target_col]
        mv = grouped.agg(["mean", "var"]).dropna().reset_index()
        mv = mv[(mv["mean"] > 0) & (mv["var"] > 0)]
        fig = go.Figure(go.Scatter(x=mv["mean"], y=mv["var"], mode="markers", name="Series × weekday"))
        line = np.array([mv["mean"].min(), mv["mean"].max()])
        fig.add_scatter(x=line, y=line, name="Poisson: Var = μ", mode="lines")
        fig.update_xaxes(type="log", title="Mean")
        fig.update_yaxes(type="log", title="Variance")
        plot(fig, "Mean–variance scaling")

    left, right = st.columns(2)
    with left:
        zi = diag["zero_inflation"]
        fig = go.Figure(go.Indicator(
            mode="gauge+number+delta", value=zi["observed_zero_share"] * 100, number={"suffix": "%"},
            delta={"reference": zi["conditional_poisson_zero_share"] * 100},
            gauge={"axis": {"range": [0, 100]},
                   "threshold": {"line": {"color": "red", "width": 4},
                                 "value": zi["conditional_poisson_zero_share"] * 100}}))
        plot(fig, "Zero share vs. Poisson expectation (red line)", 320)
    with right:
        fig = px.histogram(df, x=uc.exposure_col, nbins=50)
        plot(fig, f"Exposure distribution: {uc.exposure_col}", 320)


# ---------------------------------------------------------------- Tab 2
def tab_features() -> None:
    name, uc = use_case_picker("t2_uc")
    df = dataset(name).copy()
    df["rate"] = df[uc.target_col] / df[uc.exposure_col]

    left, right = st.columns(2)
    with left:
        if name == "walkin_covers":
            curve = df.groupby([df[uc.date_col].dt.dayofweek.rename("weekday"), "meal_period"])["rate"].mean()
            fig = px.line(curve.reset_index(), x="weekday", y="rate", color="meal_period", markers=True)
            plot(fig, "Weekly demand shape (0 = Monday)")
        else:
            lead = "days_to_arrival" if name == "room_bookings" else "lead_time_bucket"
            curve = df.groupby([lead, uc.segment_col] if lead != uc.segment_col else [lead])[uc.target_col].mean()
            curve = curve.reset_index()
            if name == "room_bookings":
                fig = px.line(curve, x=lead, y=uc.target_col, color=uc.segment_col, markers=True)
                fig.update_xaxes(autorange="reversed")
                plot(fig, "Booking pickup by days to arrival")
            else:
                curve[lead] = pd.Categorical(curve[lead], ["0-7", "8-30", "31-90", "90+"], ordered=True)
                plot(px.bar(curve.sort_values(lead), x=lead, y=uc.target_col), "Cancellations by lead bucket")
    with right:
        bins = pd.qcut(df["rate_ratio"], 12, duplicates="drop")
        curve = df.groupby([bins, uc.segment_col], observed=True)[["rate", "rate_ratio"]].mean()
        curve = curve.reset_index(level=uc.segment_col).reset_index(drop=True)
        fig = px.line(curve, x="rate_ratio", y="rate", color=uc.segment_col, markers=True)
        plot(fig, "Rate elasticity: count per exposure vs. rate ratio to comp set")

    daily = df.groupby(uc.date_col)[[uc.target_col, uc.exposure_col]].sum()
    series = daily[uc.target_col] / daily[uc.exposure_col]
    t = np.arange(len(series))
    weekly = [f(2 * np.pi * k * t / 7) for k in (1, 2, 3) for f in (np.sin, np.cos)]
    annual = [f(2 * np.pi * k * t / 365.25) for k in (1, 2) for f in (np.sin, np.cos)]
    design = np.column_stack([np.ones_like(t), *weekly, *annual])
    coef = np.linalg.lstsq(design, series.to_numpy(), rcond=None)[0]
    parts = pd.DataFrame({
        "Observed": series.to_numpy(),
        "Weekly Fourier": design[:, 1:7] @ coef[1:7],
        "Annual Fourier": design[:, 7:] @ coef[7:],
    }, index=series.index)
    parts["Residual"] = parts["Observed"] - coef[0] - parts["Weekly Fourier"] - parts["Annual Fourier"]
    fig = px.line(parts.reset_index().melt(id_vars=uc.date_col), x=uc.date_col, y="value", facet_row="variable")
    fig.update_yaxes(matches=None)
    fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
    plot(fig, "Fourier seasonality decomposition (count per exposure)", 620)

    st.subheader("Capacity censoring")
    sold_out = df["is_sold_out"] == 1
    if not sold_out.any():
        st.info("This use case has no capacity censoring. See Daily Room Bookings.")
        return
    cols = st.columns(3)
    cols[0].metric("Censored rows", f"{sold_out.mean():.2%}")
    cols[1].metric("Mean observed (sold out)", f"{df.loc[sold_out, uc.target_col].mean():.1f}")
    lost = (df["latent_demand"] - df[uc.target_col]).sum() / df["latent_demand"].sum()
    cols[2].metric("Demand lost to capacity", f"{lost:.2%}")
    sample = df[sold_out]
    fig = px.scatter(sample, x=uc.target_col, y="latent_demand", color=uc.segment_col, opacity=0.5)
    fig.add_scatter(x=[0, sample[uc.target_col].max()], y=[0, sample[uc.target_col].max()],
                    mode="lines", name="No censoring")
    plot(fig, "Sold-out rows: observed (capped) vs. latent demand (synthetic ground truth)")
    st.caption("Models train on observed counts, so sold-out forecasts estimate constrained demand.")


# ---------------------------------------------------------------- Tab 3
def tab_leaderboard() -> None:
    name, uc = use_case_picker("t3_uc")
    board = artifact_json("metrics/leaderboard.json")[name]
    meta = artifact_json("models/manifest.json")["use_cases"][name]
    columns = {"poisson_deviance": "Poisson deviance", "nb_log_likelihood": "Mean log-likelihood",
               "wmape": "wMAPE", "mae": "MAE", "rmse": "RMSE", "coverage_80": "80% coverage",
               "coverage_95": "95% coverage", "train_seconds": "Train seconds", "device": "Device"}
    table = pd.DataFrame.from_dict(board, orient="index")[list(columns)].rename(columns=columns)
    table = table.sort_values("Mean log-likelihood", ascending=False)
    st.caption(f"Holdout {meta['test_start']} to {meta['test_end']} ({meta['test_rows']:,} rows). "
               "Log-likelihood uses each model's own predictive distribution (higher is better).")
    st.dataframe(table.style.format(precision=4), width="stretch")

    cv = {m: v["cv"] for m, v in board.items() if "cv" in v}
    if cv:
        st.markdown("**Rolling-origin cross-validation (mean over folds)**")
        st.dataframe(pd.DataFrame.from_dict(cv, orient="index").style.format(precision=4), width="stretch")
    censored = {m: {"MAE censored": v["censored"]["mae"], "MAE uncensored": v["uncensored"]["mae"],
                    "n censored": v["censored"]["n"]} for m, v in board.items() if "censored" in v}
    if censored:
        st.markdown("**Censored vs. uncensored holdout rows**")
        st.dataframe(pd.DataFrame.from_dict(censored, orient="index").style.format(precision=3), width="stretch")

    preds = dataset(name, "_test_predictions")
    model = st.selectbox("Model for residuals and calibration", list(board), index=list(board).index("pytorch_deep_nb"))
    y, mu = preds[uc.target_col].to_numpy(), preds[f"mean_{model}"].to_numpy()
    residual = deviance_residuals(y, mu)
    left, right = st.columns(2)
    with left:
        take = np.random.default_rng(0).choice(len(y), min(len(y), 4000), replace=False)
        fig = px.scatter(x=mu[take], y=residual[take], opacity=0.35, labels={"x": "Predicted mean", "y": "Residual"})
        fig.add_hline(y=0, line_dash="dash")
        plot(fig, "Deviance residuals")
    with right:
        hist = np.histogram(preds[f"pit_{model}"], bins=10, range=(0, 1))[0] / len(preds)
        fig = go.Figure(go.Bar(x=np.arange(0.05, 1, 0.1), y=hist, width=0.095))
        fig.add_hline(y=0.1, line_dash="dash", annotation_text="Perfect calibration")
        plot(fig, "Randomised PIT histogram")


# ---------------------------------------------------------------- shared inputs
def scenario_inputs(prefix: str) -> tuple[str, dict, str]:
    """Widgets shared by the forecaster and the simulator."""
    name, uc = use_case_picker(f"{prefix}_uc")
    manifest = artifact_json("models/manifest.json")["use_cases"][name]
    df = dataset(name)
    model = st.selectbox("Model", API_MODELS, index=API_MODELS.index("pytorch_deep_nb"), key=f"{prefix}_model")
    a, b, c = st.columns(3)
    record: dict = {}
    with a:
        record[uc.entity_col] = st.selectbox(uc.entity_col, sorted(df[uc.entity_col].unique()),
                                             key=f"{prefix}_{name}_entity")
        record[uc.segment_col] = st.selectbox(uc.segment_col, list(df[uc.segment_col].unique()),
                                              key=f"{prefix}_{name}_segment")
        default_date = (df[uc.date_col].max() + pd.Timedelta(1, unit="D")).date()
        record[uc.date_col] = str(st.date_input(uc.date_col, default_date, key=f"{prefix}_{name}_date"))
    with b:
        if name == "room_bookings":
            record["days_to_arrival"] = st.select_slider("Days to arrival", DAYS_TO_ARRIVAL, value=7,
                                                         key=f"{prefix}_dta")
        default = float(manifest["exposure_median"][record[uc.entity_col]])
        record["exposure"] = st.number_input(f"Exposure: {uc.exposure_col}", 1.0, 100000.0, round(default, 1),
                                             key=f"{prefix}_{name}_{record[uc.entity_col]}_exposure")
        record["rate_ratio"] = st.slider("BAR rate ratio to comp set", 0.7, 1.35, 1.0, 0.01, key=f"{prefix}_rate")
    with c:
        record["weather_precip"] = st.slider("Forecast precipitation (mm)", 0.0, 60.0, 0.0, 0.5,
                                             key=f"{prefix}_precip")
        record["is_event"] = int(st.toggle("Local event", key=f"{prefix}_event"))
    return name, record, model


# ---------------------------------------------------------------- Tab 4
def tab_forecaster() -> None:
    name, record, model = scenario_inputs("t4")
    result = api_post("/api/v1/predict", {"use_case": name, "model_type": model, "record": record,
                                          "include_pmf": True})
    if result is None:
        return
    p = result["predictions"][0]
    cols = st.columns(5)
    cols[0].metric("Expected count μ̂", f"{p['mu']:.2f}")
    cols[1].metric("80% interval", f"{p['interval_80'][0]} – {p['interval_80'][1]}")
    cols[2].metric("95% interval", f"{p['interval_95'][0]} – {p['interval_95'][1]}")
    cols[3].metric("Dispersion α̂", f"{p['alpha']:.3f}")
    cols[4].metric("P(zero)", f"{p['p_zero']:.1%}")
    low, high = p["interval_80"]
    k = np.arange(len(p["pmf"]))
    fig = go.Figure()
    for title, mask in (("Inside 80% interval", (k >= low) & (k <= high)),
                        ("Outside", (k < low) | (k > high))):
        fig.add_bar(x=k[mask], y=np.array(p["pmf"])[mask], name=title)
    fig.add_vline(x=p["mu"], line_dash="dash", annotation_text="mean")
    fig.update_xaxes(title="Count")
    fig.update_yaxes(title="Probability")
    plot(fig, f"Predictive PMF ({p['distribution']})")


# ---------------------------------------------------------------- Tab 5
def tab_simulator() -> None:
    name, record, model = scenario_inputs("t5")
    st.markdown("**Shock scenario**")
    a, b, c, d = st.columns(4)
    shock = {
        "rate_ratio": a.slider("Shock rate ratio", 0.7, 1.35, 0.9, 0.01),
        "weather_precip": b.slider("Shock precipitation (mm)", 0.0, 60.0, 15.0, 0.5),
        "is_event": int(c.toggle("Shock: local event", value=True)),
        "exposure_multiplier": d.slider("Exposure multiplier", 0.5, 1.5, 1.0, 0.05),
    }
    window = st.slider("Days affected by the shock", 1, 14, (4, 8))
    result = api_post("/api/v1/simulate_shock", {
        "use_case": name, "model_type": model, "record": record, "shock": shock,
        "horizon_days": 14, "shock_days": list(range(window[0] - 1, window[1]))})
    if result is None:
        return
    summary = result["summary"]
    cols = st.columns(3)
    cols[0].metric("Baseline 14-day total", f"{summary['baseline_total']:.1f}")
    cols[1].metric("Scenario 14-day total", f"{summary['shock_total']:.1f}")
    cols[2].metric("Change", f"{summary['delta']:+.1f}", f"{summary['delta_pct']:+.1f}%")

    frame = pd.DataFrame({"date": result["dates"]})
    for scenario in ("baseline", "shock"):
        values = result[scenario]
        frame[f"{scenario}_mean"] = [v["mu"] for v in values]
        frame[f"{scenario}_p10"] = [v["p10"] for v in values]
        frame[f"{scenario}_p90"] = [v["p90"] for v in values]
    fig = go.Figure()
    for scenario, color in (("baseline", "99,110,250"), ("shock", "239,85,59")):
        fig.add_scatter(x=frame["date"], y=frame[f"{scenario}_p90"], line=dict(width=0), mode="lines", showlegend=False,
                        hoverinfo="skip")
        fig.add_scatter(x=frame["date"], y=frame[f"{scenario}_p10"], fill="tonexty", line=dict(width=0), mode="lines",
                        fillcolor=f"rgba({color},0.18)", name=f"{scenario} 80% band")
        fig.add_scatter(x=frame["date"], y=frame[f"{scenario}_mean"], line=dict(color=f"rgb({color})"),
                        name=f"{scenario} mean", mode="lines+markers")
    plot(fig, "14-day count trajectory", 420)

    day = result["pmf_day"]
    fig = go.Figure()
    for scenario in ("baseline", "shock"):
        pmf = result[scenario][day]["pmf"]
        fig.add_bar(x=list(range(len(pmf))), y=pmf, name=scenario, opacity=0.65)
    fig.update_layout(barmode="overlay")
    fig.update_xaxes(title="Count")
    plot(fig, f"Count distribution on {result['dates'][day]} (first shocked day)", 320)

    st.dataframe(frame.style.format(precision=2), width="stretch", hide_index=True)
    st.download_button("Download forecast CSV", frame.to_csv(index=False).encode("utf-8"),
                       file_name=f"{name}_{model}_14day_forecast.csv", mime="text/csv")


# ---------------------------------------------------------------- Tab 6
STAGES = ("Data", "Diagnostics", "Split", "Features", "Cross-validation", "Holdout test", "Serving", "What-if")


def stage_cards(summary: dict, flow: dict) -> None:
    """Eight bordered cards, one per pipeline stage, each with that stage's metrics."""
    data, diag, split = summary["data"], summary["diagnostics"], summary["split"]
    feats, cv, hold = flow["features"], summary["cv"], summary["holdout"]
    served, shock, gain = flow["serving"], flow["what_if"], summary["vs_poisson"]
    content = [
        [f"Rows: **{data['rows']:,}**", f"Mean / variance: **{data['mean_count']:.2f} / {data['variance']:.1f}**",
         f"Zeros: **{data['zero_share']:.1%}**", f"Censored: **{data['censored_share']:.2%}**"],
        [f"Dispersion φ: **{diag['phi']:.2f}**", "Cameron-Trivedi p: **" + ("< 0.001" if diag["cameron_trivedi_p"] < 0.001
                                     else f"{diag['cameron_trivedi_p']:.3f}") + "**",
         f"Excess zeros: **{diag['excess_zero_share']:.1%}**", f"Family: **{diag['family']}**"],
        [f"Train: **{split['train_rows']:,}**", f"Validation: **{split['val_rows']:,}**",
         f"Holdout: **{split['test_rows']:,}**", f"{split['test_start']} to {split['test_end']}"],
        [f"As of: **{feats['as_of_date']}** (lead {feats['lead_days']}d)",
         f"log(exposure): **{feats['log_exposure']:.2f}**",
         f"Velocity / trend: **{feats['velocity_7']:+.2f} / {feats['trend_28']:+.2f}**",
         f"STLY ratio: **{feats['stly_ratio']:.2f}**"],
        [f"Champion: **{summary['champion']}**",
         f"Log-likelihood: **{cv['nb_log_likelihood']:.3f}**" if cv else "CV skipped",
         f"Deviance: **{cv['poisson_deviance']:.3f}**" if cv else f"Basis: {summary['selection_basis']}",
         f"Final fit: **{summary['training']['seconds']:.2f}s** on {summary['training']['device']}"],
        [f"Log-likelihood: **{hold['nb_log_likelihood']:.3f}** ({gain['log_likelihood_gain']:+.2f} vs Poisson)",
         f"Deviance: **{hold['poisson_deviance']:.3f}** ({gain['deviance_change']:+.3f})",
         f"wMAPE / MAE: **{hold['wmape']:.3f} / {hold['mae']:.2f}**",
         f"80% / 95% coverage: **{hold['coverage_80']:.0%} / {hold['coverage_95']:.0%}**"],
        [f"Predicted: **{served['mu']:.2f}**, actual: **{flow['actual']}**",
         f"80% interval: **{served['interval_80'][0]} to {served['interval_80'][1]}** "
         f"({'hit' if served['in_80'] else 'miss'})",
         f"P(actual): **{np.exp(served['log_prob_actual']):.1%}**", f"Latency: **{served['latency_ms']:.0f} ms**"],
        [f"**{shock['label']}**", f"Baseline: **{shock['baseline_mu']:.2f}**",
         f"Scenario: **{shock['shock_mu']:.2f}**", f"Change: **{shock['delta_pct']:+.1f}%**"],
    ]
    for start in (0, 4):
        for offset, column in enumerate(st.columns(4)):
            index = start + offset
            with column.container(border=True, height=215):
                st.markdown(f"**{index + 1} · {STAGES[index]}**")
                st.markdown("  \n".join(content[index]))


def tab_flows() -> None:
    report = artifact_json("metrics/flow_metrics.json")
    name = st.selectbox("Use case", list(report["use_cases"]), format_func=label, key="t6_uc")
    summary = report["use_cases"][name]
    st.markdown(" → ".join(f"**{stage}**" for stage in STAGES))
    st.caption(f"Champion chosen by {summary['selection_basis']}. Examples are holdout rows picked by their "
               "inputs only. Stages 1-3, 5 and 6 are shared by the use case; 4, 7 and 8 are per example.")

    flows = [f for f in report["flows"] if f["use_case"] == name]
    for number, flow in enumerate(flows, start=1):
        st.subheader(f"Flow {number}: {flow['title']}")
        st.caption(" · ".join(f"{k} = {v}" for k, v in flow["input"].items()))
        stage_cards(summary, flow)
        models = pd.DataFrame(flow["models"])
        left, right = st.columns([3, 2])
        with left:
            fig = go.Figure(go.Scatter(
                x=models["model"], y=models["mu"], mode="markers", marker=dict(size=11), name="Mean, 80% interval",
                error_y=dict(type="data", symmetric=False,
                             array=[m["interval_80"][1] - m["mu"] for m in flow["models"]],
                             arrayminus=[max(m["mu"] - m["interval_80"][0], 0) for m in flow["models"]])))
            fig.add_hline(y=flow["actual"], line_dash="dash", annotation_text=f"actual {flow['actual']}")
            plot(fig, "Same input through all five served models", 320)
        with right:
            table = models[["model", "mu", "abs_error", "log_prob_actual", "in_80"]].rename(columns={
                "mu": "predicted", "abs_error": "abs error", "log_prob_actual": "log P(actual)", "in_80": "in 80%"})
            st.dataframe(table.style.format(precision=2), width="stretch", hide_index=True)

    st.subheader("Overall metrics")
    overall = report["overall"]
    cols = st.columns(5)
    cols[0].metric("Rows / holdout", f"{overall['rows']:,} / {overall['holdout_rows']:,}")
    cols[1].metric("Example flows", overall["flows"])
    cols[2].metric("Actual inside 80%", f"{overall['examples_in_80']} / {overall['flows']}")
    cols[3].metric("Actual inside 95%", f"{overall['examples_in_95']} / {overall['flows']}")
    cols[4].metric("Mean serving latency", f"{overall['mean_latency_ms']:.0f} ms")

    by_case = pd.DataFrame([{
        "use case": s["label"], "champion": s["champion"],
        "log-likelihood": s["holdout"]["nb_log_likelihood"],
        "Poisson log-likelihood": s["baseline_holdout"]["nb_log_likelihood"],
        "deviance": s["holdout"]["poisson_deviance"], "wMAPE": s["holdout"]["wmape"],
        "80% coverage": s["holdout"]["coverage_80"], "Poisson 80% coverage": s["baseline_holdout"]["coverage_80"],
    } for s in report["use_cases"].values()])
    st.dataframe(by_case.style.format(precision=3), width="stretch", hide_index=True)
    by_flow = pd.DataFrame([{
        "use case": report["use_cases"][f["use_case"]]["label"], "flow": f["title"],
        "model": f["serving"]["model"], "predicted": f["serving"]["mu"], "actual": f["actual"],
        "abs error": f["serving"]["abs_error"], "in 80%": f["serving"]["in_80"],
        "what-if change %": f["what_if"]["delta_pct"],
    } for f in report["flows"]])
    st.dataframe(by_flow.style.format(precision=2), width="stretch", hide_index=True)
    st.caption("Six examples illustrate the flow; judge model quality on the holdout metrics, not on them.")
    coverage = by_case.melt(id_vars="use case", value_vars=["80% coverage", "Poisson 80% coverage"],
                            var_name="model", value_name="coverage")
    coverage["model"] = coverage["model"].map({"80% coverage": "Champion", "Poisson 80% coverage": "Poisson GLM"})
    fig = px.bar(coverage, x="use case", y="coverage", color="model", barmode="group")
    fig.add_hline(y=0.8, line_dash="dash", annotation_text="nominal 80%")
    plot(fig, "Holdout coverage of the 80% interval", 340)


def main() -> None:
    """Render the workbench."""
    st.title("Hospitality Count Forecasting Workbench")
    if not (OUT / "models" / "manifest.json").exists():
        st.warning("No trained artifacts found. Run `python -m src.models.trainer`, then reload.")
        return
    version = artifact_json("models/manifest.json")["version"]
    st.caption(f"Model version {version} · API {API_URL} · synthetic data")
    views = {
        "1 · Data & Dispersion": tab_diagnostics,
        "2 · Features & Censoring": tab_features,
        "3 · Leaderboard & Calibration": tab_leaderboard,
        "4 · Live Forecaster": tab_forecaster,
        "5 · Shock Simulator": tab_simulator,
        "6 · End-to-End Flows": tab_flows,
    }
    for tab, view in zip(st.tabs(list(views)), views.values()):
        with tab:
            try:
                view()
            except (FileNotFoundError, KeyError) as exc:
                st.error(f"Artifacts are incomplete ({exc}). Re-run the full training pipeline.")


main()
