"""5-tab Streamlit dashboard for the Hospitality Feature Selection platform.

Run:  streamlit run src/ui/streamlit_app.py
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

from src.data.generator import TARGET, TRAP_COLLINEAR, TRAP_NOISE, TRAP_VARIANCE, generate_hospitality_data
from src.data.preprocessor import DataSplits, make_splits
from src.models.trainer import ModelBundle, load_bundle, predict_booking
from src.selectors.base import evaluate_subset
from src.selectors.orchestrator import (BASELINE, METHOD_CATALOG, build_selector, method_hyperparameters)
from src.utils.config import ARTIFACT_DIR, LOG_DIR, load_config
from src.utils.hardware import get_device_info

CFG = load_config()
TRAPS = set(TRAP_COLLINEAR + TRAP_VARIANCE + TRAP_NOISE)
METRICS = {"ROC-AUC": ("roc_auc", True), "PR-AUC": ("pr_auc", True), "Log-Loss": ("log_loss", False)}
CAT_COLORS = {"baseline": "#6b7280", "filter": "#2563eb", "wrapper": "#d97706",
              "embedded": "#059669", "hybrid": "#7c3aed"}

st.set_page_config(page_title="Hospitality Feature Selection", layout="wide", page_icon="🏨")


# ----------------------------------------------------------------------------- cached loaders
@st.cache_data(show_spinner=False)
def load_dataset(n: int) -> pd.DataFrame:
    return generate_hospitality_data(n, CFG["seed"], CFG["data"]["target_positive_rate"])


@st.cache_resource(show_spinner=False)
def load_splits(n: int) -> DataSplits:
    return make_splits(load_dataset(n), CFG["data"]["val_size"], CFG["data"]["test_size"], CFG["seed"])


@st.cache_data(show_spinner=False)
def load_artifacts() -> dict | None:
    if not (ARTIFACT_DIR / "benchmark_results.csv").exists():
        return None
    return {
        "bench": pd.read_csv(ARTIFACT_DIR / "benchmark_results.csv"),
        "jaccard": pd.read_csv(ARTIFACT_DIR / "jaccard_matrix.csv", index_col=0),
        "registry": json.loads((ARTIFACT_DIR / "model_registry.json").read_text()),
        "selected": json.loads((ARTIFACT_DIR / "selected_features.json").read_text()),
        "results": json.loads((ARTIFACT_DIR / "selection_results.json").read_text()),
    }


@st.cache_data(show_spinner=False)
def load_flows() -> dict | None:
    path = ARTIFACT_DIR / "flow_metrics.json"
    return json.loads(path.read_text()) if path.exists() else None


@st.cache_resource(show_spinner=False)
def load_model(name: str) -> ModelBundle:
    return load_bundle(name)


def tail_jsonl(path: Path, n: int) -> list[dict]:
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()[-n:]
    out = []
    for ln in lines:
        try:
            out.append(json.loads(ln))
        except json.JSONDecodeError:
            out.append({"raw": ln})
    return out


# ----------------------------------------------------------------------------- sidebar
hw = get_device_info()
with st.sidebar:
    st.title("🏨 Feature Selection Lab")
    if hw["cuda_available"]:
        st.success(f"GPU · {hw['device_name']}\n\nCUDA {hw.get('cuda_version')} · XGBoost `{hw['xgboost_device']}`")
    else:
        st.warning("CPU mode · CUDA not available (automatic fallback active)")
    n_rows = st.slider("Dataset size (live tabs 1 & 2)", 2000, 30000, CFG["data"]["n_samples"], 1000)
    corr_thr = st.slider("Correlation threshold τ", 0.50, 0.99, 0.90, 0.01)
    metric_label = st.selectbox("Target metric", list(METRICS), index=0)
    metric_key, higher_better = METRICS[metric_label]
    st.caption("Benchmark artifacts come from `python -m src.selectors.orchestrator` (15,000 rows).")

arts = load_artifacts()
st.title("Hospitality Booking-Cancellation · Feature Selection Platform")
if arts is None:
    st.error("No precomputed artifacts found. Run `python -m src.selectors.orchestrator` first.")

tabs = st.tabs(["1 · Data & Leakage Diagnostics", "2 · Feature Selection Lab",
                "3 · Benchmark & Consensus", "4 · Propensity & What-If", "5 · API Explorer & Telemetry",
                "6 · End-to-End Flows"])

# ----------------------------------------------------------------------------- tab 1
with tabs[0]:
    df = load_dataset(n_rows)
    splits = load_splits(n_rows)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{len(df):,}")
    c2.metric("Raw features", df.shape[1] - 1)
    c3.metric("Encoded features", len(splits.feature_names))
    c4.metric("Cancellation rate", f"{df[TARGET].mean():.1%}")

    left, right = st.columns([1, 2])
    with left:
        st.subheader("Target class balance")
        bal = df[TARGET].map({0: "Kept", 1: "Canceled"}).value_counts().reset_index()
        bal.columns = ["class", "count"]
        st.plotly_chart(px.bar(bal, x="class", y="count", color="class", text="count",
                               color_discrete_map={"Kept": "#2563eb", "Canceled": "#dc2626"}),
                        width="stretch")
    with right:
        st.subheader("Correlation heatmap (redundant ADR features highlighted)")
        num = df.drop(columns=[TARGET]).select_dtypes("number")
        num = num.loc[:, num.std() > 0]
        corr = num.corr()
        fig = px.imshow(corr, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto")
        fig.update_layout(height=520, margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig, width="stretch")
    pairs = (corr.where(np.triu(np.ones(corr.shape, dtype=bool), 1)).stack().abs()
             .loc[lambda s: s >= corr_thr].sort_values(ascending=False).reset_index())
    pairs.columns = ["feature_a", "feature_b", "abs_corr"]
    st.markdown(f"**Redundant pairs with |ρ| ≥ {corr_thr:.2f}**  (e.g. `adr_usd` ↔ `adr_with_resort_fee`)")
    if len(pairs):
        st.dataframe(pairs, width="stretch", hide_index=True)
    else:
        st.info("No pairs above τ.")

    st.subheader("Leakage diagnostics")
    d1, d2 = st.columns(2)
    with d1:
        rows = []
        for nm, X, y in (("train", splits.X_train, splits.y_train), ("val", splits.X_val, splits.y_val),
                         ("test", splits.X_test, splits.y_test)):
            rows.append({"split": nm, "rows": len(X), "cancel_rate": round(float(y.mean()), 4)})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        disjoint = not (set(splits.X_train.index) & set(splits.X_val.index)
                        or set(splits.X_train.index) & set(splits.X_test.index)
                        or set(splits.X_val.index) & set(splits.X_test.index))
        sc = splits.preprocessor.ct.named_transformers_["num"]
        fitted_on_train = np.allclose(sc.mean_[0], splits.raw_train["lead_time_days"].mean())
        st.markdown(f"- Partitions disjoint: **{'✅ yes' if disjoint else '❌ NO'}**\n"
                    f"- Scaler fitted on train only (train mean = scaler mean): **{'✅ yes' if fitted_on_train else '❌ NO'}**\n"
                    f"- Split happens **before** preprocessing and any selector fit.")
    with d2:
        trap_rows = [{"trap": c, "type": ("collinear" if c in TRAP_COLLINEAR else
                                          "zero-variance" if c in TRAP_VARIANCE else "noise"),
                      "variance": float(splits.X_train[c].var()) if c in splits.X_train else None}
                     for c in sorted(TRAPS)]
        st.markdown("**Planted traps** (a good selector should drop these)")
        st.dataframe(pd.DataFrame(trap_rows), hide_index=True, width="stretch")

    st.subheader("Distributions")
    feat = st.selectbox("Feature", [c for c in df.columns if c != TARGET], index=0, key="dist_feat")
    if pd.api.types.is_numeric_dtype(df[feat]):
        st.plotly_chart(px.histogram(df, x=feat, color=df[TARGET].map({0: "Kept", 1: "Canceled"}),
                                     barmode="overlay", opacity=0.65, nbins=50), width="stretch")
    else:
        ct = df.groupby(feat)[TARGET].agg(["mean", "count"]).reset_index()
        st.plotly_chart(px.bar(ct, x=feat, y="mean", text="count", labels={"mean": "cancel rate"}),
                        width="stretch")
    with st.expander("Summary statistics"):
        st.dataframe(df.describe(include="all").T, width="stretch")

# ----------------------------------------------------------------------------- tab 2
with tabs[1]:
    st.subheader("Interactive Feature Selection Lab")
    splits = load_splits(n_rows)
    cats = ["filter", "wrapper", "embedded", "hybrid"]
    c1, c2 = st.columns([1, 2])
    with c1:
        cat = st.selectbox("Paradigm", cats, key="lab_cat")
        names = [m for m, v in METHOD_CATALOG.items() if v["category"] == cat]
        method = st.selectbox("Method", names, format_func=lambda m: METHOD_CATALOG[m]["label"], key="lab_method")
        st.caption(f"✅ {METHOD_CATALOG[method]['pros']}  \n⚠️ {METHOD_CATALOG[method]['cons']}")
    with c2:
        st.markdown("**Hyper-parameters**")
        defaults = method_hyperparameters(method)
        if method.startswith("variance"):
            defaults["corr_threshold"] = corr_thr
        params: dict = {}
        cols = st.columns(3)
        for i, (k, v) in enumerate(defaults.items()):
            with cols[i % 3]:
                key = f"p_{method}_{k}"
                if isinstance(v, bool):
                    params[k] = st.checkbox(k, v, key=key)
                elif isinstance(v, int):
                    params[k] = int(st.number_input(k, value=v, step=1, key=key))
                elif isinstance(v, float):
                    params[k] = float(st.number_input(k, value=v, format="%.4f", key=key))
                else:
                    params[k] = st.text_input(k, str(v), key=key)
    if st.button("▶ Run selection", type="primary", key="lab_run"):
        with st.spinner(f"Running {method} on {len(splits.X_train):,} training rows…"):
            try:
                sel = build_selector(method, **params)
                sel.fit(splits.X_train, splits.y_train, splits.X_val, splits.y_val)
                res = sel.get_report()
                _, res.downstream_metrics = evaluate_subset(res.selected_features, splits.X_train,
                                                            splits.y_train, splits.X_test, splits.y_test)
                st.session_state["lab_result"] = res
            except Exception as exc:  # surface errors in the UI rather than crashing
                st.session_state.pop("lab_result", None)
                st.error(f"Selection failed: {exc}")
    res = st.session_state.get("lab_result")
    if res is not None:
        m = res.downstream_metrics
        k1, k2, k3, k4, k5, k6 = st.columns(6)
        k1.metric("Selected", f"{len(res.selected_features)} / {len(splits.feature_names)}")
        k2.metric("ROC-AUC (test)", f"{m['roc_auc']:.4f}")
        k3.metric("PR-AUC", f"{m['pr_auc']:.4f}")
        k4.metric("Log-loss", f"{m['log_loss']:.4f}")
        k5.metric("Runtime", f"{res.execution_time_sec:.2f}s")
        k6.metric("Device", res.device_used.upper())
        scores = pd.DataFrame({"feature": list(res.feature_scores), "score": list(res.feature_scores.values())})
        scores["status"] = np.where(scores.feature.isin(res.selected_features), "selected", "rejected")
        scores["trap"] = scores.feature.map(lambda f: "⚠ trap" if f.split("__")[0] in TRAPS else "")
        scores = scores.sort_values("score", ascending=True)
        fig = px.bar(scores, x="score", y="feature", color="status", orientation="h",
                     color_discrete_map={"selected": "#059669", "rejected": "#9ca3af"},
                     hover_data=["trap"], height=max(380, 18 * len(scores)))
        fig.update_layout(margin=dict(l=0, r=0, t=10, b=0))
        a, b = st.columns([3, 2])
        a.plotly_chart(fig, width="stretch")
        with b:
            st.markdown("**✅ Selected**")
            st.write(", ".join(f"`{f}`" for f in res.selected_features) or "—")
            st.markdown("**❌ Rejected**")
            st.write(", ".join(f"`{f}`" for f in res.dropped_features) or "—")
            kept_traps = sorted(f for f in res.selected_features if f.split("__")[0] in TRAPS)
            if kept_traps:
                st.error(f"Traps retained: {', '.join(kept_traps)}")
            else:
                st.success("All planted traps rejected 🎯")
        ex = res.extras
        if "cv_curve" in ex:
            cv = ex["cv_curve"]
            f = go.Figure(go.Scatter(x=cv["n_features"], y=cv["mean_auc"], mode="lines+markers",
                                     error_y=dict(type="data", array=cv["std_auc"])))
            f.update_layout(title="RFECV cross-validated ROC-AUC vs. number of features",
                            xaxis_title="# features", yaxis_title="CV ROC-AUC")
            st.plotly_chart(f, width="stretch")
        if "loss_curve" in ex:
            h = ex["loss_curve"]
            f = go.Figure()
            f.add_scatter(x=h["epoch"], y=h["train_loss"], name="train loss (BCE + L2,1)")
            f.add_scatter(x=h["epoch"], y=h["penalty"], name="group-lasso penalty")
            f.add_scatter(x=h["epoch"], y=h["val_auc"], name="val ROC-AUC", yaxis="y2")
            f.update_layout(title="PyTorch Group-Lasso training curves", xaxis_title="epoch",
                            yaxis2=dict(overlaying="y", side="right", title="val AUC"))
            st.plotly_chart(f, width="stretch")
        if "status" in ex:
            st.markdown("**Boruta status**")
            st.dataframe(pd.DataFrame({"feature": list(ex["status"]), "status": list(ex["status"].values()),
                                       "hits": [ex["hits"][k] for k in ex["status"]]})
                         .sort_values("hits", ascending=False), hide_index=True, width="stretch")
        if "lower_bound" in ex:
            lb = pd.DataFrame({"feature": list(ex["lower_bound"]), "mean_minus_k_sigma": list(ex["lower_bound"].values())})
            st.plotly_chart(px.bar(lb.sort_values("mean_minus_k_sigma"), x="mean_minus_k_sigma", y="feature",
                                   orientation="h", title="Permutation: μ(ΔAUC) − 1.5σ  (keep if > 0)",
                                   height=max(380, 18 * len(lb))), width="stretch")
        if "curve" in ex:
            st.plotly_chart(px.line(x=ex["curve"]["n_features"], y=ex["curve"]["val_auc"], markers=True,
                                    labels={"x": "# features", "y": "val ROC-AUC"}, title="SHAP-RFE curve"),
                            width="stretch")
        if "stages" in ex:
            st.markdown("**Consensus funnel stages**")
            st.dataframe(pd.DataFrame([{"stage": s["stage"], "kept": s["kept"], "dropped": ", ".join(s["dropped"])}
                                       for s in ex["stages"]]), hide_index=True, width="stretch")
        if "collinear_pairs" in ex:
            st.markdown(f"Low-variance dropped: `{ex['low_variance_dropped']}`")
            st.dataframe(pd.DataFrame(ex["collinear_pairs"]), hide_index=True, width="stretch")

# ----------------------------------------------------------------------------- tab 3
with tabs[2]:
    st.subheader("Cross-paradigm benchmark & consensus matrix")
    if arts is None:
        st.info("Artifacts missing.")
    else:
        bench = arts["bench"].copy()
        show = bench.rename(columns={"dimensionality_reduction_pct": "reduction_%"})
        st.dataframe(show.sort_values(metric_key, ascending=not higher_better).style.format(
            {c: "{:.4f}" for c in ["roc_auc", "pr_auc", "log_loss", "brier_score", "val_roc_auc", "inference_latency_ms"]}),
            width="stretch", hide_index=True)
        sel = bench[bench.method != BASELINE].copy()
        base_val = float(bench.loc[bench.method == BASELINE, metric_key].iloc[0])
        sel["category_c"] = sel["category"]
        fig = px.scatter(sel, x="n_features", y=metric_key, color="execution_time_sec", symbol="category",
                         hover_name="method", color_continuous_scale="Viridis", size_max=14,
                         labels={"execution_time_sec": "time (s)"}, height=480)
        fig.update_traces(marker=dict(size=13, line=dict(width=1, color="white")))
        # Pareto frontier: fewer features and a better metric dominate
        order = sel.sort_values(["n_features", metric_key], ascending=[True, not higher_better])
        best, front = None, []
        for _, r in order.iterrows():
            v = r[metric_key]
            if best is None or (v > best if higher_better else v < best):
                best = v
                front.append(r)
        fr = pd.DataFrame(front)
        fig.add_scatter(x=fr["n_features"], y=fr[metric_key], mode="lines", name="Pareto frontier",
                        line=dict(color="#111827", dash="dot"))
        fig.add_hline(y=base_val, line_dash="dash", line_color="#6b7280",
                      annotation_text=f"full-feature baseline ({metric_label})")
        fig.update_layout(title=f"Pareto: feature count vs {metric_label} (colour = execution time)")
        st.plotly_chart(fig, width="stretch")

        st.markdown("**Jaccard similarity / feature-selection agreement**")
        jac = arts["jaccard"]
        st.plotly_chart(px.imshow(jac, color_continuous_scale="Viridis", zmin=0, zmax=1, text_auto=".2f",
                                  aspect="auto", height=720), width="stretch")
        freq = pd.Series({f: sum(f in v for k, v in arts["selected"].items() if k != BASELINE)
                          for f in arts["selected"][BASELINE]}).sort_values()
        agree = px.bar(x=freq.values, y=freq.index, orientation="h", height=620,
                       labels={"x": "# methods selecting the feature (of 19)", "y": ""},
                       title="Feature agreement across all methods")
        st.plotly_chart(agree, width="stretch")

# ----------------------------------------------------------------------------- tab 4
with tabs[3]:
    st.subheader("Live booking propensity & what-if simulator")
    if arts is None:
        st.info("Artifacts missing.")
    else:
        splits_main = load_splits(CFG["data"]["n_samples"])
        pre = splits_main.preprocessor
        f1, f2, f3 = st.columns(3)
        lead = f1.slider("lead_time_days", 0, 400, 150, key="wi_lead")
        adr = f1.slider("adr_usd", 40, 600, 180, key="wi_adr")
        tier = f2.selectbox("loyalty_tier", ["None", "Silver", "Gold", "Platinum", "Titanium"], key="wi_tier")
        dep = f2.selectbox("deposit_type", ["No_Deposit", "Non_Refundable", "Partial_Deposit"], index=1, key="wi_dep")
        seg = f3.selectbox("market_segment", ["Direct_Web", "Mobile_App", "OTA_Expedia", "OTA_Booking", "Corporate", "Group"], index=3, key="wi_seg")
        pc = f3.slider("past_cancellations", 0, 8, 1, key="wi_pc")
        booking = dict(lead_time_days=lead, adr_usd=adr, loyalty_tier=tier, deposit_type=dep,
                       market_segment=seg, past_cancellations=pc)
        base_b, lean_b = load_model(arts["registry"]["baseline"]), load_model(arts["registry"]["consensus"])
        pb, pl = predict_booking(base_b, pre, booking), predict_booking(lean_b, pre, booking)
        a, b = st.columns(2)
        for col, title, p in ((a, f"Full-feature baseline ({len(base_b.features)}f)", pb),
                              (b, f"Lean consensus model ({len(lean_b.features)}f)", pl)):
            with col:
                st.markdown(f"#### {title}")
                gauge = go.Figure(go.Indicator(
                    mode="gauge+number", value=p["cancellation_probability"] * 100, number={"suffix": "%"},
                    gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#111827"},
                           "steps": [{"range": [0, 33], "color": "#bbf7d0"}, {"range": [33, 66], "color": "#fde68a"},
                                     {"range": [66, 100], "color": "#fecaca"}]}))
                gauge.update_layout(height=230, margin=dict(l=10, r=10, t=10, b=0))
                st.plotly_chart(gauge, width="stretch")
                tier_color = {"Low": "green", "Medium": "orange", "High": "red"}[p["risk_tier"]]
                st.markdown(f"Risk tier: **:{tier_color}[{p['risk_tier']}]**")
                tf = pd.DataFrame(p["top_features"])
                st.plotly_chart(px.bar(tf.iloc[::-1], x="contribution", y="feature", orientation="h",
                                       color="direction", height=260,
                                       color_discrete_map={"increases_risk": "#dc2626", "decreases_risk": "#2563eb"}),
                                width="stretch")
        st.metric("Δ probability (lean − baseline)",
                  f"{(pl['cancellation_probability'] - pb['cancellation_probability']) * 100:+.2f} pp")
        sweep = []
        for lt in range(0, 401, 20):
            bk = {**booking, "lead_time_days": lt}
            sweep.append({"lead_time_days": lt, "baseline": predict_booking(base_b, pre, bk)["cancellation_probability"],
                          "consensus": predict_booking(lean_b, pre, bk)["cancellation_probability"]})
        st.plotly_chart(px.line(pd.DataFrame(sweep), x="lead_time_days", y=["baseline", "consensus"],
                                title="What-if sweep: lead time vs cancellation probability (other inputs fixed)",
                                labels={"value": "P(cancel)"}), width="stretch")

# ----------------------------------------------------------------------------- tab 5
with tabs[4]:
    st.subheader("API explorer & telemetry")
    base_url = st.text_input("API base URL", f"http://{CFG['api']['host']}:{CFG['api']['port']}", key="api_base")
    sample_booking = {"model": "consensus", "booking": {"lead_time_days": 200, "adr_usd": 250, "loyalty_tier": "None",
                                                         "deposit_type": "Non_Refundable", "market_segment": "OTA_Booking",
                                                         "past_cancellations": 2}}
    endpoints = {"GET /api/v1/health": ("GET", "/api/v1/health", None),
                 "GET /api/v1/methods": ("GET", "/api/v1/methods", None),
                 "GET /api/v1/benchmark": ("GET", "/api/v1/benchmark", None),
                 "POST /api/v1/select": ("POST", "/api/v1/select", {"method": "anova_f", "params": {"top_k": 10}}),
                 "POST /api/v1/predict": ("POST", "/api/v1/predict", sample_booking)}
    ep = st.selectbox("Endpoint", list(endpoints), key="api_ep")
    verb, path, body = endpoints[ep]
    body_txt = st.text_area("Request body (JSON)", json.dumps(body, indent=2) if body else "", height=190,
                            disabled=body is None, key=f"api_body_{ep}")
    st.markdown(f"[Open Swagger UI]({base_url}/apidocs/)")
    if st.button("Send request", type="primary", key="api_send"):
        try:
            t0 = time.perf_counter()
            r = requests.request(verb, base_url + path, json=json.loads(body_txt) if body else None, timeout=120)
            ms = (time.perf_counter() - t0) * 1000
            if r.ok:
                st.success(f"HTTP {r.status_code} · {ms:.0f} ms")
            else:
                st.error(f"HTTP {r.status_code} · {ms:.0f} ms")
            st.json(r.json())
        except requests.exceptions.ConnectionError:
            st.error("API not reachable. Start it with `python -m src.api.app`.")
        except Exception as exc:
            st.error(f"Request failed: {exc}")

    st.markdown("### Telemetry logs")
    auto = st.toggle("Auto-refresh every 3 s", value=False, key="log_auto")
    n_lines = st.slider("Lines", 5, 200, 30, key="log_lines")

    def _logs() -> None:
        c1, c2 = st.columns(2)
        for col, fname in ((c1, "pipeline.jsonl"), (c2, "api_requests.jsonl")):
            with col:
                st.markdown(f"**output/logs/{fname}**")
                rows = tail_jsonl(LOG_DIR / fname, n_lines)
                if rows:
                    st.dataframe(pd.DataFrame(rows).iloc[::-1], hide_index=True, width="stretch", height=360)
                else:
                    st.caption("No entries yet.")

    _frag = st.fragment(run_every=3)(_logs) if auto else st.fragment(_logs)
    _frag()

# ----------------------------------------------------------------------------- tab 6
with tabs[5]:
    st.subheader("End-to-end flows: data → split → preprocess → selection → validation → test & serving")
    fl = load_flows()
    if fl is None:
        st.info("Run `python -m src.flows` (or the orchestrator) to generate flow metrics.")
    else:
        d, base = fl["data"], fl["baseline"]
        paradigm = st.radio("Paradigm", ["filter", "wrapper", "embedded", "hybrid"], horizontal=True,
                            key="flow_paradigm")
        flows = [f for f in fl["flows"] if f["paradigm"] == paradigm]
        st.caption(f"{len(flows)} example flows for **{paradigm}** · full-feature baseline: "
                   f"{base['n_features']} features, test ROC-AUC {base['test']['roc_auc']:.4f}")

        def fmt(v: float, n: int = 4) -> str:
            return f"{v:.{n}f}"

        for f in flows:
            s, v, te, ov = f["selection"], f["val"], f["test"], f["overall"]
            with st.container(border=True):
                st.markdown(f"### {METHOD_CATALOG[f['method']]['label']}  \n`{f['method']}`")
                c = st.columns(6)
                with c[0]:
                    st.markdown("**① Data**")
                    st.metric("Rows", f"{d['rows']:,}")
                    st.caption(f"{d['raw_features']} raw cols · {d['cancel_rate']:.1%} cancel · {d['planted_traps']} traps")
                with c[1]:
                    st.markdown("**② Split**")
                    st.metric("Train rows", f"{d['train_rows']:,}")
                    st.caption(f"val {d['val_rows']:,} · test {d['test_rows']:,} · stratified · "
                               f"disjoint {'✅' if d['disjoint'] else '❌'}")
                with c[2]:
                    st.markdown("**③ Preprocess**")
                    st.metric("Encoded features", d["encoded_features"])
                    st.caption("fit on train only")
                with c[3]:
                    st.markdown("**④ Selection**")
                    st.metric("Selected", f"{s['n_selected']} / {d['encoded_features']}",
                              f"-{s['reduction_pct']}% dims", delta_color="off")
                    st.caption(f"{s['runtime_sec']:.2f}s · {s['device'].upper()} · "
                               f"traps dropped {s['traps_dropped']}/{d['planted_traps']}")
                with c[4]:
                    st.markdown("**⑤ Validation model**")
                    st.metric("Val ROC-AUC", fmt(v["roc_auc"]))
                    st.caption(f"PR-AUC {fmt(v['pr_auc'])} · LogLoss {fmt(v['log_loss'])}")
                with c[5]:
                    st.markdown("**⑥ Test & serving**")
                    st.metric("Test ROC-AUC", fmt(te["roc_auc"]), f"{ov['delta_auc_vs_baseline']:+.4f} vs baseline")
                    st.caption(f"PR-AUC {fmt(te['pr_auc'])} · Brier {fmt(te['brier_score'])} · "
                               f"{te['inference_latency_ms']:.2f} ms")

                a, b = st.columns([3, 2])
                with a:
                    sub = pd.DataFrame(f["substages"])
                    fig = go.Figure()
                    fig.add_bar(x=sub["name"], y=sub["n_features"], name="# features", marker_color="#93c5fd",
                                text=sub["n_features"], yaxis="y")
                    fig.add_scatter(x=sub["name"], y=sub["val_roc_auc"], name="val ROC-AUC", yaxis="y2",
                                    mode="lines+markers", line=dict(color="#dc2626"))
                    fig.update_layout(title="Metrics at each selection step", height=330,
                                      margin=dict(l=0, r=0, t=40, b=0), yaxis=dict(title="features"),
                                      yaxis2=dict(overlaying="y", side="right", title="val AUC"),
                                      legend=dict(orientation="h", y=-0.35))
                    st.plotly_chart(fig, width="stretch", key=f"sub_{f['method']}")
                with b:
                    st.markdown("**Example bookings through this flow**")
                    ex = pd.DataFrame([{"booking": e["name"], "P(cancel)": e["probability"], "tier": e["risk_tier"],
                                        "top drivers": ", ".join(e["top_features"])} for e in f["examples"]])
                    st.dataframe(ex, hide_index=True, width="stretch")
                    st.caption(f"Traps retained: {', '.join(s['traps_kept']) or 'none'}")

        st.markdown("### Overall metrics (all example flows vs baseline)")
        rows = [{"paradigm": "baseline", "method": BASELINE, "features": base["n_features"],
                 "val_auc": base["val"]["roc_auc"], "test_auc": base["test"]["roc_auc"],
                 "test_pr_auc": base["test"]["pr_auc"], "test_logloss": base["test"]["log_loss"],
                 "Δauc_vs_base": 0.0, "latency_ms": base["test"]["inference_latency_ms"],
                 "latency_gain_%": 0.0, "traps_kept": len(TRAPS), "runtime_s": 0.0}]
        for f in fl["flows"]:
            rows.append({"paradigm": f["paradigm"], "method": f["method"], "features": f["selection"]["n_selected"],
                         "val_auc": f["val"]["roc_auc"], "test_auc": f["test"]["roc_auc"],
                         "test_pr_auc": f["test"]["pr_auc"], "test_logloss": f["test"]["log_loss"],
                         "Δauc_vs_base": f["overall"]["delta_auc_vs_baseline"],
                         "latency_ms": f["test"]["inference_latency_ms"],
                         "latency_gain_%": f["overall"]["latency_gain_pct"],
                         "traps_kept": len(f["selection"]["traps_kept"]), "runtime_s": f["selection"]["runtime_sec"]})
        ovt = pd.DataFrame(rows)
        fmts = {c: "{:.4f}" for c in ["val_auc", "test_auc", "test_pr_auc", "test_logloss", "Δauc_vs_base"]}
        fmts.update({"latency_ms": "{:.2f}", "latency_gain_%": "{:.1f}", "runtime_s": "{:.2f}"})
        st.dataframe(ovt.style.format(fmts), hide_index=True, width="stretch")
        o1, o2 = st.columns(2)
        with o1:
            figo = px.scatter(ovt, x="features", y="test_auc", color="paradigm", symbol="paradigm", text="method",
                              size="traps_kept", size_max=24,
                              title="Overall: features vs test ROC-AUC (bubble = traps kept)",
                              color_discrete_map=CAT_COLORS, height=430)
            figo.update_traces(textposition="top center", textfont_size=9)
            st.plotly_chart(figo, width="stretch", key="overall_scatter")
        with o2:
            figt = px.bar(ovt[ovt.paradigm != "baseline"], x="method", y="traps_kept", color="paradigm",
                          color_discrete_map=CAT_COLORS,
                          title=f"Planted traps still selected (of {d['planted_traps']}; lower is better)", height=430)
            st.plotly_chart(figt, width="stretch", key="overall_traps")
        gap = max(abs(f["overall"]["val_test_gap"]) for f in fl["flows"])
        st.caption(f"Largest validation–test ROC-AUC gap across flows: {gap:.3f}.")
