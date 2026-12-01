# Hospitality Feature Selection & Predictive Modeling Platform

GPU-accelerated benchmark of **19 feature-selection methods** across the four paradigms (filter, wrapper, embedded, hybrid/permutation) on a synthetic **hotel booking-cancellation** dataset with deliberately planted traps. It ships a Flask REST API with Swagger, a 6-tab Streamlit app, pytest tests and Playwright end-to-end verification.

Verified on an RTX 3090 (CUDA 13.2, torch 2.15, XGBoost 3.4). Without CUDA everything falls back to CPU automatically.

## Setup

```bash
pip install -r requirements.txt
playwright install chromium                 # only for tests/verify_e2e.py

python -m src.selectors.orchestrator        # train + benchmark -> output/artifacts/  (~2.5 min on GPU)
python -m src.api.app                       # Flask API  -> http://127.0.0.1:5000  (Swagger: /apidocs/)
streamlit run src/ui/streamlit_app.py       # UI         -> http://localhost:8501

pytest tests/test_selectors.py tests/test_api.py -v
python -m src.flows                         # (re)build per-stage flow metrics (also run by the orchestrator)
python tests/verify_e2e.py                  # starts both servers, drives them, saves screenshots
```

## Architecture

```mermaid
flowchart LR
    G[generator.py<br/>15k bookings + traps] --> S[Stratified split<br/>train / val / test]
    S --> P[Preprocessor<br/>fit on TRAIN only]
    P --> F[Filter]
    P --> W[Wrapper]
    P --> E[Embedded<br/>incl. PyTorch Group-Lasso]
    P --> H[Hybrid / Permutation<br/>Boruta, OOF, SHAP-RFE, Funnel]
    F & W & E & H --> O[orchestrator.py<br/>downstream GPU XGBoost<br/>metrics, Jaccard, registry]
    O --> A[(output/artifacts)]
    A --> API[Flask API + Swagger]
    A --> UI[Streamlit 5 tabs]
    UI -. requests .-> API
```

```mermaid
sequenceDiagram
    participant U as Client / Streamlit
    participant A as Flask API
    participant M as Model bundle (joblib)
    U->>A: POST /api/v1/predict {model, booking}
    A->>A: Pydantic validation (422 on error)
    A->>M: preprocess + XGBoost on selected subset
    M-->>A: probability + TreeSHAP contributions
    A-->>U: probability, risk tier, top features
    A->>A: append to output/logs/api_requests.jsonl
```

**Leakage control:** the split is the first operation; scalers/encoders and every selector are fitted on train only. Test data is used only for final downstream metrics, and the canonical model per category is chosen on validation AUC.

## Dataset traps (what selectors must catch)

| Trap | Features |
|---|---|
| Collinear (ρ≈0.99) | `adr_with_resort_fee` (≈ `adr_usd`), `total_stay_revenue` (= ADR × nights) |
| Zero / near-zero variance | `constant_region_code`, `legacy_pms_flag` (99.9 % zeros) |
| High-cardinality noise | `session_hash_numeric`, `random_uniform_noise`, `random_gaussian_noise_1/2` |

True drivers include a non-linear `lead_time_days` × `deposit_type` interaction, so linear selectors are at a disadvantage.

## Results (15,000 rows, test split, from `output/artifacts/benchmark_results.csv`)

| Method | Category | Features | ROC-AUC | Traps kept | Time (s) |
|---|---|---|---|---|---|
| full_baseline | – | 32 | 0.7413 | 8 | – |
| variance_collinearity_pearson | filter | 28 | 0.7427 | 6 | 0.05 |
| anova_f | filter | 15 | 0.7292 | 2 | 0.01 |
| rfecv_xgb | wrapper | 24 | 0.7420 | 6 | 11.3 |
| sfs_forward | wrapper | 12 | 0.7142 | 2 | 10.0 |
| lasso_l1 | embedded | 26 | 0.7434 | 6 | 11.1 |
| lgbm_split | embedded | 21 | 0.7362 | 6 | 0.3 |
| group_lasso_mlp (CUDA) | embedded | 23 | 0.7422 | 2 | 21.7 |
| permutation_oof | hybrid | 13 | 0.7370 | 1 | 17.1 |
| boruta | hybrid | 18 | 0.7409 | 2 | 8.7 |
| consensus_funnel | hybrid | 17 | 0.7396 | 2 | 8.7 |

Takeaways: impurity/split-count and L1 selectors keep all four noise features; Boruta and OOF permutation reject every noise and zero-variance feature while keeping AUC within ~0.5 pt of the full model with 44–59 % fewer features. The two "traps kept" for Boruta and the funnel are the collinear ADR pair, which carries real signal. Differences of a few thousandths of AUC are within noise on a single split.

## End-to-end flows (Streamlit tab 6, `src/flows.py`)

Every flow runs **Data → Split → Preprocess → Feature selection → Validation model → Test & serving** and reports metrics at each stage. Each paradigm has 2–3 example methods, and each flow scores three example bookings (risky / typical / safe) through its own final model.

| Paradigm | Example flows | Stage-level detail shown |
|---|---|---|
| Filter | `variance_collinearity_pearson`, `anova_f` | features + val AUC after variance filter, then after collinearity pruning |
| Wrapper | `rfecv_xgb`, `sfs_forward` | CV-chosen optimum / forward-selected subset |
| Embedded | `lasso_l1`, `group_lasso_mlp` | selected subset, runtime, device |
| Hybrid | `permutation_oof`, `boruta`, `consensus_funnel` | funnel: 32 → 28 → 20 → 17 features with val AUC at each stage |

Per-stage metrics: rows, cancel rate and planted traps (data); train/val/test sizes and disjointness (split); encoded feature count (preprocess); selected / dropped / traps dropped / runtime / device (selection); validation ROC-AUC, PR-AUC, log-loss; test ROC-AUC, PR-AUC, Brier, latency and delta vs the full-feature baseline (test & serving). The overall table and charts compare all flows with the baseline. Values are written to `output/artifacts/flow_metrics.json`.

Overall (test split; baseline = 32 features, ROC-AUC 0.7413):

| Flow | Features | Val AUC | Test AUC | Δ vs baseline | Latency gain | Traps kept |
|---|---|---|---|---|---|---|
| variance_collinearity_pearson | 28 | 0.7548 | 0.7427 | +0.0014 | 4.5 % | 6 |
| anova_f | 15 | 0.7391 | 0.7292 | −0.0121 | 27.2 % | 2 |
| rfecv_xgb | 24 | 0.7552 | 0.7420 | +0.0007 | 12.2 % | 6 |
| sfs_forward | 12 | 0.7233 | 0.7142 | −0.0271 | 31.7 % | 2 |
| lasso_l1 | 26 | 0.7566 | 0.7434 | +0.0021 | 8.5 % | 6 |
| group_lasso_mlp | 23 | 0.7569 | 0.7422 | +0.0009 | 13.2 % | 2 |
| permutation_oof | 13 | 0.7481 | 0.7370 | −0.0043 | 26.6 % | 1 |
| boruta | 18 | 0.7537 | 0.7409 | −0.0004 | 20.2 % | 2 |
| consensus_funnel | 17 | 0.7567 | 0.7396 | −0.0017 | 21.5 % | 2 |

Latency figures are single-row CPU timings of about 0.5–0.7 ms and noisy, so treat the gain column as indicative only.

## REST API (`/apidocs/`)

| Endpoint | Purpose |
|---|---|
| `GET /api/v1/health` | status, CUDA / GPU name, loaded models, request telemetry |
| `GET /api/v1/methods` | catalogue: category, hyper-parameters, pros/cons |
| `POST /api/v1/select` | run a method live (`method`, `params`, optional `n_samples`, `candidate_features`) |
| `GET /api/v1/benchmark` | cross-paradigm table (`?include_jaccard=true`) |
| `POST /api/v1/predict` | `model` ∈ baseline/filter/wrapper/embedded/hybrid/consensus → probability, Low/Medium/High tier, top features |

Structured JSONL logs: `output/logs/pipeline.jsonl`, `output/logs/api_requests.jsonl`.

## Verification screenshots (`tests/verify_e2e.py`, zero console/page/HTTP errors)

| | |
|---|---|
| ![Swagger](output/screenshots/01_swagger_ui_overview.png) | ![Health](output/screenshots/02_swagger_health_executed.png) |
| ![Predict schema](output/screenshots/03_swagger_predict_schema.png) | ![Tab 1](output/screenshots/04_streamlit_tab1_data_leakage.png) |

- Tab 2 Selection Lab: [filter](output/screenshots/05_streamlit_tab2_filter_run.png) · [Boruta](output/screenshots/06_streamlit_tab2_boruta_run.png) · [Group-Lasso](output/screenshots/07_streamlit_tab2_group_lasso_run.png)
- Tab 3 [Benchmark & Jaccard](output/screenshots/08_streamlit_tab3_benchmark_consensus.png)
- Tab 4 [What-if simulator](output/screenshots/09_streamlit_tab4_what_if.png)
- Tab 5 [API explorer & telemetry](output/screenshots/10_streamlit_tab5_api_telemetry.png)
- Tab 6 End-to-end flows: [filter](output/screenshots/11_streamlit_tab6_flow_filter.png) · [wrapper](output/screenshots/12_streamlit_tab6_flow_wrapper.png) · [embedded](output/screenshots/13_streamlit_tab6_flow_embedded.png) · [hybrid](output/screenshots/14_streamlit_tab6_flow_hybrid.png)

![Hybrid flows](output/screenshots/14_streamlit_tab6_flow_hybrid.png)

## Presentation

`presentation/Hospitality_Feature_Selection_E2E_Presentation.pptx` (91 slides): end-to-end flow, all 19 models, comparison metrics, flow- and stage-level metrics, a Streamlit screenshot story, appendix and glossary. See `presentation/README.md` to rebuild it.

## Notes and limitations

- Flow metrics (val/test AUC, latency) are recomputed by `python -m src.flows`, so they can differ from the benchmark CSV in the last decimals only through GPU nondeterminism and timing noise.

- LightGBM pip wheels are CPU-only, so `device_used` reports `cpu` for LightGBM; XGBoost and the PyTorch Group-Lasso run on CUDA. cuML is optional and not required.
- Sequential forward/backward selection uses a logistic-regression base model on a mutual-information pre-screened pool of 25 features to stay tractable; it therefore cannot see the non-linear interaction.
- Group-Lasso uses the penalty `λ Σ_g √|g| ‖W₁[:,g]‖₂` in the loss plus weight decay on deeper layers (without it deeper layers rescale and the penalty collapses all groups).
- Data is synthetic; AUC (~0.74) reflects the injected noise level, not real hotel performance.
