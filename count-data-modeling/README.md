# Hospitality Count Modeling and Forecasting Platform

GPU-accelerated count forecasting with uncertainty for three hospitality problems, on **synthetic data**.

| Use case | Grain | Exposure | Rows |
|---|---|---|---|
| `room_bookings` | property, stay date, days to arrival, segment | `available_rooms` | 48,600 |
| `walkin_covers` | outlet, service date, meal period | `operating_hours * table_turns` | 16,200 |
| `group_cancellations` | property, stay date, lead-time bucket | `rooms_on_books` | 10,800 |

## Setup

Python 3.12. Run every command from this folder.

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu132   # CUDA build
pip install -r requirements.txt
playwright install chromium
```

Without a GPU everything falls back to CPU. Set `FORCE_CPU=1` to force it.

## Run

```bash
python -m src.models.trainer          # data, diagnostics, CV, training, artifacts (about 2 minutes on an RTX 3090)
python -m api.app                     # API on http://127.0.0.1:5000, Swagger at /apidocs/
streamlit run ui/streamlit_app.py     # UI on http://localhost:8501 (start the API first for tabs 4 and 5)
python -m src.flows                   # rebuild flow metrics (the trainer already does this)
pytest                                # unit and integration tests
python tests/verify_e2e_playwright.py # trains, serves, asserts, screenshots (ports 5000 and 8501 must be free)
```

Options: `trainer --quick` (small budget), `trainer --use-case walkin_covers`,
`verify_e2e_playwright.py --skip-train`. `HCM_OUTPUT_DIR` redirects outputs and `API_URL` points the UI at another API.

## Layout

```text
config/config.yaml      sizes, splits, hyperparameters, ports
src/data/               generator, diagnostics, point-in-time features, schema
src/models/             GLMs, hurdle/ZINB, XGBoost/LightGBM, DeepNBNet, distributions, trainer
src/evaluation/         metrics
src/inference.py        model registry shared by the API and tests
api/app.py              Flask API
src/flows.py            end-to-end flow metrics
ui/streamlit_app.py     six-tab workbench
tests/                  pytest suite and Playwright verification
output/                 models/, metrics/, data/, logs/, screenshots/
```

## API

```bash
curl -X POST http://127.0.0.1:5000/api/v1/predict -H "Content-Type: application/json" -d '{
  "use_case": "walkin_covers", "model_type": "pytorch_deep_nb",
  "record": {"outlet_id": "OUTLET_1", "service_date": "2025-12-20", "meal_period": "dinner",
             "rate_ratio": 1.05, "weather_precip": 8, "is_event": 0}}'
```

* `GET /health`, `POST /api/v1/diagnostics`, `POST /api/v1/predict`, `POST /api/v1/simulate_shock`
* `model_type`: `poisson_glm`, `nb_glm`, `hurdle`, `xgb_nb_gpu`, `pytorch_deep_nb`
* `exposure` defaults to the entity's training median. `velocity_7`, `trend_28` and `stly_ratio` come from
  saved history and can be overridden.
* Shock fields: `rate_ratio`, `is_event`, `weather_precip`, `exposure`, `exposure_multiplier`;
  `shock_days` are zero-based offsets.
* Requests are logged to `output/logs/api_requests.jsonl`.

## Method

* **Splits** are by service date: three expanding rolling-origin folds, then an untouched 90-day holdout.
* **No leakage:** history features use only counts observed strictly before `as_of_date`; weather is a noisy
  forecast; `latent_demand` and `is_sold_out` are never inputs.
* **Models:** Poisson GLM, NB2 MLE, hurdle (logistic + zero-truncated NB), XGBoost Poisson and custom NB,
  LightGBM Poisson, `DeepNBNet`, plus a ZINB GLM when zeros are at least 40%. The deep net switches to ZINB
  under the same rule (cancellations).
* **`nb_log_likelihood`** is the mean log probability under each model's own predictive distribution.
  Poisson models are therefore scored as Poisson.

## End-to-end flows (tab 6, `src/flows.py`)

```mermaid
flowchart LR
  A[1 Data] --> B[2 Diagnostics] --> C[3 Split] --> D[4 Features]
  D --> E[5 Cross-validation] --> F[6 Holdout test] --> G[7 Serving] --> H[8 What-if]
```

Each use case has two example flows. An example is a real holdout row, picked by its inputs only (never by its
actual count). The champion is the servable model with the best cross-validated log-likelihood. Stages 1-3, 5
and 6 are shared by a use case; stages 4, 7 and 8 are specific to the example. Values are written to
`output/metrics/flow_metrics.json`. The numbers below are from one run and can shift slightly on retraining.

### Stage 1-3: data, diagnostics, split

| Metric | Room bookings | Walk-in covers | Group cancellations |
|---|---|---|---|
| Rows | 48,600 | 16,200 | 10,800 |
| Mean / variance | 3.53 / 15.6 | 46.02 / 1485 | 1.90 / 30.1 |
| Zero share | 24.9% | 0.0% | 71.7% |
| Censored share | 1.54% | 0% | 0% |
| Pearson dispersion φ | 2.47 | 10.66 | 12.91 |
| Excess zeros vs Poisson | 12.0% | 0.0% | 48.1% |
| Recommended family | Hurdle / ZINB | NB / Deep NB | Hurdle / ZINB |
| Train / validation / holdout | 40,500 / 3,240 / 4,860 | 13,500 / 1,080 / 1,620 | 9,000 / 720 / 1,080 |

Holdout window for all three: 2025-09-18 to 2025-12-16.

### Stage 4: features per example

| Flow | Example | Input highlights | As-of date (lead) | Velocity / trend | STLY |
|---|---|---|---|---|---|
| B1 | Weekend event night, transient | PROP_2, stay 2025-09-19, rate 1.28, event | 2025-09-16 (3d) | +0.07 / -0.13 | 1.40 |
| B2 | Midweek group demand | PROP_2, stay 2025-09-23, rate 0.92 | 2025-08-24 (30d) | -0.60 / -0.25 | 0.50 |
| C1 | Dry Saturday dinner | OUTLET_1, 2025-09-20, no rain | 2025-09-19 (1d) | -0.10 / -0.04 | 1.20 |
| C2 | Rainy weekday lunch | OUTLET_1, 2025-09-18, 20.8 mm | 2025-09-17 (1d) | +0.02 / +0.10 | 0.69 |
| G1 | Within 7 days, priced high | PROP_1, stay 2025-09-18, rate 1.10 | 2025-09-11 (7d) | -0.09 / +0.03 | 0.50 |
| G2 | 90+ days out, priced low | PROP_2, stay 2025-09-21, rate 0.90 | 2025-03-25 (180d) | -0.25 / +0.13 | 0.50 |

### Stage 5-6: cross-validation and holdout (overall metrics)

| Metric | Room bookings | Walk-in covers | Group cancellations |
|---|---|---|---|
| Champion | `pytorch_deep_nb` | `pytorch_deep_nb` | `hurdle` |
| CV log-likelihood / deviance | -2.128 / 2.326 | -4.329 / 10.733 | -1.329 / 5.900 |
| Holdout log-likelihood (Poisson GLM) | -1.986 (-2.278) | -4.150 (-6.665) | -1.329 (-3.365) |
| Holdout deviance (Poisson GLM) | 2.124 (2.307) | 7.991 (7.987) | 5.649 (5.787) |
| Holdout wMAPE (Poisson GLM) | 0.607 (0.633) | 0.344 (0.339) | 1.472 (1.484) |
| MAE / RMSE | 1.92 / 2.65 | 14.57 / 21.52 | 2.80 / 5.18 |
| 80% coverage (Poisson GLM) | 89% (77%) | 83% (40%) | 94% (62%) |
| 95% coverage (Poisson GLM) | 98% (90%) | 96% (57%) | 98% (84%) |

### Stage 7-8: serving and what-if per example

| Flow | Predicted | Actual | 80% interval | P(actual) | What-if | Scenario mean (change) |
|---|---|---|---|---|---|---|
| B1 | 6.53 | 4 | 3 to 11 | 11.5% | rate -10% | 7.34 (+12.5%) |
| B2 | 0.30 | 1 | 0 to 1 | 11.4% | rate -10% | 0.31 (+4.4%) |
| C1 | 51.43 | 31 | 25 to 82 | 1.6% | add 20 mm rain | 37.97 (-26.2%) |
| C2 | 11.27 | 6 | 4 to 21 | 6.4% | remove rain | 14.08 (+24.9%) |
| G1 | 1.99 | 2 | 0 to 7 | 6.5% | rate -10% | 1.74 (-12.7%) |
| G2 | 0.97 | 0 | 0 to 1 | 88.2% | rate -10% | 0.33 (-65.8%) |

All six actuals fall inside their 80% interval. Six examples illustrate the flow; they do not measure model
quality, which is what the holdout table is for.

**What-if results are model sensitivities, not causal effects.** G2's -66% is a warning case: its price is already
low and the cut moves it towards the edge of the training range. The generator adds a step in zero probability
below a rate ratio of 0.92, which the hurdle model approximates with a smooth curve, so it likely overstates the
effect. Do not price from it without controlled tests.

### Flow screenshots

* [Room bookings](output/screenshots/tab6_flows_room_bookings.png)
* [Walk-in covers](output/screenshots/tab6_flows_walkin_covers.png)
* [Group cancellations](output/screenshots/tab6_flows_group_cancellations.png)

![Room booking flows](output/screenshots/tab6_flows_room_bookings.png)

## Streamlit screenshots

Captured by `tests/verify_e2e_playwright.py` (light theme).

| Tab | Screenshot |
|---|---|
| 1 Data and dispersion | ![Tab 1](output/screenshots/tab1.png) |
| 2 Features and censoring | ![Tab 2](output/screenshots/tab2.png) |
| 3 Leaderboard and calibration | ![Tab 3](output/screenshots/tab3.png) |
| 4 Live forecaster | ![Tab 4](output/screenshots/tab4.png) |
| 5 Shock simulator | ![Tab 5](output/screenshots/tab5.png) |

Swagger UI: [swagger_apidocs.png](output/screenshots/swagger_apidocs.png)

## Presentation

`presentation/Hospitality_Count_Forecasting_E2E_Presentation.pptx` (120 slides): end-to-end flow, all models, comparisons,
stage and flow metrics, a Streamlit screenshot story, appendix and glossary. See `presentation/README.md` to rebuild it.

## Reading the results

See `output/metrics/leaderboard.json` or tab 3.

* The main gain from NB, hurdle, ZINB and deep models is in the **distribution** (log-likelihood, interval
  coverage), most visibly against Poisson on covers and cancellations. Point accuracy differs far less.
* No model wins everywhere. Boosted models lead on booking deviance; hurdle/ZINB are very competitive on
  cancellations; differences between the NB-type models on covers are small.
* Cancellation wMAPE exceeds 1 because most actuals are zero. Use the distribution, not the point forecast.

## Limitations

* Synthetic data: the results say nothing about performance on real hotel data.
* Models train on capacity-censored counts, so sold-out forecasts estimate constrained demand, not true demand.
* Forecasts past the end of the history reuse the latest history features.
* `days_to_arrival` is snapped to the nearest trained value (0, 1, 3, 7, 14, 30).
* LightGBM's pip/conda builds usually lack GPU support; it then prints a "Fatal" line and falls back to CPU.
* All inference runs on one thread. Mixing XGBoost CUDA and PyTorch across request threads crashed the
  process on Windows; see `src/inference.py`. Scale with more processes, not threads. The exit hook it needs
  uses the private `threading._register_atexit`.
* `python -m api.app` runs Flask's development server with no authentication or rate limiting. Add a
  production WSGI server and access control before exposing it.
