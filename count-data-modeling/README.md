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
ui/streamlit_app.py     five-tab workbench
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
