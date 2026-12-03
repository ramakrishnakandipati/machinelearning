// Title, TOC, summary, context, end-to-end documentation and all models.
const { HEX, X0, CW, TOP } = require("./lib");
const F = require("./facts");
const { d, UC, SHORT, NAMES, f, pct, int } = F;

const SECTIONS = [
  ["Context and key terms", "The three forecasting problems and why counts differ"],
  ["End-to-end flow", "High-level documentation, stage by stage"],
  ["All models", "Eight count models and how each works"],
  ["Model comparison", "Every model, every use case, every metric"],
  ["Flow and stage metrics", "Six example flows, stage by stage, then overall"],
  ["Scenarios in Streamlit", "A revenue manager's story in screenshots"],
  ["Conclusions", "Takeaways, recommendations, limits, next steps"],
  ["Appendix", "Settings, API, formulas, tests, artifacts"],
  ["Glossary", "Domain and modeling terms, abbreviations"],
];
const STAGES = ["Data", "Diagnostics", "Split", "Features", "Cross-validation", "Holdout test", "Serving", "What-if"];

const MODEL_INFO = {
  poisson_glm: ["Log-linear regression for the expected count, with log(exposure) as a fixed offset.",
    ["Fit by maximum likelihood (statsmodels)", "Assumes variance equals the mean", "Coefficients read as rate multipliers"],
    "Fast, explainable baseline; its mean forecast is competitive on covers.", "Intervals are far too narrow when data are overdispersed."],
  nb_glm: ["Poisson regression plus a dispersion parameter α, so variance = μ + αμ².",
    ["α and coefficients estimated jointly (NB2 maximum likelihood)", "Poisson fit supplies the starting values", "One α per use case"],
    "Realistic intervals with little extra cost.", "A single α cannot vary by situation; linear effects only."],
  hurdle: ["Two stages: will anything happen, and if so how many?",
    ["Stage 1: logistic model for P(Y > 0)", "Stage 2: zero-truncated negative binomial for positive counts", "Combined into one predictive distribution"],
    "Handles excess zeros; each stage is explainable.", "Linear effects; two sets of coefficients to maintain."],
  zinb_glm: ["Mixture of 'structural zero' and an ordinary negative binomial.",
    ["Logistic model for the structural-zero probability π", "NB2 for the remaining counts", "Joint maximum likelihood; fitted only when zeros are at least 40%"],
    "Best distribution fit on cancellations.", "Used for cancellations only; not exposed by the API."],
  xgb_poisson: ["Gradient boosted trees with the Poisson objective.",
    ["base_margin = log(exposure) + global log rate", "tree_method = hist, device = cuda", "Early stopping on the validation window"],
    "Captures non-linear effects and interactions; best booking deviance.", "Predicts a mean only; Poisson intervals are too narrow."],
  xgb_nb_gpu: ["Boosted trees with a custom negative binomial objective.",
    ["Poisson first pass estimates α", "Vectorised NB gradient and hessian (hessian floored)", "α re-estimated on the final means"],
    "Tree flexibility plus realistic intervals, on GPU.", "One α per use case; custom objective to maintain."],
  lgbm_poisson: ["Leaf-wise boosted trees with the Poisson objective.",
    ["init_score = log(exposure) + global log rate", "Tries device = gpu, falls back to CPU", "This build has no GPU support, so it ran on CPU"],
    "A second boosting implementation as a cross-check.", "Poisson intervals; leaderboard comparator only."],
  pytorch_deep_nb: ["Residual neural network with entity embeddings and distribution heads.",
    ["Mean head: μ = exposure × exp(linear)", "Dispersion head: α = softplus(linear) + 0.0001", "Optional zero gate π for ZINB (cancellations)", "CUDA mixed precision, early stopping"],
    "α varies row by row; best or near-best distribution fit.", "Least explainable; slowest to train."],
};

module.exports = function part1(ctx) {
  const bk = d.board.room_bookings, cv = d.board.walkin_covers;
  ctx.titleSlide("Hospitality Count Forecasting Platform",
    "End-to-end flow, every model, and the metrics that compare them: room pickup, restaurant covers and group cancellations",
    "All data in this deck is synthetic. Numbers come from model version " + d.version + ".");

  let s = ctx.slide("Table of contents");
  SECTIONS.forEach(([title, sub], i) => {
    const col = i < 5 ? 0 : 1, row = i % 5;
    const x = col ? 5.1 : X0, y = TOP + row * 0.8;
    s.addShape("rect", { x, y, w: 4.4, h: 0.7, fill: { color: HEX.pale }, line: { color: HEX.pale, width: 0 } });
    s.addText(String(i + 1), { x: x + 0.1, y: y + 0.15, w: 0.4, h: 0.4, fontSize: 14, bold: true, color: HEX.white, fill: { color: HEX.teal }, align: "center", valign: "middle", margin: 0 });
    ctx.text(s, title, { x: x + 0.62, y: y + 0.08, w: 3.1, h: 0.3, size: 13, bold: true, color: HEX.navy });
    ctx.text(s, sub, { x: x + 0.62, y: y + 0.39, w: 3.2, h: 0.26, size: 10, color: HEX.slate });
    ctx.text(s, String(ctx.pages[title] ?? ""), { x: x + 3.75, y: y + 0.08, w: 0.5, h: 0.3, size: 12, bold: true, color: HEX.teal, align: "right" });
  });

  s = ctx.slide("Executive summary");
  const o = d.flows.overall;
  [[int(o.rows), "synthetic rows, 3 use cases", HEX.navy], ["8", "count models compared", HEX.teal],
    [pct(cv.pytorch_deep_nb.coverage_80), `covers: Deep NB 80% interval coverage (Poisson ${pct(cv.poisson_glm.coverage_80)})`, HEX.green],
    [`${o.examples_in_80} of ${o.flows}`, "example actuals inside the 80% interval", HEX.purple]]
    .forEach(([value, label, fill], i) => ctx.stat(s, { x: X0 + i * 2.28, y: TOP, w: 2.15, h: 1.2, value, label, fill }));
  ctx.bullets(s, [
    ["Biggest gain is in uncertainty. ", "Negative binomial, hurdle, ZINB and deep models give far better predictive distributions than Poisson."],
    ["Point accuracy differs much less. ", `Booking wMAPE ranges ${f(bk[F.best("room_bookings", "wmape", -1)].wmape, 3)} to ${f(bk[F.best("room_bookings", "wmape", 1)].wmape, 3)}; on covers the Poisson GLM is competitive.`],
    ["No single winner. ", UC.map((u) => `${SHORT[u]}: ${NAMES[F.best(u, "nb_log_likelihood", 1)]}`).join("; ") + " (best holdout log-likelihood)."],
    ["Platform runs end to end ", `on an ${d.gpu}: training, REST API, six-tab Streamlit app and automated browser verification.`],
    ["Not yet production ready: ", "synthetic data, no censoring correction, no API authentication."],
  ], { y: 2.55, h: 2.6, size: 13 });

  // ---------------- 1 context
  ctx.section(SECTIONS[0][0], SECTIONS[0][1]);
  s = ctx.slide("Three hospitality counting problems");
  [["Daily room bookings (pickup)", ["Grain: property, stay date, days to arrival, market segment", "Exposure: available rooms", "Behaviour: seasonality, lead-time acceleration, sold-out censoring", "Decision: pricing and inventory control"], HEX.blue],
    ["Walk-in restaurant covers", ["Grain: outlet, service date, meal period", "Exposure: operating hours × table turns", "Behaviour: weather shocks, weekend spikes, strong overdispersion", "Decision: staffing and food purchasing"], HEX.brass],
    ["Group cancellations", ["Grain: property, stay date, lead-time bucket", "Exposure: group rooms on books", "Behaviour: mostly zeros, with bursty block cancellations", "Decision: overbooking and contract terms"], HEX.purple]]
    .forEach(([title, body, accent], i) => ctx.card(s, { x: X0 + i * 3.05, y: TOP, w: 2.9, h: 3.8, title, body: body.map((b) => b), accent, size: 12 }));

  s = ctx.slide("Why count data needs its own models");
  ctx.table(s, ["Property", "What it means", "Consequence if ignored", "Platform response"], [
    ["Non-negative integers", "0, 1, 2, … never -0.4", "Impossible forecasts", "Count likelihoods"],
    ["Exposure", "More rooms, more bookings", "Capacity read as demand", "log(exposure) offset"],
    ["Overdispersion", "Variance > mean", "Intervals far too narrow", "Negative binomial"],
    ["Excess zeros", "More zeros than expected", "Zero risk misjudged", "Hurdle / ZINB"],
    ["Censoring", "Sales capped by inventory", "Demand understated", "Flagged and reported"],
  ], { colW: [1.8, 2.3, 2.4, 2.5], rowH: 0.45, size: 12 });
  ctx.text(s, "Variance model: Var(Y) = μ + αμ². α = 0 is Poisson; larger α means more spread.", { y: 4.4, size: 13, italic: true, color: HEX.slate });

  s = ctx.slide("The data at a glance");
  ctx.table(s, ["Metric", ...UC.map((u) => SHORT[u])], [
    ["Rows", ...UC.map((u) => int(d.flows.use_cases[u].data.rows))],
    ["Mean count", ...UC.map((u) => f(d.flows.use_cases[u].data.mean_count))],
    ["Variance", ...UC.map((u) => f(d.flows.use_cases[u].data.variance, 1))],
    ["Zero share", ...UC.map((u) => pct(d.flows.use_cases[u].data.zero_share, 1))],
    ["Censored share", ...UC.map((u) => pct(d.flows.use_cases[u].data.censored_share, 2))],
    ["Exposure column", "available_rooms", "seat_turn_capacity", "rooms_on_books"],
  ], { colW: [2.4, 2.2, 2.2, 2.2], rowH: 0.4, size: 12 });
  ctx.text(s, `Period: starts ${d.config.data.start_date}, ${d.config.data.n_days} days; ${d.config.data.n_properties} properties and ${d.config.data.n_outlets} outlets; seed ${d.config.seed}.`, { y: 4.2, color: HEX.slate });

  s = ctx.slide("Key domain terms");
  [["Pickup", "Rooms booked for a stay date during a given lead-time window."],
    ["Days to arrival (DTA)", "Days between the forecast date and the stay date."],
    ["BAR rate ratio", "Our Best Available Rate divided by the competitive set's rate."],
    ["Cover", "One guest served in a restaurant."],
    ["Rooms on books", "Rooms already reserved for a future date."],
    ["STLY", "Same Time Last Year: the matching weekday 364 days earlier."]]
    .forEach(([title, body], i) => ctx.card(s, { x: X0 + (i % 3) * 3.05, y: TOP + Math.floor(i / 3) * 1.75, w: 2.9, h: 1.6, title, body, size: 12 }));

  // ---------------- 2 end-to-end documentation
  ctx.section(SECTIONS[1][0], SECTIONS[1][1]);
  s = ctx.slide("End-to-end flow in one picture");
  ctx.chain(s, STAGES, { y: 1.2, h: 0.9 });
  ctx.table(s, ["Stage", "Input", "Output", "Code"], [
    ["1 Data", "Configuration, seed", "Three count datasets", "src/data/synthetic_generator.py"],
    ["2 Diagnostics", "Pre-holdout rows", "Dispersion, zeros, family", "src/data/diagnostics.py"],
    ["3 Split", "Service dates", "Folds, validation, holdout", "src/models/trainer.py"],
    ["4 Features", "Rows + history", "Point-in-time feature matrix", "src/data/features.py"],
    ["5 Cross-validation", "Three folds", "Champion per use case", "src/models/trainer.py"],
    ["6 Holdout test", "Last 90 days", "Leaderboard, PIT", "src/evaluation/metrics.py"],
    ["7 Serving", "Business record", "Mean, intervals, PMF", "src/inference.py, api/app.py"],
    ["8 What-if", "Record + shock", "Baseline vs scenario", "api/app.py, ui/"],
  ], { y: 2.3, colW: [1.7, 1.9, 2.4, 3.0], rowH: 0.3 });

  s = ctx.slide("Platform architecture");
  [["Offline pipeline", ["python -m src.models.trainer", "Generate → diagnose → split → train → evaluate", "Writes output/models, metrics, data, logs"], HEX.blue],
    ["Artifacts", ["Models and feature builders (joblib)", "History snapshot per series", "leaderboard, diagnostics, flow_metrics JSON", "Version-stamped manifest"], HEX.brass],
    ["Serving", ["Flask API + Swagger (port " + d.config.api.port + ")", "ModelRegistry on one compute thread", "JSONL request telemetry"], HEX.green],
    ["Workbench", ["Streamlit, six tabs (port " + d.config.ui.port + ")", "Charts read artifacts", "Live forecasts call the API"], HEX.purple]]
    .forEach(([title, body, accent], i) => ctx.card(s, { x: X0 + i * 2.3, y: 1.5, w: 2.1, h: 2.9, title, body, accent }));
  [0, 1, 2].forEach((i) => s.addShape("rightArrow", { x: X0 + i * 2.3 + 2.11, y: 2.8, w: 0.18, h: 0.2, fill: { color: HEX.slate }, line: { color: HEX.slate, width: 0 } }));

  const stage = (i, title, bullets, side) => {
    const slide = ctx.slide(`Stage ${i + 1}: ${title}`);
    ctx.chain(slide, STAGES, { y: 0.98, h: 0.55, size: 8, active: i });
    ctx.bullets(slide, bullets, { y: 1.75, w: 5.4, h: 3.3, size: 13 });
    ctx.card(slide, { x: 6.15, y: 1.75, w: 3.35, h: 3.15, title: side[0], body: side[1], size: 11 });
  };
  stage(0, "synthetic data", [
    ["Gamma-Poisson draws ", "give controlled overdispersion."],
    ["Unobserved shocks: ", "weather, convention surges, segment differences."],
    ["Structural zeros ", "for far lead times and cancellations; block cancellations create bursts."],
    ["Capacity censoring ", "flags sold-out nights; true latent demand is kept for analysis only."],
  ], ["Why synthetic", ["Ground truth is known, so censoring and zero mechanisms can be checked.", "", "It cannot show how the models perform on a real hotel."]]);
  stage(1, "diagnostics and family choice", [
    ["Variance / mean ratio ", "and conditional Pearson dispersion φ = χ² / df."],
    ["Cameron-Trivedi test ", "for overdispersion."],
    ["Zero check: ", "observed P(Y=0) against the Poisson expectation."],
    ["Rule: ", "zeros ≥ 20% and excess ≥ 10 points → Hurdle/ZINB; else φ > 1.2 and p < 0.05 → NB; else Poisson."],
  ], ["Result per use case", UC.map((u) => `${SHORT[u]}: ${d.diagnostics[u].recommended_family} (φ ${f(d.diagnostics[u].pearson_dispersion_phi)})`)]);
  const sp = d.config.split;
  stage(2, "time-ordered splits", [
    ["Split by service date only; ", "never at random."],
    ["Holdout: ", `the last ${sp.test_days} days, untouched until final scoring.`],
    ["Validation: ", `${sp.val_days} days before it, for early stopping.`],
    ["Rolling origin: ", `${sp.cv_folds} expanding folds of ${sp.fold_days} days, all ending before the holdout.`],
  ], ["Timeline", ["train … → validation → holdout", "", "Fold 1: train → val → test", "Fold 2: longer train → val → test", "Fold 3: longer still → val → test"]]);
  stage(3, "leak-free features", [
    ["Calendar: ", "day-of-week and Fourier day-of-year terms."],
    ["Lead time: ", "log lead and exponential decay."],
    ["History: ", "7-day velocity, 28-day trend, STLY ratio."],
    ["Drivers: ", "rate ratio, forecast precipitation, local event."],
    ["Offset: ", "log(exposure), exposure clipped at 0.001."],
  ], ["Leakage controls", ["History uses only counts observed strictly before as_of_date.", "Weather is a noisy forecast, not the outcome.", "latent_demand and is_sold_out are never inputs.", "A test tampers with future counts and confirms features do not change."]]);
  stage(4, "cross-validation", [
    ["Every model ", "is refitted on each rolling-origin fold."],
    ["Champion: ", "the servable model with the best mean CV log-likelihood."],
    ["Chosen before ", "looking at the holdout, so the holdout stays an honest check."],
  ], ["Champions", UC.map((u) => `${SHORT[u]}: ${NAMES[d.flows.use_cases[u].champion]}`)]);
  stage(5, "holdout test and metrics", [
    ["Log-likelihood: ", "fit of the whole distribution (higher is better)."],
    ["Poisson deviance: ", "mean-forecast error suited to counts (lower is better)."],
    ["wMAPE, MAE, RMSE: ", "point errors."],
    ["80% and 95% coverage: ", "how often the actual falls inside the interval."],
    ["PIT histogram: ", "flat means well calibrated."],
  ], ["Holdout window", [`${d.flows.use_cases.room_bookings.split.test_start} to ${d.flows.use_cases.room_bookings.split.test_end}`, `${int(d.flows.overall.holdout_rows)} rows in total`]]);
  stage(6, "serving", [
    ["GET /health ", "models loaded, GPU and memory."],
    ["POST /api/v1/diagnostics ", "dispersion and zero tests on your counts."],
    ["POST /api/v1/predict ", "single or batch: mean, variance, α, 80%/95% intervals, optional PMF."],
    ["POST /api/v1/simulate_shock ", "baseline against scenario over up to 60 days."],
    ["Validation: ", "bad input returns 400; missing models return 503."],
  ], ["Same code path", ["Serving rebuilds features with the training function and the saved history.", "A test checks served values equal batch holdout predictions."]]);
  stage(7, "what-if scenarios", [
    ["Levers: ", "rate ratio, event, precipitation, exposure."],
    ["Window: ", "apply the shock to chosen days within the horizon."],
    ["Output: ", "mean and 80% band per day, totals, change, first shocked day's distribution, CSV."],
  ], ["Read with care", ["These are model sensitivities, not causal effects.", "Test price changes with controlled experiments."]]);

  s = ctx.slide("GPU acceleration and reproducibility");
  ctx.table(s, ["Component", "Accelerator used", "Fallback"], [
    ["PyTorch deep network", "CUDA, mixed precision, pinned memory", "CPU"],
    ["XGBoost (both objectives)", "tree_method=hist, device=cuda", "CPU"],
    ["LightGBM", "CPU (build lacks GPU support)", "Automatic"],
    ["statsmodels / SciPy GLMs", "CPU", "Not applicable"],
  ], { colW: [3, 4, 2], rowH: 0.42, size: 12 });
  ctx.bullets(s, [`Hardware used: ${d.gpu}.`, `Seed ${d.config.seed} for Python, NumPy and torch; FORCE_CPU=1 forces CPU.`, "Retraining on GPU can move metrics slightly."], { y: 3.5, h: 1.5, size: 13 });

  s = ctx.slide("Repository map and how to run");
  ctx.table(s, ["Path", "Purpose"], [
    ["config/config.yaml", "Sizes, splits, hyper-parameters, ports"], ["src/data/", "Generator, diagnostics, features, schema"],
    ["src/models/", "GLMs, boosting, deep net, distributions, trainer"], ["src/inference.py, src/flows.py", "Model registry; end-to-end flow metrics"],
    ["api/app.py, ui/streamlit_app.py", "REST API; six-tab workbench"], ["tests/", "pytest suite and Playwright verification"],
  ], { colW: [3.4, 5.6], rowH: 0.3 });
  ["python -m src.models.trainer", "python -m api.app", "streamlit run ui/streamlit_app.py", "pytest", "python tests/verify_e2e_playwright.py"]
    .forEach((cmd, i) => ctx.text(s, cmd, { x: i < 3 ? X0 : 5.0, y: 3.5 + (i % 3) * 0.36, w: 4.4, size: 12, face: "Consolas", color: HEX.teal }));

  // ---------------- 3 all models
  ctx.section(SECTIONS[2][0], SECTIONS[2][1]);
  s = ctx.slide("Model line-up");
  ctx.table(s, ["Model", "Family", "Predictive distribution", "Device", "In API"], F.ORDER.map((m) => [
    NAMES[m], m.startsWith("xgb") || m.startsWith("lgbm") ? "Boosted trees" : m === "pytorch_deep_nb" ? "Neural network" : "Statistical GLM",
    { poisson_glm: "Poisson", nb_glm: "NB", hurdle: "Hurdle NB", zinb_glm: "ZINB", xgb_poisson: "Poisson", xgb_nb_gpu: "NB", lgbm_poisson: "Poisson", pytorch_deep_nb: "NB or ZINB" }[m],
    m === "xgb_poisson" || m === "xgb_nb_gpu" || m === "pytorch_deep_nb" ? "cuda" : "cpu",
    F.SERVED.includes(m) ? "Yes" : "No",
  ]), { colW: [2.3, 2.0, 2.4, 1.2, 1.1], rowH: 0.36, size: 12 });

  F.ORDER.forEach((m) => {
    const [summary, how, strength, limit] = MODEL_INFO[m];
    const slide = ctx.slide(`Model: ${m === "pytorch_deep_nb" ? "Deep NB / ZINB network" : NAMES[m]}`);
    ctx.text(slide, summary, { h: 0.5, size: 14, color: HEX.teal, bold: true });
    ctx.text(slide, "How it works", { y: 1.65, w: 4.2, size: 12, bold: true, color: HEX.navy });
    ctx.bullets(slide, how, { y: 1.95, w: 4.3, h: 1.6, size: 12, gap: 4 });
    ctx.card(slide, { x: 5.1, y: 1.65, w: 4.4, h: 0.9, title: "Strength", body: strength, accent: HEX.green });
    ctx.card(slide, { x: 5.1, y: 2.65, w: 4.4, h: 0.9, title: "Limit", body: limit, accent: HEX.red });
    ctx.table(slide, ["Holdout", "Log-lik. (rank)", "Deviance (rank)", "wMAPE", "80% cover", "Fit s"], UC.map((u) => {
      const e = d.board[u][m];
      if (!e) return [SHORT[u], "not fitted", "-", "-", "-", "-"];
      return [SHORT[u], `${f(e.nb_log_likelihood, 3)} (${F.rank(u, "nb_log_likelihood", 1, m)}/${F.models(u).length})`,
        `${f(e.poisson_deviance, 3)} (${F.rank(u, "poisson_deviance", -1, m)}/${F.models(u).length})`, f(e.wmape, 3), pct(e.coverage_80), f(e.train_seconds)];
    }), { y: 3.75, colW: [2.2, 1.8, 1.8, 1.1, 1.2, 0.9], rowH: 0.3 });
  });

  return SECTIONS;
};
module.exports.SECTIONS = SECTIONS;
module.exports.STAGES = STAGES;
