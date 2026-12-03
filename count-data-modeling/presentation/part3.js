// Conclusions, appendix, glossary and abbreviations.
const { HEX, X0, TOP } = require("./lib");
const F = require("./facts");
const { d, UC, SHORT, NAMES, f, pct, signed } = F;
const { SECTIONS } = require("./part1");

const GLOSSARY = {
  "Hospitality domain terms": [
    ["Pickup", "New rooms booked for a stay date within a lead-time window."], ["Booking curve", "How reservations accumulate as the stay date approaches."],
    ["Pace", "Booking progress compared with a reference such as last year."], ["Lead time / DTA", "Days between booking (or forecasting) and arrival."],
    ["Stay date", "The night the guest occupies the room."], ["Market segment", "Demand type: transient, corporate or group."],
    ["Transient", "Individual leisure or business guests booking on their own."], ["Group block", "Rooms held together for an event or organisation."],
    ["Rooms on books", "Rooms already reserved for a future date."], ["Available rooms", "Rooms that can still be sold; the booking exposure."],
    ["BAR", "Best Available Rate: the lowest unrestricted public rate."], ["Competitive set", "Comparable hotels used as a price benchmark."],
    ["Rate ratio", "Own rate divided by the competitive set's rate."], ["Price elasticity", "How strongly demand responds to price."],
    ["Sold out", "All sellable inventory is taken; further demand is not recorded."], ["Unconstrained demand", "Demand there would be without capacity limits."],
    ["Cancellation", "A reservation withdrawn before arrival."], ["Overbooking", "Selling beyond capacity to offset expected cancellations and no-shows."],
    ["Cover", "One guest served in a restaurant."], ["Walk-in", "A guest arriving without a reservation."],
    ["Meal period", "Breakfast, lunch or dinner service."], ["Table turn", "One use of a table by a party; turns per hour measure throughput."],
    ["Outlet", "A food and beverage venue."], ["Revenue management", "Selling the right inventory at the right price and time."],
  ],
  "Count-modeling terms": [
    ["Count data", "Non-negative integers that tally events."], ["Exposure", "The size of the opportunity for events to occur."],
    ["Offset", "log(exposure) added with a fixed coefficient of 1."], ["Poisson", "Count distribution whose variance equals its mean."],
    ["Overdispersion", "Variance larger than the mean."], ["Negative binomial", "Count distribution with an extra spread parameter α."],
    ["Dispersion α", "Controls extra variance: Var = μ + αμ²."], ["Pearson φ", "Chi-square statistic over degrees of freedom; about 1 for Poisson."],
    ["Zero inflation", "More zeros than the base distribution predicts."], ["Hurdle model", "Models zero versus positive, then the positive size."],
    ["ZINB", "Mixture of structural zeros and a negative binomial."], ["Censoring", "The true value is only known to be at least the observed one."],
    ["GLM", "Regression with a link function and a chosen distribution."], ["Log link", "Models the logarithm of the mean."],
    ["Maximum likelihood", "Chooses parameters that make the data most probable."], ["PMF", "Probability of each possible count."],
    ["Prediction interval", "Range expected to contain the outcome with a stated probability."], ["Gradient boosting", "Trees added one by one to correct earlier errors."],
    ["Embedding", "A learned numeric vector representing a category."], ["Early stopping", "Stop training when validation error stops improving."],
  ],
  "Evaluation and engineering terms": [
    ["Log-likelihood", "Mean log probability of the actuals; higher is better."], ["Poisson deviance", "Count-appropriate error of the mean; lower is better."],
    ["wMAPE", "Total absolute error divided by total actuals."], ["MAE / RMSE", "Average absolute error / root of mean squared error."],
    ["Coverage", "Share of actuals inside an interval."], ["PIT", "Maps each actual through its predicted CDF; should be uniform."],
    ["Calibration", "Agreement between predicted probabilities and outcomes."], ["Holdout", "Data kept aside for the final test."],
    ["Rolling origin", "Repeated train-then-test with the cut-off moving forward."], ["Data leakage", "Using information not available at forecast time."],
    ["As-of date", "The date a forecast is made; later data are excluded."], ["Fourier terms", "Sine and cosine pairs describing seasonality."],
    ["Champion", "The model selected for use."], ["Artifact", "A saved output such as a model or metrics file."],
    ["REST API", "Web interface other systems call over HTTP."], ["Mixed precision", "Using 16-bit and 32-bit arithmetic to speed GPU work."],
  ],
};
const ABBREVIATIONS = [
  ["ADR", "Average Daily Rate"], ["AMP", "Automatic Mixed Precision"], ["API", "Application Programming Interface"], ["BAR", "Best Available Rate"],
  ["CDF", "Cumulative Distribution Function"], ["CORS", "Cross-Origin Resource Sharing"], ["CPU", "Central Processing Unit"], ["CSV", "Comma-Separated Values"],
  ["CUDA", "Compute Unified Device Architecture"], ["CV", "Cross-Validation"], ["DTA", "Days To Arrival"], ["E2E", "End to End"],
  ["F&B", "Food and Beverage"], ["GBDT", "Gradient Boosted Decision Trees"], ["GLM", "Generalised Linear Model"], ["GPU", "Graphics Processing Unit"],
  ["HTTP", "Hypertext Transfer Protocol"], ["JSON", "JavaScript Object Notation"], ["JSONL", "JSON Lines"], ["LightGBM", "Light Gradient Boosting Machine"],
  ["MAE", "Mean Absolute Error"], ["MLE", "Maximum Likelihood Estimation"], ["NB / NB2", "Negative Binomial (quadratic variance)"], ["NLL", "Negative Log-Likelihood"],
  ["PIT", "Probability Integral Transform"], ["PMF", "Probability Mass Function"], ["PMS", "Property Management System"], ["REST", "Representational State Transfer"],
  ["RM", "Revenue Management"], ["RMSE", "Root Mean Squared Error"], ["RMS", "Revenue Management System"], ["STLY", "Same Time Last Year"],
  ["UI", "User Interface"], ["VRAM", "Video Random Access Memory"], ["wMAPE", "Weighted Mean Absolute Percentage Error"], ["XGBoost", "Extreme Gradient Boosting"],
  ["ZINB", "Zero-Inflated Negative Binomial"], ["α", "Dispersion parameter"], ["μ", "Expected count"], ["π", "Structural-zero probability"], ["φ", "Pearson dispersion ratio"],
];

module.exports = function part3(ctx) {
  const uc = d.flows.use_cases;
  ctx.section(SECTIONS[6][0], SECTIONS[6][1]);
  let s = ctx.slide("Takeaways");
  ctx.bullets(s, [
    ["Diagnose first. ", "All three use cases are overdispersed; two have excess zeros."],
    ["Use a distribution, not just a mean. ", UC.map((u) => `${SHORT[u]} log-likelihood gain over Poisson ${signed(uc[u].vs_poisson.log_likelihood_gain)}`).join("; ") + "."],
    ["Complexity buys little point accuracy. ", "Boosting helps booking deviance; on covers a Poisson GLM is as good for the mean."],
    ["Simple zero-aware models compete. ", "Hurdle and ZINB match or beat the neural network on cancellations."],
    ["Calibration differs by use case. ", UC.map((u) => `${SHORT[u]} 80% coverage ${pct(uc[u].holdout.coverage_80)}`).join(", ") + "."],
  ], { size: 15, gap: 12 });

  s = ctx.slide("Recommendations by use case");
  [["Room bookings", [`Serve ${NAMES[uc.room_bookings.champion]} for distributions.`, "Keep XGBoost NB as a faster challenger.", "Add censoring correction before using peak forecasts for pricing."], HEX.blue],
    ["Walk-in covers", [`Serve ${NAMES[uc.walkin_covers.champion]} or NB GLM; their fit is very close.`, "Staff to the 80% range, not the mean.", "Never use Poisson intervals here."], HEX.brass],
    ["Group cancellations", [`Serve the ${NAMES[uc.group_cancellations.champion]} model: simple and explainable.`, "Plan overbooking from probabilities, not the average.", "Treat price what-ifs as hypotheses."], HEX.purple]]
    .forEach(([title, body, accent], i) => ctx.card(s, { x: X0 + i * 3.05, y: TOP, w: 2.9, h: 3.6, title, body, accent, size: 13 }));

  s = ctx.slide("Limitations");
  ctx.bullets(s, [
    "All data are synthetic: results do not predict performance on a real property.",
    "Models train on capped counts, so sold-out forecasts understate true demand.",
    "Forecasts beyond the history reuse the latest history features; days to arrival snaps to trained values.",
    "What-if outputs are sensitivities; a large cancellation response to price is likely overstated.",
    "The API runs on Flask's development server without authentication or rate limiting.",
    "Inference is confined to one thread to avoid a native crash; scale with processes.",
    "One seed and one holdout period; small model differences are not significance-tested.",
  ], { size: 14, gap: 9 });

  s = ctx.slide("Next steps");
  ctx.table(s, ["Priority", "Action", "Why"], [
    ["1", "Backtest on real PMS and point-of-sale data", "Synthetic results are not evidence"],
    ["2", "Add censored likelihood or demand unconstraining", "Correct peak-night demand"],
    ["3", "Production server, authentication, monitoring", "Safe exposure of the API"],
    ["4", "Bootstrap or multi-period significance checks", "Separate real gains from noise"],
    ["5", "Drift and calibration monitoring, scheduled retraining", "Keep intervals honest"],
    ["6", "Controlled price tests", "Measure causal price response"],
  ], { colW: [0.9, 4.6, 3.5], rowH: 0.42, size: 12 });

  // ---------------- appendix
  ctx.section(SECTIONS[7][0], SECTIONS[7][1]);
  const m = d.config.models;
  const kv = (o) => Object.entries(o).map(([k, v]) => [k, String(v)]);
  s = ctx.slide("A1. Boosting hyper-parameters");
  ctx.table(s, ["XGBoost", "Value"], [["num_boost_round", m.xgboost.num_boost_round], ["early_stopping_rounds", m.xgboost.early_stopping_rounds], ...kv(m.xgboost.params)], { w: 4.35, colW: [2.9, 1.45] });
  ctx.table(s, ["LightGBM", "Value"], [["num_boost_round", m.lightgbm.num_boost_round], ["early_stopping_rounds", m.lightgbm.early_stopping_rounds], ...kv(m.lightgbm.params)], { x: 5.15, w: 4.35, colW: [2.9, 1.45] });

  s = ctx.slide("A2. Deep network settings");
  ctx.table(s, ["Setting", "Value"], kv(m.deep), { w: 4.35, colW: [2.9, 1.45], rowH: 0.34 });
  ctx.table(s, ["Use case", "Head", "Epochs run"], UC.map((u) => [SHORT[u], d.deep[u].zero_inflated ? "ZINB" : "NB", d.deep[u].epochs]), { x: 5.15, w: 4.35, colW: [2.35, 0.9, 1.1], rowH: 0.34 });
  ctx.text(s, "AdamW, cosine learning-rate schedule, gradient clipping at 5.", { x: 5.15, y: 2.8, w: 4.35, h: 0.6, size: 12, color: HEX.slate });

  s = ctx.slide("A3. API example: predict");
  const p = d.api_example.response.predictions[0];
  const shown = { mu: +f(p.mu), variance: +f(p.variance), alpha: +f(p.alpha, 3), p10: p.p10, p50: p.p50, p90: p.p90, interval_80: p.interval_80, interval_95: p.interval_95 };
  [["Request: POST /api/v1/predict", d.api_example.request, 0.5], ["Response (first prediction, abridged)", shown, 5.1]].forEach(([title, body, x]) => {
    ctx.text(s, title, { x, w: 4.4, size: 12, bold: true, color: HEX.navy });
    s.addText(JSON.stringify(body, null, 1).replace(/\[\s+(\S+),\s+(\S+)\s+\]/g, "[$1, $2]"), { x, y: 1.5, w: 4.4, h: 3.5, fontSize: 10, fontFace: "Consolas", color: HEX.ink, fill: { color: HEX.pale }, valign: "top", margin: 6 });
  });

  s = ctx.slide("A4. Formulas");
  ctx.table(s, ["Quantity", "Formula"], [
    ["Mean with exposure", "μ = exposure × exp(xᵀβ)"], ["NB variance", "μ + αμ²"], ["Pearson dispersion", "φ = Σ (y − μ)² / μ  ÷  residual df"],
    ["Poisson deviance", "2 × mean[ y ln(y/μ) − (y − μ) ]"], ["NB gradient (log mean)", "(μ − y) / (1 + αμ)"], ["NB hessian", "μ(1 + αy) / (1 + αμ)²"],
    ["ZINB probability of zero", "π + (1 − π) × NB(0)"], ["Hurdle probability, k > 0", "P(Y>0) × NB(k) / (1 − NB(0))"],
    ["wMAPE", "Σ |y − μ|  ÷  Σ y"], ["Randomised PIT", "F(y−1) + u × [F(y) − F(y−1)], u uniform"],
  ], { colW: [3.2, 5.8], rowH: 0.33, size: 12 });

  s = ctx.slide("A5. Testing and verification");
  ctx.bullets(s, [
    ["Unit and integration tests: ", "generator, offsets, leakage, full-rank design, distribution maths, gradients, every model, API, flows."],
    ["Train/serve consistency: ", "served flow predictions equal batch holdout predictions."],
    ["End-to-end script: ", "trains, starts API and UI, asserts endpoints, drives Swagger and all six tabs, fails on browser errors, saves screenshots."],
    ["Run: ", "pytest   and   python tests/verify_e2e_playwright.py"],
  ], { size: 14, gap: 11 });

  s = ctx.slide("A6. Artifacts and outputs");
  ctx.table(s, ["Location", "Content"], [
    ["output/models/<use case>/", "Models, feature builder, history snapshot"], ["output/models/manifest.json", "Version, split sizes, training history"],
    ["output/metrics/leaderboard.json", "Holdout, CV and censoring metrics"], ["output/metrics/diagnostics.json", "Dispersion and zero tests"],
    ["output/metrics/flow_metrics.json", "Stage and overall flow metrics"], ["output/data/", "Datasets and holdout predictions"],
    ["output/logs/", "Pipeline and API request logs (JSONL)"], ["output/screenshots/", "Verification screenshots"],
  ], { colW: [3.8, 5.2], rowH: 0.36, size: 12 });

  s = ctx.slide("A7. Engineering issues found and fixed");
  ctx.table(s, ["Issue", "Fix"], [
    ["API crashed when XGBoost and PyTorch ran on different request threads", "All compute on one dedicated thread"],
    ["Exit code 127 from GPU boosters freed on the wrong thread", "Release models on the compute thread"],
    ["Hurdle quantiles off by one at exact ties", "Numerical tolerance"],
    ["Rank-deficient GLM design for cancellations", "Drop redundant columns"],
    ["Swagger page script error", "Complete the Swagger configuration"],
  ], { colW: [5.6, 3.4], rowH: 0.45, size: 12 });

  // ---------------- glossary
  ctx.section(SECTIONS[8][0], SECTIONS[8][1]);
  const chunks = (list, n) => Array.from({ length: Math.ceil(list.length / n) }, (_, i) => list.slice(i * n, (i + 1) * n));
  Object.entries(GLOSSARY).forEach(([title, terms]) => {
    const parts = chunks(terms, 10);
    parts.forEach((part, i) => {
      const slide = ctx.slide(parts.length > 1 ? `${title} (${i + 1}/${parts.length})` : title);
      ctx.table(slide, ["Term", "Meaning"], part, { colW: [2.4, 6.6], rowH: 0.35, size: 12 });
    });
  });
  chunks(ABBREVIATIONS, 22).forEach((part, i, all) => {
    const slide = ctx.slide(`Abbreviations (${i + 1}/${all.length})`);
    const half = Math.ceil(part.length / 2);
    [part.slice(0, half), part.slice(half)].forEach((rows, k) =>
      ctx.table(slide, ["Short", "Meaning"], rows, { x: X0 + k * 4.55, w: 4.45, colW: [1.0, 3.45], rowH: 0.32, size: 11 }));
  });
};
