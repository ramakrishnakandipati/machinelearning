// Part 1: title, TOC, summary, context, end-to-end flow (high-level documentation), all models.
const { HEX, PARADIGM_HEX, X0, CW, TOP } = require("./lib");
const d = require("./data");

const SECTIONS = [
  ["Context and key terms", "Why cancellations matter and the domain vocabulary"],
  ["End-to-end flow", "High-level documentation, stage by stage"],
  ["All models", "19 models across four paradigms"],
  ["Model comparison", "Every model vs the full-feature baseline"],
  ["Flow and stage metrics", "Metrics at each stage, per flow, and overall"],
  ["Scenarios in Streamlit", "A story told with the app's own screenshots"],
  ["Conclusions", "Takeaways, recommendations and next steps"],
  ["Appendix", "Hyper-parameters, API reference, tests, formulas"],
  ["Glossary", "Domain, ML and selection terms; abbreviations"],
];

module.exports = function part1(ctx) {
  const { pres, C } = ctx;
  const best = d.best(d.MODELS, "roc_auc");
  const minTrap = d.best(d.MODELS, "traps_kept", false);
  const lean = d.MODELS.filter((m) => m.n_features <= 18);

  // ---------------------------------------------------------------- title
  ctx.count += 1;
  let s = pres.addSlide({ masterName: "TITLE", sectionTitle: ctx.cur });
  s.addText("Hospitality Feature Selection Platform", { placeholder: "title" });
  s.addText("End-to-end flow, 19 models and the metrics that compare them: booking-cancellation propensity on GPU", { placeholder: "body" });
  ["filter", "wrapper", "embedded", "hybrid"].forEach((p, i) => {
    s.addShape(pres.ShapeType.ellipse, { x: 0.7 + i * 0.32, y: 1.0, w: 0.2, h: 0.2, fill: { color: PARADIGM_HEX[p] }, line: { color: PARADIGM_HEX[p], width: 0 }, objectName: `${p} dot` });
  });
  ctx.text(s, "Filter  |  Wrapper  |  Embedded  |  Hybrid", { x: 0.7, y: 4.5, w: 8, h: 0.35, size: 14, color: C.accent3, bold: true });
  s.addNotes("Opening: this deck documents the full platform: data, leakage-safe splitting, four feature-selection paradigms, the downstream model, the Flask API and the Streamlit app, then compares all 19 models.");

  // ---------------------------------------------------------------- TOC
  s = ctx.slide("Table of contents", "Navigation: nine sections; the appendix and glossary are reference material.");
  const colX = [0.5, 5.15];
  SECTIONS.forEach(([t, sub], i) => {
    const col = i < 5 ? 0 : 1, row = i < 5 ? i : i - 5;
    const x = colX[col], y = TOP + row * 0.78;
    s.addShape(pres.ShapeType.roundRect, { x, y, w: 4.35, h: 0.68, fill: { color: C.background2 }, line: { color: C.background2, width: 0 }, rectRadius: 0.06, objectName: `TOC ${t}` });
    s.addShape(pres.ShapeType.ellipse, { x: x + 0.12, y: y + 0.14, w: 0.4, h: 0.4, fill: { color: C.accent2 }, line: { color: C.accent2, width: 0 } });
    s.addText(String(i + 1), { x: x + 0.12, y: y + 0.14, w: 0.4, h: 0.4, fontSize: 13, bold: true, color: C.background1, align: "center", valign: "middle", margin: 0, isTextBox: true });
    s.addText(t, { x: x + 0.65, y: y + 0.05, w: 3.0, h: 0.32, fontSize: 14, bold: true, color: C.accent1, margin: 0, valign: "middle", isTextBox: true });
    s.addText(sub, { x: x + 0.65, y: y + 0.35, w: 3.05, h: 0.28, fontSize: 10, color: C.text2, margin: 0, valign: "top", isTextBox: true });
    s.addText(String(ctx.pages[t] ?? ""), { x: x + 3.7, y: y + 0.05, w: 0.55, h: 0.32, fontSize: 12, bold: true, color: C.accent2, align: "right", margin: 0, valign: "middle", isTextBox: true });
  });
  ctx.text(s, "Page numbers refer to the first slide of each section.", { x: 5.15, y: TOP + 4 * 0.78 + 0.1, w: 4.35, h: 0.3, size: 10, color: C.text2, italic: true });

  // ---------------------------------------------------------------- executive summary
  s = ctx.slide("Executive summary", "Headline: lean feature sets match the full model; rigorous selectors also remove the planted noise.");
  const stats = [
    [String(d.MODELS.length), "feature-selection models compared", C.accent1],
    [d.f4(d.BASE.roc_auc), "full-feature baseline test ROC-AUC (32 features)", C.accent2],
    [d.f4(best.roc_auc), `best model: ${best.method}`, C.accent5],
    [`${d.byCat("hybrid").find((m) => m.method === "permutation_oof").n_features} of 32`, "features kept by permutation, at −0.0043 AUC", C.accent6],
  ];
  stats.forEach(([v, l, f], i) => ctx.stat(s, { x: X0 + i * 2.28, y: TOP, w: 2.15, h: 1.25, value: v, label: l, fill: f, vsize: 28, lsize: 11 }));
  ctx.bullets(s, [
    ["Problem: ", "predict which hotel bookings will be canceled, using a small, explainable feature set that serves in under a millisecond."],
    ["Finding 1: ", `no selector beats the full model by more than ${d.f4(best.roc_auc - d.BASE.roc_auc)} ROC-AUC, so the value of selection is leaner, cleaner models rather than raw accuracy.`],
    ["Finding 2: ", `impurity-based and L1 selectors keep up to 6 of the 8 planted traps; Boruta and OOF permutation keep 1–2 and reject every pure-noise feature.`],
    ["Finding 3: ", "metrics are tracked at every stage (data, split, preprocess, selection, validation, test), so each flow can be audited end to end."],
  ], { x: X0, y: 2.6, w: CW, h: 2.55, size: 14, gap: 8 });

  ctx.section(SECTIONS[0][0], SECTIONS[0][1]);

  // ---------------------------------------------------------------- problem
  s = ctx.slide("The business problem: cancellations", "Cancellations create empty rooms; a propensity score lets revenue managers act early.");
  ctx.card(s, { x: X0, y: TOP, w: 2.9, h: 2.1, title: "Why it hurts", badge: 1, body: ["Rooms held for guests who never arrive", "Late cancellations are hard to resell", "Forecasts and pricing drift"], bullets: true, size: 13 });
  ctx.card(s, { x: X0 + 3.05, y: TOP, w: 2.9, h: 2.1, title: "What we predict", badge: 2, body: ["Target: is_canceled (0 or 1)", `Base rate ${d.pct(d.FD.cancel_rate)} in the data`, "Output: probability plus Low / Medium / High tier"], bullets: true, size: 13 });
  ctx.card(s, { x: X0 + 6.1, y: TOP, w: 2.9, h: 2.1, title: "Why feature selection", badge: 3, body: ["Fewer inputs to collect and monitor", "Less noise, lower latency", "Clear drivers for revenue teams"], bullets: true, size: 13 });
  ctx.text(s, "How the score is used", { y: 3.5, size: 16, bold: true, color: C.accent1 });
  ctx.bullets(s, [
    ["Overbooking: ", "sell a few extra rooms on high-risk nights"],
    ["Retention: ", "send confirmations or offers to Medium / High risk guests"],
    ["Pricing: ", "adjust deposit rules for risky segments such as long-lead OTA bookings"],
  ], { y: 3.9, h: 1.3, size: 14, gap: 4 });

  // ---------------------------------------------------------------- platform at a glance
  s = ctx.slide("The platform at a glance", "Six building blocks; every block is verified by tests or the end-to-end script.");
  const blocks = [
    ["Data generator", "15,000 synthetic bookings with true drivers and 8 planted traps", C.accent4],
    ["19 selectors", "Filter, wrapper, embedded and hybrid methods on GPU where possible", C.accent3],
    ["Downstream model", "GPU XGBoost trained on each selected subset", C.accent5],
    ["Flask REST API", "5 endpoints with Swagger UI, Pydantic validation, JSONL logs", C.accent2],
    ["Streamlit app", "6 tabs: data, lab, benchmark, what-if, API, flows", C.accent6],
    ["Verification", "32 pytest tests plus Playwright screenshots", C.accent1],
  ];
  blocks.forEach(([t, b, col], i) => {
    const x = X0 + (i % 3) * 3.05, y = TOP + Math.floor(i / 3) * 2.0;
    ctx.card(s, { x, y, w: 2.9, h: 1.85, title: t, badge: i + 1, badgeColor: col, body: b, size: 13 });
  });

  // ---------------------------------------------------------------- key domain terms
  s = ctx.slide("Key domain terms in 60 seconds", "Full definitions are in the glossary at the end of the deck.");
  const terms = [
    ["ADR", "Average Daily Rate: room revenue divided by rooms sold; the price level of a booking."],
    ["Lead time", "Days between booking and arrival. Longer lead means more time to change plans."],
    ["OTA", "Online Travel Agency (Expedia, Booking): free-cancel channels with higher cancel rates."],
    ["Deposit type", "No Deposit, Partial Deposit or Non-Refundable; sets the cost of canceling."],
    ["Loyalty tier", "Program status from None to Titanium; higher tiers cancel less."],
    ["Market segment", "Booking channel or guest type: Direct Web, Mobile App, OTA, Corporate, Group."],
    ["RFM", "Recency, Frequency, Monetary: guest history such as days since last stay and lifetime spend."],
    ["Propensity", "Probability that a guest will cancel (or churn), scored 0 to 1."],
  ];
  terms.forEach(([t, b], i) => {
    const x = X0 + (i % 2) * 4.55, y = TOP + Math.floor(i / 2) * 1.0;
    s.addShape(pres.ShapeType.roundRect, { x, y, w: 4.4, h: 0.9, fill: { color: C.background2 }, line: { color: C.background2, width: 0 }, rectRadius: 0.06, objectName: `${t} card` });
    s.addText(t, { x: x + 0.12, y: y + 0.08, w: 1.25, h: 0.74, fontSize: 14, bold: true, color: C.accent2, valign: "middle", margin: 0, isTextBox: true });
    s.addText(b, { x: x + 1.4, y: y + 0.06, w: 2.9, h: 0.78, fontSize: 11, color: C.text1, valign: "middle", margin: 0, isTextBox: true });
  });

  // =============================================================== SECTION: end-to-end flow
  ctx.section(SECTIONS[1][0], "High-level documentation: six stages from raw data to a scored booking");

  // flow diagram
  s = ctx.slide("End-to-end flow in six stages", "Every flow, whichever selector it uses, passes through the same six stages and is measured at each.");
  const stages = [
    ["1", "Data", "Generate 15,000 bookings with traps", "dataset.csv"],
    ["2", "Split", "Stratified train / val / test", "splits.joblib"],
    ["3", "Preprocess", "Encode and scale, fit on train", "preprocessor"],
    ["4", "Select", "Run one of 19 selectors", "selected_features.json"],
    ["5", "Validate", "Train XGBoost, score on val", "model_registry.json"],
    ["6", "Test & serve", "Score test; API and UI", "benchmark_results.csv"],
  ];
  const bw = 1.38, gap = 0.144;
  stages.forEach(([n, t, b, a], i) => {
    const x = X0 + i * (bw + gap);
    const col = [C.accent4, C.accent4, C.accent4, C.accent3, C.accent5, C.accent6][i];
    s.addShape(pres.ShapeType.roundRect, { x, y: TOP + 0.05, w: bw, h: 2.25, fill: { color: C.background2 }, line: { color: C.background2, width: 0 }, rectRadius: 0.08, objectName: `Stage ${n}` });
    s.addShape(pres.ShapeType.ellipse, { x: x + bw / 2 - 0.22, y: TOP + 0.17, w: 0.44, h: 0.44, fill: { color: col }, line: { color: col, width: 0 } });
    s.addText(n, { x: x + bw / 2 - 0.22, y: TOP + 0.17, w: 0.44, h: 0.44, fontSize: 15, bold: true, color: C.background1, align: "center", valign: "middle", margin: 0, isTextBox: true });
    s.addText(t, { x: x + 0.06, y: TOP + 0.7, w: bw - 0.12, h: 0.35, fontSize: 14, bold: true, color: C.accent1, align: "center", margin: 0, isTextBox: true });
    s.addText(b, { x: x + 0.08, y: TOP + 1.08, w: bw - 0.16, h: 0.75, fontSize: 11, color: C.text1, align: "center", valign: "top", margin: 0, isTextBox: true });
    s.addText(a, { x: x + 0.05, y: TOP + 1.85, w: bw - 0.1, h: 0.38, fontSize: 10, italic: true, color: C.text2, align: "center", valign: "middle", margin: 0, isTextBox: true });
    if (i < 5) s.addShape(pres.ShapeType.rightArrow, { x: x + bw + 0.005, y: TOP + 1.05, w: 0.135, h: 0.22, fill: { color: C.text2 }, line: { color: C.text2, width: 0 }, objectName: "Arrow" });
  });
  ctx.text(s, "Metrics collected at every stage", { y: TOP + 2.55, size: 15, bold: true, color: C.accent1 });
  ctx.table(s, ["Stage 1–3", "Stage 4", "Stage 5", "Stage 6"], [[
    "Rows, cancel rate, trap count, split sizes, disjointness, encoded feature count",
    "Features kept / dropped, traps dropped, runtime, device (CPU or CUDA)",
    "Validation ROC-AUC, PR-AUC, log-loss",
    "Test ROC-AUC, PR-AUC, Brier, latency, delta vs baseline",
  ]], { y: TOP + 2.95, colW: [2.4, 2.4, 1.9, 2.3], size: 11, rowH: 0.8, headH: 0.32 });

  // stage table
  s = ctx.slide("What happens at each stage", "Module names map to the repository so the flow can be traced in code.");
  ctx.table(s, ["Stage", "What happens", "Module", "Output"], [
    ["1 Data", "Latent-risk logit with a lead-time x deposit interaction; 17 signal columns plus 8 traps", "src/data/generator.py", "dataset.csv"],
    ["2 Split", "Stratified 60 / 20 / 20 split before any fitting; cancel rate kept equal", "src/data/preprocessor.py", "splits.joblib"],
    ["3 Preprocess", "One-hot, ordinal and standard scaling fitted on train only: 25 raw to 32 columns", "src/data/preprocessor.py", "fitted ColumnTransformer"],
    ["4 Select", "Run a selector on train; record scores, kept and dropped features", "src/selectors/*.py", "selected_features.json"],
    ["5 Validate", "Train GPU XGBoost on the subset; score validation to choose canonical models", "src/selectors/base.py", "model_registry.json"],
    ["6 Test & serve", "Score the untouched test split; serve via Flask and Streamlit", "src/api, src/ui, src/flows.py", "benchmark_results.csv, flow_metrics.json"],
  ], { y: TOP, colW: [1.15, 3.65, 2.1, 2.1], size: 11, rowH: 0.62 });

  // data
  s = ctx.slide("Stage 1: the synthetic dataset", "25 raw columns: 15 true drivers, 2 RFM aggregates, 8 traps; target is_canceled.");
  ctx.card(s, { x: X0, y: TOP, w: 2.9, h: 3.95, title: "True drivers (15)", titleColor: C.accent5, body: ["lead_time_days", "adr_usd", "loyalty_tier", "past_stays_12m", "past_cancellations", "cancellation_ratio", "length_of_stay_nights", "weekend_nights_ratio", "booking_changes_count", "special_requests_count", "days_in_waiting_list", "market_segment, deposit_type", "is_repeated_guest, room_type_upgraded"], size: 11 });
  ctx.card(s, { x: X0 + 3.05, y: TOP, w: 2.9, h: 2.0, title: "RFM aggregates (2)", titleColor: C.accent4, body: ["days_since_last_stay (recency)", "past_stays_12m (frequency)", "lifetime_spend_usd (monetary)"], size: 12 });
  ctx.card(s, { x: X0 + 3.05, y: TOP + 2.15, w: 2.9, h: 1.8, title: "Signal design", titleColor: C.accent2, body: ["Non-refundable plus lead time over 150 days adds a threshold effect", "Intercept calibrated to a 36% cancel rate"], size: 12 });
  ctx.card(s, { x: X0 + 6.1, y: TOP, w: 2.9, h: 3.95, title: "Traps (8)", titleColor: HEX.red, body: ["adr_with_resort_fee", "total_stay_revenue", "legacy_pms_flag", "constant_region_code", "session_hash_numeric", "random_uniform_noise", "random_gaussian_noise_1", "random_gaussian_noise_2"], size: 11 });

  // traps
  s = ctx.slide("The planted traps and what they test", "Each trap targets a known weakness of a selector family.");
  ctx.table(s, ["Trap", "Type", "How it is built", "Selector it tests"], [
    ["adr_with_resort_fee", "Collinear", "adr_usd x 1.03 + 22 + noise (rho 0.988)", "Collinearity pruning"],
    ["total_stay_revenue", "Collinear", "adr_usd x length_of_stay_nights", "Collinearity, tree importance"],
    ["legacy_pms_flag", "Near-zero variance", "99.9% zeros", "Variance filter"],
    ["constant_region_code", "Zero variance", "Constant 7", "Variance filter, L1"],
    ["session_hash_numeric", "High-cardinality noise", "Unique random integers", "Split-count importance"],
    ["random_uniform_noise", "Noise", "Uniform(0, 1)", "Boruta, permutation"],
    ["random_gaussian_noise_1/2", "Noise", "Normal draws, no link to target", "Boruta, permutation"],
  ], { y: TOP, colW: [2.3, 1.8, 2.9, 2.0], size: 11, rowH: 0.42 });
  ctx.text(s, "The two collinear traps still carry real price signal, so keeping one of them is defensible; the five pure-noise traps should always go.", { y: 4.7, h: 0.5, size: 12, italic: true, color: C.text2 });

  // leakage
  s = ctx.slide("Stages 2–3: leakage-safe split and preprocessing", "Split first; every transformer and selector sees only the training rows.");
  const lk = [["Train", d.FD.train_rows, "fit scalers, encoders and selectors", C.accent4], ["Validation", d.FD.val_rows, "score models, choose canonical model per paradigm", C.accent3], ["Test", d.FD.test_rows, "final metrics only, never used to choose", C.accent5]];
  lk.forEach(([t, n, b, col], i) => {
    ctx.stat(s, { x: X0 + i * 3.05, y: TOP, w: 2.9, h: 1.25, value: n.toLocaleString(), label: `${t} rows: ${b}`, fill: col, vsize: 30, lsize: 11 });
  });
  ctx.bullets(s, [
    ["Stratified: ", `cancel rate is ${d.pct(d.FD.train_rate)} train, ${d.pct(d.FD.val_rate)} validation and ${d.pct(d.FD.test_rate)} test`],
    ["Disjoint: ", "no row appears in two partitions (checked in the UI and in pytest)"],
    ["Fit on train only: ", "the StandardScaler mean equals the train mean, not the full-data mean (unit test)"],
    ["Encoding: ", "25 raw columns become 32 model columns; one-hot columns of a categorical form one group"],
    ["Selection honesty: ", "choosing the best model per paradigm uses validation AUC, so the test score stays unbiased"],
  ], { y: 2.6, h: 2.55, size: 14, gap: 7 });

  // paradigms
  s = ctx.slide("Stage 4: four selection paradigms", "Each paradigm trades speed for fidelity to the final model.");
  const par = [
    ["filter", "Filter", "Score features with statistics, no model", ["Variance + collinearity (Pearson, Spearman)", "ANOVA F, chi-square, mutual information"], "Fast but blind to interactions"],
    ["wrapper", "Wrapper", "Search subsets by training a model", ["RFECV on GPU XGBoost", "Sequential forward / backward"], "Accurate but expensive and greedy"],
    ["embedded", "Embedded", "Selection happens inside training", ["L1 and ElasticNet logistic", "XGBoost / LightGBM importance", "PyTorch Group-Lasso MLP"], "Efficient; impurity importance is biased"],
    ["hybrid", "Hybrid", "Permutation and shadow tests", ["OOF permutation importance", "Boruta, SHAP elimination", "Consensus funnel"], "Rigorous; more model fits"],
  ];
  par.forEach(([k, t, how, ms, cav], i) => {
    const x = X0 + i * 2.28;
    s.addShape(pres.ShapeType.roundRect, { x, y: TOP, w: 2.15, h: 4.0, fill: { color: C.background2 }, line: { color: C.background2, width: 0 }, rectRadius: 0.08, objectName: `${t} card` });
    s.addShape(pres.ShapeType.ellipse, { x: x + 0.15, y: TOP + 0.15, w: 0.3, h: 0.3, fill: { color: PARADIGM_HEX[k] }, line: { color: PARADIGM_HEX[k], width: 0 } });
    s.addText(t, { x: x + 0.55, y: TOP + 0.1, w: 1.5, h: 0.4, fontSize: 16, bold: true, color: C.accent1, valign: "middle", margin: 0, isTextBox: true });
    s.addText(how, { x: x + 0.15, y: TOP + 0.6, w: 1.85, h: 0.65, fontSize: 12, bold: true, color: C.text1, margin: 0, valign: "top", isTextBox: true });
    s.addText(ms.map((m, j) => ({ text: m, options: { bullet: true, breakLine: j < ms.length - 1, paraSpaceAfter: 3 } })), { x: x + 0.15, y: TOP + 1.3, w: 1.85, h: 1.5, fontSize: 11, color: C.text1, margin: 0, valign: "top", isTextBox: true });
    s.addText(`${d.byCat(k).length} models`, { x: x + 0.15, y: TOP + 2.85, w: 1.85, h: 0.3, fontSize: 12, bold: true, color: C.accent2, margin: 0, isTextBox: true });
    s.addText(cav, { x: x + 0.15, y: TOP + 3.2, w: 1.85, h: 0.7, fontSize: 11, italic: true, color: C.text2, margin: 0, valign: "top", isTextBox: true });
  });

  // downstream & metrics
  s = ctx.slide("Stages 5–6: downstream model and metrics", "All models share one downstream classifier so differences come from the feature subset alone.");
  ctx.card(s, { x: X0, y: TOP, w: 3.6, h: 4.0, title: "Downstream classifier", body: ["GPU XGBoost, 250 trees, depth 5", "Trained on train rows of the selected columns", "Same hyper-parameters for all 20 subsets", "Single-row CPU latency measured over 40 repeats"], bullets: true, size: 12 });
  ctx.table(s, ["Metric", "Reads as", "Better"], [
    ["ROC-AUC", "Ranking quality of risky vs safe bookings", "Higher"],
    ["PR-AUC", "Precision/recall for the cancel class", "Higher"],
    ["Log-loss", "Penalty for confident wrong probabilities", "Lower"],
    ["Brier", "Mean squared probability error", "Lower"],
    ["Latency (ms)", "Single booking scoring time", "Lower"],
    ["Features / reduction", "Size of the lean model", "Fewer"],
    ["Traps kept", "Planted noise still selected (of 8)", "Fewer"],
  ], { x: 4.3, y: TOP, w: 5.2, colW: [1.5, 2.9, 0.8], size: 11, rowH: 0.5 });

  // serving
  s = ctx.slide("Serving layer: Flask REST API", "Swagger UI at /apidocs lets anyone try the endpoints; requests are logged as JSON lines.");
  ctx.table(s, ["Endpoint", "Purpose", "Notes"], [
    ["GET /api/v1/health", "Status, CUDA and GPU name, loaded models", "Telemetry counters included"],
    ["GET /api/v1/methods", "Catalogue of 19 methods with hyper-parameters, pros and cons", "4 categories"],
    ["POST /api/v1/select", "Run a method live on the training split", "Optional n_samples and candidate features"],
    ["GET /api/v1/benchmark", "Cross-paradigm table; optional Jaccard matrix", "include_jaccard=true"],
    ["POST /api/v1/predict", "Probability, Low / Medium / High tier, top contributing features", "baseline, filter, wrapper, embedded, hybrid, consensus"],
  ], { y: TOP, colW: [2.2, 4.0, 2.8], size: 11, rowH: 0.5 });
  ctx.bullets(s, [
    "Pydantic validation: bad input returns HTTP 422 with field-level details; unknown methods return 400",
    "Risk tiers: Low below 0.33, Medium to 0.66, High from 0.66; contributions come from XGBoost TreeSHAP",
    "Every request is appended to output/logs/api_requests.jsonl and shown in the UI telemetry tab",
  ], { y: 4.3, h: 0.95, size: 12, gap: 2 });

  // UI
  s = ctx.slide("Serving layer: six-tab Streamlit app", "The same artifacts power the API and the UI, so numbers always agree.");
  const tabs = [["1", "Data & leakage", ["Class balance and cancel rate", "Correlation heatmap with redundant pairs", "Split and leakage checks"]], ["2", "Selection lab", ["Pick any of 19 methods", "Tune hyper-parameters, run live", "Selected vs rejected bars, curves"]], ["3", "Benchmark", ["Sortable scorecard", "Pareto plot of features vs metric", "19 x 19 Jaccard agreement"]], ["4", "What-if", ["Edit lead time, ADR, tier, deposit", "Baseline vs lean model gauges", "Lead-time sweep"]], ["5", "API & telemetry", ["Send any endpoint request", "See response and timing", "Tail the JSONL logs"]], ["6", "End-to-end flows", ["Six stage cards per flow", "Selection-step charts", "Overall table vs baseline"]]];
  tabs.forEach(([n, t, b], i) => {
    const x = X0 + (i % 3) * 3.05, y = TOP + Math.floor(i / 3) * 2.0;
    ctx.card(s, { x, y, w: 2.9, h: 1.85, title: `Tab ${n}: ${t}`, body: b, bullets: true, size: 12, titleSize: 14 });
  });

  // hardware
  s = ctx.slide("GPU acceleration with CPU fallback", "A single module decides the device so every component reports it consistently.");
  ctx.table(s, ["Component", "Device in this run", "Fallback"], [
    ["XGBoost (downstream, RFECV, Boruta, importance)", "CUDA (RTX 3090)", "CPU hist"],
    ["PyTorch Group-Lasso MLP", "CUDA", "CPU"],
    ["LightGBM importances", "CPU (pip build has no GPU)", "n/a"],
    ["Filter methods, L1 / ElasticNet, SFS", "CPU (scikit-learn)", "n/a"],
    ["RAPIDS cuML", "Optional, not installed", "scikit-learn"],
  ], { y: TOP, colW: [4.4, 2.6, 2.0], size: 12, rowH: 0.48 });
  ctx.bullets(s, [
    "Detected with torch.cuda.is_available(); XGBoost GPU is probed with a tiny fit, so a CPU-only build never crashes",
    "device_used is stored in every SelectionResult and displayed in the API /health and the UI sidebar badge",
  ], { y: 4.2, h: 1.0, size: 12, gap: 4 });

  // repo map
  s = ctx.slide("Documentation map: repository layout", "High-level documentation: where each stage lives and what it produces.");
  s.addShape(pres.ShapeType.roundRect, { x: X0, y: TOP, w: 5.0, h: 4.0, fill: { color: C.accent1 }, line: { color: C.accent1, width: 0 }, rectRadius: 0.06, objectName: "Code panel" });
  s.addText([
    "hospitality-feature-selection/", "  config.yaml        all hyper-parameters", "  src/", "    data/        generator, preprocessor", "    selectors/   base, filter, wrapper,", "                 embedded, hybrid, orchestrator", "    models/      trainer (persist, predict)", "    flows.py     per-stage flow metrics", "    api/app.py   Flask + Swagger", "    ui/streamlit_app.py  6 tabs", "  tests/         selectors, api, flows, e2e", "  output/        artifacts, logs, screenshots", "  presentation/  this deck and its builder",
  ].map((t, i, a) => ({ text: t, options: { breakLine: i < a.length - 1 } })), { x: X0 + 0.15, y: TOP + 0.12, w: 4.7, h: 3.8, fontSize: 11, fontFace: "Courier New", color: C.background2, margin: 0, valign: "top", isTextBox: true, objectName: "Repo tree" });
  ctx.card(s, { x: 5.7, y: TOP, w: 3.8, h: 1.9, title: "Artifacts in output/artifacts", body: ["benchmark_results.csv, selected_features.json", "jaccard_matrix.csv, selection_results.json", "flow_metrics.json, model_registry.json", "models/*.joblib, group_lasso_mlp.pt"], bullets: true, size: 11 });
  ctx.card(s, { x: 5.7, y: TOP + 2.05, w: 3.8, h: 1.95, title: "Logs and evidence", body: ["pipeline.jsonl and api_requests.jsonl", "14 verification screenshots", "e2e_report.json: zero console errors"], bullets: true, size: 11 });

  // how to run
  s = ctx.slide("How to run it", "Five commands reproduce everything in this deck.");
  const cmds = [
    ["1", "python -m src.selectors.orchestrator", "train and benchmark all 19 methods (about 2.5 minutes on GPU); also writes flow metrics"],
    ["2", "python -m src.api.app", "Flask API on :5000, Swagger at /apidocs/"],
    ["3", "streamlit run src/ui/streamlit_app.py", "six-tab UI on :8501"],
    ["4", "pytest tests/ --ignore=tests/verify_e2e.py", "32 unit, leakage, API and flow tests"],
    ["5", "python tests/verify_e2e.py", "start both servers, drive them with Playwright, save screenshots"],
  ];
  cmds.forEach(([n, c, b], i) => {
    const y = TOP + i * 0.8;
    s.addShape(pres.ShapeType.roundRect, { x: X0, y, w: 9.0, h: 0.7, fill: { color: C.background2 }, line: { color: C.background2, width: 0 }, rectRadius: 0.06, objectName: `Step ${n}` });
    s.addShape(pres.ShapeType.ellipse, { x: X0 + 0.12, y: y + 0.15, w: 0.4, h: 0.4, fill: { color: C.accent2 }, line: { color: C.accent2, width: 0 } });
    s.addText(n, { x: X0 + 0.12, y: y + 0.15, w: 0.4, h: 0.4, fontSize: 13, bold: true, color: C.background1, align: "center", valign: "middle", margin: 0, isTextBox: true });
    s.addText(c, { x: X0 + 0.7, y: y + 0.04, w: 8.2, h: 0.3, fontSize: 12, bold: true, fontFace: "Courier New", color: C.accent1, margin: 0, valign: "middle", isTextBox: true });
    s.addText(b, { x: X0 + 0.7, y: y + 0.36, w: 8.2, h: 0.28, fontSize: 11, color: C.text2, margin: 0, valign: "top", isTextBox: true });
  });

  // =============================================================== SECTION: all models
  ctx.section(SECTIONS[2][0], "Nineteen models, four paradigms: how each works and what it costs");

  s = ctx.slide("Model catalogue: 19 models in 4 paradigms", "Counts: 5 filter, 3 wrapper, 7 embedded, 4 hybrid.");
  d.ORDER.forEach((k, i) => {
    const x = X0 + i * 2.28, list = d.byCat(k);
    s.addShape(pres.ShapeType.roundRect, { x, y: TOP, w: 2.15, h: 3.25, fill: { color: C.background2 }, line: { color: C.background2, width: 0 }, rectRadius: 0.08, objectName: `${k} list` });
    s.addShape(pres.ShapeType.ellipse, { x: x + 0.15, y: TOP + 0.15, w: 0.3, h: 0.3, fill: { color: PARADIGM_HEX[k] }, line: { color: PARADIGM_HEX[k], width: 0 } });
    s.addText(`${k[0].toUpperCase()}${k.slice(1)} (${list.length})`, { x: x + 0.55, y: TOP + 0.1, w: 1.55, h: 0.4, fontSize: 15, bold: true, color: C.accent1, valign: "middle", margin: 0, isTextBox: true });
    s.addText(list.map((m, j) => ({ text: m.method.replace("variance_collinearity", "var_collinearity"), options: { bullet: true, breakLine: j < list.length - 1, paraSpaceAfter: 5 } })), { x: x + 0.12, y: TOP + 0.65, w: 1.95, h: 2.4, fontSize: 10, color: C.text1, margin: 0, valign: "top", isTextBox: true });
  });

  ctx.text(s, "var_collinearity = variance_collinearity. Every model is also compared with full_baseline (all 32 features).", { y: 4.55, h: 0.3, size: 11, italic: true, color: C.text2 });
  ctx.text(s, "Total: 5 + 3 + 7 + 4 = 19 models", { y: 4.85, h: 0.3, size: 14, bold: true, color: C.accent2 });

  ctx.text(s, "var_collinearity = variance_collinearity. Every model is also compared with full_baseline (all 32 features).", { y: 4.55, h: 0.3, size: 11, italic: true, color: C.text2 });
  ctx.text(s, "Total: 5 + 3 + 7 + 4 = 19 models", { y: 4.85, h: 0.3, size: 14, bold: true, color: C.accent2 });

  ctx.text(s, "var_collinearity = variance_collinearity. Every model is also compared with full_baseline (all 32 features).", { y: 4.55, h: 0.3, size: 11, italic: true, color: C.text2 });
  ctx.text(s, "Total: 5 + 3 + 7 + 4 = 19 models", { y: 4.85, h: 0.3, size: 14, bold: true, color: C.accent2 });

  ctx.text(s, "var_collinearity = variance_collinearity. Every model is also compared with full_baseline (all 32 features).", { y: 4.55, h: 0.3, size: 11, italic: true, color: C.text2 });
  ctx.text(s, "Total: 5 + 3 + 7 + 4 = 19 models", { y: 4.85, h: 0.3, size: 14, bold: true, color: C.accent2 });

  ctx.text(s, "var_collinearity = variance_collinearity. Every model is also compared with full_baseline (all 32 features).", { y: 4.55, h: 0.3, size: 11, italic: true, color: C.text2 });
  ctx.text(s, "Total: 5 + 3 + 7 + 4 = 19 models", { y: 4.85, h: 0.3, size: 14, bold: true, color: C.accent2 });

  ctx.text(s, "var_collinearity = variance_collinearity. Every model is also compared with full_baseline (all 32 features).", { y: 4.55, h: 0.3, size: 11, italic: true, color: C.text2 });
  ctx.text(s, "Total: 5 + 3 + 7 + 4 = 19 models", { y: 4.85, h: 0.3, size: 14, bold: true, color: C.accent2 });

  const how = {
    variance_collinearity_pearson: "Drops near-constant columns, then removes the weaker of any pair with |Pearson| above 0.90",
    variance_collinearity_spearman: "Same with Spearman rank correlation, catching monotone redundancy",
    anova_f: "Ranks features by ANOVA F-statistic against the target; keeps top 15",
    chi2: "Chi-square on min-max scaled features; keeps top 15",
    mutual_info: "Estimates non-linear dependence with the target; keeps top 15",
    rfecv_xgb: "Recursively removes the weakest features of a GPU XGBoost, picks size by 3-fold CV AUC",
    sfs_forward: "Greedily adds the feature that most improves CV AUC (logistic base, 25-feature pool)",
    sfs_backward: "Greedily removes the least useful feature down to 12",
    lasso_l1: "L1 logistic regression with CV-tuned strength; zero coefficients are dropped",
    elasticnet: "L1 plus L2 penalty keeps correlated groups together",
    xgb_gain: "GPU XGBoost gain importance, keep features covering 95% of total gain",
    xgb_cover: "GPU XGBoost cover importance with the same cumulative-mass cut",
    lgbm_gain: "LightGBM gain importance on CPU",
    lgbm_split: "LightGBM split-count importance; the classic noise trap",
    group_lasso_mlp: "MLP on CUDA with an L2,1 group penalty on first-layer weights; groups with tiny norm are removed",
    permutation_oof: "5-fold OOF permutation importance, 15 repeats; keep if mean minus 1.5 std of AUC drop is above 0",
    boruta: "Compares each feature with shuffled shadow copies over 30 trials; binomial test at p<0.05",
    shap_rfe: "Drops the lowest mean |SHAP| features each round; picks the smallest subset within 0.002 AUC",
    consensus_funnel: "Filter, then GPU gain top-20, then Boruta verification",
  };
  const catRows = (keys) => keys.map((m) => [
    { text: m, bold: true }, how[m], d.CAT[m].pros, d.CAT[m].cons,
    { text: String(d.B[m].n_features), align: "center" }, { text: d.f4(d.B[m].roc_auc), align: "center" },
  ]);
  const catSlide = (title, keys, note) => {
    const sl = ctx.slide(title, note);
    ctx.table(sl, ["Model", "How it works", "Strength", "Limitation", "Feat.", "AUC"], catRows(keys), { y: TOP, colW: [1.35, 2.6, 1.85, 1.85, 0.5, 0.85], size: 10, rowH: 0.62 });
    return sl;
  };
  catSlide("Filter models (5)", d.byCat("filter").map((m) => m.method), "Filter methods are model-free and run in milliseconds.");
  s = catSlide("Wrapper models (3)", d.byCat("wrapper").map((m) => m.method), "Wrappers train a model repeatedly; SFS is restricted to a mutual-information pre-screened pool.");
  ctx.text(s, "SFS note: a logistic-regression base on 25 pre-screened features cannot see the lead-time x deposit interaction, which explains its lower AUC.", { y: 3.65, h: 0.6, size: 12, italic: true, color: C.text2 });
  catSlide("Embedded models (1 of 2)", ["lasso_l1", "elasticnet", "xgb_gain", "xgb_cover"], "Embedded methods select while training.");
  catSlide("Embedded models (2 of 2)", ["lgbm_gain", "lgbm_split", "group_lasso_mlp"], "The Group-Lasso MLP is the only deep-learning selector.");
  catSlide("Hybrid and permutation models (4)", d.byCat("hybrid").map((m) => m.method), "Hybrid models validate importance against held-out or random baselines.");
};

module.exports.SECTIONS = SECTIONS;
