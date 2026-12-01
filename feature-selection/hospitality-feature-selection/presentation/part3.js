// Part 3: Streamlit scenarios, conclusions, appendix and glossary.
const { HEX, PARADIGM_HEX, X0, CW, TOP } = require("./lib");
const d = require("./data");
const P = require("./part1");
const G = require("./glossary");

module.exports = function part3(ctx) {
  const { pres, C } = ctx;
  const SEC = P.SECTIONS;
  let s;
  const jp = d.jaccardPairs();

  // =============================================================== SECTION: scenarios
  ctx.section(SEC[5][0], "Eight scenarios told through the Streamlit app's own screenshots");

  s = ctx.slide("The story: eight people, one platform", "Each scenario is a real screenshot from the verification run, with the numbers read off the screen.");
  const cast = [
    ["Data steward", "Is the data safe to model?", "Tab 1"],
    ["Data scientist", "What does a fast filter give me?", "Tab 2"],
    ["Data scientist", "Can I prove the noise is gone?", "Tab 2"],
    ["ML engineer", "Can a GPU neural selector help?", "Tab 2"],
    ["Analytics lead", "Which model should we ship?", "Tab 3"],
    ["Revenue manager", "What if this booking changes?", "Tab 4"],
    ["Product owner", "Do the flows hold up end to end?", "Tab 6"],
    ["Platform engineer", "Is the API healthy and logged?", "Swagger, Tab 5"],
  ];
  cast.forEach(([who, q, where], i) => {
    const x = X0 + (i % 4) * 2.28, y = TOP + Math.floor(i / 4) * 2.05;
    s.addShape(pres.ShapeType.roundRect, { x, y, w: 2.15, h: 1.9, fill: { color: C.background2 }, line: { color: C.background2, width: 0 }, rectRadius: 0.08, objectName: `Scenario ${i + 1}` });
    s.addShape(pres.ShapeType.ellipse, { x: x + 0.15, y: y + 0.15, w: 0.4, h: 0.4, fill: { color: C.accent2 }, line: { color: C.accent2, width: 0 } });
    s.addText(String(i + 1), { x: x + 0.15, y: y + 0.15, w: 0.4, h: 0.4, fontSize: 13, bold: true, color: C.background1, align: "center", valign: "middle", margin: 0, isTextBox: true });
    s.addText(where, { x: x + 0.65, y: y + 0.15, w: 1.4, h: 0.4, fontSize: 11, bold: true, color: C.accent2, valign: "middle", margin: 0, isTextBox: true });
    s.addText(who, { x: x + 0.15, y: y + 0.7, w: 1.85, h: 0.35, fontSize: 14, bold: true, color: C.accent1, margin: 0, isTextBox: true });
    s.addText(q, { x: x + 0.15, y: y + 1.1, w: 1.85, h: 0.7, fontSize: 12, color: C.text1, margin: 0, valign: "top", isTextBox: true });
  });

  // scenario template
  const scenario = (title, notes, persona, does, sees, sowhat, imgs) => {
    const sl = ctx.slide(title, notes);
    const tw = 3.55;
    ctx.text(sl, persona, { x: X0, y: TOP - 0.05, w: tw, h: 0.5, size: 13, bold: true, color: C.accent2 });
    ctx.text(sl, "What they do", { x: X0, y: TOP + 0.5, w: tw, h: 0.28, size: 12, bold: true, color: C.accent1 });
    ctx.bullets(sl, does, { x: X0, y: TOP + 0.8, w: tw, h: 1.1, size: 11, gap: 2 });
    ctx.text(sl, "What they see", { x: X0, y: TOP + 1.95, w: tw, h: 0.28, size: 12, bold: true, color: C.accent1 });
    ctx.bullets(sl, sees, { x: X0, y: TOP + 2.25, w: tw, h: 1.15, size: 11, gap: 2 });
    sl.addShape(pres.ShapeType.roundRect, { x: X0, y: TOP + 3.38, w: tw, h: 0.68, fill: { color: C.accent1 }, line: { color: C.accent1, width: 0 }, rectRadius: 0.06, objectName: "So what" });
    sl.addText([{ text: "So what: ", options: { bold: true, color: C.accent3 } }, { text: sowhat, options: { color: C.background1 } }], { x: X0 + 0.1, y: TOP + 3.4, w: tw - 0.2, h: 0.64, fontSize: 11, margin: 0, valign: "middle", isTextBox: true });
    ctx.image(sl, imgs[0][0], 4.3, TOP, 5.2, 4.05, { alt: imgs[0][1] });
    return sl;
  };

  scenario("Scenario 1: checking the data and leakage", "Tab 1 gives a data steward the facts before any model is trained.",
    "Data steward: is the data safe to model?",
    ["Open Tab 1, read class balance", "Scan the correlation heatmap", "Set tau to 0.90 and read redundant pairs"],
    [`${d.FD.rows.toLocaleString()} rows, 25 raw and ${d.FD.encoded_features} encoded columns, ${d.pct(d.FD.cancel_rate)} cancels`, "adr_usd and adr_with_resort_fee: |rho| = 0.988", "Leakage panel: partitions disjoint, scaler fit on train"],
    "redundancy and leakage guards are visible before modeling starts.",
    [["s04_tab1.png", "Streamlit tab 1: data and leakage diagnostics"]]);

  const vp = d.flowOf("variance_collinearity_pearson");
  scenario("Scenario 2: a fast filter in the lab", "Filters fix structure problems (constants, duplicates) but not noise.",
    "Data scientist: what does a filter give me?",
    ["Tab 2, paradigm Filter", "Method: variance + Pearson collinearity", "Press Run selection"],
    [`${vp.selection.n_selected} of 32 features kept, test ROC-AUC ${d.f4(vp.test.roc_auc)}`, "Dropped: constant_region_code, legacy_pms_flag, days_since_last_stay and adr_usd", `${vp.selection.traps_kept.length} traps kept: all 4 noise columns plus adr_with_resort_fee, which won the ADR tie`],
    "filters fix structure in milliseconds, but a tie-break can keep the trap over the real column.",
    [["s05_tab2_filter.png", "Streamlit selection lab running the variance and collinearity filter"]]);

  const bo = d.flowOf("boruta");
  scenario("Scenario 3: Boruta rejects the noise", "Shadow-feature testing is the clearest proof that noise columns are removed.",
    "Data scientist: can I prove the noise is gone?",
    ["Tab 2, paradigm Hybrid, method Boruta", "Keep 30 trials and alpha 0.05", "Read the status table"],
    [`${bo.selection.n_selected} of 32 kept, test AUC ${d.f4(bo.test.roc_auc)}`, "All six noise and zero-variance traps: Rejected", "Tentative: deposit_type__No_Deposit and room_type_upgraded"],
    "a binomial test against shuffled shadows gives an auditable verdict per feature.",
    [["s06_tab2_boruta.png", "Streamlit selection lab running Boruta on GPU"]]);

  const gl = d.flowOf("group_lasso_mlp");
  scenario("Scenario 4: Group-Lasso MLP on the GPU", "The neural selector keeps all columns of a one-hot feature together.",
    "ML engineer: can a GPU neural selector help?",
    ["Tab 2, paradigm Embedded", "Method: PyTorch Group-Lasso MLP", "Watch loss, penalty and val AUC curves"],
    [`${gl.selection.n_selected} of 32 kept on ${gl.selection.device.toUpperCase()}, test AUC ${d.f4(gl.test.roc_auc)}`, `Only ${gl.selection.traps_kept.length} traps remain`, "Penalty curve falls as irrelevant groups shrink"],
    "non-linear, group-aware selection with a visible training story.",
    [["s07_tab2_gl.png", "Streamlit selection lab running the Group-Lasso MLP"]]);

  scenario("Scenario 5: comparing all models", "Tab 3 turns 19 runs into a decision: table, Pareto plot and agreement heatmap.",
    "Analytics lead: which model should we ship?",
    ["Tab 3, sort by target metric", "Read the Pareto plot against the baseline line", "Check the Jaccard agreement heatmap"],
    [`Best AUC: ${d.best(d.MODELS, "roc_auc").method} ${d.f4(d.best(d.MODELS, "roc_auc").roc_auc)}`, `Most similar pair: ${jp[0].a} and ${jp[0].b} (${d.f2(jp[0].v)})`, "Hybrid models sit left on the frontier"],
    "pick the frontier model that matches your size and cleanliness goals.",
    [["s08_tab3.png", "Streamlit tab 3: benchmark table, Pareto plot and Jaccard heatmap"]]);

  scenario("Scenario 6: what-if on one booking", "Tab 4 compares the full model and the lean consensus model side by side.",
    "Revenue manager: what if it changes?",
    ["Tab 4 sliders: lead time, ADR, tier, deposit", "Segment OTA Booking, 1 past cancellation", "Compare the two gauges"],
    ["Baseline (32 features): 93.7%, High", "Lean consensus (17 features): 95.9%, High", "Gap of +2.20 points; sweep shows risk rising with lead time"],
    "the lean model agrees with the full model on the risk tier.",
    [["s09_tab4.png", "Streamlit tab 4: what-if simulator comparing baseline and lean models"]]);

  const fl = (m) => d.flowOf(m);
  scenario("Scenario 7a: filter flows end to end", "Tab 6 shows six stage cards per flow plus selection-step metrics and example bookings.",
    "Product owner: do the flows hold up?",
    ["Tab 6, paradigm filter", "Read stages 1 to 6 for each flow", "Check example bookings"],
    [`${vp.method}: 28 kept, val ${d.f4(vp.val.roc_auc)}, test ${d.f4(vp.test.roc_auc)}`, `anova_f: 15 kept, test ${d.f4(fl("anova_f").test.roc_auc)} (${d.sgn4(fl("anova_f").overall.delta_auc_vs_baseline)} vs baseline)`, "Selection-step chart shows features and val AUC"],
    "both flows report identical stages, so they compare like for like.",
    [["s11_flow_filter.png", "Streamlit tab 6 filter flows"]]);
  scenario("Scenario 7b: wrapper flows end to end", "Wrappers cost seconds; the cards show the runtime and device per flow.",
    "Product owner: and the wrappers?",
    ["Switch the paradigm radio to wrapper", "Compare stage-4 runtime and device", "Compare stage-6 AUC"],
    [`rfecv_xgb: 24 kept on CUDA, test ${d.f4(fl("rfecv_xgb").test.roc_auc)}`, `sfs_forward: 12 kept on CPU, test ${d.f4(fl("sfs_forward").test.roc_auc)} (${d.sgn4(fl("sfs_forward").overall.delta_auc_vs_baseline)})`, "Runtimes about 10 to 11 seconds each"],
    "RFECV keeps AUC; forward SFS buys 12 features at a clear AUC cost.",
    [["s12_flow_wrapper.png", "Streamlit tab 6 wrapper flows"]]);
  scenario("Scenario 7c: embedded flows end to end", "Embedded flows keep AUC; only the Group-Lasso also drops most traps.",
    "Product owner: and the embedded models?",
    ["Switch the paradigm radio to embedded", "Read stage 4 for traps dropped", "Compare example bookings"],
    [`lasso_l1: 26 kept, test ${d.f4(fl("lasso_l1").test.roc_auc)}, traps dropped 2/8`, `group_lasso_mlp: 23 kept on CUDA, test ${d.f4(gl.test.roc_auc)}, traps dropped 6/8`, "Both within 0.003 AUC of the baseline"],
    "same accuracy, very different cleanliness.",
    [["s13_flow_embedded.png", "Streamlit tab 6 embedded flows"]]);
  scenario("Scenario 7d: hybrid flows end to end", "Three hybrid flows; the funnel also shows its own steps in the chart.",
    "Product owner: and the hybrid flows?",
    ["Switch the paradigm radio to hybrid", "Compare the three flows' stage 4", "Read the funnel's step chart"],
    [`permutation_oof: 13 kept, test ${d.f4(fl("permutation_oof").test.roc_auc)}, 1 trap`, `boruta: 18 kept, test ${d.f4(bo.test.roc_auc)}; consensus_funnel: 17 kept, ${d.f4(fl("consensus_funnel").test.roc_auc)}`, "Shown: the first two flows; the funnel is below"],
    "leaner hybrid flows give up under 0.005 AUC for far fewer features.",
    [["s14_flow_hybrid.png", "Streamlit tab 6 hybrid flows"]]);
  scenario("Scenario 7e: overall metrics across flows", "The bottom of tab 6 compares all nine flows with the baseline in one table and two charts.",
    "Product owner: what is the overall picture?",
    ["Scroll to Overall metrics", "Read delta AUC and latency gain", "Check traps still selected"],
    ["Nine flows plus baseline in one table", "Bubble chart: features vs test AUC", "Bar chart: traps still selected (lower is better)"],
    "one screen answers whether leaner models are worth it.",
    [["s14b_flow_overall.png", "Streamlit tab 6 overall metrics table and charts"]]);
  scenario("Scenario 8a: the API in Swagger", "Swagger UI documents the five endpoints and lets an engineer execute them.",
    "Platform engineer: is the API healthy?",
    ["Open /apidocs/", "Try it out on GET /api/v1/health", "Press Execute"],
    ["Health: status ok, CUDA true, RTX 3090", "19 methods; consensus 17 features, baseline 32", "Telemetry counters and uptime"],
    "the contract and the health check are one click away.",
    [["s02_swagger_health.png", "Swagger UI executing the health endpoint"]]);
  scenario("Scenario 8b: the predict contract", "The POST /predict schema shows enum-validated inputs and the response shape.",
    "Platform engineer: what does a caller send?",
    ["Expand POST /api/v1/predict", "Read the request schema", "Note required fields"],
    ["Five required booking fields", "Enums for tier, deposit and segment", "Model kind: baseline to consensus"],
    "bad input is rejected with a clear 422 before any model runs.",
    [["s03_swagger_predict.png", "Swagger UI showing the predict schema"]]);
  scenario("Scenario 8c: API explorer and telemetry", "Tab 5 sends live requests and tails the structured JSONL logs.",
    "Platform engineer: are requests logged?",
    ["Tab 5, default endpoint GET /api/v1/health", "Press Send request", "Read the log tables"],
    ["HTTP 200 in milliseconds with the health JSON", "CUDA true, RTX 3090, XGBoost on cuda", "api_requests.jsonl and pipeline.jsonl tables"],
    "every call leaves an auditable, structured trace.",
    [["s10_tab5.png", "Streamlit tab 5: API explorer and telemetry logs"]]);

  // =============================================================== SECTION: conclusions
  ctx.section(SEC[6][0], "What we learned and what to do next");

  s = ctx.slide("Key takeaways", "Four takeaways to repeat.");
  const take = [
    ["Lean beats large when it is clean", `Boruta, permutation and the funnel keep 13–18 features within 0.005 AUC of the 32-feature baseline and reject all pure noise.`],
    ["Accuracy alone hides problems", "L1, RFECV and tree importance match the baseline AUC while keeping 5 to 6 of 8 traps."],
    ["Stage metrics make flows auditable", "Data, split, preprocess, selection, validation and test are each measured, so any drift can be located."],
    ["One downstream model isolates the effect", "Same XGBoost for every subset means differences come only from the features chosen."],
  ];
  take.forEach(([t, b], i) => ctx.card(s, { x: X0 + (i % 2) * 4.55, y: TOP + Math.floor(i / 2) * 2.05, w: 4.4, h: 1.9, title: t, badge: i + 1, body: b, size: 13 }));

  s = ctx.slide("Recommendations: which model when", "Choose by objective; all recommendations are supported by the comparison slides.");
  const permu = d.B.permutation_oof, bor = d.B.boruta, fun = d.B.consensus_funnel;
  ctx.table(s, ["Objective", "Recommended", "Evidence"], [
    ["Cleanest lean model", "permutation_oof", `${permu.n_features} features, AUC ${d.f4(permu.roc_auc)}, ${permu.traps_kept} trap`],
    ["Best balance of size, AUC and cleanliness", "boruta or consensus_funnel", `${bor.n_features} / ${fun.n_features} features, AUC ${d.f4(bor.roc_auc)} / ${d.f4(fun.roc_auc)}`],
    ["Maximum AUC, size is secondary", "elasticnet or lgbm_gain", `AUC ${d.f4(d.B.elasticnet.roc_auc)} / ${d.f4(d.B.lgbm_gain.roc_auc)}`],
    ["Fast first pass on a new dataset", "variance_collinearity_pearson", "0.05 s; removes constants and duplicates"],
    ["Non-linear, group-aware, GPU", "group_lasso_mlp", `${d.B.group_lasso_mlp.n_features} features, ${d.B.group_lasso_mlp.traps_kept} traps, AUC ${d.f4(d.B.group_lasso_mlp.roc_auc)}`],
    ["Avoid as the only selector", "mutual_info, sfs_forward, sfs_backward", "lowest AUC (0.709 to 0.714)"],
  ], { y: TOP, colW: [3.1, 2.7, 3.2], size: 12, rowH: 0.55 });

  s = ctx.slide("Limitations and next steps", "Be explicit about what the evidence does and does not show.");
  ctx.card(s, { x: X0, y: TOP, w: 4.4, h: 4.0, title: "Limitations", titleColor: HEX.red, bullets: true, size: 12, body: ["Synthetic data: AUC near 0.74 reflects injected noise, not real hotel performance", "One seed and one split: differences under about 0.002 AUC are noise", "SFS uses a linear base on a 25-feature pool", "LightGBM ran on CPU; latency timings are noisy at about 1 ms", "Collinear ADR columns carry real signal, so zero traps is not the goal"] });
  ctx.card(s, { x: 5.1, y: TOP, w: 4.4, h: 4.0, title: "Next steps", titleColor: C.accent5, bullets: true, size: 12, body: ["Repeat over many seeds and CV folds for confidence intervals", "Validate on real PMS data and add stability selection", "Calibrate probabilities and tune risk-tier thresholds to cost", "Add drift monitoring for selected features in production", "Extend the API with a selection-job queue for long methods"] });

  // =============================================================== SECTION: appendix
  ctx.section(SEC[7][0], "Reference material: hyper-parameters, API, tests, formulas");

  const paramStr = (m) => Object.entries(d.CAT[m].params).map(([k, v]) => `${k}=${v}`).join(", ");
  const names = d.MODELS.map((m) => m.method);
  [names.slice(0, 10), names.slice(10)].forEach((chunk, i) => {
    s = ctx.slide(`A${i + 1}. Default hyper-parameters (${i + 1} of 2)`, "Defaults come from config.yaml and can be overridden per request through POST /api/v1/select.");
    ctx.table(s, ["Model", "Paradigm", "Hyper-parameters (config.yaml defaults)"], chunk.map((m) => [{ text: m, bold: true }, d.CAT[m].category, paramStr(m)]), { y: TOP, colW: [2.2, 1.0, 5.8], size: 10, rowH: 0.34 });
  });

  s = ctx.slide("A3. API example: POST /api/v1/predict", "A request and the response shape; probabilities are rounded to 4 decimals.");
  const code = (x, w, title, lines) => {
    ctx.text(s, title, { x, y: TOP, w, h: 0.3, size: 13, bold: true, color: C.accent1 });
    s.addShape(pres.ShapeType.roundRect, { x, y: TOP + 0.35, w, h: 3.4, fill: { color: C.accent1 }, line: { color: C.accent1, width: 0 }, rectRadius: 0.06, objectName: `${title} code` });
    s.addText(lines.map((t, i) => ({ text: t, options: { breakLine: i < lines.length - 1 } })), { x: x + 0.12, y: TOP + 0.45, w: w - 0.24, h: 3.45, fontSize: 12, fontFace: "Courier New", color: C.background2, margin: 0, valign: "top", isTextBox: true });
  };
  const risky = d.flowOf("consensus_funnel").examples[0];
  code(X0, 4.3, "Request", ["{", '  "model": "consensus",', '  "booking": {', '    "lead_time_days": 220,', '    "adr_usd": 260,', '    "loyalty_tier": "None",', '    "deposit_type": "Non_Refundable",', '    "market_segment": "OTA_Booking",', '    "past_cancellations": 2', "  }", "}"]);
  code(5.0, 4.5, "Response (shape)", ["{", `  "cancellation_probability": ${risky.probability},`, `  "risk_tier": "${risky.risk_tier}",`, '  "model": "consensus_funnel",', '  "n_features": 17,', '  "top_features": [', `    {"feature": "${risky.top_features[0]}",`, '     "direction": "increases_risk", ...},', "    ..." , "  ]", "}"]);

  s = ctx.slide("A4. Tests and verification", "Totals: 32 pytest tests and a Playwright run with zero console, page or HTTP errors.");
  ctx.table(s, ["Suite", "Tests", "What it proves"], [
    ["tests/test_selectors.py", "16", "Splits disjoint and stratified; scaler fit on train; constant and collinear columns pruned; Boruta and permutation reject noise; funnel is lean"],
    ["tests/test_api.py", "13", "All 5 endpoints return 200 with valid schemas; all 6 model kinds predict; 400 and 422 error paths; Swagger spec served"],
    ["tests/test_flows.py", "3", "At least 2 flows per paradigm; every stage metric present; funnel shrinks stage by stage; risky booking scores above safe"],
    ["tests/verify_e2e.py", "14 shots", "Starts Flask and Streamlit, drives Swagger and all 6 tabs, saves screenshots, fails on any browser error"],
  ], { y: TOP, colW: [2.1, 0.9, 6.0], size: 11, rowH: 0.78 });

  s = ctx.slide("A5. Output artifacts", "Everything the API and UI read at start-up is precomputed by the orchestrator.");
  ctx.table(s, ["Artifact", "Written by", "Contents"], [
    ["dataset.csv, splits.joblib", "orchestrator", "Generated bookings; train / val / test frames and fitted preprocessor"],
    ["benchmark_results.csv", "orchestrator", "One row per model: AUCs, log-loss, Brier, latency, runtime, traps kept"],
    ["selected_features.json, selection_results.json", "orchestrator", "Kept and dropped features, scores and per-method extras (curves, statuses)"],
    ["jaccard_matrix.csv", "orchestrator", "19 x 19 Jaccard similarity of selected sets"],
    ["model_registry.json, models/*.joblib, group_lasso_mlp.pt", "orchestrator", "Canonical model per paradigm (by validation AUC) and persisted classifiers"],
    ["flow_metrics.json", "src/flows.py", "Stage and overall metrics for nine example flows, with example bookings"],
    ["logs/*.jsonl, screenshots/*.png", "pipeline, API, e2e", "Structured telemetry and 14 verification screenshots"],
  ], { y: TOP, colW: [3.4, 1.4, 4.2], size: 10, rowH: 0.5 });

  s = ctx.slide("A6. Metric and method formulas", "Compact reference for the quantities used throughout the deck.");
  ctx.table(s, ["Quantity", "Definition"], [
    ["ROC-AUC", "Probability a random canceled booking scores above a random kept one; 0.5 is chance, 1.0 is perfect"],
    ["PR-AUC", "Area under the precision-recall curve (average precision); sensitive to the 36% positive rate"],
    ["Log-loss", "mean( −[ y log p + (1−y) log(1−p) ] ); lower is better"],
    ["Brier score", "mean( (p − y)^2 ); lower is better"],
    ["Dimensionality reduction", "100 x (1 − features kept / 32)"],
    ["Jaccard similarity", "|A ∩ B| / |A ∪ B| between two selected feature sets"],
    ["Permutation criterion", "keep feature if mean(ΔAUC) − 1.5 x std(ΔAUC) > 0 over 5 folds x 15 repeats"],
    ["Group-Lasso penalty", "λ Σ_g √|g| ‖W₁[:, g]‖₂ added to the BCE loss; λ = 0.01"],
    ["Boruta decision", "hits = trials where a feature's gain beats the best shadow; Confirmed if P(X ≥ hits) < 0.05 "],
  ], { y: TOP, colW: [2.3, 6.7], size: 11, rowH: 0.38 });

  // =============================================================== SECTION: glossary
  ctx.section(SEC[8][0], "Domain, machine-learning and feature-selection terms, plus abbreviations");

  const chunks = (arr, n) => Array.from({ length: Math.ceil(arr.length / n) }, (_, i) => arr.slice(i * n, i * n + n));
  const gloss = (label, items, per, size, rowH) => chunks(items, per).forEach((c, i, all) => {
    const sl = ctx.slide(`Glossary: ${label} (${i + 1} of ${all.length})`, "Definitions are intentionally high level.");
    ctx.table(sl, ["Term", "Meaning", "Where it appears"], c.map(([t, m, w]) => [{ text: t, bold: true }, m, w]), { y: TOP, colW: [1.9, 5.3, 1.8], size, rowH, headH: 0.32 });
  });
  gloss("domain terms", G.domain, 6, 11, 0.56);
  gloss("machine-learning terms", G.ml, 8, 10, 0.44);
  gloss("feature-selection terms", G.fs, 9, 10, 0.38);

  chunks(G.abbr, 18).forEach((c, i, all) => {
    const sl = ctx.slide(`Abbreviations (${i + 1} of ${all.length})`, "Abbreviations used in the slides, code and logs.");
    const half = Math.ceil(c.length / 2);
    [c.slice(0, half), c.slice(half)].forEach((col, j) => ctx.table(sl, ["Abbreviation", "Meaning"], col.map(([a, m]) => [{ text: a, bold: true }, m]), { x: X0 + j * 4.6, y: TOP, w: 4.4, colW: [1.3, 3.1], size: 10, rowH: 0.37, headH: 0.32 }));
  });
};
