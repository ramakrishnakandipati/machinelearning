// Part 2: model comparison, flow-level and stage-level metrics.
const { HEX, PARADIGM_HEX, X0, CW, TOP } = require("./lib");
const d = require("./data");
const P = require("./part1");

const ordered = [...d.BM].sort((a, b) => b.roc_auc - a.roc_auc);
const colorOf = (m) => PARADIGM_HEX[m.category];

module.exports = function part2(ctx) {
  const { pres, C } = ctx;
  const SEC = P.SECTIONS;
  let s;

  // =============================================================== SECTION: model comparison
  ctx.section(SEC[3][0], "All 19 models and the full-feature baseline, side by side");

  // scorecards
  const scoreRows = (arr) => arr.map((m) => [
    { text: m.method, bold: m.method === "full_baseline" }, m.category, { text: String(m.n_features), align: "center" },
    { text: d.f4(m.roc_auc), align: "center" }, { text: d.f4(m.pr_auc), align: "center" }, { text: d.f4(m.log_loss), align: "center" },
    { text: d.f4(m.brier_score), align: "center" }, { text: d.f4(m.val_roc_auc), align: "center" }, { text: d.f2(m.execution_time_sec), align: "center" },
  ]);
  const head = ["Model", "Paradigm", "Feat.", "Test ROC-AUC", "PR-AUC", "Log-loss", "Brier", "Val ROC-AUC", "Time (s)"];
  const cw = [2.2, 0.95, 0.5, 1.0, 0.8, 0.8, 0.7, 1.05, 1.0];
  const all = d.BM;
  s = ctx.slide("Scorecard (1 of 2): baseline, filter, wrapper", "Test metrics come from the untouched test split; validation AUC is shown to expose any selection overfit.");
  ctx.table(s, head, scoreRows(all.slice(0, 9)), { y: TOP, colW: cw, size: 10, rowH: 0.38 });
  ctx.text(s, "Baseline = all 32 encoded features. Time is the selector's own runtime on this machine.", { y: 4.7, h: 0.25, size: 10, color: C.text2, italic: true });
  s = ctx.slide("Scorecard (2 of 2): embedded and hybrid", "Embedded and hybrid methods dominate the top of the ranking and the bottom of the trap count.");
  ctx.table(s, head, scoreRows(all.slice(9)), { y: TOP, colW: cw, size: 10, rowH: 0.32 });
  ctx.text(s, "Log-loss and Brier: lower is better. Differences below about 0.002 AUC are within single-split noise.", { y: 5.0, h: 0.25, size: 10, color: C.text2, italic: true });

  // chart: AUC ranking
  s = ctx.slide("Test ROC-AUC ranking of all models", "Axis starts at 0.70 to make small differences visible; colours show the paradigm.");
  s.addChart(pres.charts.BAR, [{ name: "Test ROC-AUC", labels: ordered.map((m) => m.method), values: ordered.map((m) => +m.roc_auc.toFixed(4)) }], {
    x: X0, y: TOP - 0.05, w: 6.2, h: 4.2, barDir: "bar", chartColors: ordered.map(colorOf), showValue: true, dataLabelFormatCode: "0.0000", dataLabelPosition: "outEnd",
    catAxisOrientation: "maxMin", valAxisMinVal: 0.70, valAxisMaxVal: 0.755, valAxisMajorUnit: 0.01, valAxisLabelFormatCode: "0.00", barGapWidthPct: 35,
    ...ctx.chartBase({ title: "Test ROC-AUC (axis from 0.70)" }),
  });
  d.ORDER.concat("baseline").forEach((k, i) => {
    s.addShape(pres.ShapeType.ellipse, { x: 6.95, y: TOP + 0.1 + i * 0.32, w: 0.16, h: 0.16, fill: { color: PARADIGM_HEX[k] }, line: { color: PARADIGM_HEX[k], width: 0 } });
    s.addText(k, { x: 7.2, y: TOP + 0.03 + i * 0.32, w: 1.5, h: 0.3, fontSize: 12, color: C.text1, margin: 0, valign: "middle", isTextBox: true });
  });
  const top3 = ordered.filter((m) => m.method !== "full_baseline").slice(0, 3);
  ctx.bullets(s, [
    ["Best: ", `${top3[0].method} ${d.f4(top3[0].roc_auc)}`],
    ["Next: ", `${top3[1].method}, ${top3[2].method}`],
    ["Baseline: ", `${d.f4(d.BASE.roc_auc)} with 32 features`],
    ["Lowest: ", ordered.filter((m) => m.method !== "full_baseline").slice(-3).reverse().map((m) => m.method).join(", ")],
  ], { x: 6.95, y: 3.0, w: 2.55, h: 2.2, size: 12, gap: 4 });

  // category averages
  s = ctx.slide("Paradigm averages", "Embedded and hybrid models average the highest AUC; filters spread the widest.");
  const cats = d.ORDER;
  s.addChart(pres.charts.BAR, [
    { name: "ROC-AUC", labels: cats, values: cats.map((c) => +d.catMean(c, "roc_auc").toFixed(4)) },
    { name: "PR-AUC", labels: cats, values: cats.map((c) => +d.catMean(c, "pr_auc").toFixed(4)) },
  ], { x: X0, y: TOP, w: 4.6, h: 3.95, barDir: "col", barGrouping: "clustered", chartColors: [HEX.teal, HEX.brass], showValue: true, dataLabelFormatCode: "0.000", dataLabelPosition: "outEnd",
    valAxisMinVal: 0.5, valAxisMaxVal: 0.8, valAxisMajorUnit: 0.1, valAxisLabelFormatCode: "0.0", ...ctx.chartBase({ title: "Mean test AUC by paradigm", legend: true }) });
  ctx.table(s, ["Paradigm", "Models", "Avg feat.", "Avg time (s)", "Avg traps"], cats.map((c) => [
    { text: c, bold: true }, { text: String(d.byCat(c).length), align: "center" }, { text: d.f1(d.catMean(c, "n_features")), align: "center" },
    { text: d.f2(d.catMean(c, "execution_time_sec")), align: "center" }, { text: d.f1(d.catMean(c, "traps_kept")), align: "center" },
  ]), { x: 5.3, y: TOP + 0.1, w: 4.2, colW: [1.05, 0.7, 0.85, 0.9, 0.7], size: 11, rowH: 0.42 });
  ctx.bullets(s, [
    `Hybrid keeps the fewest traps on average (${d.f1(d.catMean("hybrid", "traps_kept"))} of 8)`,
    "Filters are essentially free (milliseconds) but the statistical ones cut hardest into AUC",
    "Wrappers are slower and, with a linear base, can lose the interaction signal",
  ], { x: 5.3, y: 3.4, w: 4.2, h: 1.8, size: 12, gap: 5 });

  // signal vs traps
  s = ctx.slide("What survives: real features vs planted traps", "Green is signal kept, red is trap kept; chi2 and permutation leave the least red, Boruta and the funnel follow.");
  const sig = d.MODELS.map((m) => m.n_features - m.traps_kept), trp = d.MODELS.map((m) => m.traps_kept);
  s.addChart(pres.charts.BAR, [
    { name: "Signal features kept", labels: d.MODELS.map((m) => m.method), values: sig },
    { name: "Traps kept", labels: d.MODELS.map((m) => m.method), values: trp },
  ], { x: X0, y: TOP - 0.05, w: 6.3, h: 4.2, barDir: "bar", barGrouping: "stacked", chartColors: [HEX.green, HEX.red], showValue: true, dataLabelPosition: "ctr", dataLabelColor: "FFFFFF",
    catAxisOrientation: "maxMin", valAxisMaxVal: 32, valAxisMajorUnit: 8, barGapWidthPct: 35, ...ctx.chartBase({ title: "Selected features (of 32)", legend: true }), dataLabelColor: "FFFFFF" });
  ctx.bullets(s, [
    ["Fewest traps: ", `${d.MODELS.filter((m) => m.traps_kept === 1).map((m) => m.method).join(", ")} (1 of 8)`],
    ["Most traps: ", d.MODELS.filter((m) => m.traps_kept === 6).map((m) => m.method).join(", ")],
    ["Why 6: ", "these keep all four noise columns plus both collinear columns"],
    ["Why not 0: ", "the collinear ADR columns carry price signal, so keeping one is reasonable"],
  ], { x: 7.0, y: TOP, w: 2.5, h: 4.0, size: 11, gap: 5 });

  // runtime
  s = ctx.slide("Cost: selector runtime", "Runtime on the RTX 3090 and CPU for this machine; filters finish in milliseconds.");
  const rt = [...d.MODELS].sort((a, b) => b.execution_time_sec - a.execution_time_sec);
  s.addChart(pres.charts.BAR, [{ name: "Seconds", labels: rt.map((m) => m.method), values: rt.map((m) => +m.execution_time_sec.toFixed(2)) }], {
    x: X0, y: TOP - 0.05, w: 6.3, h: 4.2, barDir: "bar", chartColors: rt.map(colorOf), showValue: true, dataLabelFormatCode: "0.00", dataLabelPosition: "outEnd", catAxisOrientation: "maxMin", barGapWidthPct: 35,
    valAxisMinVal: 0, valAxisMaxVal: 25, valAxisMajorUnit: 5, ...ctx.chartBase({ title: "Selector runtime (seconds)" }),
  });
  const slow = rt.slice(0, 3);
  ctx.bullets(s, [
    ["Slowest: ", `${slow.map((m) => `${m.method} (${d.f1(m.execution_time_sec)}s)`).join(", ")}`],
    ["GPU helps: ", "xgb_gain finishes in under half a second; CPU L1 / ElasticNet need about 11s"],
    ["Total: ", `all 19 selectors run in about ${Math.round(d.MODELS.reduce((a, m) => a + m.execution_time_sec, 0))} seconds`],
    ["Serving: ", "single-booking latency is about 1 ms for every model, so it is not a differentiator"],
  ], { x: 7.0, y: TOP, w: 2.5, h: 4.0, size: 11, gap: 5 });

  // who wins what
  s = ctx.slide("Who wins what", "No single model wins every column; the choice depends on the objective.");
  const w = (key, hi) => d.best(d.MODELS, key, hi);
  const rows = [
    ["Highest test ROC-AUC", w("roc_auc", true).method, d.f4(w("roc_auc", true).roc_auc)],
    ["Highest PR-AUC", w("pr_auc", true).method, d.f4(w("pr_auc", true).pr_auc)],
    ["Lowest log-loss", w("log_loss", false).method, d.f4(w("log_loss", false).log_loss)],
    ["Lowest Brier score", w("brier_score", false).method, d.f4(w("brier_score", false).brier_score)],
    ["Fewest features", w("n_features", false).method, String(w("n_features", false).n_features)],
    ["Fewest traps kept", w("traps_kept", false).method, `${w("traps_kept", false).traps_kept} of 8`],
    ["Fastest selector", w("execution_time_sec", false).method, `${d.f3(w("execution_time_sec", false).execution_time_sec)} s`],
    ["Best AUC among lean (≤18) models", d.best(d.MODELS.filter((m) => m.n_features <= 18), "roc_auc").method, d.f4(d.best(d.MODELS.filter((m) => m.n_features <= 18), "roc_auc").roc_auc)],
  ];
  ctx.table(s, ["Objective", "Winner", "Value"], rows, { y: TOP, colW: [3.8, 3.4, 1.8], size: 12, rowH: 0.4 });
  ctx.text(s, "Reading: pick boruta or consensus_funnel for a clean, lean model; elasticnet or lgbm_gain when raw AUC is all that matters.", { y: 4.85, h: 0.3, size: 12, italic: true, color: C.text2 });

  // pareto
  s = ctx.slide("Pareto view: features vs AUC", "A model is on the frontier if no model with fewer features has a higher AUC.");
  const xs = d.MODELS.map((m) => m.n_features);
  const series = d.ORDER.map((c) => ({ name: c, values: d.MODELS.map((m) => (m.category === c ? +m.roc_auc.toFixed(4) : null)) }));
  s.addChart(pres.charts.SCATTER, [{ name: "Features", values: xs }, ...series], {
    x: X0, y: TOP - 0.05, w: 5.9, h: 4.2, lineSize: 0, lineDataSymbolSize: 10, chartColors: d.ORDER.map((c) => PARADIGM_HEX[c]),
    valAxisMinVal: 0.70, valAxisMaxVal: 0.75, valAxisMajorUnit: 0.01, catAxisMinVal: 10, catAxisMaxVal: 30, catAxisMajorUnit: 5,
    showCatAxisTitle: true, catAxisTitle: "Selected features", showValAxisTitle: true, valAxisTitle: "Test ROC-AUC", catAxisTitleFontSize: 10, valAxisTitleFontSize: 10,
    valAxisLabelFormatCode: "0.00", ...ctx.chartBase({ title: "Features vs test ROC-AUC", legend: true }),
  });
  const fr = d.frontier();
  ctx.text(s, "Frontier models", { x: 6.65, y: TOP, w: 2.85, h: 0.3, size: 14, bold: true, color: C.accent1 });
  ctx.table(s, ["Model", "Feat.", "AUC"], fr.map((m) => [m.method, { text: String(m.n_features), align: "center" }, { text: d.f4(m.roc_auc), align: "center" }]), { x: 6.65, y: TOP + 0.4, w: 2.85, colW: [1.55, 0.5, 0.8], size: 10, rowH: 0.34 });
  ctx.text(s, `Baseline: 32 features at ${d.f4(d.BASE.roc_auc)}. Frontier members trade AUC for size.`, { x: 6.65, y: 4.35, w: 2.85, h: 0.8, size: 11, italic: true, color: C.text2 });

  // agreement
  s = ctx.slide("Agreement across models", "Counts are of the 19 models that kept at least one encoded column of the raw feature.");
  const drivers = d.rawFeatures.filter((f) => !d.TRAPS.includes(f)).sort((a, b) => d.agree[b] - d.agree[a]);
  const traps = d.TRAPS.slice().sort((a, b) => d.agree[b] - d.agree[a]);
  s.addChart(pres.charts.BAR, [{ name: "Models", labels: drivers, values: drivers.map((f) => d.agree[f]) }], {
    x: X0, y: TOP - 0.05, w: 4.6, h: 4.2, barDir: "bar", chartColors: [HEX.green], showValue: true, dataLabelPosition: "outEnd", catAxisOrientation: "maxMin", valAxisMinVal: 0, valAxisMaxVal: 20, valAxisMajorUnit: 5, barGapWidthPct: 30,
    ...ctx.chartBase({ title: "Signal features: models keeping them" }),
  });
  s.addChart(pres.charts.BAR, [{ name: "Models", labels: traps, values: traps.map((f) => d.agree[f]) }], {
    x: 5.2, y: TOP - 0.05, w: 4.3, h: 2.6, barDir: "bar", chartColors: [HEX.red], showValue: true, dataLabelPosition: "outEnd", catAxisOrientation: "maxMin", valAxisMinVal: 0, valAxisMaxVal: 20, valAxisMajorUnit: 5, barGapWidthPct: 30,
    ...ctx.chartBase({ title: "Traps: models keeping them" }),
  });
  const jp = d.jaccardPairs();
  ctx.text(s, `Most similar: ${jp[0].a} & ${jp[0].b} (Jaccard ${d.f2(jp[0].v)}). Least similar: ${jp[jp.length - 1].a} & ${jp[jp.length - 1].b} (${d.f2(jp[jp.length - 1].v)}).`, { x: 5.2, y: 3.85, w: 4.3, h: 1.2, size: 12, color: C.text1 });

  // =============================================================== SECTION: flow & stage metrics
  ctx.section(SEC[4][0], "What is measured at each stage, for every flow, and overall");

  s = ctx.slide("Measurement framework: metrics at every stage", "Same six stages for every flow; the split on which each metric is computed is explicit.");
  ctx.table(s, ["Stage", "Metrics recorded", "Computed on", "Why it matters"], [
    ["1 Data", "Rows, raw columns, cancel rate, planted traps", "All data", "Defines the starting point"],
    ["2 Split", "Train / val / test rows, class rates, disjointness", "Partitions", "Proves no leakage"],
    ["3 Preprocess", "Encoded feature count; scaler fit on train", "Train", "Fixes the search space"],
    ["4 Selection", "Kept, dropped, % reduction, traps dropped, runtime, device", "Train", "Cost and cleanliness"],
    ["5 Validation", "ROC-AUC, PR-AUC, log-loss of the downstream model", "Validation", "Model choice, overfit check"],
    ["6 Test & serving", "ROC-AUC, PR-AUC, Brier, latency, delta vs baseline", "Test", "Unbiased final result"],
    ["Overall", "Per-flow delta AUC, latency gain, val-test gap, traps kept", "Val + test", "Compare flows fairly"],
  ], { y: TOP, colW: [1.35, 3.85, 1.4, 2.4], size: 11, rowH: 0.52 });

  s = ctx.slide("Stages 1–3 metrics (shared by all flows)", "Every flow starts from the identical data, split and encoded feature space.");
  const st3 = [[d.FD.rows.toLocaleString(), "rows (stage 1)", C.accent4], [`${d.FD.raw_features} → ${d.FD.encoded_features}`, "raw to encoded columns (stage 3)", C.accent2], [d.pct(d.FD.cancel_rate), "cancel rate (stage 1)", C.accent3], [String(d.FD.planted_traps), "planted traps (stage 1)", C.accent6]];
  st3.forEach(([v, l, f], i) => ctx.stat(s, { x: X0 + i * 2.28, y: TOP, w: 2.15, h: 1.2, value: v, label: l, fill: f, vsize: 26, lsize: 11 }));
  ctx.table(s, ["Partition (stage 2)", "Rows", "Cancel rate", "Used for"], [
    ["Train", d.FD.train_rows.toLocaleString(), d.pct(d.FD.train_rate, 2), "Fit preprocessor, selectors, downstream model"],
    ["Validation", d.FD.val_rows.toLocaleString(), d.pct(d.FD.val_rate, 2), "Stage-5 metrics, canonical model choice"],
    ["Test", d.FD.test_rows.toLocaleString(), d.pct(d.FD.test_rate, 2), "Stage-6 metrics only"],
  ], { y: 2.6, colW: [2.0, 1.1, 1.4, 4.5], size: 12, rowH: 0.42 });
  ctx.text(s, `Partitions disjoint: ${d.FD.disjoint ? "yes" : "NO"}. Baseline (32 features): validation AUC ${d.f4(d.FB.val.roc_auc)}, test AUC ${d.f4(d.FB.test.roc_auc)}.`, { y: 4.6, h: 0.4, size: 13, bold: true, color: C.accent2 });

  // per-paradigm stage tables and sub-stage slides
  const flowsOf = (p) => d.FL.filter((f) => f.paradigm === p);
  const stageRows = (fls) => [
    ["1 Data", ...fls.map(() => `${d.FD.rows.toLocaleString()} rows, ${d.pct(d.FD.cancel_rate)} cancel, ${d.FD.planted_traps} traps`)],
    ["2 Split", ...fls.map(() => `${d.FD.train_rows.toLocaleString()} / ${d.FD.val_rows.toLocaleString()} / ${d.FD.test_rows.toLocaleString()}, disjoint`)],
    ["3 Preprocess", ...fls.map(() => `${d.FD.encoded_features} encoded features, fit on train`)],
    ["4 Selection", ...fls.map((f) => `${f.selection.n_selected} of 32 kept (−${f.selection.reduction_pct}% dims); traps dropped ${f.selection.traps_dropped}/8; ${d.f2(f.selection.runtime_sec)}s on ${f.selection.device.toUpperCase()}`)],
    ["5 Validation", ...fls.map((f) => `ROC-AUC ${d.f4(f.val.roc_auc)}; PR-AUC ${d.f4(f.val.pr_auc)}; log-loss ${d.f4(f.val.log_loss)}`)],
    ["6 Test & serving", ...fls.map((f) => `ROC-AUC ${d.f4(f.test.roc_auc)} (${d.sgn4(f.overall.delta_auc_vs_baseline)} vs base); PR-AUC ${d.f4(f.test.pr_auc)}; Brier ${d.f4(f.test.brier_score)}; ${d.f2(f.test.inference_latency_ms)} ms`)],
  ];
  const noteFor = { filter: "Filters are fastest; the statistical filter shrinks to 15 features at a cost in AUC.", wrapper: "Wrappers cost seconds; RFECV keeps AUC, forward SFS trades AUC for 12 features.", embedded: "Embedded methods keep AUC; only the Group-Lasso also drops most traps.", hybrid: "Hybrid flows keep the fewest traps while holding AUC within 0.005 of baseline." };
  d.ORDER.forEach((p) => {
    const fls = flowsOf(p);
    const n = fls.length, firstW = 1.25, colw = (CW - firstW) / n;
    s = ctx.slide(`${p[0].toUpperCase()}${p.slice(1)} flows: metrics at each stage`, noteFor[p]);
    ctx.table(s, ["Stage", ...fls.map((f) => f.method)], stageRows(fls), { y: TOP, colW: [firstW, ...fls.map(() => colw)], size: n === 3 ? 10 : 11, rowH: 0.52 });
    ctx.text(s, noteFor[p], { y: 4.95, h: 0.28, size: 11, italic: true, color: C.text2 });

    // sub-stage + examples
    s = ctx.slide(`${p[0].toUpperCase()}${p.slice(1)} flows: selection steps and examples`, "Selection steps show features and validation AUC after each step; example bookings show the final model's score.");
    const sub = [];
    fls.forEach((f) => f.substages.forEach((st, i) => sub.push([{ text: i === 0 ? f.method : "", bold: true }, st.name, { text: String(st.n_features), align: "center" }, { text: d.f4(st.val_roc_auc), align: "center" }, { text: String(st.traps_left), align: "center" }])));
    ctx.table(s, ["Flow", "Step", "Feat.", "Val AUC", "Traps"], sub, { y: TOP, w: 5.6, colW: [1.35, 2.4, 0.5, 0.75, 0.6], size: 10, rowH: 0.36 });
    ctx.text(s, "Example bookings: P(cancel)", { x: 6.3, y: TOP, w: 3.2, h: 0.3, size: 13, bold: true, color: C.accent1 });
    ctx.table(s, ["Flow", "Risky", "Typical", "Safe"], fls.map((f) => [{ text: f.method, bold: true }, ...f.examples.map((e) => ({ text: `${d.f2(e.probability)} ${e.risk_tier[0]}`, align: "center" }))]), { x: 6.3, y: TOP + 0.35, w: 3.2, colW: [1.4, 0.6, 0.6, 0.6], size: 10, rowH: 0.34 });
    const cmp = [{ method: "baseline", paradigm: "baseline", v: d.FB.test.roc_auc }, ...fls.map((f) => ({ method: f.method, paradigm: f.paradigm, v: f.test.roc_auc }))];
    s.addChart(pres.charts.BAR, [{ name: "Test ROC-AUC", labels: cmp.map((c) => c.method), values: cmp.map((c) => +c.v.toFixed(4)) }], {
      x: 6.3, y: 2.6, w: 3.2, h: 2.2, barDir: "bar", chartColors: cmp.map((c) => PARADIGM_HEX[c.paradigm]), showValue: true, dataLabelFormatCode: "0.0000", dataLabelPosition: "outEnd", catAxisOrientation: "maxMin",
      valAxisMinVal: 0.70, valAxisMaxVal: 0.76, valAxisMajorUnit: 0.02, valAxisLabelFormatCode: "0.00", barGapWidthPct: 40, ...ctx.chartBase({ title: "Test ROC-AUC vs baseline" }),
    });
    ctx.text(s, "H = High, M = Medium, L = Low risk tier. Risky: long-lead non-refundable OTA. Typical: mid-lead direct, Silver. Safe: short-lead corporate Platinum.", { x: X0, y: 4.85, w: 9.0, h: 0.3, size: 10, italic: true, color: C.text2 });
  });

  // funnel deep dive
  const fun = d.flowOf("consensus_funnel");
  s = ctx.slide("Stage-level deep dive: the consensus funnel", "Each funnel stage removes features while the validation AUC stays within a narrow band.");
  const lab = ["Input", "1 Filter", "2 GPU gain", "3 Boruta"];
  s.addChart(pres.charts.BAR, [{ name: "Features", labels: lab, values: fun.substages.map((x) => x.n_features) }], {
    x: X0, y: TOP, w: 2.9, h: 3.0, barDir: "col", chartColors: [HEX.blue], showValue: true, dataLabelPosition: "outEnd", valAxisMaxVal: 40, valAxisMajorUnit: 10, ...ctx.chartBase({ title: "Features kept" }),
  });
  s.addChart(pres.charts.LINE, [{ name: "Val ROC-AUC", labels: lab, values: fun.substages.map((x) => +x.val_roc_auc.toFixed(4)) }], {
    x: 3.55, y: TOP, w: 2.95, h: 3.0, chartColors: [HEX.teal], lineSize: 3, lineDataSymbolSize: 8, showValue: true, dataLabelFormatCode: "0.0000", dataLabelPosition: "t", valAxisMinVal: 0.74, valAxisMaxVal: 0.765, valAxisMajorUnit: 0.01, valAxisLabelFormatCode: "0.00", ...ctx.chartBase({ title: "Validation ROC-AUC" }),
  });
  s.addChart(pres.charts.BAR, [{ name: "Traps", labels: lab, values: fun.substages.map((x) => x.traps_left) }], {
    x: 6.55, y: TOP, w: 2.95, h: 3.0, barDir: "col", chartColors: [HEX.red], showValue: true, dataLabelPosition: "outEnd", valAxisMaxVal: 10, valAxisMajorUnit: 2, ...ctx.chartBase({ title: "Traps still selected" }),
  });
  ctx.bullets(s, [
    ["Stage 1 (filter): ", "drops the zero-variance and collinear columns, 32 to 28"],
    ["Stage 2 (GPU gain): ", "keeps the top 20 by XGBoost gain, 28 to 20"],
    ["Stage 3 (Boruta): ", `removes 3 more, ending at ${fun.selection.n_selected} features and ${fun.selection.traps_kept.length} traps (both collinear ADR columns)`],
  ], { y: 4.25, h: 1.0, size: 12, gap: 3 });

  // overall flow table
  s = ctx.slide("Overall metrics: all example flows vs baseline", "Overall = per-flow summary against the full-feature baseline; latency gain is indicative only.");
  const orows = [[{ text: "full_baseline", bold: true }, { text: "32", align: "center" }, { text: d.f4(d.FB.val.roc_auc), align: "center" }, { text: d.f4(d.FB.test.roc_auc), align: "center" }, { text: "0.0000", align: "center" }, { text: d.f4(d.FB.test.pr_auc), align: "center" }, { text: d.f4(d.FB.test.log_loss), align: "center" }, { text: d.f2(d.FB.test.inference_latency_ms), align: "center" }, { text: "0.0", align: "center" }, { text: "8", align: "center" }]];
  d.FL.forEach((f) => orows.push([{ text: f.method, bold: true }, { text: String(f.selection.n_selected), align: "center" }, { text: d.f4(f.val.roc_auc), align: "center" }, { text: d.f4(f.test.roc_auc), align: "center" }, { text: d.sgn4(f.overall.delta_auc_vs_baseline), align: "center" }, { text: d.f4(f.test.pr_auc), align: "center" }, { text: d.f4(f.test.log_loss), align: "center" }, { text: d.f2(f.test.inference_latency_ms), align: "center" }, { text: d.f1(f.overall.latency_gain_pct), align: "center" }, { text: String(f.selection.traps_kept.length), align: "center" }]));
  ctx.table(s, ["Flow", "Feat.", "Val AUC", "Test AUC", "Δ AUC", "PR-AUC", "Log-loss", "Latency ms", "Gain %", "Traps"], orows, { y: TOP, colW: [2.2, 0.55, 0.85, 0.85, 0.8, 0.8, 0.8, 0.9, 0.65, 0.6], size: 10, rowH: 0.33 });
  ctx.text(s, `Largest validation–test gap: ${d.f4(Math.max(...d.FL.map((f) => Math.abs(f.overall.val_test_gap))))} AUC, so selection did not overfit validation.`, { y: 5.0, h: 0.25, size: 11, italic: true, color: C.text2 });

  s = ctx.slide("Overall: change in AUC and latency per flow", "Negative bars mean the lean model scored below the 32-feature baseline.");
  const fln = d.FL.map((f) => f.method);
  s.addChart(pres.charts.BAR, [{ name: "Δ test ROC-AUC", labels: fln, values: d.FL.map((f) => +f.overall.delta_auc_vs_baseline.toFixed(4)) }], {
    x: X0, y: TOP - 0.05, w: 4.5, h: 4.1, barDir: "bar", chartColors: d.FL.map((f) => PARADIGM_HEX[f.paradigm]), showValue: true, dataLabelFormatCode: "0.0000", dataLabelPosition: "outEnd", catAxisOrientation: "maxMin", catAxisLabelPos: "low", valAxisMinVal: -0.035, valAxisMaxVal: 0.01, valAxisMajorUnit: 0.01, barGapWidthPct: 35, valAxisLabelFormatCode: "0.00",
    ...ctx.chartBase({ title: "Test ROC-AUC change vs baseline" }),
  });
  s.addChart(pres.charts.BAR, [{ name: "Latency gain %", labels: fln, values: d.FL.map((f) => +f.overall.latency_gain_pct.toFixed(1)) }], {
    x: 5.05, y: TOP - 0.05, w: 4.45, h: 4.1, barDir: "bar", chartColors: d.FL.map((f) => PARADIGM_HEX[f.paradigm]), showValue: true, dataLabelFormatCode: "0.0", dataLabelPosition: "outEnd", catAxisOrientation: "maxMin", valAxisMinVal: 0, valAxisMaxVal: 40, valAxisMajorUnit: 10, barGapWidthPct: 35,
    ...ctx.chartBase({ title: "Single-row latency gain (%)" }),
  });

  // examples across flows
  s = ctx.slide("Example bookings scored by every flow", "Every flow ranks the risky booking far above the safe one; probabilities differ by only a few points.");
  const exRows = d.FL.map((f) => [{ text: f.method, bold: true }, ...f.examples.map((e) => ({ text: `${d.f2(e.probability)}  ${e.risk_tier}`, align: "center", fill: e.risk_tier === "High" ? "F6D9D2" : e.risk_tier === "Medium" ? "F8EBC9" : "D4EEE5" }))]);
  ctx.table(s, ["Flow", "Risky booking", "Typical booking", "Safe booking"], exRows, { y: TOP, colW: [2.4, 2.2, 2.2, 2.2], size: 11, rowH: 0.34 });
  ctx.text(s, "Risky: lead 220 days, ADR 260, no loyalty, non-refundable, OTA Booking, 2 past cancellations. Safe: lead 7 days, ADR 120, Platinum, no deposit, Corporate.", { y: 4.7, h: 0.5, size: 11, italic: true, color: C.text2 });

  // insights
  s = ctx.slide("Reading the metrics: what the flows tell us", "Five conclusions drawn from the stage and overall metrics.");
  const ins = [
    ["Accuracy is a plateau", `Flows sit within ${d.f4(Math.max(...d.FL.map((f) => f.test.roc_auc)) - Math.min(...d.FL.filter((f) => f.selection.n_selected > 15).map((f) => f.test.roc_auc)))} AUC of each other once 17+ features are kept.`],
    ["Over-pruning costs", "anova_f and sfs_forward (12–15 features, no interaction awareness) lose 0.012 to 0.027 AUC."],
    ["Cleanliness differs", "Traps kept range from 1 (permutation) to 6 (L1, RFECV, variance filter)."],
    ["No overfit to validation", `Validation–test AUC gaps stay between ${d.f4(Math.min(...d.FL.map((f) => Math.abs(f.overall.val_test_gap))))} and ${d.f4(Math.max(...d.FL.map((f) => Math.abs(f.overall.val_test_gap))))} for all flows.`],
    ["Stage metrics explain why", `The funnel changes val AUC by ${d.sgn4(fun.substages[1].val_roc_auc - fun.substages[0].val_roc_auc)} at stage 1 and ${d.sgn4(fun.substages[2].val_roc_auc - fun.substages[1].val_roc_auc)} at stage 2.`],
    ["Speed vs rigor", "Filters take milliseconds; Boruta and permutation take 9–17 seconds for the cleanest sets."],
  ];
  ins.forEach(([t, b], i) => ctx.card(s, { x: X0 + (i % 3) * 3.05, y: TOP + Math.floor(i / 3) * 2.0, w: 2.9, h: 1.85, title: t, badge: i + 1, body: b, size: 12 }));
};
