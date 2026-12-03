// Model comparison, flow/stage metrics and the Streamlit scenario story.
const { HEX, X0, CW, TOP } = require("./lib");
const F = require("./facts");
const { d, UC, SHORT, NAMES, SERVED, f, pct, int, signed } = F;
const { SECTIONS, STAGES } = require("./part1");

const METRICS = [["nb_log_likelihood", "Log-lik.", 1, 3], ["poisson_deviance", "Deviance", -1, 3], ["wmape", "wMAPE", -1, 3],
  ["mae", "MAE", -1, 2], ["rmse", "RMSE", -1, 2], ["coverage_80", "Cov. 80", 0, 0], ["coverage_95", "Cov. 95", 0, 0]];

function leaderboardRows(uc) {
  const winners = Object.fromEntries(METRICS.map(([k, , dir]) => [k, dir ? F.best(uc, k, dir) : null]));
  return F.models(uc).map((m) => [NAMES[m], ...METRICS.map(([k, , dir, n]) => {
    const v = d.board[uc][m][k];
    return { text: dir ? f(v, n) : pct(v), best: winners[k] === m };
  })]);
}

function comparison(ctx) {
  ctx.section(SECTIONS[3][0], SECTIONS[3][1]);
  UC.forEach((uc) => {
    let s = ctx.slide(`${SHORT[uc]}: full holdout leaderboard`);
    ctx.table(s, ["Model", ...METRICS.map((m) => m[1])], leaderboardRows(uc), { colW: [2.0, 1.05, 1.05, 1.0, 0.95, 0.95, 1.0, 1.0], rowH: 0.32 });
    ctx.text(s, `Shaded = best in column. Log-likelihood: higher is better; errors: lower is better; coverage: closest to 80% / 95% is ideal. ${int(d.flows.use_cases[uc].split.test_rows)} holdout rows.`, { y: 4.65, h: 0.45, size: 11, color: HEX.slate });

    s = ctx.slide(`${SHORT[uc]}: distribution fit and mean accuracy`);
    const names = F.models(uc).map((m) => NAMES[m]);
    ctx.bar(s, names, [{ name: "Negative log-likelihood", values: F.models(uc).map((m) => -d.board[uc][m].nb_log_likelihood) }], { x: 0.4, y: 1.0, w: 4.6, h: 3.5, title: "Negative log-likelihood (lower is better)", min: 0 });
    ctx.bar(s, names, [{ name: "Poisson deviance", values: F.models(uc).map((m) => d.board[uc][m].poisson_deviance) }], { x: 5.0, y: 1.0, w: 4.6, h: 3.5, title: "Poisson deviance (lower is better)", colors: [HEX.brass], min: 0 });
    const ll = F.best(uc, "nb_log_likelihood", 1), dev = F.best(uc, "poisson_deviance", -1);
    ctx.text(s, `Best distribution: ${NAMES[ll]} (${f(d.board[uc][ll].nb_log_likelihood, 3)} vs Poisson GLM ${f(d.board[uc].poisson_glm.nb_log_likelihood, 3)}). Best deviance: ${NAMES[dev]} (${f(d.board[uc][dev].poisson_deviance, 3)}).`, { y: 4.6, h: 0.5, size: 12, color: HEX.navy, bold: true });
  });

  const labels = F.ORDER.map((m) => NAMES[m]);
  let s = ctx.slide("Across use cases: wMAPE");
  UC.forEach((uc, i) => ctx.bar(s, F.models(uc).map((m) => NAMES[m]), [{ name: "wMAPE", values: F.models(uc).map((m) => d.board[uc][m].wmape) }], { x: 0.3 + i * 3.15, y: 1.0, w: 3.1, h: 3.6, title: SHORT[uc], min: 0, catSize: 8 }));
  ctx.text(s, "Differences between models are modest. Cancellation wMAPE exceeds 1 because most actuals are zero.", { y: 4.7, size: 12, color: HEX.slate });

  s = ctx.slide("Across use cases: interval coverage");
  ctx.bar(s, labels, UC.map((uc) => ({ name: SHORT[uc], values: F.ORDER.map((m) => (d.board[uc][m] ? d.board[uc][m].coverage_80 : null)) })), { x: 0.4, y: 1.0, w: 9.2, h: 3.6, dir: "col", title: "80% interval coverage (target 0.80)", min: 0, max: 1, colors: [HEX.blue, HEX.brass, HEX.purple] });
  ctx.text(s, "Poisson-based models under-cover badly on covers and cancellations. Counts are discrete, so intervals can over-cover. ZINB is fitted for cancellations only.", { y: 4.7, h: 0.45, size: 12, color: HEX.slate });

  s = ctx.slide("Calibration: PIT histograms of the champions");
  UC.forEach((uc, i) => {
    const champ = d.flows.use_cases[uc].champion;
    const bins = d.pit[uc][champ].map((_, k) => f(k / 10 + 0.05, 2));
    ctx.bar(s, bins, [{ name: NAMES[champ], values: d.pit[uc][champ] }, ], { x: 0.3 + i * 3.15, y: 1.0, w: 3.1, h: 1.9, dir: "col", title: `${SHORT[uc]}: ${NAMES[champ]}`, values: false, min: 0, max: 0.5, catSize: 7 });
    ctx.bar(s, bins, [{ name: "Poisson GLM", values: d.pit[uc].poisson_glm }], { x: 0.3 + i * 3.15, y: 2.95, w: 3.1, h: 1.9, dir: "col", title: "Poisson GLM", values: false, min: 0, max: 0.5, colors: [HEX.slate], catSize: 7 });
  });
  ctx.text(s, "A well calibrated model is flat at 0.10. U shapes mean intervals are too narrow.", { y: 4.9, h: 0.25, size: 11, color: HEX.slate });

  UC.forEach((uc) => {
    s = ctx.slide(`${SHORT[uc]}: cross-validation against holdout`);
    ctx.table(s, ["Model", "CV log-lik.", "Holdout log-lik.", "CV deviance", "Holdout deviance", "CV wMAPE", "Holdout wMAPE"], F.models(uc).map((m) => {
      const e = d.board[uc][m];
      return [NAMES[m], f(e.cv.nb_log_likelihood, 3), f(e.nb_log_likelihood, 3), f(e.cv.poisson_deviance, 3), f(e.poisson_deviance, 3), f(e.cv.wmape, 3), f(e.wmape, 3)];
    }), { colW: [2.1, 1.1, 1.25, 1.1, 1.3, 1.0, 1.15], rowH: 0.32 });
    ctx.text(s, `Mean of ${d.board[uc].poisson_glm.cv.folds} rolling-origin folds. Levels shift between periods, so compare models within a column.`, { y: 4.65, size: 11, color: HEX.slate });
  });

  s = ctx.slide("Training cost and capacity censoring");
  ctx.table(s, ["Fit seconds", ...UC.map((u) => SHORT[u]), "Device"], F.ORDER.map((m) => [NAMES[m], ...UC.map((u) => (d.board[u][m] ? f(d.board[u][m].train_seconds) : "-")), d.board.group_cancellations[m].device]), { w: 5.0, colW: [1.7, 0.85, 0.85, 0.95, 0.65], rowH: 0.3, size: 10 });
  const cens = F.models("room_bookings").filter((m) => d.board.room_bookings[m].censored);
  ctx.table(s, ["Bookings MAE", "Sold out", "Not sold out"], cens.map((m) => [NAMES[m], f(d.board.room_bookings[m].censored.mae), f(d.board.room_bookings[m].uncensored.mae)]), { x: 5.8, w: 3.7, colW: [1.7, 0.9, 1.1], rowH: 0.3, size: 10 });
  ctx.text(s, cens.length ? `Only ${d.board.room_bookings[cens[0]].censored.n} sold-out holdout rows; errors there are much larger for every model.` : "", { x: 5.8, y: 4.0, w: 3.7, h: 0.8, size: 11, color: HEX.slate });

  s = ctx.slide("Who wins what");
  ctx.table(s, ["Metric", ...UC.map((u) => SHORT[u])], METRICS.slice(0, 5).map(([k, label, dir]) => [label, ...UC.map((u) => NAMES[F.best(u, k, dir)])])
    .concat([["Champion (by CV, servable)", ...UC.map((u) => NAMES[d.flows.use_cases[u].champion])]]), { colW: [2.4, 2.2, 2.2, 2.2], rowH: 0.42, size: 12 });
  ctx.text(s, "Several wins are by very small margins; check the leaderboard before reading a ranking as meaningful.", { y: 4.4, size: 12, color: HEX.slate });
}

function flowSection(ctx) {
  ctx.section(SECTIONS[4][0], SECTIONS[4][1]);
  const uc3 = UC.map((u) => d.flows.use_cases[u]);
  let s = ctx.slide("Six example flows");
  ctx.chain(s, STAGES, { y: 1.05, h: 0.7 });
  ctx.table(s, ["Use case", "Flow", "Example", "Stay / service date"], d.flows.flows.map((x, i) => [SHORT[x.use_case], `F${i + 1}`, x.title, x.input.stay_date ?? x.input.service_date]), { y: 2.0, colW: [2.2, 0.6, 4.4, 1.8], rowH: 0.32 });
  ctx.text(s, "Examples are real holdout rows chosen by their inputs only, never by the actual count.", { y: 4.55, size: 12, color: HEX.slate });

  const stageTable = (title, rows, note) => {
    const slide = ctx.slide(title);
    ctx.table(slide, ["Metric", ...UC.map((u) => SHORT[u])], rows.map(([label, fn]) => [label, ...uc3.map(fn)]), { colW: [2.7, 2.1, 2.1, 2.1], rowH: 0.34, size: 12 });
    if (note) ctx.text(slide, note, { y: 4.7, size: 11, color: HEX.slate });
  };
  stageTable("Stage 1 and 2 metrics: data and diagnostics", [
    ["Rows", (u) => int(u.data.rows)], ["Mean / variance", (u) => `${f(u.data.mean_count)} / ${f(u.data.variance, 1)}`],
    ["Zero share", (u) => pct(u.data.zero_share, 1)], ["Censored share", (u) => pct(u.data.censored_share, 2)],
    ["Pearson dispersion φ", (u) => f(u.diagnostics.phi)], ["Cameron-Trivedi p", (u) => (u.diagnostics.cameron_trivedi_p < 0.001 ? "< 0.001" : f(u.diagnostics.cameron_trivedi_p, 3))],
    ["Excess zeros vs Poisson", (u) => pct(u.diagnostics.excess_zero_share, 1)], ["Recommended family", (u) => u.diagnostics.family],
  ]);
  stageTable("Stage 3 and 4 metrics: split and features", [
    ["Train rows", (u) => int(u.split.train_rows)], ["Validation rows", (u) => int(u.split.val_rows)], ["Holdout rows", (u) => int(u.split.test_rows)],
    ["Holdout window", (u) => `${u.split.test_start} to ${u.split.test_end}`], ["Numeric features", (u) => u.features.numeric],
    ["Categorical features", (u) => u.features.categorical], ["GLM design columns (full rank)", (u) => u.features.glm_design_columns],
  ]);
  stageTable("Stage 5 and 6 metrics: cross-validation and holdout", [
    ["Champion", (u) => NAMES[u.champion]], ["CV log-likelihood", (u) => f(u.cv.nb_log_likelihood, 3)], ["CV deviance", (u) => f(u.cv.poisson_deviance, 3)],
    ["Holdout log-likelihood", (u) => f(u.holdout.nb_log_likelihood, 3)], ["Holdout deviance", (u) => f(u.holdout.poisson_deviance, 3)],
    ["Holdout wMAPE", (u) => f(u.holdout.wmape, 3)], ["80% / 95% coverage", (u) => `${pct(u.holdout.coverage_80)} / ${pct(u.holdout.coverage_95)}`],
    ["Final fit", (u) => `${f(u.training.seconds)} s (${u.training.device})`],
  ]);

  d.flows.flows.forEach((x, i) => {
    const u = d.flows.use_cases[x.use_case], sv = x.serving, ft = x.features, w = x.what_if;
    s = ctx.slide(`F${i + 1}: ${x.title}`);
    ctx.text(s, `${SHORT[x.use_case]}:   ` + Object.entries(x.input).map(([k, v]) => `${k} = ${v}`).join("   ·   "), { y: 0.92, h: 0.4, size: 10, color: HEX.slate });
    const cards = [
      [`Rows ${int(u.data.rows)}`, `Mean ${f(u.data.mean_count)}`, `Zeros ${pct(u.data.zero_share, 1)}`],
      [`φ = ${f(u.diagnostics.phi)}`, `Excess zeros ${pct(u.diagnostics.excess_zero_share, 1)}`, u.diagnostics.family],
      [`Train ${int(u.split.train_rows)}`, `Validation ${int(u.split.val_rows)}`, `Holdout ${int(u.split.test_rows)}`],
      [`As of ${ft.as_of_date} (${ft.lead_days} d)`, `Velocity ${signed(ft.velocity_7)}, trend ${signed(ft.trend_28)}`, `STLY ${f(ft.stly_ratio)}, log exp. ${f(ft.log_exposure)}`],
      [NAMES[u.champion], `Log-lik. ${f(u.cv.nb_log_likelihood, 3)}`, `Deviance ${f(u.cv.poisson_deviance, 3)}`],
      [`Log-lik. ${f(u.holdout.nb_log_likelihood, 3)} (${signed(u.vs_poisson.log_likelihood_gain)} vs Poisson)`, `wMAPE ${f(u.holdout.wmape, 3)}`, `Coverage 80%: ${pct(u.holdout.coverage_80)}`],
      [`Predicted ${f(sv.mu)}, actual ${x.actual}`, `80% interval ${sv.interval_80[0]} to ${sv.interval_80[1]}`, `P(actual) ${pct(Math.exp(sv.log_prob_actual), 1)}, ${f(sv.latency_ms, 0)} ms`],
      [w.label, `${f(w.baseline_mu)} → ${f(w.shock_mu)}`, `Change ${signed(w.delta_pct, 1)}%`],
    ];
    cards.forEach((body, k) => ctx.card(s, { x: X0 + (k % 4) * 2.27, y: 1.4 + Math.floor(k / 4) * 1.5, w: 2.17, h: 1.4, title: `${k + 1} ${STAGES[k]}`, body, size: 10.5, titleSize: 12, accent: k >= 6 ? HEX.brass : HEX.teal }));
    ctx.text(s, `Outcome: actual ${x.actual} was ${sv.in_80 ? "inside" : "outside"} the 80% interval; absolute error ${f(sv.abs_error)}.`, { y: 4.55, size: 12, bold: true, color: HEX.navy });

    s = ctx.slide(`F${i + 1}: the same input through all served models`);
    const bestErr = Math.min(...x.models.map((m) => m.abs_error)), bestLp = Math.max(...x.models.map((m) => m.log_prob_actual));
    ctx.table(s, ["Model", "Predicted", "Abs. error", "80% interval", "95% interval", "P(zero)", "log P(actual)"], x.models.map((m) => [
      NAMES[m.model], f(m.mu), { text: f(m.abs_error), best: m.abs_error === bestErr }, `${m.interval_80[0]} to ${m.interval_80[1]}`, `${m.interval_95[0]} to ${m.interval_95[1]}`,
      pct(m.p_zero, 1), { text: f(m.log_prob_actual), best: m.log_prob_actual === bestLp },
    ]), { colW: [2.1, 1.1, 1.1, 1.3, 1.3, 0.9, 1.2], rowH: 0.34 });
    ctx.bar(s, x.models.map((m) => NAMES[m.model]).concat(["Actual"]), [{ name: "Count", values: x.models.map((m) => m.mu).concat([x.actual]) }], { x: 0.5, y: 3.2, w: 9, h: 1.95, dir: "col", title: "Predicted mean against actual", min: 0, fmt: "0.0" });
  });

  const o = d.flows.overall;
  s = ctx.slide("Overall flow metrics");
  [[`${int(o.rows)}`, `rows; ${int(o.holdout_rows)} held out`], [`${o.examples_in_80}/${o.flows}`, "actuals inside 80%"], [`${o.examples_in_95}/${o.flows}`, "actuals inside 95%"], [`${f(o.mean_latency_ms, 0)} ms`, "mean serving latency"], [`${f(o.training_seconds_all_models, 0)} s`, "final fits, all models"]]
    .forEach(([value, label], i) => ctx.stat(s, { x: X0 + i * 1.82, y: TOP, w: 1.72, h: 1.1, value, label, size: 22 }));
  ctx.table(s, ["Flow", "Example", "Model", "Pred.", "Actual", "Error", "In 80%", "What-if"], d.flows.flows.map((x, i) => [`F${i + 1}`, x.title, NAMES[x.serving.model], f(x.serving.mu), x.actual, f(x.serving.abs_error), x.serving.in_80 ? "Yes" : "No", `${signed(x.what_if.delta_pct, 1)}%`]), { y: 2.45, colW: [0.5, 3.3, 1.5, 0.7, 0.65, 0.7, 0.7, 0.95], rowH: 0.3, size: 10 });
  ctx.text(s, "Six examples illustrate the flow. They are not a performance estimate.", { y: 4.75, size: 11, color: HEX.slate });

  s = ctx.slide("Overall: champion against Poisson baseline");
  const names = UC.map((u) => SHORT[u]);
  const pair = (key) => [{ name: "Champion", values: uc3.map((u) => u.holdout[key]) }, { name: "Poisson GLM", values: uc3.map((u) => u.baseline_holdout[key]) }];
  ctx.bar(s, names, pair("coverage_80"), { x: 0.3, y: 1.0, w: 3.1, h: 3.5, dir: "col", title: "80% coverage", min: 0, max: 1 });
  ctx.bar(s, names, pair("wmape"), { x: 3.45, y: 1.0, w: 3.1, h: 3.5, dir: "col", title: "wMAPE", min: 0 });
  ctx.bar(s, names, pair("poisson_deviance"), { x: 6.6, y: 1.0, w: 3.1, h: 3.5, dir: "col", title: "Poisson deviance", min: 0 });
  ctx.text(s, "Coverage improves sharply; point metrics move only slightly.", { y: 4.65, size: 13, bold: true, color: HEX.navy });
}

function scenarios(ctx) {
  ctx.section(SECTIONS[5][0], SECTIONS[5][1]);
  const cap = (n) => d.captions[n];
  const val = (n, key) => cap(n)[key];
  const mu = "Expected count μ̂";
  let s = ctx.slide("The story: one week in a revenue manager's workbench");
  ctx.table(s, ["Chapter", "Question asked", "Tab"], [
    ["1", "What kind of counts am I dealing with?", "Data & Dispersion"], ["2", "What drives them, and what is hidden?", "Features & Censoring"],
    ["3", "Which model should I trust?", "Leaderboard & Calibration"], ["4", "What will happen on this date?", "Live Forecaster"],
    ["5", "What if rate, weather or events change?", "Shock Simulator"], ["6", "Can I trace a forecast end to end?", "End-to-End Flows"],
  ], { colW: [1.2, 5.0, 2.8], rowH: 0.45, size: 13 });

  // image on the left, narrative on the right
  const scene = (title, image, points) => {
    const slide = ctx.slide(title);
    ctx.image(slide, image, 0.4, 1.0, 6.4, 4.1, title);
    ctx.bullets(slide, points, { x: 7.05, y: 1.1, w: 2.55, h: 3.9, size: 12 });
  };
  const diag = (u) => d.diagnostics[u];
  scene("Scene 1: bookings are overdispersed with extra zeros", "t1_bookings", [`φ = ${val("t1_bookings", "Pearson dispersion φ")}`, `Zeros ${val("t1_bookings", "Observed zeros")}`, "The Poisson curve misses the zero bar and the tail", `Advice: ${diag("room_bookings").recommended_family}`]);
  scene("Scene 2: covers swing far more than Poisson allows", "t1_covers", [`Variance / mean ${val("t1_covers", "Variance / mean")}`, `φ = ${val("t1_covers", "Pearson dispersion φ")}`, "Almost no zeros", `Advice: ${diag("walkin_covers").recommended_family}`]);
  scene("Scene 3: cancellations are mostly zero", "t1_cancels", [`Zeros ${val("t1_cancels", "Observed zeros")}`, `φ = ${val("t1_cancels", "Pearson dispersion φ")}`, "Rare large blocks form the tail", `Advice: ${diag("group_cancellations").recommended_family}`]);
  scene("Scene 4: pickup builds and price matters", "t2_pickup", ["Pickup accelerates close to arrival", "Transient demand falls as the rate ratio rises", "Group demand is much less price sensitive"]);
  scene("Scene 5: seasonality separated into parts", "t2_fourier", ["Weekly and annual Fourier components", "The residual holds events and shocks", "The same harmonics feed the models"]);
  scene("Scene 6: sold-out nights hide demand", "t2_censoring", ["Points above the line are demand the hotel could not sell", "Latent demand exists only because data are synthetic", "Models learn capped counts, so peak demand is understated"]);
  ["bookings", "covers", "cancels"].forEach((k, i) => {
    const u = UC[i], ll = F.best(u, "nb_log_likelihood", 1);
    scene(`Scene ${7 + i}: leaderboard, ${SHORT[u].toLowerCase()}`, `t3_board_${k}`, [`Best log-likelihood: ${NAMES[ll]}`, `Champion by CV: ${NAMES[d.flows.use_cases[u].champion]}`, `80% coverage, champion ${pct(d.flows.use_cases[u].holdout.coverage_80)} vs Poisson ${pct(d.flows.use_cases[u].baseline_holdout.coverage_80)}`]);
  });
  s = ctx.slide("Scene 10: are the probabilities honest?");
  ["bookings", "covers", "cancels"].forEach((k, i) => {
    ctx.text(s, SHORT[UC[i]], { x: 0.4, y: 1.0 + i * 1.35, w: 1.6, h: 0.4, size: 12, bold: true, color: HEX.navy });
    ctx.image(s, `t3_calib_${k}`, 2.1, 1.0 + i * 1.35, 5.2, 1.28, `Residuals and PIT, ${SHORT[UC[i]]}`);
  });
  ctx.bullets(s, ["Deep NB residuals (left) and PIT histograms (right)", "Flat PIT bars indicate good calibration"], { x: 7.5, y: 1.1, w: 2.1, h: 3.5, size: 12 });

  scene("Scene 11: forecast a room pickup", "t4_bookings_base", [`Expected ${val("t4_bookings_base", mu)} rooms`, `80% interval ${val("t4_bookings_base", "80% interval")}`, `Chance of none ${val("t4_bookings_base", "P(zero)")}`, "The full probability bar chart supports the decision"]);
  scene("Scene 12: add an event and cut the rate 10%", "t4_bookings_event", [`Expected ${val("t4_bookings_base", mu)} → ${val("t4_bookings_event", mu)}`, `80% interval ${val("t4_bookings_event", "80% interval")}`, `Chance of none ${val("t4_bookings_base", "P(zero)")} → ${val("t4_bookings_event", "P(zero)")}`]);
  scene("Scene 13: restaurant breakfast, dry day", "t4_covers_dry", [`Expected ${val("t4_covers_dry", mu)} covers`, `80% interval ${val("t4_covers_dry", "80% interval")}`, "Event on and rate ratio 0.90 carry over from scene 12"]);
  scene("Scene 14: same breakfast with 20 mm of rain", "t4_covers_rain", [`Expected ${val("t4_covers_dry", mu)} → ${val("t4_covers_rain", mu)}`, `80% interval ${val("t4_covers_rain", "80% interval")}`, "Staffing can be planned to the new range"]);
  scene("Scene 15: group cancellation risk", "t4_cancels", [`Expected ${val("t4_cancels", mu)} rooms`, `Chance of none ${val("t4_cancels", "P(zero)")}`, `95% interval ${val("t4_cancels", "95% interval")}`, "Low average, long tail: plan for the block"]);
  scene("Scene 16: design the shock", "t5_inputs", ["Rate ratio, precipitation, event and exposure levers", "Choose which of the 14 days are affected", "Default: days 4 to 8"]);
  [["bookings", 0], ["covers", 1], ["cancels", 2]].forEach(([k, i], n) => {
    const key = `t5_${k}`;
    scene(`Scene ${17 + 2 * n}: 14-day shock, ${SHORT[UC[i]].toLowerCase()}`, key, [`Baseline ${val(key, "Baseline 14-day total")}`, `Scenario ${val(key, "Scenario 14-day total")}`, `Change ${val(key, "Change")}`, "Rate 0.90, 15 mm rain, event, days 4 to 8", "A model sensitivity, not a causal estimate"]);
    scene(`Scene ${18 + 2 * n}: how the distribution moves, ${SHORT[UC[i]].toLowerCase()}`, `${key}_dist`, ["Baseline and scenario probabilities on the first shocked day", "Daily table below", "CSV export for planning systems"]);
  });
  let n = 23;
  ["bookings", "covers", "cancels"].forEach((k, i) => {
    F.flowsOf(UC[i]).forEach((x, j) => {
      scene(`Scene ${n++}: ${x.title}`, `t6_${k}_flow${j + 1}`, [`Predicted ${f(x.serving.mu)}, actual ${x.actual}`, `80% interval ${x.serving.interval_80[0]} to ${x.serving.interval_80[1]}`, "Eight stage cards and five-model comparison"]);
    });
  });
  scene(`Scene ${n++}: the overall picture`, "t6_overall", ["Champion and baseline per use case", "All six flows side by side", "Coverage against the nominal 80%"]);
  scene(`Scene ${n}: the same service for other systems`, "swagger", ["Swagger UI at /apidocs", "Four operations, try-it-out enabled", "Revenue systems can call the forecasts directly"]);
}

module.exports = function part2(ctx) {
  comparison(ctx);
  flowSection(ctx);
  scenarios(ctx);
};
