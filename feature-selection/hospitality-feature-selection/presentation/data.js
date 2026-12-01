// Loads exported artifacts and derives the numbers quoted in the deck.
const D = require("./data.json");

const BM = D.benchmark;                         // benchmark rows (baseline first)
const B = Object.fromEntries(BM.map((r) => [r.method, r]));
const BASE = B.full_baseline;
const MODELS = BM.filter((r) => r.method !== "full_baseline");
const FL = D.flows.flows;                       // 9 example flows
const FD = D.flows.data;
const FB = D.flows.baseline;
const CAT = D.catalog;
const ORDER = ["filter", "wrapper", "embedded", "hybrid"];
const f4 = (v) => Number(v).toFixed(4);
const f3 = (v) => Number(v).toFixed(3);
const f2 = (v) => Number(v).toFixed(2);
const f1 = (v) => Number(v).toFixed(1);
const sgn4 = (v) => (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(4);
const pct = (v, d = 1) => (100 * v).toFixed(d) + "%";
const byCat = (c) => MODELS.filter((r) => r.category === c);
const flowOf = (m) => FL.find((f) => f.method === m);
const srcOf = (c) => c.split("__")[0];

const best = (arr, key, hi = true) => arr.reduce((a, b) => ((hi ? b[key] > a[key] : b[key] < a[key]) ? b : a));
const catMean = (c, key) => byCat(c).reduce((a, r) => a + r[key], 0) / byCat(c).length;

// feature agreement (raw feature selected by how many of the 19 methods)
const rawFeatures = [...new Set(D.selected.full_baseline.map(srcOf))];
const agree = Object.fromEntries(rawFeatures.map((f) => [f, 0]));
for (const m of MODELS) {
  const set = new Set(D.selected[m.method].map(srcOf));
  for (const f of set) agree[f] += 1;
}
const TRAPS = ["adr_with_resort_fee", "total_stay_revenue", "legacy_pms_flag", "constant_region_code",
  "session_hash_numeric", "random_uniform_noise", "random_gaussian_noise_1", "random_gaussian_noise_2"];

// Pareto frontier (min features, max test AUC)
function frontier() {
  const s = [...MODELS].sort((a, b) => a.n_features - b.n_features || b.roc_auc - a.roc_auc);
  const out = []; let bestAuc = -1;
  for (const r of s) if (r.roc_auc > bestAuc) { out.push(r); bestAuc = r.roc_auc; }
  return out;
}

// Jaccard pairs
function jaccardPairs() {
  const names = MODELS.map((r) => r.method); const out = [];
  for (let i = 0; i < names.length; i++) for (let j = i + 1; j < names.length; j++) out.push({ a: names[i], b: names[j], v: D.jaccard[names[i]][names[j]] });
  return out.sort((x, y) => y.v - x.v);
}

module.exports = { D, BM, B, BASE, MODELS, FL, FD, FB, CAT, ORDER, f4, f3, f2, f1, sgn4, pct, byCat, flowOf, srcOf, best, catMean, agree, rawFeatures, TRAPS, frontier, jaccardPairs };
