// Derived values and formatting helpers; every number comes from data.json.
const d = require("./data.json");

const UC = ["room_bookings", "walkin_covers", "group_cancellations"];
const SHORT = { room_bookings: "Room bookings", walkin_covers: "Walk-in covers", group_cancellations: "Group cancellations" };
const NAMES = { poisson_glm: "Poisson GLM", nb_glm: "NB GLM", hurdle: "Hurdle", zinb_glm: "ZINB GLM",
  xgb_poisson: "XGBoost Poisson", xgb_nb_gpu: "XGBoost NB", lgbm_poisson: "LightGBM Poisson", pytorch_deep_nb: "Deep NB" };
const ORDER = Object.keys(NAMES);
const SERVED = ["poisson_glm", "nb_glm", "hurdle", "xgb_nb_gpu", "pytorch_deep_nb"];

const f = (v, n = 2) => Number(v).toFixed(n);
const pct = (v, n = 0) => `${(100 * v).toFixed(n)}%`;
const int = (v) => Number(v).toLocaleString("en-US");
const signed = (v, n = 2) => `${v >= 0 ? "+" : ""}${Number(v).toFixed(n)}`;
const models = (uc) => ORDER.filter((m) => d.board[uc][m]);
// direction: 1 = higher is better, -1 = lower is better
const best = (uc, key, dir, from) => (from ?? models(uc)).reduce((a, b) =>
  (dir * (d.board[uc][b][key] - d.board[uc][a][key]) > 0 ? b : a));
const rank = (uc, key, dir, model) => 1 + models(uc).filter((m) => dir * (d.board[uc][m][key] - d.board[uc][model][key]) > 1e-12).length;
const flowsOf = (uc) => d.flows.flows.filter((x) => x.use_case === uc);

module.exports = { d, UC, SHORT, NAMES, ORDER, SERVED, f, pct, int, signed, models, best, rank, flowsOf };
