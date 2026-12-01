"""Export benchmark / flow / catalog data to presentation/data.json and crop screenshots to assets/.

Run from the project root:  python presentation/export_data.py
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import pandas as pd
from PIL import Image

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.selectors.orchestrator import METHOD_CATALOG, method_hyperparameters  # noqa: E402

ART = ROOT / "output" / "artifacts"
SHOTS = ROOT / "output" / "screenshots"
OUT = Path(__file__).resolve().parent
ASSETS = OUT / "assets"
ASSETS.mkdir(exist_ok=True)

bench = pd.read_csv(ART / "benchmark_results.csv")
jac = pd.read_csv(ART / "jaccard_matrix.csv", index_col=0)
data = {
    "benchmark": bench.to_dict(orient="records"),
    "flows": json.loads((ART / "flow_metrics.json").read_text()),
    "selected": json.loads((ART / "selected_features.json").read_text()),
    "registry": json.loads((ART / "model_registry.json").read_text()),
    "run_meta": json.loads((ART / "run_meta.json").read_text()),
    "jaccard": {r: {c: float(v) for c, v in row.items()} for r, row in jac.iterrows()},
    "catalog": {k: {"label": v["label"], "category": v["category"], "pros": v["pros"], "cons": v["cons"],
                    "params": method_hyperparameters(k)} for k, v in METHOD_CATALOG.items()},
}
(OUT / "data.json").write_text(json.dumps(data, indent=1, default=float))

# crops: (file, left, top, right, bottom) in ORIGINAL pixels (screenshots are 2400 px wide)
CROPS = {
    "s01_swagger.png": ("01_swagger_ui_overview.png", None),
    "s02_swagger_health.png": ("02_swagger_health_executed.png", None),
    "s03_swagger_predict.png": ("03_swagger_predict_schema.png", None),
    "s04_tab1.png": ("04_streamlit_tab1_data_leakage.png", (440, 430, 2400, 1720)),
    "s05_tab2_filter.png": ("05_streamlit_tab2_filter_run.png", (440, 1010, 2400, 2100)),
    "s06_tab2_boruta.png": ("06_streamlit_tab2_boruta_run.png", (440, 980, 2400, 2250)),
    "s07_tab2_gl.png": ("07_streamlit_tab2_group_lasso_run.png", (440, 980, 2400, 2700)),
    "s08_tab3.png": ("08_streamlit_tab3_benchmark_consensus.png", (440, 430, 2400, 1900)),
    "s09_tab4.png": ("09_streamlit_tab4_what_if.png", (440, 430, 2400, 2250)),
    "s10_tab5.png": ("10_streamlit_tab5_api_telemetry.png", (440, 430, 2400, 1900)),
    "s11_flow_filter.png": ("11_streamlit_tab6_flow_filter.png", (440, 700, 2400, 2830)),
    "s12_flow_wrapper.png": ("12_streamlit_tab6_flow_wrapper.png", (440, 700, 2400, 2830)),
    "s13_flow_embedded.png": ("13_streamlit_tab6_flow_embedded.png", (440, 700, 2400, 2830)),
    "s14_flow_hybrid.png": ("14_streamlit_tab6_flow_hybrid.png", (440, 700, 2400, 2830)),
    "s14b_flow_overall.png": ("14_streamlit_tab6_flow_hybrid.png", (400, 3845, 2400, 5100)),
}
for name, (src, box) in CROPS.items():
    im = Image.open(SHOTS / src).convert("RGB")
    if box:
        im = im.crop(box)
    if im.width > 1800:
        im = im.resize((1800, round(im.height * 1800 / im.width)), Image.LANCZOS)
    im.save(ASSETS / name, optimize=True)
    print(name, im.size)
