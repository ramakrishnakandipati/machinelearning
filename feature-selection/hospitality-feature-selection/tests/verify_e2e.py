"""End-to-end verification: start Flask + Streamlit, drive them with Playwright, save screenshots.

Usage:  python tests/verify_e2e.py
Exit code is non-zero if any console/page error, Streamlit exception or HTTP failure is seen.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path

import requests
from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils.config import SCREENSHOT_DIR, load_config  # noqa: E402

CFG = load_config()
API = f"http://{CFG['api']['host']}:{CFG['api']['port']}"
UI = f"http://127.0.0.1:{CFG['ui']['port']}"
SCALE, VIEWPORT = 1.5, {"width": 1600, "height": 2400}

problems: list[str] = []
shots: list[str] = []


def wait_http(url: str, timeout: float = 120) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            if requests.get(url, timeout=3).status_code < 500:
                return
        except requests.RequestException:
            time.sleep(1)
    raise TimeoutError(f"{url} did not come up")


def shot(page: Page, name: str) -> None:
    path = SCREENSHOT_DIR / name
    page.screenshot(path=str(path))
    shots.append(name)
    print(f"  saved {name}")


def settle(page: Page, ms: int = 1500) -> None:
    page.wait_for_selector('[data-testid="stApp"]')
    page.wait_for_timeout(ms)
    # wait for any running indicator to disappear
    page.wait_for_function("() => !document.querySelector('[data-testid=\"stStatusWidget\"]')", timeout=240000)
    page.wait_for_timeout(500)


def check_no_streamlit_errors(page: Page, label: str) -> None:
    n = page.locator('[data-testid="stException"]').count()
    if n:
        problems.append(f"{label}: {n} Streamlit exception block(s)")


def open_tab(page: Page, number: int, wait_text: str) -> None:
    page.locator('[role="tab"]').nth(number - 1).click()
    settle(page, 1800)
    page.get_by_text(wait_text).first.wait_for(state="visible", timeout=90000)
    page.wait_for_timeout(1500)


def pick(page: Page, label: str, option: str) -> None:
    page.locator('[data-testid="stSelectbox"]').filter(has_text=label).first.click()
    page.get_by_role("option", name=option, exact=True).click()
    settle(page, 800)


def main() -> int:
    SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    api = subprocess.Popen([py, "-m", "src.api.app"], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ui = subprocess.Popen([py, "-m", "streamlit", "run", "src/ui/streamlit_app.py", "--server.port", str(CFG["ui"]["port"]),
                           "--server.headless", "true", "--browser.gatherUsageStats", "false"],
                          cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_http(f"{API}/api/v1/health")
        wait_http(f"{UI}/_stcore/health")
        print("servers up")
        with sync_playwright() as p:
            browser = p.chromium.launch()
            ctx = browser.new_context(viewport=VIEWPORT, device_scale_factor=SCALE)
            page = ctx.new_page()
            page.on("pageerror", lambda e: problems.append(f"pageerror: {e} @ {page.url}"))
            page.on("console", lambda m: problems.append(f"console.{m.type}: {m.text}") if m.type == "error" else None)
            page.on("response", lambda r: problems.append(f"HTTP {r.status} {r.url}")
                    if r.status >= 400 and "favicon" not in r.url else None)

            # ---------------- Swagger UI
            page.set_viewport_size({"width": 1600, "height": 1300})
            page.goto(f"{API}/apidocs/")
            page.wait_for_selector(".swagger-ui .opblock", timeout=30000)
            shot(page, "01_swagger_ui_overview.png")
            page.locator(".opblock-summary-path", has_text="/api/v1/health").first.click()
            page.get_by_role("button", name="Try it out").first.click()
            page.get_by_role("button", name="Execute").first.click()
            page.wait_for_selector(".live-responses-table .response-col_status", timeout=30000)
            page.wait_for_timeout(800)
            shot(page, "02_swagger_health_executed.png")
            page.goto(f"{API}/apidocs/")
            page.wait_for_selector(".swagger-ui .opblock")
            page.locator(".opblock-summary-path", has_text="/api/v1/predict").first.click()
            page.wait_for_timeout(600)
            shot(page, "03_swagger_predict_schema.png")

            # ---------------- Streamlit
            page.set_viewport_size(VIEWPORT)
            page.goto(UI)
            settle(page, 3000)
            page.wait_for_selector("[data-testid='stMetric']", timeout=120000)
            check_no_streamlit_errors(page, "tab1")
            shot(page, "04_streamlit_tab1_data_leakage.png")

            open_tab(page, 2, "Interactive Feature Selection Lab")
            page.get_by_role("button", name="Run selection").click()
            settle(page, 2500)
            page.wait_for_selector("text=Selected", timeout=120000)
            check_no_streamlit_errors(page, "tab2-filter")
            shot(page, "05_streamlit_tab2_filter_run.png")
            pick(page, "Paradigm", "hybrid")
            pick(page, "Method", "Boruta shadow features (GPU XGBoost)")
            page.get_by_role("button", name="Run selection").click()
            settle(page, 2500)
            page.wait_for_selector("text=Boruta status", timeout=240000)
            check_no_streamlit_errors(page, "tab2-boruta")
            shot(page, "06_streamlit_tab2_boruta_run.png")
            pick(page, "Paradigm", "embedded")
            pick(page, "Method", "PyTorch Group-Lasso MLP (CUDA)")
            page.get_by_role("button", name="Run selection").click()
            settle(page, 2500)
            page.wait_for_selector("text=Group-Lasso training curves", timeout=240000)
            check_no_streamlit_errors(page, "tab2-grouplasso")
            shot(page, "07_streamlit_tab2_group_lasso_run.png")

            open_tab(page, 3, "Jaccard similarity")
            check_no_streamlit_errors(page, "tab3")
            shot(page, "08_streamlit_tab3_benchmark_consensus.png")

            open_tab(page, 4, "Live booking propensity")
            page.wait_for_selector("text=Lean consensus model", timeout=60000)
            check_no_streamlit_errors(page, "tab4")
            shot(page, "09_streamlit_tab4_what_if.png")

            open_tab(page, 5, "Telemetry logs")
            page.get_by_role("button", name="Send request").click()
            page.wait_for_selector("text=HTTP 200", timeout=60000)
            check_no_streamlit_errors(page, "tab5")
            shot(page, "10_streamlit_tab5_api_telemetry.png")
            open_tab(page, 6, "End-to-end flows")
            page.set_viewport_size({"width": 1600, "height": 3400})
            for i, par in enumerate(["filter", "wrapper", "embedded", "hybrid"]):
                page.locator('[data-testid="stRadio"]:visible label', has_text=par).first.click()
                settle(page, 1500)
                page.get_by_text("Overall metrics (all example flows vs baseline)").first.wait_for(state="visible", timeout=60000)
                page.wait_for_timeout(1500)
                check_no_streamlit_errors(page, f"tab6-{par}")
                shot(page, f"{11 + i}_streamlit_tab6_flow_{par}.png")
            browser.close()
    finally:
        for proc in (ui, api):
            proc.terminate()
            try:
                proc.wait(10)
            except subprocess.TimeoutExpired:
                proc.kill()

    report = {"screenshots": shots, "problems": problems, "ok": not problems}
    (SCREENSHOT_DIR / "e2e_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
