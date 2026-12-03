"""End-to-end verification: train, serve, call the API and drive both UIs.

Usage:
    python tests/verify_e2e_playwright.py [--skip-train] [--quick]
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import IO

import requests
from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.schema import USE_CASES  # noqa: E402
from src.inference import API_MODELS  # noqa: E402
from src.utils.config import load_config  # noqa: E402

CFG = load_config()
OUT = Path(CFG["output_dir"])
SHOTS = OUT / "screenshots"
API_URL = f"http://127.0.0.1:{CFG['api']['port']}"
UI_URL = f"http://127.0.0.1:{CFG['ui']['port']}"
TABS = ["1 · Data & Dispersion", "2 · Features & Censoring", "3 · Leaderboard & Calibration",
        "4 · Live Forecaster", "5 · Shock Simulator", "6 · End-to-End Flows"]
IGNORED_CONSOLE = ("favicon",)
RECORDS = {
    "room_bookings": {"property_id": "PROP_1", "stay_date": "2025-12-20", "days_to_arrival": 7,
                      "market_segment": "transient"},
    "walkin_covers": {"outlet_id": "OUTLET_1", "service_date": "2025-12-20", "meal_period": "dinner"},
    "group_cancellations": {"property_id": "PROP_2", "stay_date": "2025-12-20", "lead_time_bucket": "0-7"},
}


def check(condition: bool, message: str) -> None:
    """Record one assertion."""
    if not condition:
        raise AssertionError(message)
    print(f"  PASS  {message}")


def ensure_port_free(port: int) -> None:
    """Refuse to test against a server we did not start."""
    with socket.socket() as sock:
        if sock.connect_ex(("127.0.0.1", port)) == 0:
            raise RuntimeError(f"Port {port} is already in use; stop that process first.")


def start(command: list[str], log: IO[str]) -> subprocess.Popen:
    """Start a background server writing to ``log``."""
    env = {**os.environ, "API_URL": API_URL, "PYTHONUNBUFFERED": "1", "PYTHONPATH": str(ROOT)}
    return subprocess.Popen([sys.executable, *command], cwd=ROOT, env=env, stdout=log,
                            stderr=subprocess.STDOUT, start_new_session=os.name != "nt")


def stop(process: subprocess.Popen) -> None:
    """Terminate a server and its child processes."""
    if process.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)], capture_output=True, check=False)
    else:
        os.killpg(process.pid, 15)
    process.wait(timeout=30)


def wait_for(url: str, process: subprocess.Popen, timeout: float = 120) -> None:
    """Poll ``url`` until it returns 200."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Server for {url} exited with code {process.returncode}.")
        try:
            if requests.get(url, timeout=5).status_code == 200:
                return
        except requests.RequestException:
            pass
        time.sleep(1)
    raise TimeoutError(f"{url} was not ready after {timeout}s.")


def verify_api() -> None:
    """Integration assertions against the live API."""
    health = requests.get(f"{API_URL}/health", timeout=60).json()
    check(health["status"] == "healthy", f"/health is healthy (version {health['model_version']})")
    print(f"        GPU: {health['gpu'].get('name', 'CPU only')}")

    records = [{"count": c, "exposure": 50} for c in [0, 0, 3, 0, 11, 0, 0, 2, 0, 8, 0, 0]]
    diag = requests.post(f"{API_URL}/api/v1/diagnostics", json={"records": records}, timeout=60).json()
    check(diag["pearson_dispersion_phi"] > 1, "/api/v1/diagnostics reports overdispersion")

    for use_case, record in RECORDS.items():
        for model in API_MODELS:
            body = {"use_case": use_case, "model_type": model, "record": record}
            result = requests.post(f"{API_URL}/api/v1/predict", json=body, timeout=60).json()
            p = result["predictions"][0]
            check(p["mu"] > 0 and p["interval_95"][0] <= p["p50"] <= p["interval_95"][1],
                  f"/api/v1/predict {use_case}/{model}: mean {p['mu']:.2f}, 95% {p['interval_95']}")
        shock = requests.post(f"{API_URL}/api/v1/simulate_shock", json={
            "use_case": use_case, "model_type": "nb_glm", "record": record,
            "shock": {"exposure_multiplier": 1.25}, "horizon_days": 14}, timeout=60).json()
        check(len(shock["shock"]) == 14 and abs(shock["summary"]["delta_pct"] - 25) < 0.5,
              f"/api/v1/simulate_shock {use_case}: +25% exposure gives {shock['summary']['delta_pct']:+.1f}%")

    bad = requests.post(f"{API_URL}/api/v1/predict", json={"use_case": "x"}, timeout=60)
    check(bad.status_code == 400, "invalid requests are rejected with 400")


def watch(page: Page, errors: list[str]) -> None:
    """Collect page exceptions and console errors."""
    page.on("pageerror", lambda exc: errors.append(f"pageerror: {exc}"))

    def on_console(message) -> None:
        text = f"{message.text} {message.location.get('url', '')}"
        if message.type == "error" and not any(skip in text for skip in IGNORED_CONSOLE):
            errors.append(f"console: {text}")

    page.on("console", on_console)


def verify_swagger(page: Page) -> None:
    """Open Swagger UI and execute the health operation."""
    page.goto(f"{API_URL}/apidocs/", wait_until="networkidle")
    page.locator(".opblock").first.wait_for(timeout=30_000)
    check(page.locator(".opblock").count() == 4, "Swagger UI lists the 4 operations")
    health = page.locator(".opblock").filter(has_text="/health")
    health.locator(".opblock-summary").click()
    health.get_by_role("button", name="Try it out").click()
    health.get_by_role("button", name="Execute").click()
    health.locator(".live-responses-table .response-col_status").filter(has_text="200").wait_for(timeout=60_000)
    check(True, "Swagger 'Try it out' on /health returned 200")
    page.screenshot(path=SHOTS / "swagger_apidocs.png", full_page=True)


def settle(page: Page) -> None:
    """Wait until Streamlit has finished rerunning."""
    page.wait_for_timeout(700)
    page.wait_for_function(
        """() => { const app = document.querySelector('[data-testid="stApp"]');
                   return app && app.getAttribute('data-test-script-state') === 'notRunning'; }""",
        timeout=120_000)
    page.wait_for_timeout(1200)


def assert_clean(page: Page, context: str) -> None:
    """Fail on rendered exceptions or error alerts."""
    exceptions = page.locator('[data-testid="stException"]')
    alerts = page.locator('[data-testid="stAlertContentError"]')
    detail = " | ".join(exceptions.all_inner_texts() + alerts.all_inner_texts())
    check(exceptions.count() == 0 and alerts.count() == 0, f"no errors rendered: {context} {detail}".strip())


def screenshot(page: Page, name: str) -> None:
    """Capture the whole Streamlit page, which scrolls inside its own container."""
    height = page.evaluate(
        """() => Math.max(...[...document.querySelectorAll('[data-testid="stMain"], [data-testid="stAppViewContainer"]')]
                 .map(e => e.scrollHeight), 1000)""")
    page.set_viewport_size({"width": 1600, "height": min(int(height) + 80, 6000)})
    page.wait_for_timeout(1500)
    page.screenshot(path=SHOTS / name)
    page.set_viewport_size({"width": 1600, "height": 1000})


def choose_use_case(page: Page, label: str) -> None:
    """Pick a use case in the visible tab."""
    page.get_by_role("tabpanel").locator('[data-testid="stSelectbox"]').first.locator("input").click()
    page.get_by_role("option", name=label, exact=True).click()
    settle(page)


def verify_streamlit(page: Page) -> None:
    """Walk all six tabs, switching use cases and downloading the forecast."""
    page.goto(UI_URL, wait_until="domcontentloaded")
    page.get_by_role("tab", name=TABS[0]).wait_for(timeout=60_000)
    settle(page)
    assert_clean(page, "initial load")

    labels = [uc.label for uc in USE_CASES.values()]
    keys = list(USE_CASES)
    for index, tab in enumerate(TABS, start=1):
        page.get_by_role("tab", name=tab).click()
        settle(page)
        panel = page.get_by_role("tabpanel")
        panel.locator(".js-plotly-plot").first.wait_for(timeout=60_000)
        check(panel.locator(".js-plotly-plot").count() >= 1, f"tab '{tab}' renders charts")
        assert_clean(page, tab)
        if tab != TABS[-1]:  # the flows tab is captured once per use case below
            screenshot(page, f"tab{index}.png")
        for label, use_case in zip(labels[1:] + labels[:1], keys[1:] + keys[:1]):
            choose_use_case(page, label)
            panel.locator(".js-plotly-plot").first.wait_for(timeout=60_000)
            assert_clean(page, f"{tab} / {label}")
            if tab == TABS[-1]:
                check(panel.get_by_role("heading", name="Flow 2:").count() == 1, f"two flows shown for {label}")
                screenshot(page, f"tab6_flows_{use_case}.png")

    page.get_by_role("tab", name=TABS[4]).click()
    settle(page)
    with page.expect_download() as download:
        page.get_by_role("button", name="Download forecast CSV").click()
    lines = Path(download.value.path()).read_text(encoding="utf-8").strip().splitlines()
    check(len(lines) == 15 and "shock_mean" in lines[0], "tab 5 CSV export has 14 forecast days")


def main() -> int:
    """Run every stage and print a summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-train", action="store_true", help="reuse existing artifacts")
    parser.add_argument("--quick", action="store_true", help="train with the small test budget")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    SHOTS.mkdir(parents=True, exist_ok=True)
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    ensure_port_free(CFG["api"]["port"])
    ensure_port_free(CFG["ui"]["port"])

    started = time.time()
    processes: list[subprocess.Popen] = []
    logs: list[IO[str]] = []
    errors: list[str] = []
    failure: str | None = None
    try:
        if not args.skip_train:
            print("[1/4] Generating data and training models")
            command = [sys.executable, "-m", "src.models.trainer"] + (["--quick"] if args.quick else [])
            subprocess.run(command, cwd=ROOT, check=True)
        board = json.loads((OUT / "metrics" / "leaderboard.json").read_text(encoding="utf-8"))
        check(set(board) == set(USE_CASES), "leaderboard.json covers all three use cases")
        flows = json.loads((OUT / "metrics" / "flow_metrics.json").read_text(encoding="utf-8"))["flows"]
        check(all(sum(f["use_case"] == name for f in flows) >= 2 for name in USE_CASES),
              "flow_metrics.json has at least two flows per use case")

        print("[2/4] Starting API and Streamlit")
        for name, command in (
            ("api", ["-m", "api.app"]),
            ("ui", ["-m", "streamlit", "run", "ui/streamlit_app.py", "--server.headless", "true",
                    "--server.port", str(CFG["ui"]["port"]), "--server.address", "127.0.0.1",
                    "--browser.gatherUsageStats", "false"]),
        ):
            logs.append(open(OUT / "logs" / f"e2e_{name}.log", "w", encoding="utf-8"))
            processes.append(start(command, logs[-1]))
        wait_for(f"{API_URL}/health", processes[0])
        wait_for(f"{UI_URL}/_stcore/health", processes[1])

        print("[3/4] API assertions")
        verify_api()

        print("[4/4] Browser verification")
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            context = browser.new_context(viewport={"width": 1600, "height": 1000},
                                          device_scale_factor=1.5, accept_downloads=True)
            page = context.new_page()
            watch(page, errors)
            verify_swagger(page)
            verify_streamlit(page)
            browser.close()
        check(not errors, "no browser console or page errors " + " | ".join(errors[:5]))
    except Exception as exc:  # report every failure in the summary
        failure = f"{type(exc).__name__}: {exc}"
    finally:
        for process in processes:
            stop(process)
        for log in logs:
            log.close()

    print("\n" + "=" * 60)
    print(f"E2E verification {'FAILED' if failure else 'PASSED'} in {time.time() - started:.0f}s")
    if failure:
        print(failure)
        for message in errors:
            print(message)
    print(f"Screenshots: {SHOTS}")
    print("=" * 60)
    return 1 if failure else 0


if __name__ == "__main__":
    sys.exit(main())
