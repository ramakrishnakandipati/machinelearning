"""Capture focused Streamlit screenshots that tell the scenario story in the deck.

Starts the API and UI itself. Writes ``assets/*.png`` and ``assets/captions.json``
(the metric values visible in each screenshot).

Usage (from count-data-modeling/):
    python presentation/capture_scenarios.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from playwright.sync_api import Locator, Page, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tests.verify_e2e_playwright import (API_URL, CFG, OUT, TABS, UI_URL, choose_use_case,  # noqa: E402
                                         ensure_port_free, settle, start, stop, wait_for)

ASSETS = Path(__file__).resolve().parent / "assets"
LABELS = {"bookings": "Daily Room Bookings (Pickup)", "covers": "Walk-In Restaurant Covers",
          "cancels": "Group Cancellations"}
CAPTIONS: dict[str, dict[str, str]] = {}


def panel(page: Page) -> Locator:
    return page.get_by_role("tabpanel")


def go_tab(page: Page, index: int) -> None:
    page.get_by_role("tab", name=TABS[index - 1]).click()
    settle(page)


def region(page: Page, name: str, top: Locator, bottom: Locator) -> None:
    """Screenshot the full panel width from the top of ``top`` to the bottom of ``bottom``."""
    settle(page)
    box, first, last = panel(page).bounding_box(), top.bounding_box(), bottom.bounding_box()
    page.screenshot(path=ASSETS / f"{name}.png", clip={
        "x": box["x"] - 8, "y": first["y"] - 8, "width": box["width"] + 16,
        "height": last["y"] + last["height"] - first["y"] + 16})
    values = {}
    for metric in panel(page).locator('[data-testid="stMetric"]').all():
        lines = [line.strip() for line in metric.inner_text().split("\n") if line.strip()]
        if len(lines) >= 2:
            values[lines[0]] = lines[1]
    CAPTIONS[name] = values


def nth(page: Page, testid: str, index: int) -> Locator:
    return panel(page).locator(f'[data-testid="{testid}"]').nth(index)


def press(page: Page, label: str, key: str, times: int) -> None:
    """Move the slider with the given label using the keyboard."""
    slider = panel(page).locator('[data-testid="stSlider"]').filter(has_text=label).get_by_role("slider").first
    slider.focus()
    for _ in range(times):
        slider.press(key)
        page.wait_for_timeout(15)
    settle(page)


def toggle(page: Page, label: str) -> None:
    panel(page).get_by_text(label, exact=True).click()
    settle(page)


def capture(page: Page) -> None:
    chart, select, metric = "stPlotlyChart", "stSelectbox", "stMetric"

    go_tab(page, 1)
    for key, label in LABELS.items():
        choose_use_case(page, label)
        region(page, f"t1_{key}", nth(page, select, 0), nth(page, chart, 1))
    choose_use_case(page, LABELS["cancels"])
    region(page, "t1_zero_exposure", nth(page, chart, 2), nth(page, chart, 3))

    go_tab(page, 2)
    region(page, "t2_pickup", nth(page, select, 0), nth(page, chart, 1))
    region(page, "t2_fourier", nth(page, chart, 2), nth(page, chart, 2))
    region(page, "t2_censoring", panel(page).get_by_role("heading", name="Capacity censoring"), nth(page, chart, 3))
    choose_use_case(page, LABELS["covers"])
    region(page, "t2_covers", nth(page, select, 0), nth(page, chart, 1))

    go_tab(page, 3)
    for key, label in LABELS.items():
        choose_use_case(page, label)
        region(page, f"t3_board_{key}", nth(page, select, 0), nth(page, "stDataFrame", 1))
        region(page, f"t3_calib_{key}", nth(page, chart, 0), nth(page, chart, 1))

    # Tab 4: a revenue manager's what-if questions on single forecasts.
    go_tab(page, 4)
    top = lambda: nth(page, select, 0)  # noqa: E731
    region(page, "t4_bookings_base", top(), nth(page, chart, 0))
    toggle(page, "Local event")
    press(page, "BAR rate ratio", "ArrowLeft", 10)
    region(page, "t4_bookings_event", top(), nth(page, chart, 0))
    choose_use_case(page, LABELS["covers"])
    region(page, "t4_covers_dry", top(), nth(page, chart, 0))
    press(page, "Forecast precipitation", "ArrowRight", 40)
    region(page, "t4_covers_rain", top(), nth(page, chart, 0))
    choose_use_case(page, LABELS["cancels"])
    region(page, "t4_cancels", top(), nth(page, chart, 0))

    # Tab 5: 14-day shock scenarios.
    go_tab(page, 5)
    for key, label in LABELS.items():
        choose_use_case(page, label)
        region(page, f"t5_{key}", nth(page, metric, 0), nth(page, chart, 0))
        region(page, f"t5_{key}_dist", nth(page, chart, 1), nth(page, "stDataFrame", 0))
    choose_use_case(page, LABELS["bookings"])
    region(page, "t5_inputs", panel(page).get_by_text("Shock scenario", exact=True), nth(page, "stSlider", -1))

    go_tab(page, 6)
    cards = '[data-testid="stVerticalBlockBorderWrapper"], [data-testid="stVerticalBlock"]'
    for key, label in LABELS.items():
        choose_use_case(page, label)
        second = panel(page).get_by_role("heading", name="Flow 2:")
        region(page, f"t6_{key}_flow1", panel(page).get_by_role("heading", name="Flow 1:"), nth(page, chart, 0))
        region(page, f"t6_{key}_flow2", second, nth(page, chart, 1))
    region(page, "t6_overall", panel(page).get_by_role("heading", name="Overall metrics"), nth(page, chart, -1))
    del cards

    page.goto(f"{API_URL}/apidocs/", wait_until="networkidle")
    page.locator(".opblock").first.wait_for(timeout=30_000)
    page.set_viewport_size({"width": 1400, "height": 800})
    page.screenshot(path=ASSETS / "swagger.png")


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    ensure_port_free(CFG["api"]["port"])
    ensure_port_free(CFG["ui"]["port"])
    processes, logs = [], []
    try:
        for name, command in (
            ("api", ["-m", "api.app"]),
            ("ui", ["-m", "streamlit", "run", "ui/streamlit_app.py", "--server.headless", "true",
                    "--server.port", str(CFG["ui"]["port"]), "--server.address", "127.0.0.1",
                    "--browser.gatherUsageStats", "false", "--client.toolbarMode", "minimal"]),
        ):
            logs.append(open(OUT / "logs" / f"capture_{name}.log", "w", encoding="utf-8"))
            processes.append(start(command, logs[-1]))
        wait_for(f"{API_URL}/health", processes[0])
        wait_for(f"{UI_URL}/_stcore/health", processes[1])
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1400, "height": 4200}, device_scale_factor=1.5)
            page.goto(UI_URL)
            page.get_by_role("tab", name=TABS[0]).wait_for(timeout=60_000)
            settle(page)
            capture(page)
            browser.close()
    finally:
        for process in processes:
            stop(process)
        for log in logs:
            log.close()
    (ASSETS / "captions.json").write_text(json.dumps(CAPTIONS, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{len(list(ASSETS.glob('*.png')))} screenshots in {ASSETS}")


if __name__ == "__main__":
    main()
