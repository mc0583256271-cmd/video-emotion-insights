"""Capture README screenshots of the running app with Playwright.

    python scripts/capture_screenshots.py http://localhost:8501 docs

Runs the sample video and the sample image through the real app and saves full-page PNGs.
The first analysis downloads the model, so generous timeouts are used.
"""

from __future__ import annotations

import sys
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

MODEL_TIMEOUT_MS = 10 * 60 * 1000


def analyze_sample(page: Page, url: str, sample: str, done_text: str) -> None:
    """Open the app, pick ``sample`` in the sidebar, press Analyze and wait for ``done_text``."""
    page.goto(url, wait_until="networkidle")
    sidebar = page.get_by_test_id("stSidebar")
    analyze = sidebar.get_by_role("button", name="Analyze", exact=True)
    analyze.wait_for(timeout=60_000)
    sidebar.get_by_test_id("stSelectbox").click()
    page.get_by_role("option", name=sample, exact=True).click()
    analyze.click()
    page.get_by_text(done_text, exact=True).first.wait_for(timeout=MODEL_TIMEOUT_MS)
    page.wait_for_timeout(3000)  # let charts and media finish rendering


def show_video_frame(page: Page, seconds: float) -> None:
    """Seek the annotated video to ``seconds`` (best effort: gives up after 5 s)."""
    page.evaluate(
        """async (t) => {
            const v = document.querySelector("video");
            if (!v) return;
            const once = (event) => new Promise(r => v.addEventListener(event, r, {once: true}));
            const timeout = new Promise(r => setTimeout(r, 5000));  // codec may be unavailable
            if (v.readyState < 1) await Promise.race([once("loadedmetadata"), timeout]);
            const seeked = once("seeked");
            v.currentTime = t;
            await Promise.race([seeked, timeout]);
        }""",
        seconds,
    )
    page.wait_for_timeout(1000)


def screenshot_all(page: Page, path: Path) -> None:
    """Grow the viewport to the app's scroll height (Streamlit scrolls internally), then capture."""
    height = page.evaluate(
        "() => document.querySelector('[data-testid=\"stMain\"]')?.scrollHeight ?? 1000"
    )
    page.set_viewport_size({"width": 1440, "height": int(height) + 40})
    page.wait_for_timeout(1500)
    page.screenshot(path=str(path))
    page.set_viewport_size({"width": 1440, "height": 1000})


def main(url: str, out_dir: str) -> None:
    """Save ``app_video.png`` and ``app_image.png`` into ``out_dir``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        try:  # Google Chrome can play the H.264 video; bundled Chromium cannot.
            browser = p.chromium.launch(channel="chrome")
        except Exception:
            browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 1000}, device_scale_factor=1)
        analyze_sample(page, url, "demo.mp4", "Notable moments")
        show_video_frame(page, 4.0)
        screenshot_all(page, out / "app_video.png")
        analyze_sample(page, url, "faces.jpg", "Dominant emotion per face")
        screenshot_all(page, out / "app_image.png")
        browser.close()
    print("saved:", *sorted(str(f) for f in out.glob("*.png")))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8501", *sys.argv[2:3] or ["docs"])
