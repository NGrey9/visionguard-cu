"""Playwright browser sandbox and local HTTP server for VisionGuard-CU.

Separation of Concerns:
- The VisionGuardAgent NEVER receives a Playwright `Page` or DOM handle.
- Only raw PNG pixel screenshots cross into the agent, and only raw `(x, y)`
  mouse clicks cross back from the agent.
- Ground-truth DOM state (`window.__VISIONGUARD_HARNESS__`) is read strictly by
  the benchmark scorer AFTER the agent completes its action or abstention.
"""

from __future__ import annotations

import functools
import glob
import io
import os
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional

from PIL import Image

VIEWPORT_WIDTH = 1024
VIEWPORT_HEIGHT = 680


class _QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return


class LocalAppServer:
    """Serves `app/` on an ephemeral localhost port for deterministic evaluation."""

    def __init__(self, app_dir: Path) -> None:
        self.app_dir = app_dir.resolve()
        self._server: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self.port: int = 0

    def __enter__(self) -> "LocalAppServer":
        handler = functools.partial(_QuietHandler, directory=str(self.app_dir))
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.port = int(self._server.server_address[1])
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None

    def url_for_layout(self, layout: str) -> str:
        return f"http://127.0.0.1:{self.port}/index.html?layout={layout}"


def _find_chromium_executable() -> Optional[str]:
    """Locate an installed Chromium, Chrome, or Edge binary across OS environments."""
    local_app = os.environ.get("LOCALAPPDATA", "")
    candidates = []
    if local_app:
        candidates.extend(
            sorted(
                glob.glob(
                    os.path.join(local_app, "ms-playwright", "chromium-*", "chrome-win64", "chrome.exe")
                ),
                reverse=True,
            )
        )
        candidates.extend(
            sorted(
                glob.glob(
                    os.path.join(local_app, "ms-playwright", "chromium-*", "chrome-win", "chrome.exe")
                ),
                reverse=True,
            )
        )
    candidates.extend(
        [
            r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        ]
    )
    for path in candidates:
        if path and os.path.exists(path):
            return path
    return None


class BrowserSandbox:
    """Thin Playwright wrapper exposing pure PNG capture and raw pixel clicks."""

    def __init__(self) -> None:
        from playwright.sync_api import sync_playwright

        self._pw = sync_playwright().start()
        self._browser = self._launch_browser()
        self._context = self._browser.new_context(
            viewport={"width": VIEWPORT_WIDTH, "height": VIEWPORT_HEIGHT},
            device_scale_factor=1,
        )
        self._page = self._context.new_page()

    def _launch_browser(self) -> Any:
        try:
            return self._pw.chromium.launch(headless=True)
        except Exception:
            exe = _find_chromium_executable()
            if exe:
                return self._pw.chromium.launch(headless=True, executable_path=exe)
            for channel in ("chrome", "msedge"):
                try:
                    return self._pw.chromium.launch(headless=True, channel=channel)
                except Exception:
                    continue
            raise

    def open(self, url: str) -> None:
        self._page.goto(url, wait_until="networkidle")
        self._page.wait_for_timeout(120)

    def capture_screenshot(self) -> Image.Image:
        png_bytes = self._page.screenshot(full_page=False)
        return Image.open(io.BytesIO(png_bytes)).convert("RGB")

    def click_pixel(self, x: int, y: int) -> None:
        self._page.mouse.click(float(x), float(y))
        self._page.wait_for_timeout(150)

    def read_harness_state(self) -> Dict[str, Any]:
        """Evaluation-only ground truth read AFTER agent execution finishes."""
        return dict(self._page.evaluate("() => window.__VISIONGUARD_HARNESS__"))

    def close(self) -> None:
        try:
            self._context.close()
        finally:
            try:
                self._browser.close()
            finally:
                self._pw.stop()

    def __enter__(self) -> "BrowserSandbox":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
