"""Playwright multi-angle capture for VLM-judge contact sheets.

Mirrors render_spotlight._browser_capture_factory but parameterizes the
<model-viewer> camera-orbit azimuth/elevation and returns one PNG per azimuth.
Heavy (browser); built lazily by the judge and D-Gen scripts (judge_vlm, trait_judge,
scope_judge, score_completeness, run_dgen, run_dgen_ab, render_one_sheet)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import config  # noqa: E402

# `loaded` is not the settled frame. model-viewer 3.5.0 keeps its default progress bar painted
# across the top 5 px for 1.3 s after load (`.bar.hide { transition: opacity 0.3s 1s }`), so a
# screenshot before then carries a dark band. Measured on three corpus GLBs (0.35-29 MB): that
# band is the only pixel change after `loaded`. Throws, rather than passing, if the bar is gone
# from a future model-viewer, so this wait gets rechecked instead of silently doing nothing.
MV_SETTLED = """sel => {
  const mv = document.querySelector(sel);
  if (!mv || !mv.loaded) return false;
  const bar = mv.shadowRoot && mv.shadowRoot.querySelector('#default-progress-bar > .bar');
  if (!bar) throw new Error('model-viewer progress bar not found: recheck MV_SETTLED');
  return getComputedStyle(bar).opacity === '0';
}"""
TWO_FRAMES = "() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))"


def _glb_url_path(glb_abs: str, root: str) -> str:
    """The URL path that the server rooted at `root` serves `glb_abs` under.

    Both paths are made absolute and normalised first, as the browser normalises the URL: a
    `..` that climbs out of `root` raises ValueError here instead of being read as a different
    file under it. FileNotFoundError if no file is there, so a missing GLB is named at once
    instead of waiting out the page's load timeout. Each path segment is percent-encoded
    whole, so `#`, `?`, `%`, a quote or a backslash in a file name stays part of that name in
    the URL and in the HTML attribute."""
    from urllib.parse import quote

    rel = Path(os.path.abspath(glb_abs)).relative_to(os.path.abspath(root))
    if not Path(root, rel).is_file():
        raise FileNotFoundError(f"no GLB to capture at {glb_abs}")
    return "/" + "/".join(quote(part, safe="") for part in rel.parts)


def browser_capture_multi_factory():
    """Returns capture_multi(glb_abs, azimuths, elev) -> list[png bytes].

    The GLB must be a file under config.ASSET_DIR as it was when the factory ran (the root the
    server serves): ValueError if it is outside that root, FileNotFoundError if it is not there.
    `capture_multi.close()` stops the browser, Playwright and the server; it is safe to call
    twice. If the factory itself fails, whatever it had started is stopped before it raises."""
    import http.server
    import socketserver
    import threading
    from html import escape

    asset_root = os.path.abspath(config.ASSET_DIR)
    _state: dict = {"glb_url": "", "az": 30, "elev": 75}

    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *a, **k):
            super().__init__(*a, directory=asset_root, **k)

        def log_message(self, *a):
            pass

        def do_GET(self):  # noqa: N802
            if self.path.startswith("/_render.html"):
                glb_url, az, elev = _state["glb_url"], _state["az"], _state["elev"]
                body = (
                    "<!doctype html><html><head>"
                    '<meta name="viewport" content="width=device-width,initial-scale=1">'
                    '<script type="module" '
                    'src="https://ajax.googleapis.com/ajax/libs/model-viewer/3.5.0'
                    '/model-viewer.min.js"></script>'
                    "</head><body style='margin:0'>"
                    f'<model-viewer id="mv" src="{escape(glb_url)}" '
                    f'camera-orbit="{escape(f"{az}deg {elev}deg auto")}" '
                    'environment-image="neutral" '
                    'shadow-intensity="1" shadow-softness="0.8" '
                    'style="width:512px;height:512px;'
                    'background:linear-gradient(180deg,#b4babf 0%,#6f767c 100%)">'
                    "</model-viewer></body></html>"
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                super().do_GET()

    class Server(socketserver.ThreadingMixIn, socketserver.TCPServer):
        # One thread per connection: a connection that never sends a request (a browser's
        # speculative preconnect) would otherwise hold every later one, the page and the GLB
        # included, until the load timeout.
        daemon_threads = True

    httpd = Server(("127.0.0.1", 0), Handler)
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

    def stop_server():
        httpd.shutdown()
        httpd.server_close()

    try:
        from playwright.sync_api import sync_playwright

        pw = sync_playwright().start()
        try:
            browser = pw.chromium.launch()
        except BaseException:
            pw.stop()
            raise
    except BaseException:
        stop_server()
        raise

    def capture_multi(glb_abs: str, azimuths: list[int], elev: int) -> list[bytes]:
        # Load the GLB ONCE, then re-aim the camera per azimuth via cameraOrbit +
        # jumpCameraToGoal() (no page reload). The previous new-page-per-azimuth loop re-fetched
        # and re-parsed the mesh for every view — for the large (30-40MB) recon GLBs that meant
        # 8× the load cost and blew the load timeout. One load per output; the wait timeout is
        # generous (120s) so a big mesh finishes parsing. Output is unchanged: one PNG per azimuth.
        _state["glb_url"] = _glb_url_path(glb_abs, asset_root)
        _state["elev"] = elev
        _state["az"] = azimuths[0] if azimuths else 30
        page = browser.new_page(viewport={"width": 512, "height": 512})
        try:
            page.goto(f"http://127.0.0.1:{port}/_render.html")
            page.wait_for_function("document.querySelector('#mv')?.loaded === true", timeout=120000)
            page.wait_for_function(MV_SETTLED, arg="#mv", timeout=10000)
            pngs: list[bytes] = []
            for az in azimuths:
                # Snap (not animate) the camera to this azimuth, then wait two frames so the
                # render loop has drawn the new view before the screenshot.
                page.eval_on_selector(
                    "#mv",
                    "(mv, o) => { mv.cameraOrbit = o; mv.jumpCameraToGoal(); }",
                    f"{az}deg {elev}deg auto",
                )
                page.evaluate(TWO_FRAMES)
                pngs.append(page.locator("#mv").screenshot())
        finally:
            page.close()
        return pngs

    closed = False

    def close() -> None:
        nonlocal closed
        if closed:
            return
        closed = True
        try:
            browser.close()
        finally:
            try:
                pw.stop()
            finally:
                stop_server()

    capture_multi.close = close
    return capture_multi
