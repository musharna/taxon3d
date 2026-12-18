"""Capture a static <model-viewer> PNG thumbnail per ModelOutput → Critique.render_path.

A transient http.server roots ASSET_DIR so model-viewer fetches the GLB over http
(file:// is blocked by browser security). Playwright drives model-viewer, waits for
its load event, screenshots the element. Commits per output (never holds the SQLite
write lock across a render — see recon_service.rescore_all)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import select  # noqa: E402
from sqlalchemy.exc import IntegrityError, SQLAlchemyError  # noqa: E402

from app import config  # noqa: E402
from app.models import Critique, ModelOutput  # noqa: E402
from scripts.judge_capture import MV_SETTLED  # noqa: E402

# Before 2026-12-15 a failed render was recorded by writing this over critic_note, the critique
# the public spotlight page shows. Such a note is this script's own error text, not a critique.
_LEGACY_ERROR_NOTE = "render failed: "


def _get_or_create_critique(db, output_id: int) -> Critique:
    c = db.execute(select(Critique).where(Critique.output_id == output_id)).scalars().first()
    if c is None:
        c = Critique(output_id=output_id)
        db.add(c)
        db.flush()
    return c


def _commit_critique(db, output_id: int, *, status: str, render_path: str | None = None) -> None:
    """Upsert the output's Critique status (and render_path) and commit. critic_note is the
    critique, not ours to write; only a legacy error note this script stored there is cleared.

    scripts/render_thumbnails.py upserts the same row, so it can insert between our SELECT and
    INSERT; the unique output_id then refuses ours and the retry updates its row instead."""
    try:
        c = _get_or_create_critique(db, output_id)
    except IntegrityError:
        db.rollback()
        c = _get_or_create_critique(db, output_id)
    c.status = status
    if render_path is not None:
        c.render_path = render_path
    if (c.critic_note or "").startswith(_LEGACY_ERROR_NOTE):
        c.critic_note = ""
    db.commit()


def render_outputs(db, output_ids: list[int], *, capture) -> dict:
    """capture(glb_abs_path: str) -> png bytes. Injectable for tests.

    Each output is its own unit: a missing output, a failed capture or a failed DB write is
    counted in `errors`, printed to stderr with the output id, marked status="error" on the
    output's Critique where it can be, and the batch goes on."""
    rendered = errors = 0
    renders_dir = Path(config.ASSET_DIR) / "renders"
    renders_dir.mkdir(parents=True, exist_ok=True)
    for oid in output_ids:
        out = None
        try:
            out = db.get(ModelOutput, oid)
            if out is None:
                # No Critique row: its output_id would reference nothing (the FK refuses it).
                raise LookupError(f"output {oid} not found")
            # Run the multi-second Playwright capture BEFORE acquiring any write lock.
            try:
                png = capture(str(Path(config.ASSET_DIR) / out.asset_path))
            except Exception as e:  # noqa: BLE001 — best-effort batch
                raise RuntimeError(f"render failed: {e}") from e
            rel = f"renders/{oid}.png"
            (Path(config.ASSET_DIR) / rel).write_bytes(png)
            # Write phase: upsert Critique and commit (per output: short lock window).
            _commit_critique(db, oid, status="ok", render_path=rel)
            rendered += 1
        except Exception as e:  # noqa: BLE001 — best-effort batch
            errors += 1
            print(f"output {oid}: {e}", file=sys.stderr)
            if isinstance(e, SQLAlchemyError):
                db.rollback()  # a failed flush/commit leaves the session unusable until this
            if out is not None:
                try:
                    _commit_critique(db, oid, status="error")
                except SQLAlchemyError as rec:
                    db.rollback()
                    print(f"output {oid}: error status not recorded: {rec}", file=sys.stderr)
    return {"rendered": rendered, "errors": errors}


def _browser_capture_factory():
    """Real capture: a transient static server + Playwright model-viewer screenshot.
    Returns capture(glb_abs_path) -> png bytes. Heavy import, so built lazily.

    The HTML page is served from the same local server as the GLB so the page
    origin is http://127.0.0.1:<port> (not null), which satisfies the CORS policy
    that model-viewer enforces when fetching the GLB via XHR/fetch.
    """
    import html
    import http.server
    import os
    import socketserver
    import threading
    import urllib.parse

    asset_root = os.path.abspath(config.ASSET_DIR)

    # Current GLB rel-path for the active render; mutated per capture() call.
    _state: dict = {"glb_rel": ""}

    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *a, **k):
            super().__init__(*a, directory=asset_root, **k)

        def log_message(self, *a):
            pass

        def do_GET(self):  # noqa: N802
            if self.path == "/_render.html":
                # Quoted as a URL path ('#', '?', '%' in a file name are not URL syntax), then
                # escaped as an attribute value.
                src = html.escape(urllib.parse.quote(_state["glb_rel"], safe="/"), quote=True)
                body = (
                    "<!doctype html><html><head>"
                    '<meta name="viewport" content="width=device-width,initial-scale=1">'
                    '<script type="module" '
                    'src="https://ajax.googleapis.com/ajax/libs/model-viewer/3.5.0'
                    '/model-viewer.min.js"></script>'
                    "</head><body style='margin:0'>"
                    f'<model-viewer id="mv" src="/{src}" '
                    'camera-orbit="30deg 75deg auto" environment-image="neutral" '
                    'shadow-intensity="1" shadow-softness="0.8" '
                    # Mid-gray studio gradient (not white): untextured laser-scan meshes
                    # render near-white and vanish on a white canvas (independent-critic
                    # FAIL 2026-06-21). Gray lifts their silhouette; colored AI/artist
                    # models still read well on neutral gray.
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

    httpd = socketserver.TCPServer(("127.0.0.1", 0), Handler)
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

    def capture(glb_abs_path: str) -> bytes:
        # Normalized first: `relative_to` is lexical, and a browser resolves "/../x" to "/x",
        # so an un-normalized path climbing out of the asset dir rendered a different file.
        # ValueError if the GLB is not under the served root.
        rel = Path(os.path.abspath(glb_abs_path)).relative_to(asset_root)
        _state["glb_rel"] = rel.as_posix()
        page = browser.new_page(viewport={"width": 512, "height": 512})
        try:
            page.goto(f"http://127.0.0.1:{port}/_render.html")
            page.wait_for_function("document.querySelector('#mv')?.loaded === true", timeout=30000)
            page.wait_for_function(MV_SETTLED, arg="#mv", timeout=10000)  # past the progress bar
            return page.locator("#mv").screenshot()
        finally:
            page.close()

    def close() -> None:
        """Release the browser, the Playwright driver and the local server."""
        try:
            browser.close()
        finally:
            try:
                pw.stop()
            finally:
                stop_server()

    capture.close = close
    return capture


def main() -> int:
    import argparse

    from app.database import SessionLocal
    from app.models import Task
    from app.spotlight import find_spotlight

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--slug", required=True, help="spotlight slug to render")
    args = ap.parse_args()
    db = SessionLocal()
    try:
        spot = find_spotlight(args.slug)
        if spot is None:
            print(f"no spotlight '{args.slug}'")
            return 1
        task = db.execute(select(Task).where(Task.title == spot["task_title"])).scalars().first()
        if task is None:
            print("subject task not present")
            return 1
        oids = [
            o.id
            for o in db.execute(
                select(ModelOutput).where(
                    ModelOutput.task_id == task.id, ModelOutput.is_gold.is_(False)
                )
            ).scalars()
        ]
        capture = _browser_capture_factory()
        try:
            res = render_outputs(db, oids, capture=capture)
        finally:
            capture.close()
        print(res)
        return 0
    finally:
        db.close()


if __name__ == "__main__":
    raise SystemExit(main())
