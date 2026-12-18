"""Render a card thumbnail (PNG) for each votable GLB via headless model-viewer.

Drives the SAME <model-viewer> the app uses: navigates to an app page (same origin, so the
GLB loads without CORS — set_content's null origin is blocked), injects a model-viewer pointing
at /assets/<path> (percent-encoded, see asset_src), waits for its 'load' event, screenshots the element, and stores it via
app.thumbnails.store_thumbnail (→ Critique.render_path). Requires the server running.

Usage: BIO3D_DATABASE_URL=… BIO3D_DATA_DIR=… python scripts/render_thumbnails.py [--limit N] [--force] [--base URL]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from urllib.parse import quote

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import select  # noqa: E402

from app.database import SessionLocal  # noqa: E402
from app.models import Critique, ModelOutput  # noqa: E402
from app.storage import get_storage  # noqa: E402
from app.thumbnails import store_thumbnail, thumbnail_rel_path  # noqa: E402
from scripts.judge_capture import MV_SETTLED  # noqa: E402

# `src` is set as a DOM attribute value, never spliced into markup: the asset path used to be
# concatenated into innerHTML, so a '"' in it closed the attribute and added attributes of its own.
INJECT = """
async (src) => {
  document.body.innerHTML =
    '<model-viewer id="thumb" style="width:400px;height:400px;background:#0d1117" ' +
    'camera-controls exposure="1" shadow-intensity="0.6"></model-viewer>';
  const m = document.getElementById('thumb');
  m.setAttribute('src', src);
  await new Promise((res) => {
    m.addEventListener('load', res, { once: true });
    m.addEventListener('error', res, { once: true });
    setTimeout(res, 20000);
  });
  return m.loaded === true;
}
"""


def asset_src(asset_path: str) -> str:
    """Same-origin URL of an asset as the app's /assets mount serves it.

    Percent-encodes every character a URL would otherwise read as syntax: unencoded, a '#' or
    '?' in the path ended it early (the browser fetched /assets/seed/a for seed/a#1.glb), and a
    literal '%' was read as an escape. StaticFiles decodes the path back to the file name.
    """
    return "/assets/" + quote(asset_path, safe="/")


def _non_negative_int(value: str) -> int:
    n = int(value)  # a ValueError here is reported by argparse as "invalid … value"
    if n < 0:
        # todo[:-1] would silently render every output but the last one.
        raise argparse.ArgumentTypeError(f"must be 0 (all) or a positive count, got {n}")
    return n


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--limit", type=_non_negative_int, default=0, help="cap number rendered (0 = all)"
    )
    ap.add_argument("--force", action="store_true", help="re-render even if a thumbnail exists")
    ap.add_argument("--base", default="http://127.0.0.1:8000", help="running server base URL")
    args = ap.parse_args()

    from playwright.sync_api import sync_playwright

    store = get_storage()
    db = SessionLocal()
    rendered = skipped = errors = 0
    try:
        outs = (
            db.execute(
                select(ModelOutput).where(
                    ModelOutput.is_gold.is_(False), ModelOutput.asset_format == "glb"
                )
            )
            .scalars()
            .all()
        )
        todo = []
        for o in outs:
            if not args.force:
                crit = (
                    db.execute(select(Critique).where(Critique.output_id == o.id)).scalars().first()
                )
                if crit and crit.render_path:
                    try:
                        have = store.exists(crit.render_path)
                    except Exception as e:  # noqa: BLE001 — e.g. an S3 403/5xx on this one key
                        # S3StorageBackend.exists re-raises anything but a 404 so it cannot pass
                        # for "missing"; that is this output's error, not the whole batch's.
                        print(f"  error id={o.id} {o.asset_path}: {e}")
                        errors += 1
                        continue
                    if have:
                        skipped += 1
                        continue
            todo.append(o)
        if args.limit:
            todo = todo[: args.limit]
        print(
            f"{len(outs)} GLB outputs · {skipped} already have thumbnails · rendering {len(todo)}"
        )

        with sync_playwright() as p:
            b = p.chromium.launch(
                args=[
                    "--use-angle=swiftshader",
                    "--ignore-gpu-blocklist",
                    "--enable-unsafe-swiftshader",
                ]
            )
            pg = b.new_page(viewport={"width": 420, "height": 420})
            # Must be a page that actually LOADS model-viewer. base.html gates the viewer
            # bundle behind the `viewer_assets` block, so data-dense pages (methodology,
            # leaderboard, models, …) deliberately omit it. This used to point at
            # /methodology: after that split the injected <model-viewer> never upgraded,
            # so it had no layout box and every screenshot() failed "element is not
            # visible" after a 30s timeout — 0 thumbnails written, silently, for the
            # whole batch. /arena mounts a viewer, so the bundle is present.
            pg.goto(f"{args.base}/arena", wait_until="domcontentloaded")
            # Fail loud rather than time out once per output if that ever changes again.
            pg.wait_for_function("() => !!customElements.get('model-viewer')", timeout=15000)
            for o in todo:
                try:
                    loaded = pg.evaluate(INJECT, asset_src(o.asset_path))
                    if loaded:
                        # Wait out model-viewer's post-load progress bar (see MV_SETTLED);
                        # the fixed 900 ms this replaces was shorter than it, so every
                        # thumbnail carried the bar's band across its top edge.
                        pg.wait_for_function(MV_SETTLED, arg="#thumb", timeout=10000)
                    png = pg.locator("#thumb").screenshot()
                    if not loaded:
                        print(f"  warn  id={o.id} model not loaded (captured anyway)")
                    store_thumbnail(db, o, png, storage=store)
                    db.commit()
                    rendered += 1
                    if rendered % 25 == 0:
                        print(f"  …{rendered} rendered")
                except Exception as e:  # noqa: BLE001 — one bad asset never aborts the batch
                    print(f"  error id={o.id} {o.asset_path}: {e}")
                    errors += 1
                    db.rollback()
            b.close()
    finally:
        db.close()
    print(f"done: rendered {rendered}, skipped {skipped}, errors {errors}")
    print(f"(thumbnails stored under {thumbnail_rel_path(0).rsplit('/', 1)[0]}/)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
