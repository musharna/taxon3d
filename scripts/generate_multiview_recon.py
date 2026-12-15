"""Multi-view recon track: per subject, reference photo → NVS (N views) → existing multi-view
recon → recon:* outputs. New piece is the NVS view-generation + per-subject wiring; the MV recon
core (generate_api_multiview) + recon: source class are reused.

Run (key-gated REPLICATE_API_TOKEN + FAL_KEY):
    .venv/bin/python scripts/generate_multiview_recon.py [--subject pinus|arabidopsis] [--refresh]
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import select  # noqa: E402

from app import config  # noqa: E402
from app.image3d import MULTIVIEW_PROVIDERS, NVS_PROVIDERS  # noqa: E402
from app.models import Task  # noqa: E402
from scripts.generate_api_multiview import generate_api_multiview  # noqa: E402

# slug → reference photo (asset-store-relative) + recon Task title (the GT-bound subject task).
SUBJECTS: dict[str, dict] = {
    "pinus": {
        "ref": "reference/pinus_ref.jpg",
        "task_title": "Pinus sylvestris — single-image → 3D reconstruction",
    },
    "arabidopsis": {
        "ref": "reference/arabidopsis_ref.jpg",
        "task_title": "Arabidopsis thaliana — single-image → 3D reconstruction",
    },
}


# A cached view's name: `view_<i>.png` with an ASCII decimal index. Other names the `view_*.png`
# glob also matches (`view_final.png`, `view_1_0.png`, `view_٣.png`) are not views this module
# wrote; `int()` would crash on some and silently alias others (PEP 515 underscores, Unicode
# digits, signs, whitespace), so they are not read as views.
_VIEW_NAME = re.compile(r"view_([0-9]+)\.png", re.ASCII)


def _cached_view_files(views_dir) -> list[tuple[int, Path]]:
    """(index, path) of every `view_<i>.png` regular file in views_dir, by index then name."""
    if views_dir is None:
        return []
    found = []
    for p in Path(views_dir).glob("view_*.png"):
        m = _VIEW_NAME.fullmatch(p.name)
        if m and p.is_file():
            found.append((int(m.group(1)), p))
    return sorted(found, key=lambda ip: (ip[0], ip[1].name))


def _load_cached_views(views_dir) -> list[bytes]:
    """Return cached view bytes (view_<i>.png) in numeric index order, or [] if none on disk."""
    return [p.read_bytes() for _i, p in _cached_view_files(views_dir)]


def _write_cached_views(views_dir, views: list[bytes]) -> None:
    """Replace the cache in views_dir with exactly `views` as view_0..view_<n-1>.png.

    Every view is written to a temp file first, so a failed write leaves the previous cache whole
    (and no temp file behind). Only then are the old views removed and the new ones renamed into
    place, so the cache never holds views from two NVS generations.
    """
    views_dir = Path(views_dir)
    views_dir.mkdir(parents=True, exist_ok=True)
    staged: list[tuple[Path, Path]] = []
    try:
        for i, v in enumerate(views):
            final = views_dir / f"view_{i}.png"
            tmp = views_dir / f".view_{i}.png.tmp"
            staged.append((tmp, final))
            tmp.write_bytes(v)
        keep = {final for _tmp, final in staged}
        for _i, p in _cached_view_files(views_dir):
            if p not in keep:
                p.unlink()
        for tmp, final in staged:
            os.replace(tmp, final)
    except BaseException:
        for tmp, _final in staged:
            tmp.unlink(missing_ok=True)
        raise


def run_subject(
    db, subject, *, env, nvs_fn, mv_providers, views_dir, score_fn=None, refresh=False
) -> dict:
    """nvs_fn(image_bytes, api_key=...) -> list[bytes]; mv_providers like MULTIVIEW_PROVIDERS.

    Idempotent: if ≥2 cached views_dir/view_*.png exist and not refresh, reuse them (no NVS call,
    no REPLICATE_API_TOKEN needed); otherwise generate via NVS and (re)write the cache.
    Raises RuntimeError for a subject task missing from the DB before any NVS call is paid for.
    """
    ref = Path(config.ASSET_DIR) / subject["ref"]
    if not ref.exists():
        return {"subject": subject["task_title"], "skipped": f"missing ref {ref}"}
    cached = [] if refresh else _load_cached_views(views_dir)
    if len(cached) >= 2:
        views, from_cache = cached, True
    else:
        rep_key = env.get("REPLICATE_API_TOKEN")
        if not rep_key:
            return {"subject": subject["task_title"], "skipped": "no REPLICATE_API_TOKEN"}
        # generate_api_multiview raises this for a missing task; check before paying for NVS.
        if db.execute(select(Task.id).where(Task.title == subject["task_title"])).first() is None:
            raise RuntimeError(f"subject task not found: {subject['task_title']!r}")
        try:
            views = nvs_fn(ref.read_bytes(), api_key=rep_key)
        except Exception as e:  # noqa: BLE001
            return {"subject": subject["task_title"], "skipped": f"nvs error: {type(e).__name__}"}
        if len(views) < 2:
            return {"subject": subject["task_title"], "skipped": f"nvs returned {len(views)} views"}
        from_cache = False
        if views_dir is not None:
            _write_cached_views(views_dir, views)
    # Every provider goes to the recon core, which skips (and counts) the ones with no key.
    report = generate_api_multiview(
        db,
        views,
        providers=mv_providers,
        env=env,
        score_fn=score_fn,
        task_title=subject["task_title"],
    )
    return {
        "subject": subject["task_title"],
        "n_views": len(views),
        "cached": from_cache,
        "recon": report,
    }


def main() -> int:
    import argparse

    from app import recon_service
    from app.database import SessionLocal

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--subject", choices=sorted(SUBJECTS), default=None)
    ap.add_argument(
        "--refresh",
        action="store_true",
        help="ignore cached views and regenerate via NVS",
    )
    args = ap.parse_args()
    subjects = [args.subject] if args.subject else list(SUBJECTS)
    nvs_fn = NVS_PROVIDERS["zero123plusplus"][0]
    failed = 0
    with SessionLocal() as db:
        for slug in subjects:
            vdir = Path(config.ASSET_DIR) / "reference" / "views" / slug
            # One subject's failure (no task, an unwritable cache) is reported against that
            # subject, and the rest still run; the exit status says something failed.
            try:
                res = run_subject(
                    db,
                    SUBJECTS[slug],
                    env=os.environ,
                    nvs_fn=nvs_fn,
                    mv_providers=MULTIVIEW_PROVIDERS,
                    views_dir=vdir,
                    score_fn=recon_service.score_and_store,
                    refresh=args.refresh,
                )
            except Exception as e:  # noqa: BLE001 — scoped to this subject, reported, exit 1
                db.rollback()
                failed += 1
                res = {"subject": SUBJECTS[slug]["task_title"], "error": f"{type(e).__name__}: {e}"}
            print(res)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
