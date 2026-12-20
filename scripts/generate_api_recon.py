"""Generate tomato 3D models via image-to-3D APIs from the canonical reference photo, and
ingest them as AI-reconstruction outputs. `generate_api_recon` is the testable core
(providers + env injected); `main()` wires the real reference image, PROVIDERS, and the
recon scorer. Commits per object. API keys come from env and are never logged.
"""

from __future__ import annotations

import functools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import select  # noqa: E402

from app import ingest  # noqa: E402
from app.models import ModelOutput, Task  # noqa: E402

TOMATO_TITLE = "Solanum lycopersicum — single-image → 3D reconstruction"
MAIZE_TITLE = "Zea mays — single-image → 3D reconstruction"
ROSE_TITLE = "Rosa — single-image → 3D reconstruction"
ARABIDOPSIS_TITLE = "Arabidopsis thaliana — single-image → 3D reconstruction"
PINE_TITLE = "Pinus sylvestris — single-image → 3D reconstruction"
# Per-crop: subject task + its CC reference photo. The API recon path attaches api:<provider>
# outputs to the subject by title (no GT/ReconTask needed); key-gated per provider.
CROPS = {
    "tomato": {
        "task_title": TOMATO_TITLE,
        "image": "data/assets/reference/tomato_ref_clean.jpg",
        "subject": "tomato plant",
    },
    "maize": {
        "task_title": MAIZE_TITLE,
        "image": "data/assets/reference/maize_ref.jpg",
        "subject": "maize plant",
    },
    "rose": {
        "task_title": ROSE_TITLE,
        "image": "data/assets/reference/rose_ref_clean.jpg",
        "subject": "rose plant",
    },
    "soybean": {
        "task_title": "Glycine max — single-image → 3D reconstruction",
        "image": "data/assets/reference/soybean_ref_clean.jpg",
        "subject": "soybean plant",
    },
    "arabidopsis": {
        "task_title": ARABIDOPSIS_TITLE,
        "image": "data/assets/reference/arabidopsis_ref.jpg",
        "subject": "arabidopsis rosette plant",
    },
    "pinus": {
        "task_title": PINE_TITLE,
        "image": "data/assets/reference/pinus_ref.jpg",
        "subject": "pine tree",
    },
    # Kingdom Fungi + easy-plant expansion (CC-clean reference photos)
    "puffball": {
        "task_title": "Lycoperdon perlatum — single-image → 3D reconstruction",
        "image": "data/assets/reference/puffball_ref.jpg",
        "subject": "puffball mushroom",
    },
    "gourd": {
        "task_title": "Cucurbita pepo — single-image → 3D reconstruction",
        "image": "data/assets/reference/gourd_ref.jpg",
        "subject": "gourd",
    },
    "hericium": {
        "task_title": "Hericium erinaceus — single-image → 3D reconstruction",
        # _clean, not hericium_ref.jpg: that file is a THREE-PANEL COLLAGE (a trunk plus two
        # close-ups at different scales in one frame), so every reconstructor was being asked to
        # model three photographs as one object. flag_recon_reliability measured this taxon at
        # 0.50 recon completeness against 1.00 for text_native, which shares the subject but not
        # the photo. Kept as hericium_ref_collage_old.jpg.
        "image": "data/assets/reference/hericium_ref_clean.jpg",
        "subject": "lion's mane mushroom",
    },
    # Fungi expansion wave-2 (real-specimen CC photos: bolete/amanita CC-BY-3.0, morel/turkey-tail CC0)
    "bolete": {
        "task_title": "Boletus edulis — single-image → 3D reconstruction",
        "image": "data/assets/reference/bolete_ref.jpg",
        "subject": "bolete mushroom",
    },
    "amanita": {
        "task_title": "Amanita muscaria — single-image → 3D reconstruction",
        "image": "data/assets/reference/amanita_ref.jpg",
        "subject": "fly agaric mushroom",
    },
    "morel": {
        "task_title": "Morchella esculenta — single-image → 3D reconstruction",
        "image": "data/assets/reference/morel_ref.jpg",
        "subject": "morel mushroom",
    },
    "turkeytail": {
        "task_title": "Trametes versicolor — single-image → 3D reconstruction",
        "image": "data/assets/reference/turkeytail_ref.jpg",
        "subject": "turkey tail bracket fungus",
    },
    # Kingdom Animalia (SP3) — CC-clean reference photos (dog CC-BY, mallard/monarch CC-BY-SA, goldfish CC0)
    "dog": {
        "task_title": "Canis lupus familiaris — single-image → 3D reconstruction",
        "image": "data/assets/reference/dog_ref_clean.jpg",
        "subject": "dog",
    },
    "mallard": {
        "task_title": "Anas platyrhynchos — single-image → 3D reconstruction",
        "image": "data/assets/reference/mallard_ref_clean.jpg",
        "subject": "mallard duck",
    },
    "monarch": {
        "task_title": "Danaus plexippus — single-image → 3D reconstruction",
        "image": "data/assets/reference/monarch_ref_clean.jpg",
        "subject": "monarch butterfly",
    },
    "goldfish": {
        "task_title": "Carassius auratus — single-image → 3D reconstruction",
        "image": "data/assets/reference/goldfish_ref_clean.jpg",
        "subject": "goldfish",
    },
}


# fal models that segment-then-reconstruct and REQUIRE a plain-language subject prompt: SAM-3D's
# auto-segmentation returns no masks on a clean single-subject photo, so we pass the crop's subject
# as extra_input["prompt"]. (Meshy 6 / Pixal3D / TRELLIS / Rodin need no prompt.)
PROMPT_REQUIRING_SLUGS = frozenset({"fal:sam-3d"})


def apply_subject_prompts(providers: dict, subject: str | None) -> dict:
    """Return a providers dict where prompt-requiring models carry the crop's plain-language
    subject as extra_input={"prompt": subject}; every other provider passes through by identity.
    A falsy subject leaves providers untouched (the model then fails loud rather than reconstruct
    nothing)."""
    if not subject:
        return providers
    out = dict(providers)
    for slug in PROMPT_REQUIRING_SLUGS & providers.keys():
        fn, env_var, name = providers[slug]
        # Merge into any extra_input the provider's partial already binds (fal:hunyuan3d-v2 binds
        # textured_mesh): a partial-of-partial REPLACES a keyword, so passing only the prompt
        # would silently drop the provider's own inputs.
        bound = (getattr(fn, "keywords", None) or {}).get("extra_input") or {}
        extra = {**bound, "prompt": subject}
        out[slug] = (functools.partial(fn, extra_input=extra), env_var, name)
    return out


def select_providers(providers: dict, only: str | None) -> dict:
    """Restrict `providers` to the comma-separated slugs named in `only`; a falsy `only` passes
    everything through unchanged.

    Raises ValueError naming the offending slug when `only` names something absent, and when a
    non-empty `only` names no slug at all (",", " "). Plain filter
    semantics would be quietly expensive here: a typo would select nothing, the run would report
    zero generated, and that is indistinguishable from a finished no-op. The flag exists so one
    model can be re-run without re-paying for the other twelve, so a wrong name must stop the
    run rather than skip it.
    """
    if not only:
        return providers
    wanted = {s.strip() for s in only.split(",") if s.strip()}
    if not wanted:
        # "," or " " was given, so a selection was asked for, but it names nothing: the same
        # silent zero-generated run as a typo.
        raise ValueError(f"--only names no provider slug: {only!r}; available: {sorted(providers)}")
    unknown = wanted - providers.keys()
    if unknown:
        raise ValueError(
            f"--only names providers that do not exist: {sorted(unknown)}; "
            f"available: {sorted(providers)}"
        )
    return {s: v for s, v in providers.items() if s in wanted}


def _provenance(slug: str, name: str) -> tuple[str, str]:
    """(license, external_url) for an api: provider, derived from the slug prefix."""
    if slug.startswith("fal:"):
        url = "https://fal.ai"
    elif slug.startswith("replicate:"):
        url = "https://replicate.com"
    elif slug == "tripo":
        url = "https://platform.tripo3d.ai"
    else:
        url = ""
    return f"{name} generated-asset terms (see provider)", url


def generate_api_recon(
    db,
    image_bytes,
    *,
    providers,
    env,
    score_fn=None,
    task_title=TOMATO_TITLE,
    input_image_rel=None,
    skip_existing=False,
    max_workers=8,
) -> dict:
    """`input_image_rel` is the storage-relative path of the photo fed to the models (e.g.
    'reference/maize_ref.jpg'); recorded per output so the page can show which image produced it.

    Providers run CONCURRENTLY (they are I/O-bound: submit→poll→download, mostly waiting on a
    remote GPU), cutting wall-time from ~sum to ~max of the provider calls at no extra cost. Each
    provider fn returns GLB bytes and touches no DB, so the threads are safe; register+score run
    serially in this thread. `skip_existing` is our own result cache — FAL/Replicate don't dedup
    identical inputs, so skipping a (task, provider) we already hold avoids re-paying on re-runs."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    task = db.execute(select(Task).where(Task.title == task_title)).scalars().first()
    if task is None:
        raise RuntimeError(f"subject task not found: {task_title!r}")
    report = {
        "generated": 0,
        "skipped_no_key": 0,
        "skipped_exists": 0,
        "errors": 0,
        "by_provider": {},
    }

    existing: set[str] = set()
    if skip_existing:
        existing = {
            o.source[len("api:") :]
            for o in db.execute(
                select(ModelOutput).where(
                    ModelOutput.task_id == task.id,
                    ModelOutput.source.like("api:%"),
                    ~ModelOutput.source.like("api:text:%"),
                )
            ).scalars()
        }

    to_run = {}  # slug -> (fn, key, name)
    for slug, (fn, env_var, name) in providers.items():
        if slug in existing:
            report["skipped_exists"] += 1
            continue
        key = env.get(env_var)
        if not key:
            report["skipped_no_key"] += 1
            continue
        to_run[slug] = (fn, key, name)
    if not to_run:
        return report

    def _call(slug):
        fn, key, _name = to_run[slug]
        return fn(image_bytes, api_key=key)

    with ThreadPoolExecutor(max_workers=min(max_workers, len(to_run))) as ex:
        futures = {ex.submit(_call, slug): slug for slug in to_run}
        for fut in as_completed(futures):
            slug = futures[fut]
            name = to_run[slug][2]
            try:
                glb = fut.result()
            except Exception as e:  # noqa: BLE001 — one provider never aborts the batch
                # Provider passes the key in a header, never in exception text, so str(e) is safe.
                print(f"  {slug} generation failed: {type(e).__name__}: {e}")
                report["errors"] += 1
                continue
            try:
                out, _created = ingest.register_output(
                    db,
                    task_id=task.id,
                    generator_slug=slug,
                    generator_name=name,
                    data=glb,
                    ext="glb",
                    title=f"{name} recon",
                    meta={
                        "depiction": "whole_plant",
                        "provider": slug,
                        "input_image": input_image_rel,
                    },
                    # Passed in, not set on `out` afterwards: register_output classifies the
                    # generator's paradigm from it, and a keyword-less slug (fal:sam-3d,
                    # fal:pixal3d) is otherwise left with none, off the arena vote roster.
                    source=f"api:{slug}",
                )
                out.license, out.external_url = _provenance(slug, name)
                out.attribution = f"Generated by {name} from CC reference photo"
                db.commit()  # provenance committed → hosted
                report["generated"] += 1
                report["by_provider"][slug] = report["by_provider"].get(slug, 0) + 1
                if score_fn is not None:
                    # Read while the session is healthy: a scorer whose flush fails leaves it
                    # needing a rollback, and reading the expired `out.id` then would raise into
                    # the outer handler and count this provider as an error too.
                    out_id = out.id
                    try:
                        score_fn(db, out)
                        db.commit()
                    except Exception as e:  # noqa: BLE001 — scoring best-effort; object stays hosted
                        print(f"  score failed for {out_id}: {e}")
                        # Guard the rollback itself: a secondary failure here must NOT escape to
                        # the outer except (double-counting the provider as generated+error).
                        try:
                            db.rollback()
                        except Exception:  # noqa: BLE001
                            pass
            except Exception as e:  # noqa: BLE001 — a DB/register failure for one output
                print(f"  {slug} register failed: {type(e).__name__}: {e}")
                report["errors"] += 1
                db.rollback()
    return report


def main() -> int:
    import argparse
    import os

    from app import config, recon_service
    from app.database import SessionLocal
    from app.image3d import PROVIDERS

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--crop", default="tomato", choices=sorted(CROPS))
    ap.add_argument(
        "--force",
        action="store_true",
        help="regenerate providers even if this task already has their output (default: skip "
        "existing — our result cache, since FAL/Replicate don't dedup identical inputs)",
    )
    ap.add_argument(
        "--only",
        help="comma-separated provider slugs to run, e.g. 'fal:hyper3d,tripo' (default: every "
        "provider whose API key is in env). Pair with --force to re-run one model on a task "
        "that already holds output from the others, without re-paying for those others.",
    )
    args = ap.parse_args()
    crop = CROPS[args.crop]

    # storage-relative path of the reference (asset store root is data/assets/) for per-output
    # provenance; the photo is read from that same place in the configured asset store, so a
    # BIO3D_DATA_DIR deployment reads the photo its provenance names, not the checkout's copy.
    input_image_rel = crop["image"].split("data/assets/", 1)[-1]
    ref = Path(config.ASSET_DIR) / input_image_rel
    if not ref.exists():
        print(f"reference image missing: {ref} — source the CC photo first")
        return 1
    image_bytes = ref.read_bytes()
    try:
        selected = select_providers(PROVIDERS, args.only)
    except ValueError as exc:
        print(exc)
        return 1
    active = {s: v for s, v in selected.items() if os.environ.get(v[1])}
    # An explicitly named provider that we then silently drop for a missing key would spend
    # nothing and still print a success report, so say so and stop.
    keyless = sorted(selected.keys() - active.keys()) if args.only else []
    if keyless:
        print(f"--only named providers whose API key is not in env: {keyless}")
        return 1
    # SAM-3D (and any other prompt-requiring model) needs the crop's plain-language subject to
    # segment; inject it so the batch loop's fn(image, api_key=...) call carries the prompt.
    active = apply_subject_prompts(active, crop.get("subject"))
    if not active:
        print("no provider API key in env (e.g. TRIPO_API_KEY) — nothing to generate")
        return 0
    db = SessionLocal()
    try:
        report = generate_api_recon(
            db,
            image_bytes,
            providers=active,
            env=os.environ,
            score_fn=recon_service.score_and_store,
            task_title=crop["task_title"],
            input_image_rel=input_image_rel,
            skip_existing=not args.force,
        )
        print(report)
    finally:
        db.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
