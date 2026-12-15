"""Ingest a volumetric scan (CT / MRI / X-ray) as a `<modality>:<dataset>` entry — a new
sensor axis for the arena. `ingest_volumetric` is the testable core (volume→GLB + scorer
injected); `main()` (added later) wires app.volume_convert + a local volume dir.

The pilot dataset is barley root MRI (IPK e!DAL, CC-BY-4.0) — a cereal stand-in for the
verified maize-volumetric gap (no open maize anatomy volume exists). See
the volumetric-modality design (internal).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import select  # noqa: E402

from app import ingest  # noqa: E402
from app.models import Task  # noqa: E402
from app.sourcing import VOLUMETRIC_DATASETS  # noqa: E402
from app.volume_convert import VolumeConvertError  # noqa: E402

# Every extension the converter reads, matched without regard to case (app.volume_convert
# lowercases the suffix before dispatching on it). Longest first, so .nii.gz is stripped whole.
VOLUME_SUFFIXES = (".nii.gz", ".tiff", ".nii", ".tif")


def _volume_id(path) -> str:
    """The volume's file name without its volume extension: 'root_07.nii.gz' -> 'root_07'.
    Path.stem drops only the last suffix, which left '.nii' on every gzipped NIfTI."""
    name = Path(path).name
    for suffix in VOLUME_SUFFIXES:
        if name.lower().endswith(suffix) and len(name) > len(suffix):
            return name[: -len(suffix)]
    return Path(path).stem


def find_volumes(root: Path) -> list[str]:
    """Every path under root, recursively and in path order, named with a volume extension.
    The extension is matched in any case, as the converter reads it: a scanner's 'SCAN.NII.GZ'
    or 'ROSE.TIF' is a volume. A directory so named is listed too, as the converter reads a
    directory of TIFF slices."""
    return sorted(str(p) for p in root.rglob("*") if p.name.lower().endswith(VOLUME_SUFFIXES))


def ingest_volumetric(
    db,
    volume_paths,
    *,
    dataset,
    to_glb,
    score_fn=None,
    task_title,
    modality=None,
    depiction="root_system",
    limit=5,
) -> dict:
    """Host each volume as source=`<modality.lower()>:<dataset>` on the subject task.

    modality defaults to the dataset's own (VOLUMETRIC_DATASETS[dataset]['modality']), so a CT
    dataset is hosted as 'ct:...' unless the caller says otherwise.
    depiction labels what the volume shows (e.g. 'root_system' for root MRI, 'whole_plant' for a
    whole-plant CT) — drives the spotlight grouping + which outputs are GT-scorable.
    limit caps how many of volume_paths are converted, the first ones in order: 0 or more, or
    None for all of them."""
    meta_d = VOLUMETRIC_DATASETS[dataset]
    if limit is not None and limit < 0:
        raise ValueError(f"limit must be 0 or more, got {limit}")
    if modality is None:
        modality = meta_d["modality"]
    source = f"{modality.lower()}:{dataset}"
    task = db.execute(select(Task).where(Task.title == task_title)).scalars().first()
    if task is None:
        raise RuntimeError(f"subject task not found: {task_title!r}")
    report = {"hosted": 0, "skipped": 0, "errors": 0, "by_depiction": {}}
    for path in list(volume_paths)[:limit]:
        vid = path
        try:
            vid = _volume_id(path)
            try:
                glb = to_glb(path)
            except VolumeConvertError as e:
                print(f"  skip {vid}: {e}")
                report["skipped"] += 1
                continue
            out, _created = ingest.register_output(
                db,
                task_id=task.id,
                generator_slug=source,
                generator_name=meta_d["name"],
                # Passed, not assigned afterwards: the generator's paradigm is classified from
                # it (-> capture_scan), and the output is created with it.
                source=source,
                data=glb,
                ext="glb",
                title=f"{meta_d['name']} — {vid}",
                meta={
                    "depiction": depiction,
                    "dataset": dataset,
                    "modality": modality,
                    "render": "mesh",
                    "caveat": "approximate marching-cubes iso-surface (threshold-dependent), "
                    "not a polished asset",
                },
            )
            out.source = source  # an existing duplicate keeps the current provenance too
            out.license = meta_d["license"]
            out.attribution = meta_d["attribution"]
            out.external_url = meta_d["url"]
            db.commit()  # provenance committed → hosted
            report["hosted"] += 1
            report["by_depiction"][depiction] = report["by_depiction"].get(depiction, 0) + 1
            if score_fn is not None and depiction == "whole_plant":
                try:
                    score_fn(db, out)
                    db.commit()
                except Exception as e:  # noqa: BLE001 — scoring best-effort; object stays hosted
                    print(f"  score failed for {out.id}: {e}")
                    db.rollback()
        except Exception as e:  # noqa: BLE001 — one bad volume never aborts the batch
            print(f"  error {vid}: {e}")
            report["errors"] += 1
            db.rollback()
    return report


def main() -> int:
    import argparse

    from app.database import SessionLocal
    from app.seed import seed_rose_subject, seed_volumetric_subjects
    from app.volume_convert import volume_to_glb

    BARLEY_TITLE = "Hordeum vulgare — barley root system (3D MRI)"
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="ipk-barley-mri", choices=sorted(VOLUMETRIC_DATASETS))
    ap.add_argument("--task", default=BARLEY_TITLE, help="subject task title to attach to")
    ap.add_argument(
        "--modality", default=None, help="source prefix (default: the dataset's own, e.g. CT)"
    )
    ap.add_argument(
        "--depiction", default="root_system", help="what the volume shows (e.g. whole_plant)"
    )
    ap.add_argument("--dir", required=True, help="local dir of volume files (.nii/.nii.gz/.tif)")
    ap.add_argument("--threshold", type=float, default=None, help="iso-level (default: Otsu)")
    ap.add_argument("--max-faces", type=int, default=200_000)
    ap.add_argument("--step", type=int, default=1, help="marching-cubes downsample stride")
    ap.add_argument("--limit", type=int, default=1)
    args = ap.parse_args()
    if args.limit < 0:
        ap.error(f"--limit must be 0 or more, got {args.limit}")

    root = Path(args.dir)
    if not root.exists():
        print(f"volume dir not found: {root}")
        return 1
    vols = find_volumes(root)
    if not vols:
        print(f"no .nii/.nii.gz/.tif volumes under {root}")
        return 1

    def to_glb(path: str) -> bytes:
        return volume_to_glb(
            path, threshold=args.threshold, max_faces=args.max_faces, step_size=args.step
        )

    db = SessionLocal()
    try:
        seed_volumetric_subjects(db)  # ensure the barley subject Task exists
        seed_rose_subject(db)  # ensure the rose subject Task exists (for ct:rose-x)
        db.commit()
        report = ingest_volumetric(
            db,
            vols,
            dataset=args.dataset,
            to_glb=to_glb,
            task_title=args.task,
            modality=args.modality,
            depiction=args.depiction,
            limit=args.limit,
        )
        print(report)
    finally:
        db.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
