# scripts/add_reference_photo.py
"""Ingest an OWNED / CC-licensed reference photo as a recon input: copy it to
{taxon}_ref_clean.jpg and write the provenance sidecar as {taxon}_ref.json, whose `file` field
names the copied photo. Clearance is keyed by that `file` field, not by the sidecar's own
filename (reference_provenance.cleared_reference_images()), so the record covers exactly the one
photo it describes and no other photo of the same taxon. Keep the `{taxon}_ref.json` name anyway
— it is the house convention and keeps one obvious record per taxon. Does NOT touch the DB or
call any paid regen — after this, run:
  scripts/generate_api_recon.py --crop {taxon} --force   (then completeness scoring)
and point CROPS[{taxon}] at {taxon}_ref_clean.jpg if not already."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

# bootstrap: allow `python scripts/<name>.py` without PYTHONPATH (repo root on sys.path)
import sys as _sys
import pathlib as _pl

_sys.path.insert(0, str(_pl.Path(__file__).resolve().parent.parent))

from app.licensing import REDISTRIBUTABLE_LICENSES, normalize_license
from app.reference_provenance import _REQUIRED


def _check_taxon(taxon: str) -> None:
    """The taxon becomes the stem of two file names in each destination, so it must be one plain
    stem. A separator wrote the pair outside the destination (or into a subfolder the
    `*_ref*.json` scan never reads), and edge whitespace wrote a record whose `file` the gate reads
    stripped, so it cleared a name that is not the photo's."""
    if not taxon or taxon != taxon.strip() or any(c in taxon for c in ("/", "\\", "\x00")):
        raise ValueError(
            f"taxon {taxon!r} is not a plain file-name stem (empty, edge whitespace, a path "
            "separator or a NUL)"
        )


def write_reference_photo(
    *,
    taxon: str,
    image_path: Path,
    author: str,
    license_: str,
    source_url: str,
    download_url: str,
    subject: str,
    title: str,
    note: str,
    dest_dirs: list[Path],
    force: bool = False,
) -> Path:
    """Copy `image_path` to `{taxon}_ref_clean.jpg` and write `{taxon}_ref.json` in every one of
    `dest_dirs`, returning the photo's path in the first. Every input is checked, and without
    `force` every target in every destination, before anything is written; a destination named
    twice is written once. Without `force` a target that appears after that check is refused,
    not overwritten, and a failure part-way removes the files this call created."""
    _check_taxon(taxon)
    if not dest_dirs:
        raise ValueError("dest_dirs is empty: there is nowhere to write the photo and its record")
    norm = normalize_license(license_)
    if norm not in REDISTRIBUTABLE_LICENSES:
        raise ValueError(
            f"license {license_!r} normalizes to {norm!r}, not in the redistribution allowlist "
            f"{sorted(REDISTRIBUTABLE_LICENSES)}"
        )
    sidecar = {
        "subject": subject,
        "file": f"{taxon}_ref_clean.jpg",
        "source": source_url.split("/")[2] if "//" in source_url else source_url,
        "source_url": source_url,
        "download_url": download_url,
        "license": norm,
        "author": author,
        "attribution": f"{title} by {author}, {norm}",
        "title": title,
        "note": note,
    }
    missing = _REQUIRED - set(sidecar)
    if missing:
        raise ValueError(f"sidecar missing required fields: {sorted(missing)}")
    if not all(str(sidecar[k]).strip() for k in ("author", "attribution", "title", "subject")):
        raise ValueError("author/attribution/title/subject must all be non-empty")
    if not image_path.is_file():
        raise FileNotFoundError(f"reference photo {image_path} does not exist or is not a file")

    # House convention: one record per taxon, named {taxon}_ref.json, whose `file` field points at
    # the actual {taxon}_ref_clean.jpg image. Clearance follows that `file` field, so the record
    # covers only the photo it names.
    jpg_name, sidecar_name = f"{taxon}_ref_clean.jpg", f"{taxon}_ref.json"
    dirs: list[Path] = []
    seen: set[Path] = set()
    for d in dest_dirs:
        if d.resolve() not in seen:
            seen.add(d.resolve())
            dirs.append(d)

    # Guard the SIDECAR path too (not just the image): a taxon may already have a curated original
    # {taxon}_ref.json (e.g. morel_ref.json = Philip Precey/iNat/CC0) even when no _ref_clean.jpg
    # exists yet — writing unconditionally would silently destroy that provenance record. Refuse
    # without force if EITHER target exists in ANY destination, before writing to any of them:
    # checked per destination inside the write loop, a clash in the second left the first written.
    if not force:
        clash = [p for d in dirs for p in (d / jpg_name, d / sidecar_name) if p.exists()]
        if clash:
            raise FileExistsError(
                f"{', '.join(map(str, clash))} exists — use force=True to overwrite (this can "
                f"replace a curated original {sidecar_name} provenance record); nothing was written"
            )

    payload = json.dumps(sidecar, indent=2)
    created: list[Path] = []
    try:
        for d in dirs:
            d.mkdir(parents=True, exist_ok=True)
            jpg, sidecar_path = d / jpg_name, d / sidecar_name
            if force:
                # The photo already in place (a re-run to correct the record) is not copied onto
                # itself, which shutil refuses with SameFileError before the record is rewritten.
                if not (jpg.exists() and jpg.samefile(image_path)):
                    shutil.copyfile(image_path, jpg)
                sidecar_path.write_text(payload, encoding="utf-8")
                continue
            # Exclusive create: a target that appeared since the check above (another ingest, a
            # checkout landing mid-copy) is refused, not overwritten.
            with open(image_path, "rb") as src, open(jpg, "xb") as out:
                created.append(jpg)
                shutil.copyfileobj(src, out)
            with open(sidecar_path, "x", encoding="utf-8") as out:
                created.append(sidecar_path)
                out.write(payload)
    except BaseException:
        # Take back what this call created, so a failure leaves no photo without its record. Only
        # files created here: under force an overwritten file has no earlier copy to restore.
        for p in created:
            p.unlink(missing_ok=True)
        raise
    return dirs[0] / jpg_name


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--taxon", required=True)
    ap.add_argument("--image", required=True, type=Path)
    ap.add_argument("--author", required=True)
    ap.add_argument("--license", dest="license_", required=True)
    ap.add_argument("--source-url", required=True)
    ap.add_argument("--download-url", required=True)
    ap.add_argument("--subject", required=True)
    ap.add_argument("--title", required=True)
    ap.add_argument("--note", default="Owner-supplied CC reference photo.")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    from app import config

    main_ref = config.ASSET_DIR / "reference"
    dest_dirs = [main_ref]
    out = write_reference_photo(
        taxon=a.taxon,
        image_path=a.image,
        author=a.author,
        license_=a.license_,
        source_url=a.source_url,
        download_url=a.download_url,
        subject=a.subject,
        title=a.title,
        note=a.note,
        dest_dirs=dest_dirs,
        force=a.force,
    )
    print(
        f"wrote {out} + sidecar. Next: point CROPS[{a.taxon!r}] at {a.taxon}_ref_clean.jpg, "
        f"then `python scripts/generate_api_recon.py --crop {a.taxon} --force` + score completeness."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
