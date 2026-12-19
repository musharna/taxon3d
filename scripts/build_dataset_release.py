"""Build a citable dataset release: SP1 export bundle + LICENSE + DATASHEET + VERSION + votes."""

from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import tarfile
import tempfile
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import config, dataset  # noqa: E402
from app.database import SessionLocal  # noqa: E402
from app.dbguard import add_write_target_args, confirm_write_target  # noqa: E402
from app.storage import StorageBackend, get_storage  # noqa: E402
from scripts.export_public import export_bundle  # noqa: E402

_TEXT_SUFFIXES = {".json", ".md", ".txt", ""}
_BINARY_PATH_PARTS = {"assets", "gt"}


def _release_version(version: str) -> str:
    """Return `version` if it can name the release directory, the tarball and VERSION's first line.

    It becomes `<out parent>/<version>.tar.gz`, the archive's top directory and the first line of
    VERSION, so it must be exactly one path component on one line: a separator would write the
    tarball somewhere else (`../x`) or into a directory that does not exist (`a/b`), and a newline
    would forge VERSION's `sha256:` line.
    """
    if (
        not isinstance(version, str)
        or version in {"", ".", ".."}
        or "/" in version
        or "\\" in version
        or any(unicodedata.category(c) == "Cc" for c in version)
    ):
        raise ValueError(
            f"release version {version!r} must be one path component on one line "
            "(no '/', '\\', control characters, '.' or '..')"
        )
    return version


def _leak_needles() -> list[str]:
    """The strings whose presence in a shipped text file means an internal path leaked.

    Each path is searched for as written and as a JSON writer escapes it (`json.dumps` stores a
    non-ASCII home as `\\u00f6...`, so the raw form never appears in rows.json). The filesystem
    root is not a needle: with HOME=/ every file holding any path would read as a leak.
    """
    needles: list[str] = []
    for path in (Path.home(), config.GT_BUNDLE_DIR):
        if path.parent == path:
            continue
        raw = str(path)
        needles += [raw, json.dumps(raw)[1:-1]]
    return needles


def _assert_no_leak(root: Path) -> None:
    needles = _leak_needles()
    files = sorted(p for p in root.rglob("*") if p.is_file())
    if any(p.suffix.lower() == ".npy" for p in files):
        raise RuntimeError(f"release {root} contains raw .npy GT — refusing to publish")
    for p in files:
        suffix = p.suffix.lower()
        if suffix not in _TEXT_SUFFIXES:
            continue
        # Under assets/ and gt/ an extensionless file is a blob named by its storage key (GLB/PLY
        # bytes, never a text-leak carrier); a .json/.md/.txt there is text all the same — the
        # reference-gallery manifests ship as assets/reference/gallery/<slug>/manifest.json.
        if not suffix and set(p.relative_to(root).parts[:-1]) & _BINARY_PATH_PARTS:
            continue
        text = p.read_bytes().decode("utf-8", "ignore")
        if any(needle in text for needle in needles):
            raise RuntimeError(f"release {root} leaks an agrigen path in {p}")


def _anonymous(member: tarfile.TarInfo) -> tarfile.TarInfo:
    """Drop the builder's account and clock from a tar header (the leak gate keeps them out of the
    text). A member's mtime is when THIS build wrote the file, not a property of the data, so it is
    pinned: identical inputs must give a byte-identical tarball."""
    member.uid = member.gid = 0
    member.uname = member.gname = ""
    member.mtime = 0
    return member


def _write_tarball(src: Path, tarball: Path, arcname: str) -> None:
    """Write the tarball under a temporary name and move it into place only once complete.

    A build that fails while archiving leaves no truncated `<version>.tar.gz` behind, and a
    previous complete tarball of the same version stays as it was.
    """
    fd, tmp_name = tempfile.mkstemp(dir=tarball.parent, prefix=f".{tarball.name}.", suffix=".part")
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        # gzip is opened here rather than through tarfile's "w:gz", which stamps the gzip header
        # with the build's wall clock and the temporary file's random name. mtime=0 is gzip's
        # "no timestamp"; filename="" writes no name.
        with (
            open(tmp, "wb") as raw,
            gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz,
            tarfile.open(fileobj=gz, mode="w") as tf,
        ):
            tf.add(src, arcname=arcname, filter=_anonymous)
        os.replace(tmp, tarball)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _csv_list(raw: str) -> list[str]:
    """Parse a comma-separated allowlist flag: entries stripped, empty entries dropped.

    An entry is matched exactly against task titles and generator slugs, so the space in
    `--tasks "a, b"` left task `b` out of the release without a word.
    """
    items = [s.strip() for s in raw.split(",") if s.strip()]
    if not items:
        raise argparse.ArgumentTypeError("needs at least one comma-separated entry")
    return items


def build_release(
    db, storage: StorageBackend, *, version, task_titles, generator_slugs, out_dir
) -> dict:
    version = _release_version(version)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest = export_bundle(
        db,
        storage,
        task_titles=task_titles,
        generator_slugs=generator_slugs,
        out_dir=out / "bundle",
        posture="redistribute",
    )
    rows = json.loads((out / "bundle" / "rows.json").read_text(encoding="utf-8"))
    rollup = dataset.license_rollup(rows.get("model_output", []))

    (out / "LICENSE").write_text(dataset.render_license(rollup), encoding="utf-8")
    (out / "DATASHEET.md").write_text(
        dataset.render_datasheet(version, manifest, rollup), encoding="utf-8"
    )
    (out / "VERSION").write_text(
        f"{version}\nsha256:{manifest.get('sha256', '')}\n", encoding="utf-8"
    )
    comp_ids = {r["id"] for r in rows.get("comparison", [])}
    (out / "preference_records.json").write_text(
        json.dumps(dataset.build_preference_records(db, comparison_ids=comp_ids)),
        encoding="utf-8",
    )

    _assert_no_leak(out)

    tarball = out.parent / f"{version}.tar.gz"
    _write_tarball(out, tarball, version)
    return {
        "version": version,
        "sha256": manifest.get("sha256", ""),
        "n_outputs": manifest.get("n_outputs", 0),
        "tarball": str(tarball),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", required=True)
    ap.add_argument("--tasks", required=True, type=_csv_list, help="comma-separated task titles")
    ap.add_argument(
        "--generators", required=True, type=_csv_list, help="comma-separated generator slugs"
    )
    ap.add_argument("--out", required=True)
    add_write_target_args(ap)
    a = ap.parse_args()
    confirm_write_target(a, purpose=f"read the DB and write release bundle {a.version} to {a.out}")
    db = SessionLocal()
    try:
        summary = build_release(
            db,
            get_storage(),
            version=a.version,
            task_titles=a.tasks,
            generator_slugs=a.generators,
            out_dir=a.out,
        )
    finally:
        db.close()
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
