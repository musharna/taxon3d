"""Hypothesis properties of scripts/add_reference_photo.write_reference_photo.

1. Round trip: any accepted call writes the photo byte for byte and a record that the clearance
   gate (`reference_provenance.cleared_reference_images`) reads as clearing exactly that photo,
   with every field given back as written and the license normalized to an allowlisted fixpoint.
2. All or nothing: any call, accepted or refused, leaves every destination either holding the
   complete pair or exactly as it was. A refusal never writes, and never touches a file it found.

Derandomized, bounded, no example database, filesystem only (a temp dir per example).
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest import mock

from hypothesis import given, settings
from hypothesis import strategies as st

from app import reference_provenance
from app.licensing import REDISTRIBUTABLE_LICENSES, normalize_license
from scripts.add_reference_photo import write_reference_photo

SETTINGS = settings(max_examples=150, derandomize=True, database=None, deadline=None)

# Text a file name can hold on POSIX: no lone surrogates (not encodable), no separator, no NUL.
_name_chars = st.characters(blacklist_categories=("Cs",), blacklist_characters="/\\\x00")
plain_taxa = st.text(_name_chars, min_size=1, max_size=40).filter(lambda t: t == t.strip())
non_blank = st.text(min_size=1, max_size=60).filter(lambda s: s.strip() != "")
any_text = st.text(max_size=60)


@st.composite
def allowlisted_spellings(draw) -> str:
    """An allowlisted license id as a person might type it: any case, '-' as space or '_'."""
    lic = draw(st.sampled_from(sorted(REDISTRIBUTABLE_LICENSES)))
    sep = draw(st.sampled_from(["-", " ", "_"]))
    case = draw(st.sampled_from([str.upper, str.lower, str, str.title]))
    return case(lic.replace("-", sep))


def _tree(root: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()
    }


@SETTINGS
@given(
    taxon=plain_taxa,
    photo=st.binary(max_size=256),
    author=non_blank,
    title=non_blank,
    subject=non_blank,
    note=any_text,
    source_url=any_text,
    download_url=any_text,
    license_=allowlisted_spellings(),
)
def test_an_accepted_record_clears_exactly_its_photo_and_round_trips(
    taxon, photo, author, title, subject, note, source_url, download_url, license_
):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        src = root / "src.bin"
        src.write_bytes(photo)
        dest = root / "reference"
        try:
            out = write_reference_photo(
                taxon=taxon,
                image_path=src,
                author=author,
                license_=license_,
                source_url=source_url,
                download_url=download_url,
                subject=subject,
                title=title,
                note=note,
                dest_dirs=[dest],
            )
        except OSError:
            # A name the filesystem cannot hold (too long) is the OS's refusal, and must leave
            # nothing behind; every shorter plain taxon must be accepted.
            assert len(f"{taxon}_ref_clean.jpg".encode()) > 255
            assert not dest.exists() or _tree(dest) == {}
            return
        jpg = f"{taxon}_ref_clean.jpg"
        assert out == dest / jpg
        assert sorted(_tree(dest)) == sorted([jpg, f"{taxon}_ref.json"])
        assert out.read_bytes() == photo
        meta = json.loads((dest / f"{taxon}_ref.json").read_text(encoding="utf-8"))
        norm = normalize_license(license_)
        assert norm in REDISTRIBUTABLE_LICENSES and normalize_license(norm) == norm
        assert meta == {
            "subject": subject,
            "file": jpg,
            "source": source_url.split("/")[2] if "//" in source_url else source_url,
            "source_url": source_url,
            "download_url": download_url,
            "license": norm,
            "author": author,
            "attribution": f"{title} by {author}, {norm}",
            "title": title,
            "note": note,
        }
        with mock.patch.object(reference_provenance, "_ref_dir", lambda: dest):
            assert reference_provenance.cleared_reference_images() == {jpg}


@st.composite
def calls(draw) -> dict:
    """A call that may be valid or not, against destinations that may already hold files."""
    taxon = draw(
        st.one_of(
            plain_taxa,
            st.sampled_from(["", " basil", "basil\n", "../up", "a/b", "a\\b", "x\x00y"]),
        )
    )
    return dict(
        taxon=taxon,
        author=draw(st.one_of(non_blank, st.sampled_from(["", " ", "\t\n"]))),
        title=draw(st.one_of(non_blank, st.just("  "))),
        subject=draw(st.one_of(non_blank, st.just(""))),
        license_=draw(st.one_of(allowlisted_spellings(), any_text)),
        n_dirs=draw(st.integers(0, 3)),
        dup=draw(st.booleans()),
        # Which (destination index, file kind) already exist before the call.
        pre=draw(st.sets(st.tuples(st.integers(0, 2), st.sampled_from(["jpg", "json"])))),
        force=draw(st.booleans()),
        photo_exists=draw(st.booleans()),
    )


@SETTINGS
@given(c=calls())
def test_every_call_leaves_each_destination_complete_or_untouched(c):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        src = root / "src.bin"
        if c["photo_exists"]:
            src.write_bytes(b"\xff\xd8new photo")
        dirs = [root / f"d{i}" for i in range(c["n_dirs"])]
        if c["dup"] and dirs:
            dirs.append(root / "x" / ".." / dirs[0].name)
        safe = c["taxon"] and "/" not in c["taxon"] and "\x00" not in c["taxon"]
        for i, kind in c["pre"]:
            if i < c["n_dirs"] and safe:
                dirs[i].mkdir(exist_ok=True)
                name = f"{c['taxon']}_ref_clean.jpg" if kind == "jpg" else f"{c['taxon']}_ref.json"
                try:
                    (dirs[i] / name).write_bytes(b"theirs " + kind.encode())
                except OSError:
                    pass  # a name too long to exist cannot pre-exist
        before = _tree(root)
        try:
            write_reference_photo(
                taxon=c["taxon"],
                image_path=src,
                author=c["author"],
                license_=c["license_"],
                source_url="https://example.com/p",
                download_url="https://example.com/p.jpg",
                subject=c["subject"],
                title=c["title"],
                note="n",
                dest_dirs=dirs,
                force=c["force"],
            )
        except (ValueError, FileExistsError, FileNotFoundError, OSError):
            assert _tree(root) == before, "a refused call changed the tree"
            return
        # Accepted: every refusal condition was absent.
        assert dirs and c["photo_exists"]
        assert normalize_license(c["license_"]) in REDISTRIBUTABLE_LICENSES
        assert c["force"] or not any(i < c["n_dirs"] for i, _ in c["pre"])
        jpg, rec = f"{c['taxon']}_ref_clean.jpg", f"{c['taxon']}_ref.json"
        after = _tree(root)
        for d in dirs[: c["n_dirs"]]:
            rel = str(d.relative_to(root))
            assert after[f"{rel}/{jpg}"] == b"\xff\xd8new photo"
            assert json.loads(after[f"{rel}/{rec}"])["file"] == jpg
        # Nothing else changed: only the pair in each destination was added or replaced.
        changed = {k for k in after if before.get(k) != after[k]}
        assert changed <= {f"d{i}/{n}" for i in range(c["n_dirs"]) for n in (jpg, rec)}
