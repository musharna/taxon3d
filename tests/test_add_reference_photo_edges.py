"""Edge inputs for scripts/add_reference_photo.write_reference_photo, each beside a valid call.

Every refusal here must leave every destination directory exactly as it was: the function writes
a photo and the provenance record that clears it, and a half-written pair (a photo with no
record, or one destination written while another refused) is worse than no write at all.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest

import scripts.add_reference_photo as arp
from scripts.add_reference_photo import write_reference_photo

PHOTO = b"\xff\xd8\xff\xe0JFIFdummyjpeg"


def _kw(tmp_path: Path, **over) -> dict:
    src = tmp_path / "in.jpg"
    if not src.exists():
        src.write_bytes(PHOTO)
    kw = dict(
        taxon="basil",
        image_path=src,
        author="A. Author",
        license_="CC0-1.0",
        source_url="https://example.com/basil",
        download_url="https://example.com/basil.jpg",
        subject="Ocimum basilicum (whole plant)",
        title="Basil plant",
        note="Owner-shot nursery photo.",
        dest_dirs=[tmp_path / "reference"],
    )
    kw.update(over)
    return kw


def _tree(root: Path) -> dict[str, bytes]:
    """Every file under root, by relative path, with its bytes."""
    if not root.exists():
        return {}
    return {
        str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()
    }


# --- several destinations: refuse before writing anything -------------------------------------


def test_a_clash_in_a_later_destination_writes_nothing_in_an_earlier_one(tmp_path):
    first, second = tmp_path / "a", tmp_path / "b"
    second.mkdir()
    (second / "basil_ref.json").write_text('{"curated": true}')
    with pytest.raises(FileExistsError, match="basil_ref.json"):
        write_reference_photo(**_kw(tmp_path, dest_dirs=[first, second]))
    # The refusal names the clash, and the first destination was not written before it was found.
    assert _tree(first) == {}
    assert _tree(second) == {"basil_ref.json": b'{"curated": true}'}


def test_two_clean_destinations_both_get_the_photo_and_the_record(tmp_path):
    first, second = tmp_path / "a", tmp_path / "b"
    out = write_reference_photo(**_kw(tmp_path, dest_dirs=[first, second]))
    assert out == first / "basil_ref_clean.jpg"
    for d in (first, second):
        assert sorted(_tree(d)) == ["basil_ref.json", "basil_ref_clean.jpg"]
        assert (d / "basil_ref_clean.jpg").read_bytes() == PHOTO
        assert json.loads((d / "basil_ref.json").read_text())["file"] == "basil_ref_clean.jpg"


def test_the_same_destination_named_twice_is_written_once(tmp_path):
    d = tmp_path / "reference"
    spelled_differently = tmp_path / "x" / ".." / "reference"
    out = write_reference_photo(**_kw(tmp_path, dest_dirs=[d, spelled_differently]))
    assert out == d / "basil_ref_clean.jpg"
    assert sorted(_tree(d)) == ["basil_ref.json", "basil_ref_clean.jpg"]
    assert (d / "basil_ref_clean.jpg").read_bytes() == PHOTO


def test_no_destination_is_a_value_error_not_an_assertion(tmp_path):
    with pytest.raises(ValueError, match="dest_dirs"):
        write_reference_photo(**_kw(tmp_path, dest_dirs=[]))


# --- the taxon names two files, so it must be one plain file-name stem --------------------------


@pytest.mark.parametrize(
    "taxon",
    ["", " basil", "basil ", "\tbasil", "../escape", "sub/basil", "..\\escape", "bas\x00il"],
)
def test_a_taxon_that_is_not_a_plain_stem_is_refused_and_nothing_is_written(tmp_path, taxon):
    dest = tmp_path / "deep" / "reference"
    with pytest.raises(ValueError, match="taxon"):
        write_reference_photo(**_kw(tmp_path, taxon=taxon, dest_dirs=[dest]))
    assert not dest.exists()
    # Nothing escaped the destination either: the only file in the tree is the source photo.
    assert _tree(tmp_path) == {"in.jpg": PHOTO}


@pytest.mark.parametrize("taxon", ["basil", "Pinus_sylvestris", "rose-2", "turkeytail", "café"])
def test_a_plain_taxon_is_written_and_its_record_clears_its_photo(tmp_path, monkeypatch, taxon):
    from app import reference_provenance

    dest = tmp_path / "reference"
    monkeypatch.setattr(reference_provenance, "_ref_dir", lambda: dest)
    out = write_reference_photo(**_kw(tmp_path, taxon=taxon, dest_dirs=[dest]))
    assert out == dest / f"{taxon}_ref_clean.jpg"
    assert reference_provenance.cleared_reference_images() == {f"{taxon}_ref_clean.jpg"}


# --- the source photo ---------------------------------------------------------------------------


def test_a_missing_photo_is_refused_before_any_destination_is_created(tmp_path):
    dest = tmp_path / "reference"
    missing = tmp_path / "nope.jpg"
    with pytest.raises(FileNotFoundError, match="nope.jpg"):
        write_reference_photo(**_kw(tmp_path, image_path=missing, dest_dirs=[dest]))
    assert not dest.exists()


def test_force_with_the_photo_already_in_place_rewrites_the_record(tmp_path):
    # Re-running with --force to correct a sidecar, pointing --image at the photo already
    # ingested, copied the file onto itself: shutil.SameFileError, and the record was not fixed.
    dest = tmp_path / "reference"
    write_reference_photo(**_kw(tmp_path, dest_dirs=[dest]))
    in_place = dest / "basil_ref_clean.jpg"
    write_reference_photo(
        **_kw(tmp_path, image_path=in_place, author="Corrected Author", dest_dirs=[dest]),
        force=True,
    )
    assert in_place.read_bytes() == PHOTO
    meta = json.loads((dest / "basil_ref.json").read_text())
    assert meta["author"] == "Corrected Author"


def test_force_overwrites_an_existing_pair_with_the_new_photo(tmp_path):
    dest = tmp_path / "reference"
    write_reference_photo(**_kw(tmp_path, dest_dirs=[dest]))
    newer = tmp_path / "newer.jpg"
    newer.write_bytes(b"\xff\xd8newer")
    write_reference_photo(
        **_kw(tmp_path, image_path=newer, title="Newer", dest_dirs=[dest]), force=True
    )
    assert (dest / "basil_ref_clean.jpg").read_bytes() == b"\xff\xd8newer"
    assert json.loads((dest / "basil_ref.json").read_text())["title"] == "Newer"


# --- check-then-act: a file that appears after the existence check -----------------------------


def test_a_record_created_during_the_copy_is_not_clobbered(tmp_path, monkeypatch):
    # Copying a large photo takes time; a curated record that lands in that window (another
    # ingest, a git checkout) was overwritten without force. It must be refused instead, and the
    # photo this call copied must be taken back so no unrecorded photo is left behind.
    dest = tmp_path / "reference"
    curated = b'{"curated": "provenance"}'
    real_copyfileobj = shutil.copyfileobj
    real_copyfile = shutil.copyfile

    def racing_copyfileobj(src, dst, *a, **k):
        (dest / "basil_ref.json").write_bytes(curated)
        return real_copyfileobj(src, dst, *a, **k)

    def racing_copyfile(src, dst, *a, **k):
        (dest / "basil_ref.json").write_bytes(curated)
        return real_copyfile(src, dst, *a, **k)

    monkeypatch.setattr(arp.shutil, "copyfileobj", racing_copyfileobj)
    monkeypatch.setattr(arp.shutil, "copyfile", racing_copyfile)
    with pytest.raises(FileExistsError):
        write_reference_photo(**_kw(tmp_path, dest_dirs=[dest]))
    assert _tree(dest) == {"basil_ref.json": curated}


def test_a_photo_created_during_the_check_is_not_clobbered(tmp_path, monkeypatch):
    # The same window for the photo itself: it appears after the check, before the copy.
    dest = tmp_path / "reference"
    dest.mkdir()
    theirs = b"\xff\xd8theirs"
    real_mkdir = Path.mkdir

    def racing_mkdir(self, *a, **k):
        real_mkdir(self, *a, **k)
        if self == dest:
            (dest / "basil_ref_clean.jpg").write_bytes(theirs)

    monkeypatch.setattr(Path, "mkdir", racing_mkdir)
    with pytest.raises(FileExistsError):
        write_reference_photo(**_kw(tmp_path, dest_dirs=[dest]))
    assert _tree(dest) == {"basil_ref_clean.jpg": theirs}


def test_a_failed_second_destination_takes_back_the_first(tmp_path, monkeypatch):
    # A write that fails part-way (disk full, permissions) on the second destination leaves no
    # photo-without-record pair in the first.
    first, second = tmp_path / "a", tmp_path / "b"
    real_open = open

    def failing_open(file, mode="r", *a, **k):
        if Path(file).parent == second and any(m in mode for m in "wxa"):
            raise OSError(28, "No space left on device")
        return real_open(file, mode, *a, **k)

    monkeypatch.setattr("builtins.open", failing_open)
    with pytest.raises(OSError, match="No space"):
        write_reference_photo(**_kw(tmp_path, dest_dirs=[first, second]))
    assert _tree(first) == {}
    assert _tree(second) == {}


# --- the other refusals -------------------------------------------------------------------------


@pytest.mark.parametrize("field", ["author", "title", "subject"])
@pytest.mark.parametrize("blank", ["", "   ", "\n\t"])
def test_a_blank_required_field_is_refused_and_nothing_is_written(tmp_path, field, blank):
    dest = tmp_path / "reference"
    with pytest.raises(ValueError, match="non-empty"):
        write_reference_photo(**_kw(tmp_path, dest_dirs=[dest], **{field: blank}))
    assert not dest.exists()


@pytest.mark.parametrize("lic", ["All Rights Reserved", "CC-BY-NC-4.0", "by-nd", "", "   "])
def test_a_license_outside_the_allowlist_is_refused_and_nothing_is_written(tmp_path, lic):
    dest = tmp_path / "reference"
    with pytest.raises(ValueError, match="redistribution allowlist"):
        write_reference_photo(**_kw(tmp_path, license_=lic, dest_dirs=[dest]))
    assert not dest.exists()


def test_a_field_the_gate_requires_and_the_script_does_not_write_is_refused(tmp_path, monkeypatch):
    # If the gate's required set grows, the script must refuse rather than write a record the
    # gate will not clear.
    dest = tmp_path / "reference"
    monkeypatch.setattr(arp, "_REQUIRED", arp._REQUIRED | {"capture_date"})
    with pytest.raises(ValueError, match=r"missing required fields: \['capture_date'\]"):
        write_reference_photo(**_kw(tmp_path, dest_dirs=[dest]))
    assert not dest.exists()


def test_the_record_is_the_whole_literal_sidecar(tmp_path):
    dest = tmp_path / "reference"
    write_reference_photo(
        **_kw(
            tmp_path,
            license_="by (Sketchfab, someone)",
            source_url="https://www.inaturalist.org/photos/1",
            author="Zoë Ñandú",
            dest_dirs=[dest],
        )
    )
    assert json.loads((dest / "basil_ref.json").read_text(encoding="utf-8")) == {
        "subject": "Ocimum basilicum (whole plant)",
        "file": "basil_ref_clean.jpg",
        "source": "www.inaturalist.org",
        "source_url": "https://www.inaturalist.org/photos/1",
        "download_url": "https://example.com/basil.jpg",
        "license": "CC-BY-4.0",
        "author": "Zoë Ñandú",
        "attribution": "Basil plant by Zoë Ñandú, CC-BY-4.0",
        "title": "Basil plant",
        "note": "Owner-shot nursery photo.",
    }


def test_a_source_url_without_a_scheme_is_its_own_source(tmp_path):
    dest = tmp_path / "reference"
    write_reference_photo(**_kw(tmp_path, source_url="owner archive", dest_dirs=[dest]))
    assert json.loads((dest / "basil_ref.json").read_text())["source"] == "owner archive"


# --- the CLI ------------------------------------------------------------------------------------


def _argv(src: Path, *extra: str) -> list[str]:
    return [
        "add_reference_photo.py",
        "--taxon",
        "basil",
        "--image",
        str(src),
        "--author",
        "A. Author",
        "--license",
        "CC-BY-4.0",
        "--source-url",
        "https://example.com/basil",
        "--download-url",
        "https://example.com/basil.jpg",
        "--subject",
        "Ocimum basilicum",
        "--title",
        "Basil plant",
        *extra,
    ]


def test_main_writes_into_the_asset_reference_dir_and_says_what_is_next(
    tmp_path, monkeypatch, capsys
):
    from app import config

    src = tmp_path / "in.jpg"
    src.write_bytes(PHOTO)
    monkeypatch.setattr(config, "ASSET_DIR", tmp_path / "assets")
    monkeypatch.setattr(sys, "argv", _argv(src))
    assert arp.main() == 0
    ref = tmp_path / "assets" / "reference"
    assert (ref / "basil_ref_clean.jpg").read_bytes() == PHOTO
    meta = json.loads((ref / "basil_ref.json").read_text())
    assert meta["note"] == "Owner-supplied CC reference photo."
    assert meta["license"] == "CC-BY-4.0"
    assert capsys.readouterr().out == (
        f"wrote {ref / 'basil_ref_clean.jpg'} + sidecar. Next: point CROPS['basil'] at "
        "basil_ref_clean.jpg, then `python scripts/generate_api_recon.py --crop basil --force` "
        "+ score completeness.\n"
    )
    # A second run without --force is refused; with --force (and a note) it rewrites.
    monkeypatch.setattr(sys, "argv", _argv(src))
    with pytest.raises(FileExistsError):
        arp.main()
    monkeypatch.setattr(sys, "argv", _argv(src, "--force", "--note", "re-shot"))
    assert arp.main() == 0
    assert json.loads((ref / "basil_ref.json").read_text())["note"] == "re-shot"


def test_running_the_script_exits_with_mains_status(tmp_path, monkeypatch):
    import runpy

    from app import config

    src = tmp_path / "in.jpg"
    src.write_bytes(PHOTO)
    monkeypatch.setattr(config, "ASSET_DIR", tmp_path / "assets")
    monkeypatch.setattr(sys, "argv", _argv(src))
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(arp.__file__, run_name="__main__")
    assert exc.value.code == 0
    assert (tmp_path / "assets" / "reference" / "basil_ref.json").exists()
