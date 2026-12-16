"""Regression tests from the 2026-12-15 correctness review of scripts/build_dataset_release.py.

Each test was seen failing on the unfixed module; each sits beside a positive control showing the
valid path still works. No database, network or subprocess beyond a local Python interpreter:
`export_bundle` and `build_preference_records` are replaced by fakes that write a minimal bundle,
so these tests pin what THIS module does with the bundle it is handed.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tarfile
import textwrap
from pathlib import Path

import pytest

from app import config
import scripts.build_dataset_release as bdr

HOME = "/home/builder"
GT_DIR = "/srv/agrigen/gt_bundle_prod"


def _fake_export(calls: list | None = None, *, attribution: str = "Taxon3D", extra=None):
    """A stand-in for export_public.export_bundle that writes the files a real bundle has."""

    def fake(db, storage, *, task_titles, generator_slugs, out_dir, posture):
        if calls is not None:
            calls.append(
                dict(task_titles=task_titles, generator_slugs=generator_slugs, out_dir=out_dir)
            )
        out = Path(out_dir)
        (out / "assets").mkdir(parents=True, exist_ok=True)
        (out / "gt").mkdir(parents=True, exist_ok=True)
        rows = {
            "task": [{"id": 1, "title": "maize-a"}],
            "model_output": [
                {
                    "id": 1,
                    "license": "CC-BY-4.0",
                    "attribution": attribution,
                    "source": "bio3d-arena",
                    "asset_path": "a.glb",
                }
            ],
            "comparison": [{"id": 7}],
        }
        raw = json.dumps(rows, sort_keys=True).encode()
        (out / "rows.json").write_bytes(raw)
        (out / "assets" / "a.glb").write_bytes(b"glTF\x02\x00\x00\x00binary")
        for rel, data in (extra or {}).items():
            p = out / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
        manifest = {
            "sha256": hashlib.sha256(raw).hexdigest(),
            "n_outputs": 1,
            "counts": {"task": 1, "generator": 1, "model_output": 1, "metric": 0},
        }
        (out / "manifest.json").write_text(json.dumps(manifest))
        return manifest

    return fake


@pytest.fixture
def fakes(monkeypatch):
    """Patch the export and the vote query; pin the leak-check needles to known values."""
    calls: list = []
    monkeypatch.setattr(bdr, "export_bundle", _fake_export(calls))
    monkeypatch.setattr(
        bdr.dataset,
        "build_preference_records",
        lambda db, comparison_ids: {"n_votes": 0, "votes": [], "ids": sorted(comparison_ids)},
    )
    monkeypatch.setenv("HOME", HOME)
    monkeypatch.setattr(config, "GT_BUNDLE_DIR", Path(GT_DIR))
    return calls


def _build(out: Path, version: str = "2026.12-v1") -> dict:
    return bdr.build_release(
        None,
        None,
        version=version,
        task_titles=["maize-a"],
        generator_slugs=["lpy"],
        out_dir=out,
    )


# --- the version is a single path component ---------------------------------------------------


@pytest.mark.parametrize(
    "version",
    [
        "../escape",  # tarball written one level above the releases dir
        "a/b",  # tarball path in a directory that does not exist, after the whole export ran
        "a\\b",  # a separator on the platform the tarball is extracted on
        "",  # ".tar.gz", a hidden file, with no top-level directory in the archive
        ".",
        "..",
        "v1\nsha256:forged",  # VERSION is "<version>\nsha256:<hash>": a newline forges the hash
        "v1\x00",
    ],
)
def test_a_version_that_is_not_one_path_component_is_refused_before_any_work(
    fakes, tmp_path, version
):
    out = tmp_path / "releases" / "out"
    with pytest.raises(ValueError, match="version"):
        _build(out, version)
    assert fakes == []  # refused before the export ran
    assert not out.exists()
    assert not list(tmp_path.rglob("*.tar.gz"))


@pytest.mark.parametrize("version", ["2026.12-v1", "v1 rc", "v1.0+build.5", "räkning-1"])
def test_a_one_component_version_still_builds_its_tarball_beside_out(fakes, tmp_path, version):
    out = tmp_path / "releases" / "out"
    summary = _build(out, version)
    tarball = tmp_path / "releases" / f"{version}.tar.gz"
    assert summary["tarball"] == str(tarball) and tarball.is_file()
    assert (out / "VERSION").read_text(encoding="utf-8").split("\n")[0] == version
    with tarfile.open(tarball) as tf:
        names = tf.getnames()
    assert names and all(n == version or n.startswith(version + "/") for n in names)
    assert f"{version}/bundle/rows.json" in names


# --- the tarball ----------------------------------------------------------------------------


def test_a_tarball_that_fails_partway_leaves_no_partial_release(fakes, tmp_path, monkeypatch):
    def boom(self, *a, **k):
        raise OSError("No space left on device")

    monkeypatch.setattr(tarfile.TarFile, "add", boom)
    out = tmp_path / "releases" / "out"
    with pytest.raises(OSError, match="No space"):
        _build(out)
    # A truncated .tar.gz named like a release is worse than none: it looks finished.
    assert sorted(p.name for p in (tmp_path / "releases").iterdir()) == ["out"]


def test_a_failed_rebuild_keeps_the_previous_tarball_whole(fakes, tmp_path, monkeypatch):
    out = tmp_path / "releases" / "out"
    _build(out)
    tarball = tmp_path / "releases" / "2026.12-v1.tar.gz"
    before = tarball.read_bytes()

    def boom(self, *a, **k):
        raise OSError("No space left on device")

    monkeypatch.setattr(tarfile.TarFile, "add", boom)
    with pytest.raises(OSError):
        _build(out)
    assert tarball.read_bytes() == before
    with tarfile.open(tarball) as tf:
        assert "2026.12-v1/VERSION" in tf.getnames()


def test_tar_members_do_not_carry_the_builders_account(fakes, tmp_path):
    """The leak gate refuses the builder's home path in the text files; the tar headers carried
    the same login name (and uid) in every member's owner fields."""
    out = tmp_path / "releases" / "out"
    summary = _build(out)
    with tarfile.open(summary["tarball"]) as tf:
        members = tf.getmembers()
    assert members
    assert {(m.uname, m.gname, m.uid, m.gid) for m in members} == {("", "", 0, 0)}
    # Positive control: the content itself is untouched.
    with tarfile.open(summary["tarball"]) as tf:
        got = tf.extractfile("2026.12-v1/bundle/rows.json").read()
    assert got == (out / "bundle" / "rows.json").read_bytes()


# --- the leak gate ---------------------------------------------------------------------------


def _tree(root: Path, files: dict[str, bytes]) -> Path:
    for rel, data in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    return root


def test_a_non_ascii_home_is_found_in_json_that_escaped_it(tmp_path, monkeypatch):
    home = "/home/jösé"
    monkeypatch.setenv("HOME", home)
    monkeypatch.setattr(config, "GT_BUNDLE_DIR", Path(GT_DIR))
    # json.dumps (ensure_ascii, the default every writer here uses) stores "/home/jösé".
    raw = json.dumps({"asset": f"{home}/scan.ply"}).encode()
    assert home.encode() not in raw
    root = _tree(tmp_path / "r", {"bundle/rows.json": raw})
    with pytest.raises(RuntimeError, match="leaks"):
        bdr._assert_no_leak(root)


def test_a_non_ascii_home_written_raw_is_still_found(tmp_path, monkeypatch):
    home = "/home/jösé"
    monkeypatch.setenv("HOME", home)
    monkeypatch.setattr(config, "GT_BUNDLE_DIR", Path(GT_DIR))
    root = _tree(tmp_path / "r", {"DATASHEET.md": f"built in {home}/x\n".encode()})
    with pytest.raises(RuntimeError, match="leaks"):
        bdr._assert_no_leak(root)


def test_a_text_manifest_under_assets_is_scanned(tmp_path, monkeypatch):
    """The gallery manifests ship as JSON under bundle/assets/reference/gallery/<slug>/; the
    assets/ skip is for binary blobs, and treated them as one."""
    monkeypatch.setenv("HOME", HOME)
    monkeypatch.setattr(config, "GT_BUNDLE_DIR", Path(GT_DIR))
    manifest = json.dumps([{"file": "1.jpg", "local": f"{HOME}/gallery/1.jpg"}]).encode()
    root = _tree(
        tmp_path / "r",
        {"bundle/assets/reference/gallery/zea-mays/manifest.json": manifest},
    )
    with pytest.raises(RuntimeError, match="manifest.json"):
        bdr._assert_no_leak(root)


def test_binary_blobs_under_assets_and_gt_are_still_not_text_scanned(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", HOME)
    monkeypatch.setattr(config, "GT_BUNDLE_DIR", Path(GT_DIR))
    blob = b"glTF\x02\x00" + HOME.encode() + b"\x00\xff"
    root = _tree(
        tmp_path / "r",
        {
            "bundle/assets/a.glb": blob,
            "bundle/assets/keyed-by-hash": blob,  # extensionless storage key
            "bundle/gt/zea-mays.glb": blob,
            "bundle/assets/reference/gallery/zea-mays/manifest.json": b'[{"file": "1.jpg"}]',
            "bundle/rows.json": b'{"model_output": []}',
        },
    )
    bdr._assert_no_leak(root)


def test_a_home_at_the_filesystem_root_is_not_a_needle(tmp_path, monkeypatch):
    """HOME=/ (a container run as a uid with no passwd entry) made "/" a needle, so every release
    whose rows hold a path at all was refused as a leak."""
    monkeypatch.setenv("HOME", "/")
    monkeypatch.setattr(config, "GT_BUNDLE_DIR", Path(GT_DIR))
    root = _tree(tmp_path / "r", {"bundle/rows.json": b'{"asset_path": "maize/a.glb"}'})
    bdr._assert_no_leak(root)
    # Positive control: the GT bundle dir is still a needle with HOME=/.
    (root / "DATASHEET.md").write_text(f"see {GT_DIR}/maize.npy\n")
    with pytest.raises(RuntimeError, match="leaks"):
        bdr._assert_no_leak(root)


@pytest.mark.parametrize("name", ["bundle/gt/maize.NPY", "bundle/assets/x.Npy"])
def test_raw_gt_is_refused_whatever_the_suffix_case(tmp_path, monkeypatch, name):
    monkeypatch.setenv("HOME", HOME)
    root = _tree(tmp_path / "r", {name: b"\x93NUMPY"})
    with pytest.raises(RuntimeError, match=r"\.npy"):
        bdr._assert_no_leak(root)


def test_an_upper_case_text_suffix_is_scanned(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", HOME)
    monkeypatch.setattr(config, "GT_BUNDLE_DIR", Path(GT_DIR))
    root = _tree(tmp_path / "r", {"NOTES.JSON": json.dumps({"p": f"{HOME}/x"}).encode()})
    with pytest.raises(RuntimeError, match="NOTES.JSON"):
        bdr._assert_no_leak(root)


def test_a_clean_release_passes_the_leak_gate(fakes, tmp_path):
    out = tmp_path / "releases" / "out"
    summary = _build(out)
    assert summary["n_outputs"] == 1
    prefs = json.loads((out / "preference_records.json").read_text(encoding="utf-8"))
    assert prefs["ids"] == [7]  # scoped to the bundle's own comparisons


def test_a_release_that_leaks_writes_no_tarball(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", HOME)
    monkeypatch.setattr(config, "GT_BUNDLE_DIR", Path(GT_DIR))
    monkeypatch.setattr(
        bdr, "export_bundle", _fake_export(extra={"notes.txt": f"{HOME}/x".encode()})
    )
    monkeypatch.setattr(
        bdr.dataset, "build_preference_records", lambda db, comparison_ids: {"votes": []}
    )
    out = tmp_path / "releases" / "out"
    with pytest.raises(RuntimeError, match="notes.txt"):
        _build(out)
    assert not list((tmp_path / "releases").glob("*.tar.gz*"))


# --- text encoding ---------------------------------------------------------------------------

_DRIVER = textwrap.dedent(
    """
    import json, sys
    from pathlib import Path
    sys.path.insert(0, sys.argv[1])
    sys.path.insert(0, sys.argv[2])
    import scripts.build_dataset_release as bdr
    from test_build_dataset_release_review import _fake_export
    bdr.export_bundle = _fake_export(attribution="M\\u00fcller & \\u5c71\\u7530 (CC)")
    bdr.dataset.build_preference_records = lambda db, comparison_ids: {"votes": []}
    bdr.build_release(None, None, version="v1", task_titles=["t"], generator_slugs=["g"],
                      out_dir=Path(sys.argv[3]))
    """
)


@pytest.mark.parametrize("locale_env", [{"LC_ALL": "C", "PYTHONUTF8": "0"}, {"PYTHONUTF8": "1"}])
def test_release_text_files_are_utf8_under_any_locale(tmp_path, locale_env):
    """LICENSE and DATASHEET.md always hold an em dash, and LICENSE repeats each asset's
    attribution; they were written in the locale's encoding, so an ASCII or Latin-1 locale
    crashed the build (or wrote a file no UTF-8 reader could open)."""
    root = Path(__file__).resolve().parent.parent
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("LC_", "LANG", "PYTHONUTF8", "PYTHONIOENCODING"))
    }
    env.update(locale_env, PYTHONCOERCECLOCALE="0", HOME=HOME, BIO3D_DATA_DIR=str(tmp_path))
    out = tmp_path / "rel" / "v1"
    driver = tmp_path / "driver.py"
    driver.write_text(_DRIVER, encoding="ascii")  # an ASCII-locale interpreter must parse it
    r = subprocess.run(
        [sys.executable, str(driver), str(root), str(root / "tests"), str(out)],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
    )
    assert r.returncode == 0, r.stderr[-2000:]
    lic = (out / "LICENSE").read_bytes().decode("utf-8")
    assert "Taxon3D — Benchmark" in lic and "Müller & 山田 (CC)" in lic
    assert "—" in (out / "DATASHEET.md").read_bytes().decode("utf-8")


# --- the command line ------------------------------------------------------------------------


class _DB:
    closed = False

    def close(self):
        self.closed = True


@pytest.fixture
def cli(monkeypatch, tmp_path):
    db = _DB()
    seen: dict = {}

    def fake_build(db_, storage, **kw):
        seen.update(kw)
        if kw["version"] == "explode":
            raise RuntimeError("export failed")
        return {"version": kw["version"], "sha256": "ab", "n_outputs": 0, "tarball": "x"}

    monkeypatch.setattr(bdr, "SessionLocal", lambda: db)
    monkeypatch.setattr(bdr, "get_storage", lambda: object())
    monkeypatch.setattr(bdr, "build_release", fake_build)
    monkeypatch.setattr(config, "DATABASE_URL", f"sqlite:///{tmp_path}/test.db")

    def run(*argv):
        argv = [*argv, "--out", str(tmp_path / "rel" / "out"), "--apply"]
        monkeypatch.setattr(sys, "argv", ["build_dataset_release", *argv])
        return bdr.main()

    return db, seen, run


def test_list_flags_ignore_spaces_and_empty_entries(cli, capsys):
    db, seen, run = cli
    rc = run("--version", "v1", "--tasks", "maize-a, wheat-x,", "--generators", " lpy , dgen")
    assert rc == 0
    # " wheat-x" matched no task title, so the release silently left that task out.
    assert seen["task_titles"] == ["maize-a", "wheat-x"]
    assert seen["generator_slugs"] == ["lpy", "dgen"]
    assert json.loads(capsys.readouterr().out.split("purpose:", 1)[1].split("\n", 1)[1]) == {
        "version": "v1",
        "sha256": "ab",
        "n_outputs": 0,
        "tarball": "x",
    }
    assert db.closed


@pytest.mark.parametrize("flag", ["--tasks", "--generators"])
@pytest.mark.parametrize("value", ["", ",", " , "])
def test_an_empty_allowlist_is_a_usage_error_not_an_empty_release(cli, flag, value):
    db, seen, run = cli
    argv = {"--version": "v1", "--tasks": "maize-a", "--generators": "lpy", flag: value}
    with pytest.raises(SystemExit) as e:
        run(*[x for kv in argv.items() for x in kv])
    assert e.value.code == 2
    assert seen == {}


def test_the_session_is_closed_when_the_build_fails(cli):
    db, seen, run = cli
    with pytest.raises(RuntimeError, match="export failed"):
        run("--version", "explode", "--tasks", "t", "--generators", "g")
    assert db.closed
