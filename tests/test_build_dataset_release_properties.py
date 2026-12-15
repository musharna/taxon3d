"""Hypothesis properties of scripts/build_dataset_release.py.

The invariants the module promises:

* a version is one path component on one line, and every member of the tarball sits under it;
* the leak gate refuses a text file holding an internal path anywhere in the tree, in the form a
  JSON writer stores it, and passes a tree that holds none;
* an allowlist flag parses to stripped, non-empty entries in the order given.

No database, network or subprocess: the export and the vote query are fakes (see
tests/test_build_dataset_release_review.py). Derandomized, bounded, no example database, as in
tests/test_property_fuzz.py.
"""

from __future__ import annotations

import argparse
import json
import os
import tarfile
import tempfile
from pathlib import Path

import pytest
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

from app import config
import scripts.build_dataset_release as bdr
from tests.test_build_dataset_release_review import _fake_export

HOME = "/home/builder"
GT_DIR = "/srv/agrigen/gt_bundle_prod"


def _settings(n: int):
    return settings(
        max_examples=n,
        derandomize=True,
        database=None,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
    )


# Printable text with no surrogates (a filesystem cannot encode them), kept short enough that
# "<version>.tar.gz" and its temporary name fit in one 255-byte path component.
_chars = st.characters(blacklist_categories=("Cs", "Cc"))
valid_versions = st.text(
    alphabet=st.characters(blacklist_categories=("Cs", "Cc"), blacklist_characters="/\\"),
    min_size=1,
    max_size=24,
).filter(lambda v: v not in {".", ".."})
bad_versions = st.one_of(
    st.sampled_from(["", ".", ".."]),
    st.tuples(
        st.text(_chars, max_size=8),
        st.sampled_from("/\\\n\r\t\x00\x7f"),
        st.text(_chars, max_size=8),
    ).map("".join),
)


@pytest.fixture
def patched(monkeypatch):
    calls: list = []
    monkeypatch.setattr(bdr, "export_bundle", _fake_export(calls))
    monkeypatch.setattr(
        bdr.dataset, "build_preference_records", lambda db, comparison_ids: {"votes": []}
    )
    monkeypatch.setenv("HOME", HOME)
    monkeypatch.setattr(config, "GT_BUNDLE_DIR", Path(GT_DIR))
    return calls


def _build(out: Path, version: str) -> dict:
    return bdr.build_release(
        None, None, version=version, task_titles=["t"], generator_slugs=["g"], out_dir=out
    )


@_settings(40)
@given(version=valid_versions)
def test_every_tarball_member_sits_under_the_version(patched, version):
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "releases" / "out"
        summary = _build(out, version)
        tarball = Path(d) / "releases" / f"{version}.tar.gz"
        assert summary["tarball"] == str(tarball)
        assert sorted(os.listdir(Path(d) / "releases")) == sorted(["out", tarball.name])
        assert (out / "VERSION").read_text(encoding="utf-8").split("\n")[:2] == [
            version,
            f"sha256:{summary['sha256']}",
        ]
        with tarfile.open(tarball) as tf:
            members = tf.getmembers()
        assert all(m.name == version or m.name.startswith(version + "/") for m in members)
        assert all((m.uname, m.gname) == ("", "") for m in members)


@_settings(150)
@given(version=bad_versions)
def test_a_bad_version_is_refused_before_the_export(patched, version):
    with pytest.raises(ValueError, match="version"):
        bdr._release_version(version)
    with tempfile.TemporaryDirectory() as d:
        with pytest.raises(ValueError, match="version"):
            _build(Path(d) / "out", version)
        assert os.listdir(d) == []
    assert patched == []


# --- the leak gate ---------------------------------------------------------------------------

_segment = st.text(
    alphabet=st.characters(whitelist_categories=("Ll", "Nd"), max_codepoint=0x7F),
    min_size=1,
    max_size=6,
)
_dirs = st.lists(st.one_of(_segment, st.sampled_from(["assets", "gt", "bundle"])), max_size=3)
_text_suffix = st.sampled_from([".json", ".md", ".txt", ".JSON", ".Md"])
_homes = st.sampled_from([HOME, "/home/jösé", "/Users/Zoë Smith", "/home/山田"])
_payload = st.text(_chars, max_size=60)


def _write(root: Path, parts: list[str], name: str, data: bytes) -> Path:
    p = root.joinpath(*parts, name)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return p


@_settings(200)
@given(
    home=_homes,
    dirs=_dirs,
    stem=_segment,
    suffix=_text_suffix,
    before=_payload,
    after=_payload,
    as_json=st.booleans(),
)
def test_an_internal_path_in_any_text_file_is_refused(
    monkeypatch, home, dirs, stem, suffix, before, after, as_json
):
    monkeypatch.setenv("HOME", home)
    monkeypatch.setattr(config, "GT_BUNDLE_DIR", Path(GT_DIR))
    leaked = before + home + "/x" + after
    data = (json.dumps({"p": leaked}) if as_json else leaked).encode("utf-8")
    with tempfile.TemporaryDirectory() as d:
        _write(Path(d), dirs, stem + suffix, data)
        with pytest.raises(RuntimeError, match="leaks"):
            bdr._assert_no_leak(Path(d))


@_settings(200)
@given(
    home=_homes,
    files=st.lists(st.tuples(_dirs, _segment, _text_suffix, _payload, st.booleans()), max_size=4),
)
def test_a_tree_without_internal_paths_passes(monkeypatch, home, files):
    monkeypatch.setenv("HOME", home)
    monkeypatch.setattr(config, "GT_BUNDLE_DIR", Path(GT_DIR))
    needles = bdr._leak_needles()
    with tempfile.TemporaryDirectory() as d:
        for i, (dirs, stem, suffix, payload, as_json) in enumerate(files):
            data = json.dumps({"p": payload}) if as_json else payload
            assume(not any(n in data for n in needles))
            # A file and a directory can't share a name; the index keeps every file distinct.
            _write(Path(d), dirs, f"{stem}{i}{suffix}", data.encode("utf-8"))
        bdr._assert_no_leak(Path(d))


@_settings(100)
@given(dirs=_dirs, stem=_segment, suffix=st.sampled_from([".npy", ".NPY", ".nPy"]))
def test_raw_gt_anywhere_is_refused(monkeypatch, dirs, stem, suffix):
    monkeypatch.setenv("HOME", HOME)
    with tempfile.TemporaryDirectory() as d:
        _write(Path(d), dirs, stem + suffix, b"\x93NUMPY")
        with pytest.raises(RuntimeError, match=r"\.npy"):
            bdr._assert_no_leak(Path(d))


# --- allowlist flags -------------------------------------------------------------------------


@_settings(300)
@given(raw=st.text(st.characters(blacklist_categories=("Cs",)), max_size=60))
def test_an_allowlist_flag_parses_to_stripped_entries_in_order(raw):
    expected = [s.strip() for s in raw.split(",") if s.strip()]
    if not expected:
        with pytest.raises(argparse.ArgumentTypeError):
            bdr._csv_list(raw)
        return
    got = bdr._csv_list(raw)
    assert got == expected
    assert all(s and s == s.strip() and "," not in s for s in got)
    assert bdr._csv_list(",".join(got)) == got  # a parsed list round-trips
