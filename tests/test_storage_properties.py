"""Property tests for `app/storage.py`'s invariants, over generated keys and bytes.

Derandomized like `tests/test_property_fuzz.py`, so a failure reproduces on every run. Each
property states something every caller leans on:

- a saved object reads back byte-for-byte, and its size and presence agree with it;
- whatever text a key holds, the local backend never touches a file outside its root;
- `url_for` names exactly the key it was given, once the browser has decoded it;
- `content_type_for` never raises and reads only the last segment's extension;
- the local and S3 backends answer the same for the same keys.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from app import storage
from app.storage import _CONTENT_TYPES, LocalStorageBackend, content_type_for
from tests._fake_boto import install

PROPS = settings(
    max_examples=150,
    derandomize=True,
    database=None,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
)

# One path segment a filesystem can hold: no '/', no NUL, no lone surrogate (which cannot be
# encoded to a filename), not '.' or '..', and short enough for NAME_MAX with the temp suffix.
_SEG = (
    st.text(
        alphabet=st.characters(blacklist_categories=("Cs",), blacklist_characters="/\x00"),
        min_size=1,
        max_size=40,
    )
    .filter(lambda s: s not in (".", ".."))
    .filter(lambda s: len(s.encode()) <= 120)
)
_KEY = st.lists(_SEG, min_size=1, max_size=4).map("/".join)
# Anything at all a caller might pass as a key, hostile or malformed.
_ANY_KEY = st.one_of(
    st.text(alphabet=st.characters(blacklist_categories=("Cs",), blacklist_characters="\x00")),
    # The characters a URL or a path gives meaning to, densely enough to meet each other.
    st.text(alphabet="a/.#?%+;=&2F0 ", max_size=12),
    st.lists(st.sampled_from(["..", ".", "", "a", "b.glb", "/", "~"]), max_size=6).map("/".join),
    st.lists(st.sampled_from(["..", "a", "b.glb"]), min_size=1, max_size=4).map(
        lambda p: "/" + "/".join(p)
    ),
)
_TYPES = set(_CONTENT_TYPES.values()) | {"application/octet-stream"}


def _files(top: Path) -> set[str]:
    return {str(Path(d, f).relative_to(top)) for d, _, fs in os.walk(top) for f in fs}


# --------------------------------------------------------------------------- local backend


@PROPS
@given(writes=st.lists(st.tuples(_KEY, st.binary(max_size=2048)), min_size=1, max_size=6))
def test_local_last_write_wins_and_reads_back_exactly(writes):
    with tempfile.TemporaryDirectory() as d:
        s = LocalStorageBackend(Path(d))
        expected: dict[str, bytes] = {}
        for key, data in writes:
            norm = "/".join(p for p in key.split("/") if p not in ("", "."))
            # A key whose prefix is already a file cannot also be a directory; skip that pair.
            if any(k.startswith(norm + "/") or norm.startswith(k + "/") for k in expected):
                continue
            s.save(key, data)
            expected[norm] = data
        for key, data in expected.items():
            assert s.read(key) == data
            assert s.exists(key) is True
            assert s.size(key) == len(data)
        assert _files(Path(d)) == set(expected), "a temp file or stray object was left behind"


@PROPS
@given(key=_ANY_KEY, data=st.binary(max_size=64))
def test_local_never_touches_a_file_outside_its_root(key, data):
    with tempfile.TemporaryDirectory() as d:
        top = Path(d)
        root = top / "r" / "root"
        root.mkdir(parents=True)
        (top / "r" / "outside.glb").write_bytes(b"outside")
        s = LocalStorageBackend(root)
        before = _files(top)
        try:
            s.save(key, data)
        except ValueError:
            pass
        except OSError:
            pass  # a name the filesystem itself refuses (too long, a file used as a dir)
        added = _files(top) - before
        assert all(Path(top, f).is_relative_to(root) for f in added), added
        assert (top / "r" / "outside.glb").read_bytes() == b"outside"
        # Presence and size never report the file sitting just outside the root.
        if s.exists(key):
            assert s._path(key) is not None and s._path(key).is_relative_to(root)
            assert s.size(key) == len(s.read(key))
        else:
            assert s.size(key) is None


@PROPS
@given(key=_ANY_KEY)
def test_local_predicates_are_total(key):
    """exists() and size() answer for any key; they are the guard callers run before read()."""
    s = LocalStorageBackend(Path(tempfile.gettempdir()) / "taxon3d-storage-prop-empty")
    assert s.exists(key) in (True, False)
    assert s.size(key) is None or s.size(key) >= 0


# --------------------------------------------------------------------------- url_for


@PROPS
@given(key=_ANY_KEY, prefix=st.sampled_from(["/assets", "/assets/", "", "/x/y"]))
def test_local_url_for_decodes_back_to_the_key(key, prefix):
    url = LocalStorageBackend(Path("/nonexistent"), url_prefix=prefix).url_for(key)
    parts = urlsplit(url)
    assert parts.query == "" and parts.fragment == ""
    base = prefix.rstrip("/") + "/"
    assert url.startswith(base)
    assert unquote(url[len(base) :]) == key


@PROPS
@given(key=_KEY, prefix=st.sampled_from(["", "p", "/p/q/"]))
def test_s3_public_url_decodes_back_to_the_object_key(key, prefix):
    with pytest.MonkeyPatch.context() as mp:
        install(mp)
        s = storage.S3StorageBackend("b", prefix=prefix, public_base_url="https://cdn.example/")
        url = s.url_for(key)
    parts = urlsplit(url)
    assert (parts.scheme, parts.netloc, parts.query, parts.fragment) == (
        "https",
        "cdn.example",
        "",
        "",
    )
    assert unquote(parts.path) == "/" + s._key(key)


# --------------------------------------------------------------------------- content_type_for


@PROPS
@given(key=_ANY_KEY)
def test_content_type_is_total_and_from_the_known_set(key):
    assert content_type_for(key) in _TYPES


@PROPS
@given(dirs=st.lists(_SEG, max_size=3), name=_SEG)
def test_content_type_reads_only_the_last_segment(dirs, name):
    assert content_type_for("/".join([*dirs, name])) == content_type_for(name)


@PROPS
@given(stem=_SEG, ext=st.sampled_from(sorted(_CONTENT_TYPES)))
def test_content_type_is_case_insensitive_on_known_extensions(stem, ext):
    want = _CONTENT_TYPES[ext]
    for e in (ext, ext.upper(), ext.capitalize()):
        assert content_type_for(f"{stem}.{e}") == want


# --------------------------------------------------------------------------- backend parity


@PROPS
@given(
    writes=st.dictionaries(
        st.lists(st.from_regex(r"[a-z0-9_]{1,8}", fullmatch=True), min_size=1, max_size=2).map(
            lambda p: "/".join(p) + ".glb"
        ),
        st.binary(max_size=256),
        max_size=5,
    ),
    probes=st.lists(_KEY, max_size=4),
)
def test_local_and_s3_agree_on_reads_presence_and_size(writes, probes):
    with tempfile.TemporaryDirectory() as d, pytest.MonkeyPatch.context() as mp:
        install(mp)
        local = LocalStorageBackend(Path(d))
        s3 = storage.S3StorageBackend("b", prefix="p")
        for key, data in writes.items():
            local.save(key, data)
            s3.save(key, data)
        for key in [*writes, *probes]:
            assert local.exists(key) == s3.exists(key), key
            assert local.size(key) == s3.size(key), key
            if local.exists(key):
                assert local.read(key) == s3.read(key)
