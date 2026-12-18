"""Correctness of `app/storage.py` on edge keys, failed writes and both backends.

Each regression below was seen failing on the unfixed module, and each sits beside a positive
control for the valid path. The S3 backend is driven through a fake `boto3`/`botocore` put in
`sys.modules`: no network, and CI does not install boto3 at all.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.testclient import TestClient

from app import config, storage
from app.storage import LocalStorageBackend, content_type_for
from tests._fake_boto import ClientError as _ClientError
from tests._fake_boto import install

REPO = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- content_type_for


@pytest.mark.parametrize(
    "key",
    ["renders/glb", "reference/gallery/zea_mays/png", "json", "assets.v2/glb"],
)
def test_extensionless_key_is_octet_stream_not_typed_by_its_name(key):
    """A key whose last segment has no dot has no extension. The old `rsplit(".")` took the
    WHOLE key as the extension when there was no dot anywhere, so a file called `glb` was
    served as a glTF binary and one called `png` as an image."""
    assert content_type_for(key) == "application/octet-stream"


@pytest.mark.parametrize(
    "key,expected",
    [
        ("renders/12.png", "image/png"),
        ("assets.v2/a.GLB", "model/gltf-binary"),
        ("a.b.c/x.tar.json", "application/json"),
        ("dir.glb/readme", "application/octet-stream"),
    ],
)
def test_extension_is_read_from_the_last_segment(key, expected):
    """Positive control: a dot in a DIRECTORY name never types the file inside it."""
    assert content_type_for(key) == expected


# --------------------------------------------------------------------------- local key containment


def test_local_save_refuses_a_key_that_climbs_out_of_the_root(tmp_path):
    root = tmp_path / "assets"
    root.mkdir()
    st = LocalStorageBackend(root)
    with pytest.raises(ValueError, match=r"\.\./escaped\.glb"):
        st.save("../escaped.glb", b"x")
    assert not (tmp_path / "escaped.glb").exists()


def test_local_save_refuses_an_absolute_key(tmp_path):
    """`Path(root) / "/abs"` is `/abs`: the root is dropped entirely."""
    root = tmp_path / "assets"
    root.mkdir()
    target = tmp_path / "outside" / "abs.glb"
    st = LocalStorageBackend(root)
    with pytest.raises(ValueError):
        st.save(str(target), b"x")
    assert not target.exists()


def test_local_read_refuses_a_key_outside_the_root(tmp_path):
    root = tmp_path / "assets"
    root.mkdir()
    (tmp_path / "secret.txt").write_bytes(b"not an asset")
    st = LocalStorageBackend(root)
    with pytest.raises(ValueError):
        st.read("../secret.txt")
    with pytest.raises(ValueError):
        st.read(str(tmp_path / "secret.txt"))


def test_local_exists_and_size_do_not_see_files_outside_the_root(tmp_path):
    """The store holds nothing outside its root, so asking about such a key answers absent,
    exactly as the S3 backend does for a key it was never given. Absent, not raising: these are
    the guards every caller asks before a read, and several ask them in a loop over rows."""
    root = tmp_path / "assets"
    root.mkdir()
    (tmp_path / "secret.txt").write_bytes(b"not an asset")
    st = LocalStorageBackend(root)
    assert st.exists("../secret.txt") is False
    assert st.size("../secret.txt") is None
    assert st.exists(str(tmp_path / "secret.txt")) is False
    assert st.size(str(tmp_path / "secret.txt")) is None


def test_one_escaping_key_in_a_pass_over_rows_skips_only_that_row(tmp_path):
    """The exists()-then-read pattern callers run over many rows must lose the bad row only."""
    root = tmp_path / "assets"
    (root / "a").mkdir(parents=True)
    (root / "a" / "1.glb").write_bytes(b"one")
    (root / "a" / "2.glb").write_bytes(b"two")
    (tmp_path / "x.glb").write_bytes(b"outside")
    st = LocalStorageBackend(root)
    keys = ["a/1.glb", "../x.glb", "a/2.glb"]
    got = {k: st.read(k) for k in keys if st.exists(k)}
    assert got == {"a/1.glb": b"one", "a/2.glb": b"two"}


def test_local_keys_that_stay_inside_the_root_still_work(tmp_path):
    """Positive control: nested keys, a `./` lead, doubled slashes and unicode names."""
    st = LocalStorageBackend(tmp_path)
    st.save("a/b/c.glb", b"abc")
    assert st.read("a/b/c.glb") == b"abc"
    assert st.read("./a/b/c.glb") == b"abc"
    assert st.read("a//b/c.glb") == b"abc"
    assert st.exists("a/b/c.glb") is True
    assert st.size("a/b/c.glb") == 3
    st.save("gallery/café/ünï.jpg", b"\xff\xd8")
    assert st.read("gallery/café/ünï.jpg") == b"\xff\xd8"


@pytest.mark.parametrize("key", ["", ".", "a/..", "a/x/../b/c.glb", ".."])
def test_local_key_with_no_name_or_a_parent_segment_is_not_an_object(tmp_path, key):
    """`..` is refused wherever it sits, not resolved: `a/link/../b` means something else on
    disk than on paper once `link` is a symlink, and no key this app writes contains one."""
    st = LocalStorageBackend(tmp_path)
    assert st.exists(key) is False
    assert st.size(key) is None
    with pytest.raises(ValueError):
        st.save(key, b"x")
    with pytest.raises(ValueError):
        st.read(key)


# --------------------------------------------------------------------------- url_for escaping


def _served(st: LocalStorageBackend, key: str) -> tuple[int, bytes]:
    app = FastAPI()
    app.mount("/assets", StaticFiles(directory=str(st.root)), name="assets")
    r = TestClient(app).get(st.url_for(key))
    return r.status_code, r.content


@pytest.mark.parametrize("name", ["a#1.jpg", "what?.png", "100%.glb", "a b.glb", "ü.glb"])
def test_local_url_for_reaches_the_file_through_staticfiles(tmp_path, name):
    """`url_for` was an unescaped f-string, so a `#` cut the URL at a fragment, a `?` at a
    query and a literal `%` was decoded on the way in: each requested a different file."""
    st = LocalStorageBackend(tmp_path)
    key = f"reference/gallery/x/{name}"
    st.save(key, b"payload")
    assert _served(st, key) == (200, b"payload")


def test_local_url_for_plain_keys_are_unchanged(tmp_path):
    """Positive control: the common key shape keeps its exact URL."""
    st = LocalStorageBackend(tmp_path, url_prefix="/assets/")
    assert st.url_for("uploads/0a1b_c-d.v2.glb") == "/assets/uploads/0a1b_c-d.v2.glb"
    st.save("renders/7.png", b"png")
    assert _served(st, "renders/7.png") == (200, b"png")


# --------------------------------------------------------------------------- partial writes

_PARTIAL_WRITE = textwrap.dedent(
    """
    import resource, signal, sys
    sys.path.insert(0, sys.argv[1])
    from pathlib import Path
    from app.storage import LocalStorageBackend

    root = Path(sys.argv[2])
    st = LocalStorageBackend(root)
    st.save("gt/old.glb", b"o" * 100)          # a complete earlier version under the limit
    signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    resource.setrlimit(resource.RLIMIT_FSIZE, (4096, resource.RLIM_INFINITY))
    for key in ("gt/new.glb", "gt/old.glb"):
        try:
            st.save(key, b"x" * 100_000)
        except OSError as e:
            print(key, "failed", e.errno)
        else:
            print(key, "saved")
    """
)


@pytest.mark.skipif(sys.platform == "win32", reason="RLIMIT_FSIZE is POSIX")
def test_a_save_that_fails_midway_leaves_no_partial_object(tmp_path):
    """A write that dies part way (disk full, file-size limit) left a truncated blob AT THE
    KEY, which `exists()` then reported as present: `find_gt_glb` would serve a truncated GT
    mesh and never re-bake it. Replacing an older version also destroyed it. A real write
    limit, in a child process so the limit cannot touch the test runner."""
    root = tmp_path / "assets"
    out = subprocess.run(
        [sys.executable, "-c", _PARTIAL_WRITE, str(REPO), str(root)],
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    ).stdout
    assert "gt/new.glb failed" in out and "gt/old.glb failed" in out, out
    st = LocalStorageBackend(root)
    assert st.exists("gt/new.glb") is False
    assert st.read("gt/old.glb") == b"o" * 100
    assert sorted(p.name for p in (root / "gt").iterdir()) == ["old.glb"], "temp file leaked"


def test_save_replaces_an_existing_object_whole(tmp_path):
    """Positive control: an overwrite lands complete and leaves only the key behind."""
    st = LocalStorageBackend(tmp_path)
    st.save("m/a.glb", b"old-bytes-longer")
    st.save("m/a.glb", b"new")
    assert st.read("m/a.glb") == b"new"
    assert st.size("m/a.glb") == 3
    assert [p.name for p in (tmp_path / "m").iterdir()] == ["a.glb"]


def test_a_file_name_at_name_max_still_saves(tmp_path):
    """The temp name must not grow with the key's: a 255-byte name saved before the temp file."""
    name = "n" * 251 + ".glb"
    st = LocalStorageBackend(tmp_path)
    st.save(f"long/{name}", b"ok")
    assert st.read(f"long/{name}") == b"ok"
    assert [p.name for p in (tmp_path / "long").iterdir()] == [name]


def test_saved_file_honours_the_umask_like_a_plain_write(tmp_path):
    """A temp-file write must not narrow permissions: StaticFiles or a sidecar web server may
    run as another user. 0o666 under the umask, as `Path.write_bytes` gives."""
    old = os.umask(0o022)
    try:
        LocalStorageBackend(tmp_path).save("p/a.glb", b"x")
    finally:
        os.umask(old)
    assert (tmp_path / "p" / "a.glb").stat().st_mode & 0o777 == 0o644


def test_save_accepts_bytes_like_data(tmp_path):
    st = LocalStorageBackend(tmp_path)
    st.save("b/a.bin", bytearray(b"ba"))
    st.save("b/m.bin", memoryview(b"mv"))
    assert st.read("b/a.bin") == b"ba"
    assert st.read("b/m.bin") == b"mv"


# --------------------------------------------------------------------------- local size race


def test_local_size_is_none_when_the_file_vanishes_mid_call(tmp_path, monkeypatch):
    """`size` checked is_file() and then stat()ed: a delete in between (a concurrent re-import
    or cleanup) raised FileNotFoundError out of a call documented to answer None for absent."""
    st = LocalStorageBackend(tmp_path)
    st.save("r/a.glb", b"abc")
    target = tmp_path / "r" / "a.glb"
    real_is_file, real_stat = Path.is_file, Path.stat

    inside_check = []  # is_file() stats through Path.stat; that inner stat must see the file

    def vanish():
        if os.path.lexists(target):
            os.unlink(target)

    def is_file_then_vanish(self, *a, **k):
        inside_check.append(1)
        try:
            ok = real_is_file(self, *a, **k)
        finally:
            inside_check.pop()
        if self == target:
            vanish()
        return ok

    def stat_after_vanish(self, *a, **k):
        if self == target and not inside_check:
            vanish()
        return real_stat(self, *a, **k)

    monkeypatch.setattr(Path, "is_file", is_file_then_vanish)
    monkeypatch.setattr(Path, "stat", stat_after_vanish)
    assert st.size("r/a.glb") is None


def test_local_predicates_answer_absent_where_is_file_did(tmp_path):
    """Positive control for the single-stat `size`: a NUL in a key and a symlink loop read as
    absent, as they did through is_file(), and a key under a FILE is absent, not an error."""
    st = LocalStorageBackend(tmp_path)
    st.save("f.glb", b"abc")
    os.symlink(tmp_path / "loop", tmp_path / "loop")
    for key in ("a\x00b.glb", "loop", "f.glb/under"):
        assert st.exists(key) is False, key
        assert st.size(key) is None, key
    with pytest.raises(ValueError):
        st.save("a\x00b.glb", b"x")


def test_local_size_still_raises_on_a_permission_error(tmp_path, monkeypatch):
    """Absent is not a catch-all: an unreadable directory is a fault, not a missing object."""
    st = LocalStorageBackend(tmp_path)
    st.save("p/a.glb", b"abc")

    def denied(self, *a, **k):
        raise PermissionError(13, "Permission denied", str(self))

    monkeypatch.setattr(Path, "stat", denied)
    with pytest.raises(PermissionError):
        st.size("p/a.glb")


def test_local_size_of_a_directory_key_is_none(tmp_path):
    st = LocalStorageBackend(tmp_path)
    st.save("d/a.glb", b"abc")
    assert st.size("d") is None
    assert st.exists("d") is False
    assert st.size("d/a.glb") == 3


# --------------------------------------------------------------------------- S3 via a fake boto3


@pytest.fixture
def fake_boto(monkeypatch):
    return install(monkeypatch)


def test_s3_requires_a_bucket(fake_boto):
    with pytest.raises(ValueError, match="BIO3D_S3_BUCKET"):
        storage.S3StorageBackend("")
    assert fake_boto.made == []


def test_s3_roundtrip_with_prefix_and_content_type(fake_boto):
    st = storage.S3StorageBackend("bkt", prefix="/prod/", public_base_url="https://cdn.x/")
    assert st.remote is True and fake_boto.made == ["s3"]
    st.save("uploads/a.GLB", b"glb")
    assert fake_boto.client.objects == {
        ("bkt", "prod/uploads/a.GLB"): (b"glb", "model/gltf-binary")
    }
    assert st.read("uploads/a.GLB") == b"glb"
    assert st.exists("uploads/a.GLB") is True
    assert st.size("uploads/a.GLB") == 3
    assert st.exists("uploads/b.glb") is False
    assert st.size("uploads/b.glb") is None
    assert st.url_for("uploads/a.GLB") == "https://cdn.x/prod/uploads/a.GLB"


def test_s3_without_prefix_uses_the_key_as_given(fake_boto):
    st = storage.S3StorageBackend("bkt")
    st.save("x.json", b"{}")
    assert ("bkt", "x.json") in fake_boto.client.objects
    assert fake_boto.client.objects[("bkt", "x.json")][1] == "application/json"


def test_s3_public_url_escapes_the_key(fake_boto):
    """Same fault as the local URL: a `#` or `?` in a key cut the CDN URL short."""
    st = storage.S3StorageBackend("bkt", prefix="p", public_base_url="https://cdn.x")
    assert st.url_for("g/a#1 b?.jpg") == "https://cdn.x/p/g/a%231%20b%3F.jpg"
    assert st.url_for("g/plain-1.jpg") == "https://cdn.x/p/g/plain-1.jpg"


def test_s3_without_public_base_presigns_the_raw_key(fake_boto):
    """boto3 encodes the key itself, so the presign call must get it unescaped."""
    st = storage.S3StorageBackend("bkt", prefix="p", presign_ttl=60)
    assert st.url_for("g/a#1.jpg") == "https://signed.example/bkt/p/g/a#1.jpg?ttl=60"
    assert fake_boto.client.calls[-1] == (
        "presign",
        "get_object",
        {"Bucket": "bkt", "Key": "p/g/a#1.jpg"},
        60,
    )


@pytest.mark.parametrize("code", ["404", "NoSuchKey", "NotFound"])
def test_s3_not_found_codes_read_as_absent(fake_boto, code):
    fake_boto.client.head_error = code
    st = storage.S3StorageBackend("bkt")
    assert st.exists("a.glb") is False
    assert st.size("a.glb") is None


@pytest.mark.parametrize("code", ["403", "AccessDenied", "500", "SlowDown", ""])
def test_s3_other_head_errors_raise_rather_than_read_as_absent(fake_boto, code):
    fake_boto.client.head_error = code
    st = storage.S3StorageBackend("bkt")
    with pytest.raises(_ClientError):
        st.exists("a.glb")
    with pytest.raises(_ClientError):
        st.size("a.glb")


def test_s3_read_of_a_missing_key_raises(fake_boto):
    st = storage.S3StorageBackend("bkt")
    with pytest.raises(_ClientError):
        st.read("missing.glb")


# --------------------------------------------------------------------------- selection


def test_get_storage_selects_s3_from_config(fake_boto, monkeypatch):
    monkeypatch.setattr(config, "STORAGE_BACKEND", "s3")
    monkeypatch.setattr(config, "S3_BUCKET", "bkt")
    monkeypatch.setattr(config, "S3_PREFIX", "pre")
    monkeypatch.setattr(config, "S3_PUBLIC_BASE_URL", "")
    monkeypatch.setattr(config, "S3_PRESIGN_TTL", 120)
    storage.get_storage.cache_clear()
    try:
        st = storage.get_storage()
        assert isinstance(st, storage.S3StorageBackend)
        assert (st.bucket, st.prefix, st.public_base_url, st.presign_ttl) == ("bkt", "pre", "", 120)
        assert storage.get_storage() is st
    finally:
        storage.get_storage.cache_clear()


def test_get_storage_defaults_to_local_under_asset_dir():
    storage.get_storage.cache_clear()
    try:
        st = storage.get_storage()
        assert isinstance(st, LocalStorageBackend)
        assert st.root == Path(config.ASSET_DIR)
    finally:
        storage.get_storage.cache_clear()


# --------------------------------------------------------------------------- base-class default


class _DictStore(storage.StorageBackend):
    def __init__(self):
        self.d: dict[str, bytes] = {}

    def save(self, rel_path, data):
        self.d[rel_path] = bytes(data)

    def url_for(self, rel_path):
        return rel_path

    def read(self, rel_path):
        return self.d[rel_path]

    def exists(self, rel_path):
        return rel_path in self.d


def test_base_size_default_reads_length_or_none():
    s = _DictStore()
    s.save("a", b"12345")
    assert s.size("a") == 5
    assert s.size("b") is None
    assert s.remote is False
