"""Asset storage abstraction — decouples 3D blobs from the app server.

Local filesystem (default, served by StaticFiles) or S3-compatible object storage
(production scale: assets live in a bucket, optionally fronted by a CDN). Selecting
a backend is a config switch; the ingestion/serving code never changes.
"""

from __future__ import annotations

import abc
import errno
import functools
import os
import stat
import uuid
from pathlib import Path, PurePosixPath
from urllib.parse import quote

from . import config

_CONTENT_TYPES = {
    "glb": "model/gltf-binary",
    "gltf": "model/gltf+json",
    "pdb": "chemical/x-pdb",
    "ent": "chemical/x-pdb",
    "cif": "chemical/x-cif",
    "mmcif": "chemical/x-cif",
    "sdf": "chemical/x-mdl-sdfile",
    "mol": "chemical/x-mdl-molfile",
    # Web assets. Absent until the reference galleries began travelling the S3 path: images had
    # only ever been served by the LOCAL backend, where StaticFiles derives the type from the
    # filename and the stored metadata never mattered. On S3 the stored ContentType IS what the
    # browser gets, and every .jpg was landing as application/octet-stream.
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "png": "image/png",
    "webp": "image/webp",
    "gif": "image/gif",
    "svg": "image/svg+xml",
    "json": "application/json",
}


# What Path.is_file() treats as "no such file" rather than an error (pathlib._ignore_error).
_ABSENT_ERRNOS = frozenset({errno.ENOENT, errno.ENOTDIR, errno.EBADF, errno.ELOOP})


def content_type_for(rel_path: str) -> str:
    # The extension of the LAST segment only. A key with no dot anywhere is extensionless:
    # splitting the whole key would read `json` (the file name) as the extension `json`.
    name = rel_path.rsplit("/", 1)[-1]
    ext = name.rsplit(".", 1)[-1].lower() if "." in name else ""
    return _CONTENT_TYPES.get(ext, "application/octet-stream")


def _url_path(key: str) -> str:
    """A key as a URL path: `#`, `?` and `%` would otherwise end or rewrite it in the browser."""
    return quote(key, safe="/")


class StorageBackend(abc.ABC):
    """Save bytes under a relative key, resolve a browser URL, read bytes back."""

    remote: bool = False

    @abc.abstractmethod
    def save(self, rel_path: str, data: bytes) -> None: ...

    @abc.abstractmethod
    def url_for(self, rel_path: str) -> str: ...

    @abc.abstractmethod
    def read(self, rel_path: str) -> bytes: ...

    @abc.abstractmethod
    def exists(self, rel_path: str) -> bool: ...

    def size(self, rel_path: str) -> int | None:
        """Byte size of a stored object, or None when it is absent.

        Exists so callers can ask "is the stored copy the SAME as mine", not merely "is something
        there". The bundle uploader needs that distinction: re-publishing a mesh at a key that
        already holds an older version is the normal case for a release, and an exists()-only
        check silently skips it — which would have shipped a 9.1x compression that never replaced
        a single live file.
        """
        return len(self.read(rel_path)) if self.exists(rel_path) else None


class LocalStorageBackend(StorageBackend):
    """Filesystem storage under ASSET_DIR, served at `url_prefix` by StaticFiles."""

    remote = False

    def __init__(self, root: Path, url_prefix: str = "/assets"):
        self.root = Path(root)
        self.url_prefix = url_prefix.rstrip("/")

    def _path(self, rel_path: str) -> Path | None:
        """The file a key names under the root, or None when it names nothing there.

        `root / key` is not containment: an absolute key replaces the root outright and `..`
        climbs out of it. Such a key cannot be an object of THIS store (S3 treats it as a
        literal key it was never given), so it is refused here, lexically. `..` is refused
        wherever it sits rather than resolved, because resolving it on paper and on disk
        disagree once a directory on the way is a symlink.
        """
        p = PurePosixPath(rel_path)
        if p.is_absolute() or not p.parts or ".." in p.parts:
            return None
        return self.root.joinpath(*p.parts)

    def _require(self, rel_path: str) -> Path:
        p = self._path(rel_path)
        if p is None:
            raise ValueError(
                f"storage key {rel_path!r} does not name a file under {self.root}: "
                "keys are relative, non-empty and contain no '..'"
            )
        return p

    def save(self, rel_path: str, data: bytes) -> None:
        """Write the whole object or nothing.

        Written to a sibling temp file and renamed over the key, so a write that fails part
        way (disk full, a size limit, a crash) never leaves a truncated object that exists()
        reports as present, nor destroys the version it was replacing. The temp file is
        created 0o666 under the umask, the same mode `Path.write_bytes` gives, and its name has
        a fixed length so a file name that fits NAME_MAX still fits with the temp name.
        """
        dest = self._require(rel_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(f".tmp-{uuid.uuid4().hex}")
        try:
            with open(tmp, "xb") as f:
                f.write(data)
            os.replace(tmp, dest)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise

    def url_for(self, rel_path: str) -> str:
        return f"{self.url_prefix}/{_url_path(rel_path)}"

    def read(self, rel_path: str) -> bytes:
        return self._require(rel_path).read_bytes()

    def exists(self, rel_path: str) -> bool:
        p = self._path(rel_path)
        return p is not None and p.is_file()

    def size(self, rel_path: str) -> int | None:
        # One stat, not is_file() then stat(): a delete between the two raised out of a call
        # whose contract for an absent object is None. The errors read as absent are the ones
        # is_file() reads as "not a file"; anything else (EACCES, EIO) still raises.
        p = self._path(rel_path)
        if p is None:
            return None
        try:
            st = p.stat()
        except ValueError:  # an embedded NUL: no file can have that name
            return None
        except OSError as e:
            if e.errno in _ABSENT_ERRNOS:
                return None
            raise
        return st.st_size if stat.S_ISREG(st.st_mode) else None


class S3StorageBackend(StorageBackend):
    """S3-compatible object storage. boto3 is imported lazily (optional dep).

    url_for returns a public CDN/base URL if configured, else a presigned GET URL.
    """

    remote = True

    def __init__(
        self,
        bucket: str,
        prefix: str = "",
        public_base_url: str = "",
        presign_ttl: int = 3600,
    ):
        import boto3  # lazy: only needed when the S3 backend is selected

        if not bucket:
            raise ValueError("S3 storage requires BIO3D_S3_BUCKET")
        self._s3 = boto3.client("s3")
        self.bucket = bucket
        self.prefix = prefix.strip("/")
        self.public_base_url = public_base_url.rstrip("/")
        self.presign_ttl = presign_ttl

    def _key(self, rel_path: str) -> str:
        return f"{self.prefix}/{rel_path}" if self.prefix else rel_path

    def save(self, rel_path: str, data: bytes) -> None:
        self._s3.put_object(
            Bucket=self.bucket,
            Key=self._key(rel_path),
            Body=data,
            ContentType=content_type_for(rel_path),
        )

    def url_for(self, rel_path: str) -> str:
        key = self._key(rel_path)
        if self.public_base_url:
            return f"{self.public_base_url}/{_url_path(key)}"
        return self._s3.generate_presigned_url(
            "get_object",
            Params={"Bucket": self.bucket, "Key": key},
            ExpiresIn=self.presign_ttl,
        )

    def read(self, rel_path: str) -> bytes:
        return self._s3.get_object(Bucket=self.bucket, Key=self._key(rel_path))["Body"].read()

    def exists(self, rel_path: str) -> bool:
        import botocore.exceptions

        try:
            self._s3.head_object(Bucket=self.bucket, Key=self._key(rel_path))
            return True
        except botocore.exceptions.ClientError as e:
            # Only a genuine "not found" means False; re-raise 403/5xx/network so a
            # transient/permission error can't masquerade as a missing object.
            code = str(e.response.get("Error", {}).get("Code", ""))
            if code in ("404", "NoSuchKey", "NotFound"):
                return False
            raise

    def size(self, rel_path: str) -> int | None:
        """ContentLength from a HEAD — one cheap round trip, no body transfer."""
        import botocore.exceptions

        try:
            return int(
                self._s3.head_object(Bucket=self.bucket, Key=self._key(rel_path))["ContentLength"]
            )
        except botocore.exceptions.ClientError as e:
            code = str(e.response.get("Error", {}).get("Code", ""))
            if code in ("404", "NoSuchKey", "NotFound"):
                return None
            raise


def _make_backend() -> StorageBackend:
    if config.STORAGE_BACKEND == "s3":
        return S3StorageBackend(
            config.S3_BUCKET, config.S3_PREFIX, config.S3_PUBLIC_BASE_URL, config.S3_PRESIGN_TTL
        )
    return LocalStorageBackend(config.ASSET_DIR)


@functools.lru_cache(maxsize=1)
def get_storage() -> StorageBackend:
    """Process-wide singleton storage backend selected from config."""
    return _make_backend()
