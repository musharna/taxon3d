"""An in-memory stand-in for the boto3 S3 client calls scripts/backup_to_r2.py makes.

No network, no boto3: `install(monkeypatch, fake)` puts a module named `boto3` in sys.modules
whose `client()` returns `fake`. `list_objects_v2` pages like S3 does (lexicographic key order,
`IsTruncated` + `NextContinuationToken`), with a page size a test can shrink below S3's 1000.
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace


class FakeS3:
    def __init__(self, objects: dict[str, datetime] | None = None, *, page_size: int = 1000):
        self.objects: dict[str, datetime] = dict(objects or {})
        self.sizes: dict[str, int] = {k: 1 for k in self.objects}
        self.page_size = page_size
        self.uploaded: list[tuple[str, str, str, dict]] = []
        self.deleted: list[str] = []
        self.list_calls = 0
        self.client_kwargs: dict | None = None
        self.size_skew = 0  # bytes the "server" reports beyond the real size (a short upload)

    def upload_file(self, filename, bucket, key, ExtraArgs=None):
        self.uploaded.append((filename, bucket, key, ExtraArgs))
        self.objects[key] = datetime.now(UTC)
        self.sizes[key] = Path(filename).stat().st_size + self.size_skew

    def head_object(self, Bucket, Key):
        return {"ContentLength": self.sizes[Key]}

    def list_objects_v2(self, Bucket, Prefix, ContinuationToken=None, **_):
        self.list_calls += 1
        keys = sorted(k for k in self.objects if k.startswith(Prefix))
        start = int(ContinuationToken or 0)
        page = keys[start : start + self.page_size]
        resp: dict = {"KeyCount": len(page), "IsTruncated": start + self.page_size < len(keys)}
        if page:  # S3 omits Contents entirely on an empty page
            resp["Contents"] = [{"Key": k, "LastModified": self.objects[k]} for k in page]
        if resp["IsTruncated"]:
            resp["NextContinuationToken"] = str(start + self.page_size)
        return resp

    def delete_object(self, Bucket, Key):
        self.deleted.append(Key)
        del self.objects[Key]


ENV = {
    "BACKUP_S3_ENDPOINT": "https://example.invalid",
    "BACKUP_S3_BUCKET": "bucket",
    "AWS_ACCESS_KEY_ID": "id",
    "AWS_SECRET_ACCESS_KEY": "secret",
}


def install(monkeypatch, fake: FakeS3, *, env: dict[str, str] | None = None) -> None:
    for k, v in (ENV if env is None else env).items():
        monkeypatch.setenv(k, v)

    def client(service, **kwargs):
        assert service == "s3"
        fake.client_kwargs = kwargs
        return fake

    monkeypatch.setitem(sys.modules, "boto3", SimpleNamespace(client=client))
