"""A stand-in for the boto3 S3 client and botocore's ClientError, for `app.storage` tests.

CI does not install boto3 (it is in requirements-scale.txt), and no test may reach a bucket,
so `install` puts fake `boto3` / `botocore.exceptions` modules in `sys.modules`.
"""

from __future__ import annotations

import sys
import types

import pytest


class ClientError(Exception):
    def __init__(self, code):
        super().__init__(code)
        self.response = {"Error": {"Code": code}}


class _Body:
    def __init__(self, data):
        self._data = data

    def read(self):
        return self._data


class FakeS3:
    def __init__(self, head_error=None):
        self.objects: dict[tuple[str, str], tuple[bytes, str]] = {}
        self.calls: list[tuple] = []
        self.head_error = head_error

    def put_object(self, *, Bucket, Key, Body, ContentType):
        self.calls.append(("put", Bucket, Key, ContentType))
        self.objects[(Bucket, Key)] = (bytes(Body), ContentType)

    def get_object(self, *, Bucket, Key):
        self.calls.append(("get", Bucket, Key))
        if (Bucket, Key) not in self.objects:
            raise ClientError("NoSuchKey")
        return {"Body": _Body(self.objects[(Bucket, Key)][0])}

    def head_object(self, *, Bucket, Key):
        self.calls.append(("head", Bucket, Key))
        if self.head_error is not None:
            raise ClientError(self.head_error)
        if (Bucket, Key) not in self.objects:
            raise ClientError("404")
        return {"ContentLength": len(self.objects[(Bucket, Key)][0])}

    def generate_presigned_url(self, op, *, Params, ExpiresIn):
        self.calls.append(("presign", op, Params, ExpiresIn))
        return f"https://signed.example/{Params['Bucket']}/{Params['Key']}?ttl={ExpiresIn}"


def install(monkeypatch: pytest.MonkeyPatch) -> types.SimpleNamespace:
    """Fake boto3 + botocore in sys.modules; returns the one client and the services made."""
    client = FakeS3()
    made: list[str] = []

    def _client(service):
        made.append(service)
        return client

    boto3 = types.ModuleType("boto3")
    boto3.client = _client
    botocore = types.ModuleType("botocore")
    exc = types.ModuleType("botocore.exceptions")
    exc.ClientError = ClientError
    botocore.exceptions = exc
    monkeypatch.setitem(sys.modules, "boto3", boto3)
    monkeypatch.setitem(sys.modules, "botocore", botocore)
    monkeypatch.setitem(sys.modules, "botocore.exceptions", exc)
    return types.SimpleNamespace(client=client, made=made)
