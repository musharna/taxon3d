"""_data_uri pinned exactly (#195): the sniffed mime type and the whole URI."""

import base64

import pytest

from app.image3d import _data_uri

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def test_png_bytes_are_declared_png():
    data = PNG_MAGIC + b"\x00\x00\x00\rIHDR"
    assert _data_uri(data) == "data:image/png;base64," + base64.b64encode(data).decode()
    assert _data_uri(data) == "data:image/png;base64,iVBORw0KGgoAAAANSUhEUg=="


@pytest.mark.parametrize(
    "data",
    [
        b"\xff\xd8\xff\xe0JFIF",  # JPEG
        b"\x89png\r\n\x1a\nrest",  # magic in the wrong case
        b"\x89PNG\r\n\x1a",  # one byte short of the magic
        b"X" + PNG_MAGIC,  # magic not at the start
        b"",
    ],
)
def test_anything_else_is_declared_jpeg(data):
    assert _data_uri(data) == "data:image/jpeg;base64," + base64.b64encode(data).decode()
    assert _data_uri(PNG_MAGIC + data).startswith("data:image/png;base64,")


def test_a_given_mime_is_used_as_is():
    assert _data_uri(PNG_MAGIC, "image/webp") == "data:image/webp;base64,iVBORw0KGgo="
    assert _data_uri(b"\xff\xd8", mime="text/plain") == "data:text/plain;base64,/9g="
