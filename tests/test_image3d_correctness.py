"""app.image3d correctness regressions: each test here failed on the code before its fix.

No outside network. The key tests send through the real httpx stack to a loopback socket that
listens and never answers, because the leak happens in h11's header check, which a MockTransport
skips; every other test drives a real httpx.Client over an httpx.MockTransport. `time.sleep` is
recorded, so a retried request costs nothing.
"""

import io
import json
import socket

import httpx
import pytest
from PIL import Image, ImageOps

from app import image3d
from app.image3d import (
    FalTransport,
    Image3DError,
    NvsReplicateTransport,
    ReplicateTransport,
    TripoTransport,
    generate_fal,
    generate_nvs,
    generate_replicate,
    generate_tripo,
)


@pytest.fixture
def slept(monkeypatch):
    s = []
    monkeypatch.setattr(image3d.time, "sleep", s.append)
    return s


# --- an API key that no HTTP header can carry -------------------------------------------------

SECRET = "sk-live-0123456789SECRET"
REAL_CLIENT = httpx.Client  # the fixture below replaces httpx.Client; a caller's own is this


@pytest.fixture
def silent_peer():
    """A loopback port that accepts connections and never answers (the kernel completes the
    handshake from the listen backlog), so a request that does reach the wire fails on a 2 s
    read timeout instead of on anything this module does."""
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    s.listen(16)
    yield f"http://127.0.0.1:{s.getsockname()[1]}"
    s.close()


def _first_request(cls, base, key):
    """Each live transport's first authenticated request, made with `key`."""
    t = cls(httpx.Client(timeout=2))
    t.BASE = base
    if cls is TripoTransport:
        return t.upload(b"img", key)
    return t.submit(b"img", "fal-ai/x", key)


def _key_id(value):
    """A test id with no backslash: pytest escapes an `ids=` name again in each later session of
    one process, and mutmut then cannot find the test by the name it recorded."""
    return ascii(value).replace("\\", "/")


TRANSPORTS = [TripoTransport, FalTransport, ReplicateTransport, NvsReplicateTransport]
# What h11 refuses in a header value: a trailing newline (a key file read whole), CRLF (a
# Windows .env line), trailing whitespace, a control character, and an empty key ("Key " ends
# in a space).
BAD_KEYS = [
    SECRET + "\n",
    SECRET + "\r\n",
    SECRET + " ",
    SECRET + "\t",
    SECRET[:5] + "\x00" + SECRET[5:],
    SECRET[:5] + "\x0b" + SECRET[5:],
    "",
]
# Control characters h11 lets through but RFC 9110 field-value forbids (only HTAB is allowed):
# refused too, so the screen does not rest on h11's leniency and matches its own message.
RFC_ONLY_BAD_KEYS = [SECRET[:5] + c + SECRET[5:] for c in ("\x01", "\x08", "\x1f", "\x7f")]


@pytest.mark.parametrize("key", RFC_ONLY_BAD_KEYS, ids=_key_id)
@pytest.mark.parametrize("scheme", ["Bearer", "Key"])
def test_every_control_character_but_htab_is_refused_unseen(scheme, key):
    # Before: only NUL, LF, CR, VT and FF were screened, while the message promised "a control
    # character"; a key holding \x01 or DEL was handed on as a sendable header.
    with pytest.raises(Image3DError) as e:
        image3d._auth_header(scheme, key)
    assert "SECRET" not in str(e.value) and "control character" in str(e.value)
    # positive control: an inner HTAB is field-value whitespace and is still sent
    assert image3d._auth_header(scheme, SECRET[:5] + "\t" + SECRET[5:]) == {
        "Authorization": f"{scheme} {SECRET[:5]}\t{SECRET[5:]}"
    }


@pytest.mark.parametrize("cls", TRANSPORTS)
@pytest.mark.parametrize("key", BAD_KEYS, ids=_key_id)
def test_a_key_a_header_cannot_carry_fails_at_once_without_echoing_it(cls, key, silent_peer, slept):
    # Before: h11 raised LocalProtocolError("Illegal header value b'Key sk-live-...\n'"), a
    # TransportError, so _send_with_retry slept 2+4+8+16 s and re-raised it with the whole key
    # in its text, which every batch script prints as `{type}: {e}`.
    with pytest.raises(Image3DError) as e:
        _first_request(cls, silent_peer, key)
    assert "SECRET" not in str(e.value) and "SECRET" not in repr(e.value)
    assert "0123456789" not in str(e.value)
    assert slept == []  # nothing to retry: the key will not get better


@pytest.mark.parametrize("cls", TRANSPORTS)
def test_a_non_ascii_key_is_an_image3d_error(cls, silent_peer, slept):
    # Before: httpx raised a bare UnicodeEncodeError naming the character and its position.
    with pytest.raises(Image3DError):
        _first_request(cls, silent_peer, SECRET + "É")
    assert slept == []


def test_generate_fal_with_a_newline_key_names_no_key(silent_peer, slept):
    t = FalTransport(httpx.Client(timeout=2))
    t.BASE = silent_peer
    with pytest.raises(Image3DError) as e:
        generate_fal(b"img", api_key=SECRET + "\n", model="fal-ai/x", transport=t)
    assert "SECRET" not in str(e.value)
    assert "API key" in str(e.value)  # says what to fix
    assert slept == []


@pytest.mark.parametrize(
    "cls, scheme",
    [
        (TripoTransport, "Bearer"),
        (FalTransport, "Key"),
        (ReplicateTransport, "Bearer"),
        (NvsReplicateTransport, "Bearer"),
    ],
)
# A leading space or an inner tab is a legal header value, sent today: still sent, unjudged.
@pytest.mark.parametrize("key", [SECRET, " " + SECRET, SECRET + "\tx"], ids=_key_id)
def test_a_key_a_header_can_carry_is_still_sent_exactly(cls, scheme, key, slept):
    # positive control: the header goes out byte for byte and the provider's answer decides
    sent = []

    def peer(request):
        sent.append(request.headers["authorization"])
        return httpx.Response(401, json={})

    t = cls(httpx.Client(transport=httpx.MockTransport(peer)))
    with pytest.raises(httpx.HTTPStatusError):
        t.upload(b"img", key) if cls is TripoTransport else t.submit(b"img", "o/m", key)
    assert sent == [f"{scheme} {key}"]


# --- the httpx.Client a default transport builds is closed ----------------------------------


def _png(size=(8, 8), color=(10, 200, 30)):
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, "PNG")
    return buf.getvalue()


def _routes(fail_status=None):
    """Every provider's happy path, by (method, url). `fail_status` replaces each poll's status."""
    replicate_model = {
        "latest_version": {
            "id": "v1",
            "openapi_schema": {"components": {"schemas": {"Input": {"properties": {"image": {}}}}}},
        }
    }
    poll = {
        "tripo": {
            "code": 0,
            "data": {
                "status": fail_status or "success",
                "output": {"model": "https://cdn.test/m.glb"},
            },
        },
        "fal": {"status": fail_status or "COMPLETED"},
        "rep": {"status": fail_status or "succeeded", "output": "https://cdn.test/m.glb"},
        "nvs": {"status": fail_status or "succeeded", "output": "https://cdn.test/sheet.png"},
    }
    return {
        ("POST", "https://api.tripo3d.ai/v2/openapi/upload"): {
            "code": 0,
            "data": {"file_token": "f"},
        },
        ("POST", "https://api.tripo3d.ai/v2/openapi/task"): {"code": 0, "data": {"task_id": "t1"}},
        ("GET", "https://api.tripo3d.ai/v2/openapi/task/t1"): poll["tripo"],
        ("POST", "https://queue.fal.run/fal-ai/x"): {
            "status_url": "https://queue.fal.run/s",
            "response_url": "https://queue.fal.run/r",
        },
        ("GET", "https://queue.fal.run/s"): poll["fal"],
        ("GET", "https://queue.fal.run/r"): {"model_mesh": {"url": "https://cdn.test/m.glb"}},
        ("GET", "https://api.replicate.com/v1/models/o/m"): replicate_model,
        ("GET", "https://api.replicate.com/v1/models/o/nvs"): {"latest_version": {"id": "v-nvs"}},
        # one predictions endpoint for both: the pinned version says whose poll url comes back
        ("POST", "https://api.replicate.com/v1/predictions"): lambda r: {
            "urls": {"get": "https://r.test/" + json.loads(r.content)["version"]}
        },
        ("GET", "https://r.test/v1"): poll["rep"],
        ("GET", "https://r.test/v-nvs"): poll["nvs"],
        ("GET", "https://cdn.test/m.glb"): b"glTF-bytes",
        ("GET", "https://cdn.test/sheet.png"): _png((4, 6)),
    }


@pytest.fixture
def built(monkeypatch):
    """Every httpx.Client the module builds, each a real client over a scripted peer."""
    clients = []
    state = {"routes": _routes()}

    def peer(request):
        body = state["routes"][(request.method, str(request.url))]
        if callable(body):
            body = body(request)
        if isinstance(body, bytes):
            return httpx.Response(200, content=body)
        return httpx.Response(200, json=body)

    real = REAL_CLIENT

    def factory(**kw):
        assert kw == {"timeout": 60}
        clients.append(real(transport=httpx.MockTransport(peer)))
        return clients[-1]

    monkeypatch.setattr(image3d.httpx, "Client", factory)
    return clients, state


RUNS = {
    "tripo": lambda: generate_tripo(b"img", api_key="k", poll_interval_s=0),
    "fal": lambda: generate_fal(b"img", api_key="k", model="fal-ai/x", poll_interval_s=0),
    "replicate": lambda: generate_replicate(b"img", api_key="k", model="o/m", poll_interval_s=0),
    "nvs": lambda: generate_nvs(
        b"img", api_key="k", model="o/nvs", n_views=6, grid=(2, 3), poll_interval_s=0
    ),
}


@pytest.mark.parametrize("name", list(RUNS))
def test_a_built_transport_closes_its_client_after_a_job(name, built, slept):
    # Before: `transport or XTransport()` built an httpx.Client per job and never closed it, so
    # its pooled sockets stayed open until the garbage collector reached them (ResourceWarning:
    # unclosed socket), one pool per provider per task across a whole batch.
    clients, _ = built
    out = RUNS[name]()
    assert out  # the job itself still succeeds
    assert len(clients) == 1
    assert clients[0].is_closed


@pytest.mark.parametrize("name", list(RUNS))
def test_a_built_transport_closes_its_client_when_the_job_fails(name, built, slept):
    clients, state = built
    state["routes"] = _routes(fail_status="failed")
    with pytest.raises(Image3DError):
        RUNS[name]()
    assert len(clients) == 1 and clients[0].is_closed


def test_a_client_the_caller_passes_in_stays_open(built, slept):
    # positive control: the caller's own client is the caller's to close
    clients, _ = built
    routes = _routes()

    def peer(request):
        body = routes[(request.method, str(request.url))]
        body = body(request) if callable(body) else body
        return httpx.Response(
            200, **({"content": body} if isinstance(body, bytes) else {"json": body})
        )

    mine = REAL_CLIENT(transport=httpx.MockTransport(peer))
    t = FalTransport(mine)
    assert generate_fal(b"img", api_key="k", model="fal-ai/x", transport=t) == b"glTF-bytes"
    assert not mine.is_closed and clients == []
    t.close()
    assert not mine.is_closed  # close() on a transport never closes a client it was given


def test_a_transport_closes_the_client_it_built():
    t = FalTransport()
    with t as same:
        assert same is t and not t._client.is_closed
    assert t._client.is_closed


# --- a phone photo's EXIF orientation -------------------------------------------------------


def _oriented_jpeg(size, orientation):
    """A JPEG stored `size` wide, left half blue and right half red, with an EXIF orientation."""
    w, h = size
    im = Image.new("RGB", size, (220, 20, 20))
    im.paste((20, 20, 220), (0, 0, w // 2, h))
    exif = Image.Exif()
    exif[0x0112] = orientation
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=95, exif=exif.tobytes())
    return buf.getvalue()


def _decode(data):
    return Image.open(io.BytesIO(data))


def test_a_rotated_phone_photo_is_sent_upright():
    # Before: the re-encode dropped the EXIF block but kept the sensor's pixel order, so a
    # portrait photo (orientation 6: rotate 90° clockwise to view) reached the provider on
    # its side, 40×20 instead of 20×40, with the left half (blue) where the top should be.
    out = _decode(image3d._downscale_image(_oriented_jpeg((40, 20), 6)))
    assert out.size == (20, 40)
    top, bottom = out.getpixel((10, 5)), out.getpixel((10, 35))
    assert top[2] > 150 and top[0] < 100  # blue on top
    assert bottom[0] > 150 and bottom[2] < 100  # red below
    assert out.getexif().get(0x0112) in (None, 1)  # no second rotation left for a viewer


def test_a_rotated_photo_is_fitted_to_max_dim_on_its_upright_sides():
    out = _decode(image3d._downscale_image(_oriented_jpeg((2000, 1000), 8), max_dim=1024))
    assert out.size == (512, 1024)


@pytest.mark.parametrize("orientation", range(1, 9))
def test_every_orientation_matches_what_a_viewer_shows(orientation):
    src = _oriented_jpeg((40, 20), orientation)
    shown = ImageOps.exif_transpose(_decode(src))
    assert _decode(image3d._downscale_image(src)).size == shown.size


def test_a_photo_without_exif_is_unchanged_in_shape():
    # positive control: no EXIF, no rotation
    buf = io.BytesIO()
    Image.new("RGB", (40, 20), (1, 2, 3)).save(buf, "JPEG")
    assert _decode(image3d._downscale_image(buf.getvalue())).size == (40, 20)


# --- fal: a submit response with no response_url ---------------------------------------------


@pytest.mark.parametrize("req", [{}, {"response_url": ""}, {"response_url": None}])
def test_fal_poll_without_a_response_url_is_an_image3d_error(req, slept):
    # Before: status_url was checked ("Image3DError, not KeyError") but response_url was read
    # with req["response_url"], so the completed (and paid-for) job ended in a bare KeyError, or
    # for a null one in a request to the URL "None".
    sent = []

    def peer(request):
        sent.append(str(request.url))
        return httpx.Response(200, json={"status": "COMPLETED"})

    t = FalTransport(httpx.Client(transport=httpx.MockTransport(peer)))
    with pytest.raises(Image3DError) as e:
        t.poll({"status_url": "https://queue.fal.run/s", **req}, "k")
    assert str(e.value) == "fal: job COMPLETED but no response_url in submit response"
    assert sent == ["https://queue.fal.run/s"]  # the status poll, and nothing after it


def test_fal_poll_with_both_urls_still_reads_the_mesh(slept):
    # positive control
    def peer(request):
        if str(request.url).endswith("/s"):
            return httpx.Response(200, json={"status": "COMPLETED"})
        return httpx.Response(200, json={"model_mesh": {"url": "https://cdn.test/m.glb"}})

    t = FalTransport(httpx.Client(transport=httpx.MockTransport(peer)))
    req = {"status_url": "https://q/s", "response_url": "https://q/r"}
    assert t.poll(req, "k") == ("COMPLETED", "https://cdn.test/m.glb")
