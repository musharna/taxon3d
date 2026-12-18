"""app.image3d invariants, property-tested (hypothesis, derandomized like tests/test_property_fuzz.py).

No network and no real waiting: transports are scripted fakes, and `time` inside app.image3d is
one fake clock, so a poll loop that never ends raises instead of hanging.
"""

import base64
import io

import h11
import httpx
import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st
from PIL import Image, ImageOps

from app import image3d
from app.image3d import (
    _MAX_RETRY_AFTER_S,
    Image3DError,
    _auth_header,
    _data_uri,
    _downscale_image,
    _normalize_views,
    _send_with_retry,
    generate_fal,
    generate_nvs,
    generate_replicate,
    generate_tripo,
)


def _settings(n: int):
    return settings(
        max_examples=n,
        derandomize=True,
        database=None,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
    )


FAST = _settings(300)
SLOW = _settings(60)


class Clock:
    """`time` for app.image3d: monotonic() and sleep() on one counter; refuses to spin forever."""

    def __init__(self):
        self.now = 0.0
        self.slept = []

    def monotonic(self):
        return self.now

    def sleep(self, s):
        assert s >= 0
        self.slept.append(s)
        self.now += s
        if len(self.slept) > 10_000:
            raise RuntimeError("loop did not stop")


@pytest.fixture
def clock(monkeypatch):
    c = Clock()
    monkeypatch.setattr(image3d, "time", c)
    return c


# --- _auth_header: refuses exactly what an HTTP header cannot carry, and never echoes the key --

KEY_TEXT = st.text(
    alphabet=st.one_of(
        st.sampled_from("sk-_.ABCxyz0129 \t\n\r\x00\x0b\x0c\x01\x7fÉ€"),
        st.characters(),
    ),
    max_size=24,
)


def _header_goes_out(value: str) -> bool:
    """The oracle: httpx encodes a header value as ASCII, then h11 validates it."""
    try:
        raw = value.encode("ascii")
        h11.Request(method="GET", target="/", headers=[("Host", "x"), ("Authorization", raw)])
    except (UnicodeEncodeError, h11.LocalProtocolError):
        return False
    return True


def _is_ctl(ch: str) -> bool:
    """RFC 9110 CTL other than HTAB: the field-value grammar has no place for one."""
    return (ord(ch) < 0x20 and ch != "\t") or ch == "\x7f"


@FAST
@given(scheme=st.sampled_from(["Bearer", "Key"]), key=KEY_TEXT)
# A trailing SP/HTAB is refused whatever h11 does with it; these pin that branch, and the
# inner-whitespace keys are its positive control (still sent).
@example(scheme="Bearer", key="sk ")
@example(scheme="Key", key="sk\t")
@example(scheme="Bearer", key="sk x")
@example(scheme="Key", key="sk\tx")
def test_auth_header_refuses_what_h11_or_rfc_9110_refuses(scheme, key):
    # h11 refuses NUL, CR, LF, VT and FF anywhere; RFC 9110 refuses every CTL but HTAB; and
    # _auth_header refuses a trailing SP/HTAB itself, so the oracle states that rule rather than
    # resting on the installed h11 (an unpinned transitive dependency) also refusing it. The
    # screen refuses the union, and nothing else: a header h11 would send goes out unless it
    # holds such a control character or ends in whitespace.
    goes_out = (
        bool(key)
        and key[-1] not in " \t"
        and _header_goes_out(f"{scheme} {key}")
        and not any(_is_ctl(ch) for ch in key)
    )
    if goes_out:
        assert _auth_header(scheme, key) == {"Authorization": f"{scheme} {key}"}
        return
    with pytest.raises(Image3DError) as e:
        _auth_header(scheme, key)
    with pytest.raises(Image3DError) as empty:
        _auth_header(scheme, "")
    assert str(e.value) == str(empty.value)  # the message is the same whatever the key held


# --- _data_uri: lossless, and labelled by the payload's own magic bytes -------------------------


@FAST
@given(data=st.binary(max_size=64), png=st.booleans())
def test_data_uri_round_trips_and_sniffs_png(data, png):
    payload = (b"\x89PNG\r\n\x1a\n" + data) if png else data
    uri = _data_uri(payload)
    head, b64 = uri.split(",", 1)
    assert base64.b64decode(b64, validate=True) == payload
    is_png = payload[:8] == b"\x89PNG\r\n\x1a\n"
    assert head == ("data:image/png;base64" if is_png else "data:image/jpeg;base64")


@FAST
@given(data=st.binary(max_size=32), mime=st.sampled_from(["image/webp", "image/png", "x/y"]))
def test_data_uri_keeps_an_explicit_mime(data, mime):
    assert _data_uri(data, mime).startswith(f"data:{mime};base64,")


# --- _send_with_retry: bounded tries, bounded waits, the last answer returned -----------------


class _Resp:
    def __init__(self, status, retry_after=None):
        self.status_code = status
        self.headers = {} if retry_after is None else {"Retry-After": retry_after}


OUTCOME = st.one_of(
    st.builds(
        _Resp,
        st.sampled_from([200, 201, 204, 400, 401, 403, 404, 422, 429, 500, 502, 503, 504]),
        st.one_of(
            st.none(),
            st.integers(0, 10**6).map(str),
            st.text(max_size=8),
        ),
    ),
    st.sampled_from(["reset", "timeout"]),
)


@FAST
@given(script=st.lists(OUTCOME, min_size=1, max_size=8), attempts=st.integers(1, 7))
def test_send_with_retry_is_bounded_and_returns_what_it_last_got(script, attempts, monkeypatch):
    slept = []
    monkeypatch.setattr(image3d, "time", type("T", (), {"sleep": staticmethod(slept.append)}))
    calls = []

    def call():
        out = script[min(len(calls), len(script) - 1)]
        calls.append(out)
        if out == "reset":
            raise httpx.ReadError("reset")
        if out == "timeout":
            raise httpx.ReadTimeout("slow")
        return out

    try:
        got = _send_with_retry(call, attempts=attempts, base_delay=0.5)
    except httpx.TransportError:
        assert len(calls) == attempts and isinstance(calls[-1], str)
    else:
        assert got is calls[-1]
        retryable = got.status_code in image3d._RETRY_STATUS or (
            got.status_code == 403 and len(calls) < image3d._FLAKY_403_ATTEMPTS
        )
        assert not retryable or len(calls) == attempts
    assert 1 <= len(calls) <= attempts
    assert len(slept) == len(calls) - 1  # one wait between tries, none after the last
    longest_backoff = 0.5 * 2 ** max(attempts - 2, 0)
    assert all(0 <= s <= max(_MAX_RETRY_AFTER_S, longest_backoff) for s in slept)


@FAST
@given(header=st.text(max_size=12), status=st.sampled_from([429, 503]))
def test_retry_after_is_read_only_as_ascii_seconds(header, status, monkeypatch):
    slept = []
    monkeypatch.setattr(image3d, "time", type("T", (), {"sleep": staticmethod(slept.append)}))
    ok = _Resp(200)
    script = iter([_Resp(status, header), ok])
    assert _send_with_retry(lambda: next(script)) is ok
    if header.isascii() and header.isdigit():
        assert slept == [min(float(header), _MAX_RETRY_AFTER_S)]
    else:
        assert slept == [2.0]


# --- _downscale_image: upright, RGB JPEG, inside max_dim, never upscaled ---------------------


def _jpeg(size, orientation):
    im = Image.new("RGB", size, (90, 140, 200))
    exif = Image.Exif()
    exif[0x0112] = orientation
    buf = io.BytesIO()
    im.save(buf, "JPEG", exif=exif.tobytes())
    return buf.getvalue()


@SLOW
@given(
    w=st.integers(1, 240),
    h=st.integers(1, 240),
    orientation=st.integers(1, 8),
    max_dim=st.integers(1, 160),
)
def test_downscale_fits_the_upright_image_inside_max_dim(w, h, orientation, max_dim):
    src = _jpeg((w, h), orientation)
    shown = ImageOps.exif_transpose(Image.open(io.BytesIO(src))).size
    out = Image.open(io.BytesIO(_downscale_image(src, max_dim=max_dim)))
    assert (out.format, out.mode) == ("JPEG", "RGB")
    if max(shown) <= max_dim:
        assert out.size == shown  # never upscaled
    else:
        assert max(out.size) <= max_dim and min(out.size) >= 1
        # the long side stays the long side: a portrait photo is not sent as landscape
        assert (out.size[0] >= out.size[1]) == (shown[0] >= shown[1]) or out.size[0] == out.size[1]


@FAST
@given(data=st.binary(max_size=64))
def test_downscale_passes_undecodable_bytes_through(data):
    if data.startswith((b"\x89PNG", b"\xff\xd8", b"GIF", b"BM", b"RIFF", b"II", b"MM")):
        return  # possibly decodable; the property is about garbage
    try:
        Image.open(io.BytesIO(data)).load()
    except Exception:
        assert _downscale_image(data) is data


# --- _normalize_views: exactly n_views, de-tiled left-to-right, top-to-bottom -----------------


@st.composite
def sheets(draw):
    # n >= 2: for n_views=1 a single output is already "a list of n_views images" and is
    # returned whole (test_one_view_wanted_is_the_one_output_whole, below).
    cols, rows = draw(st.integers(1, 4)), draw(st.integers(1, 4))
    cols = max(cols, 3 - rows)  # at least two tiles
    tw, th = draw(st.integers(1, 6)), draw(st.integers(1, 6))
    n = draw(st.integers(2, cols * rows))
    return cols, rows, tw, th, n


@SLOW
@given(spec=sheets())
def test_a_sheet_is_cut_into_its_tiles_in_reading_order(spec):
    cols, rows, tw, th, n = spec
    sheet = Image.new("RGB", (cols * tw, rows * th))
    for r in range(rows):
        for c in range(cols):
            sheet.paste((r * 40, c * 40, 7), (c * tw, r * th, (c + 1) * tw, (r + 1) * th))
    buf = io.BytesIO()
    sheet.save(buf, "PNG")
    views = _normalize_views([buf.getvalue()], n, (cols, rows))
    assert len(views) == n
    for i, v in enumerate(views):
        tile = Image.open(io.BytesIO(v))
        assert (tile.format, tile.size) == ("PNG", (tw, th))
        r, c = divmod(i, cols)
        assert tile.convert("RGB").getpixel((0, 0)) == (r * 40, c * 40, 7)


def test_one_view_wanted_is_the_one_output_whole():
    buf = io.BytesIO()
    Image.new("RGB", (4, 6)).save(buf, "PNG")
    assert _normalize_views([buf.getvalue()], 1, (2, 3)) == [buf.getvalue()]


@FAST
@given(
    outs=st.lists(st.binary(min_size=1, max_size=4), min_size=1, max_size=9), n=st.integers(1, 9)
)
def test_a_list_of_views_is_cut_to_n_or_refused(outs, n):
    if len(outs) >= n:
        assert _normalize_views(outs, n, (2, 3)) == outs[:n]
    elif len(outs) > 1:
        with pytest.raises(Image3DError):
            _normalize_views(outs, n, (2, 3))


@FAST
@given(cols=st.integers(1, 4), rows=st.integers(1, 4), extra=st.integers(1, 4))
def test_a_sheet_with_too_few_tiles_is_refused(cols, rows, extra):
    buf = io.BytesIO()
    Image.new("RGB", (cols * 4, rows * 4)).save(buf, "PNG")
    with pytest.raises(Image3DError):
        _normalize_views([buf.getvalue()], cols * rows + extra, (cols, rows))


# --- the poll loops: a result, a failure or a timeout, inside the budget ---------------------

PENDING = st.sampled_from(["IN_QUEUE", "IN_PROGRESS", "starting", "processing", "queued", "", None])
SUCCESS = st.sampled_from(sorted(image3d._SUCCESS)).flatmap(
    lambda s: st.sampled_from([s, s.upper(), s.title()])
)
FAILED = st.sampled_from(sorted(image3d._FAILED)).flatmap(
    lambda s: st.sampled_from([s, s.upper(), s.title()])
)


class Scripted:
    """A transport for generate_fal/_replicate/_nvs: polls answer from `statuses`, each poll
    costing `poll_cost` seconds on the fake clock; the last status repeats."""

    def __init__(self, clock, statuses, poll_cost, result):
        self.clock, self.statuses, self.poll_cost, self.result = clock, statuses, poll_cost, result
        self.polls = 0

    def submit(self, *a):
        return {"req": 1}

    def poll(self, req, api_key):
        self.clock.now += self.poll_cost
        status = self.statuses[min(self.polls, len(self.statuses) - 1)]
        self.polls += 1
        ok = (status or "").lower() in image3d._SUCCESS
        return status, (self.result if ok else None)

    def download(self, url):
        return b"GLB"


RUNNERS = {
    "fal": (lambda t, **kw: generate_fal(b"i", api_key="k", model="m", transport=t, **kw), "u"),
    "replicate": (
        lambda t, **kw: generate_replicate(b"i", api_key="k", model="m", transport=t, **kw),
        "u",
    ),
    "nvs": (
        lambda t, **kw: generate_nvs(b"i", api_key="k", model="m", n_views=2, transport=t, **kw),
        [b"a", b"b"],
    ),
}


@FAST
@given(
    which=st.sampled_from(sorted(RUNNERS)),
    pending=st.lists(PENDING, max_size=12),
    end=st.one_of(st.none(), SUCCESS, FAILED),
    timeout_s=st.integers(0, 60),
    poll_interval_s=st.integers(1, 7),
    poll_cost=st.sampled_from([0, 0.5, 3]),
)
def test_a_poll_loop_ends_in_its_result_its_failure_or_its_timeout(
    which, pending, end, timeout_s, poll_interval_s, poll_cost, clock
):
    clock.now, clock.slept = 0.0, []
    run, result = RUNNERS[which]
    statuses = pending + ([end] if end is not None else []) or [None]
    t = Scripted(clock, statuses, poll_cost, result)
    try:
        out = run(t, timeout_s=timeout_s, poll_interval_s=poll_interval_s)
    except Image3DError as e:
        msg = str(e)
        last = statuses[min(t.polls - 1, len(statuses) - 1)]
        if end is not None and (end or "").lower() in image3d._FAILED and last == end:
            assert end in msg
        else:
            assert "timed out" in msg and clock.now >= timeout_s
    else:
        assert end is not None and end.lower() in image3d._SUCCESS
        assert out == (b"GLB" if which != "nvs" else [b"a", b"b"])
    # the budget is checked before every sleep, so no sleep starts past it
    assert clock.now - poll_cost * t.polls - poll_interval_s < timeout_s or not clock.slept
    assert t.polls <= timeout_s // poll_interval_s + 2


@FAST
@given(
    pending=st.lists(st.sampled_from(["queued", "running", "SUCCESS", "Failed"]), max_size=6),
    end=st.sampled_from(["success", "failed", "banned"]),
)
def test_tripo_reads_its_statuses_in_its_own_lowercase(pending, end, clock):
    # Tripo's API answers in lowercase; an upper-case word is not one of its terminal statuses.
    statuses = pending + [end]

    class T:
        polls = 0

        def upload(self, *a):
            return "f"

        def create_task(self, *a):
            return "t"

        def poll(self, *a):
            s = statuses[min(self.polls, len(statuses) - 1)]
            self.polls += 1
            return s, "u"

        def download(self, url):
            return b"GLB"

    t = T()
    if end == "success":
        assert generate_tripo(b"i", api_key="k", transport=t, timeout_s=10**6) == b"GLB"
    else:
        with pytest.raises(Image3DError, match=end):
            generate_tripo(b"i", api_key="k", transport=t, timeout_s=10**6)
    assert t.polls == len(statuses)
