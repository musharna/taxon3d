"""scripts/submit_indexnow.py: read the live sitemap, check the key file, POST to IndexNow.

Nothing here touches the network: `urllib.request.urlopen` is replaced by `FakeWeb`, which
serves the pages a test gives it and records every POST. The sitemaps are written the way
`app/main.py::sitemap_xml` writes them (each `<loc>` through `xml.sax.saxutils.escape`), so the
round trip under test is the one production runs.
"""

from __future__ import annotations

import io
import json
import runpy
import sys
import urllib.error
import urllib.request
from xml.sax.saxutils import escape as xml_escape

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from app import indexnow
from scripts import submit_indexnow as s

KEY = "abc123def456-0000"
SITE = "https://taxon3d.org"


def sitemap(urls: list[str]) -> str:
    """The body `app/main.py::sitemap_xml` serves for these URLs."""
    body = "".join(f"<url><loc>{xml_escape(u)}</loc></url>" for u in urls)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        f'<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">{body}</urlset>'
    )


class _Resp(io.BytesIO):
    def __init__(self, body: bytes, status: int = 200):
        super().__init__(body)
        self.status = status


class FakeWeb:
    """Stands in for urlopen. `pages` maps a URL to a body (str/bytes), an HTTP error code
    (int) or an exception to raise; `post_results` is consumed one per POST the same way
    (default: 200)."""

    def __init__(self, pages: dict, post_results: list | None = None):
        self.pages = pages
        self.post_results = list(post_results or [])
        self.gets: list[str] = []
        self.posts: list[dict] = []

    def __call__(self, req, timeout=None):
        url = req.full_url
        if req.get_method() == "POST":
            assert url == indexnow.ENDPOINT
            self.posts.append(json.loads(req.data.decode("utf-8")))
            result = self.post_results.pop(0) if self.post_results else 200
        else:
            self.gets.append(url)
            result = self.pages.get(url, 404)
        if isinstance(result, BaseException):
            raise result
        if isinstance(result, int):
            if result >= 400:
                raise urllib.error.HTTPError(url, result, "err", None, io.BytesIO(b""))
            return _Resp(b"", status=result)
        return _Resp(result.encode("utf-8") if isinstance(result, str) else result)


@pytest.fixture
def web(monkeypatch):
    def install(pages, post_results=None):
        fake = FakeWeb(pages, post_results)
        monkeypatch.setattr(urllib.request, "urlopen", fake)
        return fake

    return install


def run(monkeypatch, *argv: str) -> int:
    monkeypatch.setattr(sys, "argv", ["submit_indexnow.py", *argv])
    return s.main()


def site(urls, *, key=KEY, base=SITE, extra=None):
    pages = {f"{base}/sitemap.xml": sitemap(urls), f"{base}{indexnow.KEY_PATH}": key + "\n"}
    pages.update(extra or {})
    return pages


# ------------------------------------------------------------------ positive controls


def test_submits_the_live_sitemap_in_one_post(web, monkeypatch):
    urls = [f"{SITE}/", f"{SITE}/models", f"{SITE}/organism/rosa"]
    fake = web(site(urls))
    assert run(monkeypatch, "--base-url", SITE + "/") == 0
    assert fake.posts == [
        {
            "host": "taxon3d.org",
            "key": KEY,
            "keyLocation": f"{SITE}{indexnow.KEY_PATH}",
            "urlList": urls,
        }
    ]


@pytest.mark.parametrize("status", [200, 202])
def test_200_and_202_are_success(web, monkeypatch, capsys, status):
    web(site([f"{SITE}/a"]), post_results=[status])
    assert run(monkeypatch, "--base-url", SITE) == 0
    assert f"HTTP {status} — " in capsys.readouterr().out


def test_an_api_refusal_is_exit_status_1_with_its_meaning(web, monkeypatch, capsys):
    web(site([f"{SITE}/a"]), post_results=[403])
    assert run(monkeypatch, "--base-url", SITE) == 1
    assert "HTTP 403 — key not found" in capsys.readouterr().err


def test_an_undocumented_status_points_at_the_docs(web, monkeypatch, capsys):
    web(site([f"{SITE}/a"]), post_results=[418])
    assert run(monkeypatch, "--base-url", SITE) == 1
    assert "HTTP 418 — see indexnow.org" in capsys.readouterr().err


def test_missing_key_file_names_the_env_var(web, monkeypatch, capsys):
    pages = site([f"{SITE}/a"])
    del pages[f"{SITE}{indexnow.KEY_PATH}"]
    fake = web(pages)
    with pytest.raises(SystemExit) as exc:
        s.remote_key(SITE)
    assert "BIO3D_INDEXNOW_KEY" in str(exc.value) and "HTTP 404" in str(exc.value)
    assert run(monkeypatch, "--base-url", SITE) == 1
    assert "BIO3D_INDEXNOW_KEY" in capsys.readouterr().err
    assert fake.posts == []


def test_an_empty_sitemap_submits_nothing(web, monkeypatch):
    fake = web(site([]))
    with pytest.raises(SystemExit, match="nothing to submit"):
        run(monkeypatch, "--base-url", SITE)
    assert fake.posts == []


def test_run_as_a_script_exits_with_mains_status(web, monkeypatch):
    fake = web(site([f"{SITE}/a"]), post_results=[422])
    monkeypatch.setattr(sys, "argv", ["submit_indexnow.py", "--base-url", SITE])
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(s.__file__, run_name="__main__")
    assert exc.value.code == 1
    assert len(fake.posts) == 1


def test_dry_run_prints_a_truncated_payload_and_posts_nothing(web, monkeypatch, capsys):
    urls = [f"{SITE}/p{i}" for i in range(8)]
    fake = web(site(urls))
    assert run(monkeypatch, "--base-url", SITE, "--dry-run") == 0
    out = capsys.readouterr().out
    shown = json.loads(out[out.index("{") :])
    assert shown["urlList"] == urls[:5] + ["..."]
    assert shown["key"] == KEY
    assert fake.posts == []


def test_a_large_sitemap_is_split_at_the_documented_ceiling(web, monkeypatch):
    urls = [f"{SITE}/p{i}" for i in range(indexnow.MAX_URLS_PER_REQUEST + 3)]
    fake = web(site(urls))
    assert run(monkeypatch, "--base-url", SITE) == 0
    assert [len(p["urlList"]) for p in fake.posts] == [indexnow.MAX_URLS_PER_REQUEST, 3]
    assert [u for p in fake.posts for u in p["urlList"]] == urls


def test_the_default_base_url_is_the_production_site(web, monkeypatch):
    fake = web(site([f"{SITE}/a"]))
    assert run(monkeypatch) == 0
    assert fake.gets[0] == f"{SITE}/sitemap.xml"


# ------------------------------------------------------------------ regressions


def test_an_escaped_loc_is_submitted_as_the_url_it_names(web):
    """The app escapes `&` as `&amp;` in every `<loc>`; a text match submitted the escaped
    form, a URL the site does not serve."""
    urls = [f"{SITE}/models?kingdom=plantae&sort=elo", f"{SITE}/o/a<b>'c\""]
    web(site(urls))
    assert s.sitemap_urls(SITE) == urls


def test_a_loc_wrapped_over_lines_is_still_read(web):
    """XML allows whitespace around the URL; a single-line text match dropped it silently."""
    body = (
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
        f"<url>\n  <loc>\n    {SITE}/a\n  </loc>\n</url>"
        f"<url><loc><![CDATA[{SITE}/b?x=1&y=2]]></loc></url>"
        "</urlset>"
    )
    web({f"{SITE}/sitemap.xml": body})
    assert s.sitemap_urls(SITE) == [f"{SITE}/a", f"{SITE}/b?x=1&y=2"]


def test_a_url_listed_twice_is_submitted_once(web, monkeypatch):
    fake = web(site([f"{SITE}/a", f"{SITE}/b", f"{SITE}/a"]))
    assert run(monkeypatch, "--base-url", SITE) == 0
    assert fake.posts[0]["urlList"] == [f"{SITE}/a", f"{SITE}/b"]


def test_image_locs_are_not_page_urls(web):
    """An image-sitemap extension's `<image:loc>` names an image, not a page."""
    body = (
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9" '
        'xmlns:image="http://www.google.com/schemas/sitemap-image/1.1">'
        f"<url><loc>{SITE}/a</loc><image:image><image:loc>{SITE}/a.png</image:loc>"
        "</image:image></url></urlset>"
    )
    web({f"{SITE}/sitemap.xml": body})
    assert s.sitemap_urls(SITE) == [f"{SITE}/a"]


def test_a_sitemap_that_is_not_xml_is_refused_by_name(web):
    web({f"{SITE}/sitemap.xml": "<html><body>Maintenance</body>"})
    with pytest.raises(SystemExit, match="sitemap.xml"):
        s.sitemap_urls(SITE)


@pytest.mark.parametrize(
    "body",
    [
        "",
        "  \n",
        "<!doctype html><html><body>Not here</body></html>",
        "short",
        "x" * 129,
        "has space in it",
        "\ufeffabc123def456",
        "abc123def456\x00",
    ],
)
def test_a_key_file_that_holds_no_key_is_refused_there(web, body):
    """remote_key's docstring: fail loudly if the live site is not serving the key. An empty
    body, an HTML page or a malformed key passed through, and the run ended in a ValueError
    blaming the local env var, or in the 403 the check exists to avoid."""
    web({f"{SITE}{indexnow.KEY_PATH}": body})
    with pytest.raises(SystemExit, match="indexnow-key.txt"):
        s.remote_key(SITE)


@pytest.mark.parametrize("key", ["abcdefgh", "A" * 128, "abc123def456-0000", "0-0-0-0-"])
def test_a_documented_key_is_accepted(web, key):
    web({f"{SITE}{indexnow.KEY_PATH}": f"  {key}\r\n"})
    assert s.remote_key(SITE) == key


def test_the_key_is_checked_on_the_host_the_api_will_check(web, monkeypatch, capsys):
    """Run against the fly.dev alias while the sitemap names the custom domain: the API reads
    keyLocation on the custom domain, so that is where the key must be served. The check read
    it from --base-url and POSTed into a 403."""
    alias = "https://taxon3d.fly.dev"
    pages = {
        f"{alias}/sitemap.xml": sitemap([f"{SITE}/a"]),
        f"{alias}{indexnow.KEY_PATH}": KEY,
        f"{SITE}{indexnow.KEY_PATH}": 404,
    }
    fake = web(pages)
    assert run(monkeypatch, "--base-url", alias) == 1
    assert fake.posts == []
    assert f"{SITE}{indexnow.KEY_PATH}" in capsys.readouterr().err


def test_the_alias_works_when_the_canonical_host_serves_the_key(web, monkeypatch):
    alias = "https://taxon3d.fly.dev"
    pages = {
        f"{alias}/sitemap.xml": sitemap([f"{SITE}/a"]),
        f"{SITE}{indexnow.KEY_PATH}": KEY,
    }
    fake = web(pages)
    assert run(monkeypatch, "--base-url", alias) == 0
    assert fake.posts[0]["keyLocation"] == f"{SITE}{indexnow.KEY_PATH}"


def test_one_relative_loc_does_not_abort_the_submission(web, monkeypatch, capsys):
    """One `<loc>` that is not an absolute URL made the whole list mixed-host, and
    build_payload's ValueError ended the run with nothing submitted."""
    fake = web(site([f"{SITE}/a", "/relative", "", f"{SITE}/b", "http://[::1"]))
    assert run(monkeypatch, "--base-url", SITE) == 1
    assert [p["urlList"] for p in fake.posts] == [[f"{SITE}/a", f"{SITE}/b"]]
    err = capsys.readouterr().err
    assert "/relative" in err and "http://[::1" in err


def test_a_sitemap_spanning_hosts_is_submitted_per_host(web, monkeypatch):
    other = "https://www.taxon3d.org"
    fake = web(
        site([f"{SITE}/a", f"{other}/b", f"{SITE}/c"], extra={f"{other}{indexnow.KEY_PATH}": KEY})
    )
    assert run(monkeypatch, "--base-url", SITE) == 0
    assert [(p["host"], p["urlList"]) for p in fake.posts] == [
        ("taxon3d.org", [f"{SITE}/a", f"{SITE}/c"]),
        ("www.taxon3d.org", [f"{other}/b"]),
    ]


def test_a_host_without_a_key_skips_only_that_host(web, monkeypatch):
    fake = web(site([f"{SITE}/a", "https://cdn.example/x.glb"]))
    assert run(monkeypatch, "--base-url", SITE) == 1
    assert [p["urlList"] for p in fake.posts] == [[f"{SITE}/a"]]


@pytest.mark.parametrize(
    "error",
    [urllib.error.URLError("dns"), TimeoutError("timed out"), ConnectionResetError("reset")],
)
def test_a_network_failure_on_one_batch_does_not_drop_the_next(web, monkeypatch, capsys, error):
    """A timeout on batch one propagated out of submit() and batch two was never sent."""
    monkeypatch.setattr(indexnow, "MAX_URLS_PER_REQUEST", 2)
    urls = [f"{SITE}/p{i}" for i in range(4)]
    fake = web(site(urls), post_results=[error, 200])
    assert run(monkeypatch, "--base-url", SITE) == 1
    assert [p["urlList"] for p in fake.posts] == [urls[:2], urls[2:]]
    assert "failed" in capsys.readouterr().err


def test_dry_run_does_not_invent_urls(web, monkeypatch, capsys):
    """Three URLs printed as three plus "...", a payload longer than the one that would be
    sent."""
    urls = [f"{SITE}/a", f"{SITE}/b", f"{SITE}/c"]
    web(site(urls))
    assert run(monkeypatch, "--base-url", SITE, "--dry-run") == 0
    out = capsys.readouterr().out
    assert json.loads(out[out.index("{") :])["urlList"] == urls


@pytest.mark.parametrize("base", ["taxon3d.org", "ftp://taxon3d.org", "https://", "http://[::1"])
def test_a_base_url_that_is_not_http_is_a_usage_error(web, monkeypatch, capsys, base):
    """A missing scheme ended in urllib's "unknown url type" ValueError traceback."""
    fake = web({})
    with pytest.raises(SystemExit) as exc:
        run(monkeypatch, "--base-url", base)
    assert exc.value.code == 2
    assert "--base-url" in capsys.readouterr().err
    assert fake.gets == []


# ------------------------------------------------------------------ properties

FAST = settings(
    max_examples=60,
    deadline=None,
    derandomize=True,
    database=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)

_path = st.text(
    alphabet=st.characters(exclude_categories=("Cs", "Cc"), exclude_characters="\ufffe\uffff"),
    max_size=12,
).map(lambda p: p.strip())
_hosts = st.sampled_from(["taxon3d.org", "www.taxon3d.org", "mirror.example"])


@FAST
@given(st.lists(_path, max_size=20))
def test_sitemap_round_trips_every_url_once_in_order(monkeypatch, paths):
    urls = [f"{SITE}/{p}" for p in paths]
    monkeypatch.setattr(urllib.request, "urlopen", FakeWeb({f"{SITE}/sitemap.xml": sitemap(urls)}))
    assert s.sitemap_urls(SITE) == list(dict.fromkeys(urls))


@FAST
@given(
    st.lists(st.tuples(_hosts, _path), min_size=1, max_size=25),
    st.lists(st.sampled_from(["", "/rel", "mailto:x@y", "//no-scheme/a"]), max_size=3),
    st.sets(_hosts),
    st.integers(1, 4),
)
def test_every_submittable_url_is_posted_once_to_its_own_host(
    monkeypatch, entries, junk, keyless, ceiling
):
    monkeypatch.setattr(indexnow, "MAX_URLS_PER_REQUEST", ceiling)
    monkeypatch.setattr(sys, "argv", ["submit_indexnow.py", "--base-url", SITE])
    urls = [f"https://{h}/{p}" for h, p in entries] + junk
    pages = {f"{SITE}/sitemap.xml": sitemap(urls)}
    for h in {"taxon3d.org", "www.taxon3d.org", "mirror.example"} - keyless:
        pages[f"https://{h}{indexnow.KEY_PATH}"] = KEY
    fake = FakeWeb(pages)
    monkeypatch.setattr(urllib.request, "urlopen", fake)

    rc = s.main()

    unique = list(dict.fromkeys(urls))
    expected = [
        u for u in unique if u.startswith("https://") and u[8:].split("/")[0] not in keyless
    ]
    posted = [u for p in fake.posts for u in p["urlList"]]
    assert sorted(posted) == sorted(expected)
    assert len(posted) == len(set(posted))
    for p in fake.posts:
        assert 1 <= len(p["urlList"]) <= ceiling
        assert p["keyLocation"] == f"https://{p['host']}{indexnow.KEY_PATH}"
        assert all(u.startswith(f"https://{p['host']}/") for u in p["urlList"])
    assert rc == (0 if len(expected) == len(unique) else 1)


@FAST
@given(st.text(max_size=140))
def test_remote_key_returns_a_documented_key_or_refuses(monkeypatch, body):
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        FakeWeb({f"{SITE}{indexnow.KEY_PATH}": body.encode("utf-8", "surrogatepass")}),
    )
    try:
        key = s.remote_key(SITE)
    except SystemExit:
        return
    assert key == body.strip()
    assert 8 <= len(key) <= 128
    assert all(c.isascii() and (c.isalnum() or c == "-") for c in key)
