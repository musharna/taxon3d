"""A fake `playwright.sync_api` for scripts/render_spotlight.py's browser capture.

The fake page does what a browser does with the page the capture's local server returns:
fetches /_render.html, reads the <model-viewer> src out of it as an HTML parser would,
resolves it against the page URL (dropping any fragment, removing dot segments,
percent-encoding what a browser encodes) and fetches that URL from the same server. A GLB it
cannot fetch never reaches `loaded`, so the wait times out as it would in Chromium. The
"screenshot" is b"PNG:" + the GLB bytes, so a test can tell which file was rendered.
"""

from __future__ import annotations

import html.parser
import sys
import types
import urllib.error
import urllib.parse
import urllib.request


class FakeTimeout(Exception):
    pass


class _MVSrc(html.parser.HTMLParser):
    def __init__(self):
        super().__init__()
        self.src = None

    def handle_starttag(self, tag, attrs):
        if tag == "model-viewer":
            self.src = dict(attrs).get("src")


_NO_PROXY = urllib.request.build_opener(urllib.request.ProxyHandler({}))
# What a browser leaves as-is when it serializes a URL path: it percent-encodes spaces,
# quotes, angle brackets, controls and non-ASCII, and keeps existing %-escapes.
_BROWSER_SAFE = "/:?#[]@!$&'()*+,;=%~"


class FakePage:
    def __init__(self, browser):
        self.browser = browser
        self.closed = False
        self.glb = None

    def goto(self, url):
        body = _NO_PROXY.open(url).read().decode()
        parser = _MVSrc()
        parser.feed(body)
        target = urllib.parse.urldefrag(urllib.parse.urljoin(url, parser.src))[0]
        target = urllib.parse.quote(target, safe=_BROWSER_SAFE)
        self.browser.fetched.append(urllib.parse.urlsplit(target).path)
        try:
            self.glb = _NO_PROXY.open(target).read()
        except urllib.error.HTTPError:
            self.glb = None  # model-viewer never reaches `loaded`

    def wait_for_function(self, expr, arg=None, timeout=None):
        if self.glb is None:
            raise FakeTimeout(f"Timeout {timeout}ms exceeded")

    def locator(self, sel):
        assert sel == "#mv"
        return types.SimpleNamespace(screenshot=lambda: b"PNG:" + self.glb)

    def close(self):
        self.closed = True


class FakeBrowser:
    def __init__(self):
        self.pages = []
        self.fetched = []
        self.closed = False

    def new_page(self, viewport):
        assert viewport == {"width": 512, "height": 512}
        page = FakePage(self)
        self.pages.append(page)
        return page

    def close(self):
        self.closed = True


class FakePlaywright:
    def __init__(self):
        self.browser = FakeBrowser()
        self.stopped = False
        self.launch_error = None
        self.chromium = types.SimpleNamespace(launch=self._launch)

    def _launch(self):
        if self.launch_error:
            raise self.launch_error
        return self.browser

    def stop(self):
        self.stopped = True


def install(monkeypatch) -> FakePlaywright:
    """Make `from playwright.sync_api import sync_playwright` return the fake."""
    pw = FakePlaywright()
    mod = types.ModuleType("playwright.sync_api")
    mod.sync_playwright = lambda: types.SimpleNamespace(start=lambda: pw)
    monkeypatch.setitem(sys.modules, "playwright", types.ModuleType("playwright"))
    monkeypatch.setitem(sys.modules, "playwright.sync_api", mod)
    return pw
