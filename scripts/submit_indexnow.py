#!/usr/bin/env python3
"""Submit this site's sitemap URLs to IndexNow.

One POST reaches Bing, Yandex, Seznam and Naver. Unlike Search Console it needs no account —
the key file on the domain is the proof of ownership — which is why this can live in the repo
and be run from anywhere.

Usage:

    # what would be submitted; reads the sitemap and key file, sends nothing to IndexNow
    python scripts/submit_indexnow.py --dry-run

    # for real, against the live site
    python scripts/submit_indexnow.py --base-url https://taxon3d.org

The key must already be served at `/indexnow-key.txt` on every host the sitemap names (the
`keyLocation` the API reads; normally that is `<base-url>` itself) — that is the app reading
BIO3D_INDEXNOW_KEY (see app/indexnow.py), so a deploy without the env var set will be refused
here rather than earning a 403 from the API. A host whose key file is missing or malformed, and
a `<loc>` that is not an absolute http(s) URL, are reported and skipped; the rest is still
submitted, and the exit status is 1. Run it after a deploy that adds or changes URLs;
running it when nothing changed is not harmful but wastes everyone's quota.

Deliberately reads the URL list from the LIVE sitemap rather than rebuilding it locally: the
point is to submit what the site actually serves, and a locally-computed list could differ from
the deployed one — which is exactly the class of drift the sitemap work has been fixing.
"""

from __future__ import annotations

import argparse
import http.client
import json
import re
import sys
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET  # nosec B405 - parses the operator's own sitemap; see sitemap_urls
from pathlib import Path
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import indexnow  # noqa: E402

TIMEOUT = 30
UA = "bio3d-arena/0.1 (+https://github.com/musharna/taxon3d; indexnow submitter)"

#: The documented key format (app/indexnow.py, indexnow.org/documentation): 8-128 characters
#: of [a-zA-Z0-9-]. Anything else is refused by the API, so it is refused here first.
_KEY = re.compile(r"[A-Za-z0-9-]{8,128}")

#: `<loc>` in the sitemap namespace, or with none. An extension's `<image:loc>` is not a page.
_LOC_TAGS = ("{http://www.sitemaps.org/schemas/sitemap/0.9}loc", "loc")


class KeyNotServed(SystemExit):
    """The live site is not serving a usable key at a `keyLocation` the API will read."""


def _fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:  # nosec B310 - operator's --base-url (default https://taxon3d.org)
        return r.read()


def sitemap_urls(base_url: str) -> list[str]:
    """Every `<loc>` in the live sitemap, as the URL it names: each once, in sitemap order.

    Parsed as XML, not matched as text: the app writes each `<loc>` through
    `xml.sax.saxutils.escape`, so a URL with `&` arrives as `&amp;`, and XML also allows the
    URL to sit on its own line or in a CDATA section. A text match submitted the escaped form
    (a URL the site does not serve) and silently dropped the other two.

    The input is the operator's own site, and ElementTree neither resolves external entities
    nor (with the expat Python ships) lets internal ones expand without bound.
    """
    url = f"{base_url}/sitemap.xml"
    try:
        root = ET.fromstring(_fetch(url))  # nosec B314 - see docstring
    except ET.ParseError as e:
        raise SystemExit(f"{url} is not a well-formed sitemap ({e})") from e
    locs = ((el.text or "").strip() for el in root.iter() if el.tag in _LOC_TAGS)
    return list(dict.fromkeys(locs))


def remote_key(base_url: str) -> str:
    """The key the LIVE site is serving. Fail loudly if it is not."""
    url = f"{base_url}{indexnow.KEY_PATH}"
    try:
        body = _fetch(url)
    except urllib.error.HTTPError as e:
        raise KeyNotServed(
            f"no key file at {url} (HTTP {e.code}). The deploy needs "
            "BIO3D_INDEXNOW_KEY set — without it the API would answer 403 and the reason "
            "would be several steps removed from the cause."
        ) from e
    key = body.decode("utf-8", "replace").strip()
    if not _KEY.fullmatch(key):
        shown = key if len(key) <= 40 else key[:40] + "..."
        raise KeyNotServed(
            f"{url} answered, but not with an IndexNow key (8-128 characters of "
            f"[a-zA-Z0-9-]): got {shown!r}. Check BIO3D_INDEXNOW_KEY on the deploy — the API "
            "would answer 403."
        )
    return key


def _by_origin(urls: list[str]) -> tuple[dict[str, list[str]], list[str]]:
    """Group submittable URLs by `scheme://host`, the unit one POST and one key file cover;
    return the `<loc>` entries that are not absolute http(s) URLs separately."""
    groups: dict[str, list[str]] = {}
    unusable: list[str] = []
    for u in urls:
        try:
            parts = urlsplit(u)
        except ValueError:  # e.g. an unterminated IPv6 literal
            unusable.append(u)
            continue
        if parts.scheme not in ("http", "https") or not parts.netloc:
            unusable.append(u)
            continue
        groups.setdefault(f"{parts.scheme}://{parts.netloc}", []).append(u)
    return groups, unusable


def submit(payload: dict, *, dry_run: bool) -> int:
    if dry_run:
        shown = payload["urlList"][:5] + (["..."] if len(payload["urlList"]) > 5 else [])
        print(json.dumps({**payload, "urlList": shown}, indent=2))
        return 0
    req = urllib.request.Request(
        indexnow.ENDPOINT,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json; charset=utf-8", "User-Agent": UA},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as r:  # nosec B310 - indexnow.ENDPOINT constant
            print(f"  HTTP {r.status} — {_MEANING.get(r.status, 'see indexnow.org')}")
            return 0
    except urllib.error.HTTPError as e:
        print(f"  HTTP {e.code} — {_MEANING.get(e.code, 'see indexnow.org')}", file=sys.stderr)
        return 1
    except (OSError, http.client.HTTPException) as e:  # URLError, timeouts, dropped connections
        # One batch's failure is that batch's: the next one is still sent, and the run exits 1.
        print(f"  request failed: {e!r}", file=sys.stderr)
        return 1


#: Documented at indexnow.org/documentation (checked 2026-07-30). 202 is a SUCCESS: the
#: submission was accepted and the key is being validated asynchronously.
_MEANING = {
    200: "accepted",
    202: "accepted, key validation pending",
    400: "malformed request",
    403: "key not found or does not match the key file",
    422: "a URL does not belong to the declared host",
    429: "rate limited",
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", default="https://taxon3d.org")
    ap.add_argument("--dry-run", action="store_true", help="print the payload, send nothing")
    args = ap.parse_args()

    base = args.base_url.rstrip("/")
    try:
        parts = urlsplit(base)
    except ValueError:
        parts = None
    if parts is None or parts.scheme not in ("http", "https") or not parts.netloc:
        ap.error(f"--base-url must be an absolute http(s) URL, got {args.base_url!r}")

    urls = sitemap_urls(base)
    if not urls:
        raise SystemExit(f"no <loc> entries in {base}/sitemap.xml — nothing to submit")
    groups, unusable = _by_origin(urls)

    print(f"{len(urls)} URLs from {base}/sitemap.xml")
    rc = 0
    if unusable:
        print(
            f"skipping {len(unusable)} <loc> entries that are not absolute http(s) URLs: "
            f"{unusable[:10]!r}",
            file=sys.stderr,
        )
        rc = 1
    # The API checks the key at keyLocation, which is on the URLs' own host — not necessarily
    # --base-url (the fly.dev alias serves a sitemap naming the custom domain). So the key is
    # checked there, once per host, and a host without one skips only its own URLs.
    for origin, group in groups.items():
        try:
            key = remote_key(origin)
        except KeyNotServed as e:
            print(e, file=sys.stderr)
            rc = 1
            continue
        print(f"{len(group)} URLs on {origin}, key served at {origin}{indexnow.KEY_PATH}")
        for batch in indexnow.batches(group):
            print(f"submitting {len(batch)} URLs...")
            rc |= submit(indexnow.build_payload(batch, key=key), dry_run=args.dry_run)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
