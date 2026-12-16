"""Property tests for scripts/source_reference_gallery.py's main invariants.

Derandomized, like tests/test_property_fuzz.py. Every network call is stubbed.

  * a pool walk returns the first n distinct admissible photos, in order, and never more;
  * the curated set topped up from the observation pool fills to min(n, what both pools hold);
  * every admitted photo carries a licence the one allowlist admits;
  * a re-source is all-or-nothing: whichever download fails, the gallery the app reads is either
    the old one exactly or the new one exactly, and no staging dir is left behind;
  * a roster name in any casing is read as its roster spelling, and nothing else is renamed.
"""

from __future__ import annotations

import io
import json
import tempfile
import urllib.error
import urllib.parse
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from app.licensing import REDISTRIBUTABLE_LICENSES
from scripts import source_reference_gallery as srg

SETTINGS = settings(
    max_examples=200,
    derandomize=True,
    database=None,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
)

_CODES = st.sampled_from(["cc0", "cc-by", "cc-by-sa", "cc-by-nc", "cc-by-nd", "c", None, ""])
_IDS = st.integers(min_value=1, max_value=12)
_PHOTOS = st.lists(st.tuples(_IDS, _CODES), max_size=20)


def _inat(pid: int, code) -> dict:
    return {"id": pid, "license_code": code, "url": f"https://i.example/{pid}/square.jpg"}


def _admissible(photos) -> list[int]:
    """Oracle: distinct ids, first occurrence order, of photos whose licence is admitted."""
    out: list[int] = []
    for pid, code in photos:
        if srg._INAT_LICENCE.get(code or "") in REDISTRIBUTABLE_LICENSES and pid not in out:
            out.append(pid)
    return out


@SETTINGS
@given(
    rows=st.lists(st.one_of(st.none(), _IDS.map(lambda i: {"photo_id": i}))), n=st.integers(-3, 25)
)
def test_first_unique_is_the_first_n_distinct_rows(rows, n):
    got = srg._first_unique(iter(rows), n)
    oracle: list[int] = []
    for r in rows:
        if r and r["photo_id"] not in oracle:
            oracle.append(r["photo_id"])
    assert [r["photo_id"] for r in got] == oracle[: max(n, 0)]


@SETTINGS
@given(curated=_PHOTOS, observed=_PHOTOS, n=st.integers(1, 15))
def test_the_topped_up_gallery_fills_to_what_the_pools_hold(monkeypatch, curated, observed, n):
    def _get(url):
        if "/v1/taxa/" in url:
            return {"results": [{"taxon_photos": [{"photo": _inat(*p)} for p in curated]}]}
        per_page = int(urllib.parse.parse_qs(urllib.parse.urlparse(url).query)["per_page"][0])
        return {"results": [{"photos": [_inat(*p)]} for p in observed][:per_page]}

    monkeypatch.setattr(srg, "_get", _get)
    rows = srg._cc_photos(99, n)
    ids = [r["photo_id"] for r in rows]

    cur = _admissible(curated)
    pool = cur + [i for i in _admissible(observed[: max(3 * n, 12)]) if i not in cur]
    assert ids == pool[:n]
    assert all(r["license"] in REDISTRIBUTABLE_LICENSES for r in rows)


@SETTINGS
@given(
    labels=st.lists(
        st.tuples(
            st.integers(1, 30),
            st.sampled_from(
                ["CC0", "CC BY 4.0", "CC BY-SA 3.0", "CC BY-NC 2.0", "Public domain", "", "GFDL"]
            ),
            st.text(max_size=30),
        ),
        max_size=25,
    ),
    n=st.integers(1, 10),
)
def test_commons_admits_only_gallery_licences_and_credits_each(monkeypatch, labels, n):
    pages = {
        str(i): {
            "pageid": pid,
            "imageinfo": [
                {
                    "url": f"https://c.example/{pid}.jpg",
                    "extmetadata": {
                        "LicenseShortName": {"value": lic},
                        "Artist": {"value": artist},
                    },
                }
            ],
        }
        for i, (pid, lic, artist) in enumerate(labels)
    }
    monkeypatch.setattr(srg, "_get", lambda url: {"query": {"pages": pages}})
    rows = srg._commons_photos("rose", n)
    assert len(rows) <= n
    assert len({r["photo_id"] for r in rows}) == len(rows)
    for r in rows:
        assert r["license"] in srg.GALLERY_LICENSES <= REDISTRIBUTABLE_LICENSES
        assert r["attribution"].endswith(f"{r['license']} via Wikimedia Commons")
        assert "\n" not in r["attribution"]


@SETTINGS
@given(raw=st.text())
def test_plain_text_is_one_trimmed_line(raw):
    out = srg._plain_text(raw)
    assert out == out.strip()
    assert "  " not in out
    assert not any(c in out for c in "\n\r\t")


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


@SETTINGS
@given(
    old_count=st.integers(0, 4),
    new_count=st.integers(1, 5),
    fail_at=st.one_of(st.none(), st.integers(0, 4)),
)
def test_a_resource_is_all_or_nothing(monkeypatch, old_count, new_count, fail_at):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "gallery"
        monkeypatch.setattr(srg, "GALLERY_ROOT", root)
        monkeypatch.setattr(srg.time, "sleep", lambda s: None)
        d = root / "zea_mays"
        old: dict[str, tuple] = {}
        if old_count:
            d.mkdir(parents=True)
            manifest = []
            for i in range(1, old_count + 1):
                (d / f"{i}.jpg").write_bytes(b"old%d" % i)
                manifest.append({"file": f"{i}.jpg", "attribution": f"old {i}", "passed_qa": True})
                old[f"{i}.jpg"] = (f"old {i}", b"old%d" % i)
            (d / "manifest.json").write_text(json.dumps(manifest))

        photos = [
            {"photo_id": 100 + i, "attribution": f"new {i}", "url": f"https://p/{i}"}
            for i in range(new_count)
        ]
        failing = None if fail_at is None or fail_at >= new_count else photos[fail_at]["url"]

        def urlopen(req, timeout=None):
            if req.full_url == failing:
                raise urllib.error.URLError("reset")
            return _Resp(b"new:" + req.full_url.encode())

        monkeypatch.setattr(srg.urllib.request, "urlopen", urlopen)
        monkeypatch.setattr(srg, "_resolve_taxon_id", lambda b: 1)
        monkeypatch.setattr(srg, "_cc_photos", lambda *a, **k: photos)

        if failing:
            with pytest.raises(urllib.error.URLError):
                srg.source_taxon("Zea mays", new_count, True)
        else:
            srg.source_taxon("Zea mays", new_count, True)

        served = {}
        if (d / "manifest.json").exists():
            for item in json.loads((d / "manifest.json").read_text()):
                served[item["file"]] = (item["attribution"], (d / item["file"]).read_bytes())
        new = {
            f"{i + 1}.jpg": (p["attribution"], b"new:" + p["url"].encode())
            for i, p in enumerate(photos)
        }
        assert served == (old if failing else new)
        on_disk = sorted(p.name for p in d.iterdir()) if d.exists() else []
        assert on_disk == sorted([*served, "manifest.json"] if served else [])
        # No staging dir survives, whatever happened.
        assert not root.exists() or [p.name for p in root.iterdir()] in ([], ["zea_mays"])


_ROSTER = sorted(srg._ROSTER_NAMES.values())


@SETTINGS
@given(name=st.sampled_from(_ROSTER), flips=st.lists(st.booleans(), min_size=40, max_size=40))
def test_any_casing_of_a_roster_name_reads_as_its_roster_spelling(name, flips):
    cased = "".join(c.upper() if f else c.lower() for c, f in zip(name, flips))
    assert srg._roster_name(f"  {cased} ") == name
    assert srg._slug(srg._roster_name(cased)) == srg._slug(name)


@SETTINGS
@given(name=st.text(max_size=40))
def test_a_name_no_roster_lists_is_left_exactly_as_given(name):
    if name.strip().casefold() in srg._ROSTER_NAMES:
        return
    assert srg._roster_name(name) == name
