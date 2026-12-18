"""Correctness review of scripts/source_reference_gallery.py (2026-12-15).

Every network call is stubbed: `_get` for the JSON APIs and `urllib.request.urlopen` for the
photo downloads. `GALLERY_ROOT` points at a tmp dir and `time.sleep` is a no-op.

Each regression below was seen failing on the unfixed module, and sits beside a positive
control that the valid path still works.
"""

from __future__ import annotations

import io
import json
import urllib.error
import urllib.parse

import pytest

from scripts import source_reference_gallery as srg


# --- harness ----------------------------------------------------------------------------------


class _Resp(io.BytesIO):
    """What `urlopen` returns, as a context manager."""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


def _fake_urlopen(bodies: dict[str, bytes | Exception]):
    """Serve each URL's bytes, or raise the Exception given for it."""
    calls: list[str] = []

    def urlopen(req, timeout=None):
        url = req.full_url if hasattr(req, "full_url") else req
        calls.append(url)
        body = bodies[url]
        if isinstance(body, Exception):
            raise body
        return _Resp(body)

    urlopen.calls = calls
    return urlopen


@pytest.fixture
def gallery(tmp_path, monkeypatch):
    root = tmp_path / "gallery"
    monkeypatch.setattr(srg, "GALLERY_ROOT", root)
    monkeypatch.setattr(srg.time, "sleep", lambda s: None)
    return root


def _photo(pid: int, *, lic="CC BY 4.0") -> dict:
    return {
        "photo_id": pid,
        "license": srg._commons_licence(lic),
        "attribution": f"author {pid}",
        "url": f"https://photos.example/{pid}.jpg",
        "source": "wikimedia-commons",
    }


def _seed_gallery(root, slug: str, files: dict[str, bytes], *, attribution="old author") -> list:
    d = root / slug
    d.mkdir(parents=True)
    manifest = []
    for fn, data in files.items():
        (d / fn).write_bytes(data)
        manifest.append(
            {"file": fn, "attribution": attribution, "passed_qa": True, "url": f"old/{fn}"}
        )
    (d / "manifest.json").write_text(json.dumps(manifest))
    return manifest


def _served(root, slug: str) -> dict[str, tuple[str, bytes]]:
    """What the app would show: every manifest entry with the bytes its file now holds."""
    d = root / slug
    mpath = d / "manifest.json"
    if not mpath.exists():
        return {}
    return {
        i["file"]: (i.get("attribution"), (d / i["file"]).read_bytes())
        for i in json.loads(mpath.read_text())
    }


# --- 1. a failed --force re-source must not relabel the old gallery ---------------------------


def test_a_failed_force_resource_leaves_every_served_photo_with_its_own_credit(
    gallery, monkeypatch
):
    """The old manifest carries `passed_qa: true` and the old authors' credit. Writing the new
    photos over 1.jpg..k.jpg in place and then failing on photo k+1 left that manifest pointing at
    the NEW bytes: unjudged photos reached voters, credited to someone who did not take them."""
    _seed_gallery(gallery, "zea_mays", {"1.jpg": b"old-1", "2.jpg": b"old-2"})
    before = _served(gallery, "zea_mays")
    new = [_photo(11), _photo(12)]
    monkeypatch.setattr(srg, "_resolve_taxon_id", lambda b: 1)
    monkeypatch.setattr(srg, "_cc_photos", lambda *a, **k: new)
    monkeypatch.setattr(
        srg.urllib.request,
        "urlopen",
        _fake_urlopen({new[0]["url"]: b"new-1", new[1]["url"]: urllib.error.URLError("reset")}),
    )
    with pytest.raises(urllib.error.URLError):
        srg.source_taxon("Zea mays", 2, True)
    assert _served(gallery, "zea_mays") == before


def test_a_failed_first_source_leaves_no_orphan_files(gallery, monkeypatch):
    new = [_photo(11), _photo(12)]
    monkeypatch.setattr(srg, "_resolve_taxon_id", lambda b: 1)
    monkeypatch.setattr(srg, "_cc_photos", lambda *a, **k: new)
    monkeypatch.setattr(
        srg.urllib.request,
        "urlopen",
        _fake_urlopen({new[0]["url"]: b"new-1", new[1]["url"]: urllib.error.URLError("reset")}),
    )
    with pytest.raises(urllib.error.URLError):
        srg.source_taxon("Zea mays", 2, True)
    leftovers = [p for p in gallery.rglob("*") if p.is_file()] if gallery.exists() else []
    assert leftovers == []


def test_a_smaller_force_resource_removes_the_photos_it_no_longer_lists(gallery, monkeypatch):
    """Re-sourcing 3 photos as 1 left 2.jpg and 3.jpg on disk under no manifest entry."""
    _seed_gallery(gallery, "zea_mays", {"1.jpg": b"a", "2.jpg": b"b", "3.jpg": b"c"})
    new = [_photo(11)]
    monkeypatch.setattr(srg, "_resolve_taxon_id", lambda b: 1)
    monkeypatch.setattr(srg, "_cc_photos", lambda *a, **k: new)
    monkeypatch.setattr(srg.urllib.request, "urlopen", _fake_urlopen({new[0]["url"]: b"new-1"}))
    assert srg.source_taxon("Zea mays", 1, True) == {
        "taxon": "Zea mays",
        "status": "sourced",
        "n": 1,
    }
    assert sorted(p.name for p in (gallery / "zea_mays").iterdir()) == ["1.jpg", "manifest.json"]


def test_a_successful_force_resource_replaces_files_and_manifest_together(gallery, monkeypatch):
    """Positive control for the three above: a clean re-source serves only the new photos, each
    with its own credit, and drops the old QA verdicts (the new photos are unjudged)."""
    _seed_gallery(gallery, "zea_mays", {"1.jpg": b"old-1", "2.jpg": b"old-2"})
    new = [_photo(11), _photo(12)]
    monkeypatch.setattr(srg, "_resolve_taxon_id", lambda b: 1)
    monkeypatch.setattr(srg, "_cc_photos", lambda *a, **k: new)
    monkeypatch.setattr(
        srg.urllib.request,
        "urlopen",
        _fake_urlopen({new[0]["url"]: b"new-1", new[1]["url"]: b"new-2"}),
    )
    assert srg.source_taxon("Zea mays", 2, True)["status"] == "sourced"
    assert _served(gallery, "zea_mays") == {
        "1.jpg": ("author 11", b"new-1"),
        "2.jpg": ("author 12", b"new-2"),
    }
    manifest = json.loads((gallery / "zea_mays" / "manifest.json").read_text())
    assert manifest == [{"file": f"{i}.jpg", **p} for i, p in enumerate(new, 1)]
    assert not any("passed_qa" in m for m in manifest)
    # Nothing is left beside the gallery dir either (no staging dir survives).
    assert sorted(p.name for p in gallery.iterdir()) == ["zea_mays"]


def test_a_force_resource_keeps_files_this_script_did_not_write(gallery, monkeypatch):
    """Only the numbered photos this script names are ever replaced or removed."""
    _seed_gallery(gallery, "zea_mays", {"1.jpg": b"old-1", "notes.txt": b"keep me"})
    new = [_photo(11)]
    monkeypatch.setattr(srg, "_resolve_taxon_id", lambda b: 1)
    monkeypatch.setattr(srg, "_cc_photos", lambda *a, **k: new)
    monkeypatch.setattr(srg.urllib.request, "urlopen", _fake_urlopen({new[0]["url"]: b"n"}))
    srg.source_taxon("Zea mays", 1, True)
    assert (gallery / "zea_mays" / "notes.txt").read_bytes() == b"keep me"


# --- 2. the curated set topped up from an overlapping pool ------------------------------------


def _inat_photo(pid: int, code="cc-by") -> dict:
    return {
        "id": pid,
        "license_code": code,
        "attribution": f"(c) user {pid}",
        "url": f"https://static.inat.example/photos/{pid}/square.jpg",
    }


def _inat_stub(monkeypatch, curated: list[int], observed: list[int]):
    def _get(url):
        if "/v1/taxa/" in url:
            return {"results": [{"taxon_photos": [{"photo": _inat_photo(p)} for p in curated]}]}
        per_page = int(urllib.parse.parse_qs(urllib.parse.urlparse(url).query)["per_page"][0])
        obs = [{"photos": [_inat_photo(p)]} for p in observed][:per_page]
        return {"results": obs}

    monkeypatch.setattr(srg, "_get", _get)


def test_the_top_up_fills_the_gallery_when_the_pool_repeats_curated_photos(monkeypatch):
    """The curated taxon_photos are drawn from the most-faved observations, which is exactly what
    the top-up asks for first. Asking for only `n - len(out)` and then dropping the repeats left a
    gallery short although the pool held more: here 2 of 4, with photos 3 and 4 right there."""
    _inat_stub(monkeypatch, curated=[1, 2], observed=[1, 2, 3, 4, 5])
    rows = srg._cc_photos(99, 4)
    assert [r["photo_id"] for r in rows] == [1, 2, 3, 4]


def test_the_top_up_without_overlap_still_stops_at_n(monkeypatch):
    """Positive control: a disjoint pool fills to exactly n, curated photos first."""
    _inat_stub(monkeypatch, curated=[1], observed=[7, 8, 9, 10])
    rows = srg._cc_photos(99, 3)
    assert [r["photo_id"] for r in rows] == [1, 7, 8]


def test_a_full_curated_set_never_reaches_the_observation_pool(monkeypatch):
    calls: list[str] = []

    def _get(url):
        calls.append(url)
        return {"results": [{"taxon_photos": [{"photo": _inat_photo(p)} for p in (1, 2, 3)]}]}

    monkeypatch.setattr(srg, "_get", _get)
    assert [r["photo_id"] for r in srg._cc_photos(99, 2)] == [1, 2]
    assert len(calls) == 1


# --- 3. n <= 0 ---------------------------------------------------------------------------------


@pytest.mark.parametrize("n", [0, -1])
def test_a_non_positive_n_returns_no_observation_photos(monkeypatch, n):
    """The stop check ran AFTER the append, so asking for 0 photos returned 1."""
    _inat_stub(monkeypatch, curated=[], observed=[1, 2, 3])
    assert srg._cc_photos_from_observations(99, n) == []


@pytest.mark.parametrize("n", [0, -1])
def test_a_non_positive_n_returns_no_curated_photos(monkeypatch, n):
    _inat_stub(monkeypatch, curated=[1, 2, 3], observed=[4, 5])
    assert srg._cc_photos(99, n) == []


@pytest.mark.parametrize("n", [0, -1])
def test_a_non_positive_n_returns_no_commons_photos(monkeypatch, n):
    page = {
        "pageid": 1,
        "imageinfo": [
            {"thumburl": "https://x/1.jpg", "extmetadata": {"LicenseShortName": {"value": "CC0"}}}
        ],
    }
    monkeypatch.setattr(srg, "_get", lambda url: {"query": {"pages": {"1": page}}})
    assert srg._commons_photos("rose", n) == []


@pytest.mark.parametrize("n", [1, 2])
def test_a_positive_n_returns_exactly_n(monkeypatch, n):
    """Positive control for the three above."""
    _inat_stub(monkeypatch, curated=[], observed=[1, 2, 3])
    assert len(srg._cc_photos_from_observations(99, n)) == n


@pytest.mark.parametrize("n", [0, -3])
def test_source_taxon_refuses_a_non_positive_n_before_any_request(gallery, monkeypatch, n):
    monkeypatch.setattr(srg, "_get", lambda url: pytest.fail("no request expected"))
    with pytest.raises(ValueError, match="n must be"):
        srg.source_taxon("Zea mays", n, True)


@pytest.mark.parametrize("arg", ["0", "-2", "x"])
def test_the_cli_refuses_a_non_positive_n(monkeypatch, arg):
    monkeypatch.setattr("sys.argv", ["source_reference_gallery.py", "--n", arg])
    monkeypatch.setattr(srg, "source_taxon", lambda *a: pytest.fail("must not source"))
    with pytest.raises(SystemExit) as e:
        srg.main()
    assert e.value.code == 2


# --- 4. roster lookups vs. a case-insensitive resolver ----------------------------------------


@pytest.mark.parametrize("given", ["rosa", "ROSA", "Rosa"])
def test_rosa_goes_to_commons_whatever_its_case(gallery, monkeypatch, given):
    """The resolver matches names case-insensitively, so `--taxa rosa` resolved on iNaturalist to
    the Rosa genus and filled the rosa gallery from its WILD pool — the pool COMMONS_SEARCH exists
    to avoid, written to the same slug as the Commons gallery."""
    called = {}
    monkeypatch.setattr(srg, "_commons_photos", lambda s, n: called.setdefault("commons", s) and [])
    monkeypatch.setattr(srg, "_cc_photos", lambda *a, **k: called.setdefault("inat", a) and [])
    monkeypatch.setattr(srg, "_resolve_taxon_id", lambda b: 47216)
    srg.source_taxon(given, 8, True)
    assert "commons" in called and "inat" not in called


@pytest.mark.parametrize(
    "given,flag",
    [
        ("danaus plexippus", "adult_only"),
        ("DANAUS PLEXIPPUS", "adult_only"),
        ("zea mays", "cultivated"),
        ("canis lupus familiaris", "cultivated"),
    ],
)
def test_pool_rules_apply_whatever_the_case(gallery, monkeypatch, given, flag):
    seen = {}

    def _cc_photos(tid, n, *, cultivated=False, adult_only=False):
        seen.update(cultivated=cultivated, adult_only=adult_only)
        return []

    monkeypatch.setattr(srg, "_resolve_taxon_id", lambda b: seen.setdefault("asked", b) and 1)
    monkeypatch.setattr(srg, "_cc_photos", _cc_photos)
    srg.source_taxon(given, 8, True)
    assert seen[flag] is True


def test_the_inaturalist_name_translation_applies_whatever_the_case(gallery, monkeypatch):
    seen = {}

    def _get(url):
        seen["url"] = url
        return {"results": [{"id": 47144, "name": "Canis familiaris", "rank": "species"}]}

    monkeypatch.setattr(srg, "_get", _get)
    monkeypatch.setattr(srg, "_cc_photos", lambda *a, **k: [])
    srg.source_taxon("canis lupus familiaris", 8, True)
    assert "q=Canis+familiaris" in seen["url"]


def test_an_unlisted_taxon_keeps_its_name_and_gets_no_pool_rule(gallery, monkeypatch):
    """Positive control: canonicalising the roster names must not rename or reroute anything
    the rosters do not list."""
    seen = {}

    def _cc_photos(tid, n, *, cultivated=False, adult_only=False):
        seen.update(cultivated=cultivated, adult_only=adult_only)
        return []

    monkeypatch.setattr(srg, "_resolve_taxon_id", lambda b: seen.setdefault("asked", b) and 5)
    monkeypatch.setattr(srg, "_cc_photos", _cc_photos)
    assert srg.source_taxon("quercus robur", 8, True) == {
        "taxon": "quercus robur",
        "status": "no-cc-photos",
    }
    assert seen == {"asked": "quercus robur", "cultivated": False, "adult_only": False}


# --- paths no test reached before this review ---------------------------------------------------


def test_get_sends_the_project_user_agent_and_decodes_json(monkeypatch):
    seen = {}

    def urlopen(req, timeout=None):
        seen.update(url=req.full_url, ua=req.get_header("User-agent"), timeout=timeout)
        return _Resp(b'{"results": [1, "\\u00e9"]}')

    monkeypatch.setattr(srg.urllib.request, "urlopen", urlopen)
    assert srg._get("https://api.inaturalist.org/v1/taxa?q=x") == {"results": [1, "é"]}
    assert seen == {"url": "https://api.inaturalist.org/v1/taxa?q=x", "ua": srg.UA, "timeout": 30}


def test_an_existing_gallery_is_skipped_without_a_request(gallery, monkeypatch):
    _seed_gallery(gallery, "zea_mays", {"1.jpg": b"a", "2.jpg": b"b"})
    monkeypatch.setattr(srg, "_get", lambda url: pytest.fail("no request expected"))
    assert srg.source_taxon("Zea mays", 8, False) == {
        "taxon": "Zea mays",
        "status": "exists",
        "n": 2,
    }


def test_a_taxon_that_does_not_resolve_writes_nothing(gallery, monkeypatch):
    monkeypatch.setattr(srg, "_resolve_taxon_id", lambda b: None)
    assert srg.source_taxon("Nonesuch nullus", 8, True) == {
        "taxon": "Nonesuch nullus",
        "status": "no-taxon",
    }
    assert not gallery.exists()


def test_an_empty_pool_writes_nothing(gallery, monkeypatch):
    monkeypatch.setattr(srg, "_resolve_taxon_id", lambda b: 3)
    monkeypatch.setattr(srg, "_cc_photos", lambda *a, **k: [])
    assert srg.source_taxon("Zea mays", 8, True)["status"] == "no-cc-photos"
    assert not gallery.exists()


def test_photo_rows_need_an_admissible_licence_and_a_url():
    assert srg._photo_row({"id": 1, "license_code": "cc-by-nc", "url": "u/square.jpg"}) is None
    assert srg._photo_row({"id": 1, "license_code": None, "url": "u/square.jpg"}) is None
    assert srg._photo_row({"id": 1, "license_code": "cc0", "url": ""}) is None
    assert srg._photo_row({"id": 1, "license_code": "cc0", "url": "u/1/square.jpg"}) == {
        "photo_id": 1,
        "license": "CC0-1.0",
        "attribution": "",
        "url": "u/1/medium.jpg",
        "source": "inaturalist",
    }


def test_a_commons_file_with_no_url_is_dropped():
    page = {"pageid": 1, "imageinfo": [{"extmetadata": {"LicenseShortName": {"value": "CC0"}}}]}
    assert srg._commons_row(page) is None


def test_a_commons_file_with_no_artist_is_still_credited_to_its_licence():
    page = {
        "pageid": 9,
        "imageinfo": [
            {"url": "https://x/9.jpg", "extmetadata": {"LicenseShortName": {"value": "CC0"}}}
        ],
    }
    assert srg._commons_row(page) == {
        "photo_id": 9,
        "license": "CC0-1.0",
        "attribution": "CC0-1.0 via Wikimedia Commons",
        "url": "https://x/9.jpg",
        "source": "wikimedia-commons",
        "page": "",
    }


def test_the_commons_walk_stops_at_its_page_cap(monkeypatch):
    calls: list[str] = []

    def _get(url):
        calls.append(url)
        return {"query": {"pages": {}}, "continue": {"gsroffset": len(calls) * 50}}

    monkeypatch.setattr(srg, "_get", _get)
    monkeypatch.setattr(srg.time, "sleep", lambda s: None)
    assert srg._commons_photos("rose", 5) == []
    assert len(calls) == srg._COMMONS_MAX_PAGES


def test_one_failing_taxon_does_not_abort_the_batch(monkeypatch, capsys):
    """main's documented contract: one taxon never aborts the batch."""

    def source_taxon(binomial, n, force):
        if binomial == "Bad one":
            raise RuntimeError("boom")
        return {"taxon": binomial, "status": "sourced", "n": n}

    monkeypatch.setattr(srg, "source_taxon", source_taxon)
    monkeypatch.setattr(
        "sys.argv",
        ["source_reference_gallery.py", "--taxa", " Zea mays, Bad one,,Rosa ", "--n", "3"],
    )
    assert srg.main() == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines == [
        str({"taxon": "Zea mays", "status": "sourced", "n": 3}),
        str({"taxon": "Bad one", "status": "error", "error": "RuntimeError('boom')"}),
        str({"taxon": "Rosa", "status": "sourced", "n": 3}),
    ]


def test_with_no_taxa_given_main_runs_the_whole_roster(monkeypatch, capsys):
    seen: list = []
    monkeypatch.setattr(srg, "source_taxon", lambda b, n, f: seen.append((b, n, f)) or {})
    monkeypatch.setattr("sys.argv", ["source_reference_gallery.py", "--force"])
    assert srg.main() == 0
    assert seen == [(t, 8, True) for t in srg.TAXA]
