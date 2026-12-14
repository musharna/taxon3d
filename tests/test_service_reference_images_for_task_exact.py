"""Exact values for `service.reference_images_for_task`, the reference photos shown beside a ballot.

No test compared its whole list, so the exemption that lets a recon's input photo through (and
only for an exempt task, only a visible output's, only a cleared photo, each once), the gallery
filter (`passed_qa` must be the literal True, an entry needs a `file`), the storage paths and the
default credit could change unseen. Storage and photo clearance are recorders here; each test
compares the whole list on a private in-memory database.
"""

from __future__ import annotations

import datetime as dt
import json

import pytest

from app import config, reference_provenance, service
from tests._service_db import cat, close_db, gen, new_db, out, task


class _Storage:
    def __init__(self, manifests):
        self.manifests = manifests
        self.urls = []

    def exists(self, rel):
        return rel in self.manifests

    def read(self, rel):
        m = self.manifests[rel]
        return m if isinstance(m, bytes) else json.dumps(m).encode()

    def url_for(self, rel):
        self.urls.append(rel)
        return f"https://cdn/{rel}"


@pytest.fixture
def db():
    s = new_db()
    yield s
    close_db(s)


@pytest.fixture
def env(monkeypatch):
    service.reference_gallery_cache_clear()
    monkeypatch.setattr(config, "INPUT_REFERENCE_EXEMPT_SLUGS", {"hordeum_vulgare"})
    names, cleared_calls = [], []

    def image_name(img):
        names.append(img)
        return img.rsplit("/", 1)[-1]

    def cleared():
        cleared_calls.append(1)
        return {"a.jpg", "c.jpg", "d.jpg"}

    monkeypatch.setattr(reference_provenance, "_image_name", image_name)
    monkeypatch.setattr(reference_provenance, "cleared_reference_images", cleared)
    holder = {}

    def install(manifests):
        st = _Storage(manifests)
        monkeypatch.setattr(service, "get_storage", lambda: st)
        holder["st"] = st
        return st

    yield {"names": names, "cleared": cleared_calls, "install": install}
    service.reference_gallery_cache_clear()


GALLERY = [
    {"file": "1.jpg", "passed_qa": True, "attribution": "by A (cc-by)"},
    {"file": "2.jpg", "passed_qa": "pending"},
    {"file": "3.jpg"},
    {"passed_qa": True},
    {"file": "4.jpg", "passed_qa": True},
    {"file": "5.jpg", "passed_qa": False},
    {"file": "6.jpg", "passed_qa": 1},
]


def _seed(db, title):
    c = cat(db, "plants")
    t, other = task(db, c, title), task(db, c, "Other — x")
    g = gen(db, "g")
    # "[1]" and "5" are valid JSON that is not an object: `.get` raised AttributeError, which
    # the deliberate skip below did not catch, so the exempt task's every ballot failed.
    for meta in ("not json", "null", "[1]", "5", "", "{}", '{"input_image": ""}'):
        out(db, t, g, meta_json=meta)
    out(db, t, g, meta_json='{"input_image": "uploads/b.jpg"}')
    out(db, t, g, meta_json='{"input_image": "uploads/a.jpg"}')
    out(db, t, g, meta_json='{"input_image": "uploads/a.jpg"}')
    out(db, t, g, meta_json='{"input_image": "uploads/c.jpg"}', hidden_at=dt.datetime(2026, 1, 1))
    out(db, other, g, meta_json='{"input_image": "uploads/d.jpg"}')
    out(db, t, g, meta_json='{"input_image": "x/c.jpg"}')
    db.commit()
    return t


def test_an_ordinary_task_shows_only_passed_gallery_photos(db, env):
    st = env["install"]({"reference/gallery/rosa_rugosa/manifest.json": GALLERY})
    t = _seed(db, "Rosa rugosa — single-image → mesh")
    assert service.reference_images_for_task(db, t) == [
        {"url": "https://cdn/reference/gallery/rosa_rugosa/1.jpg", "credit": "by A (cc-by)"},
        {"url": "https://cdn/reference/gallery/rosa_rugosa/4.jpg", "credit": "iNaturalist"},
    ]
    assert env["cleared"] == [] and env["names"] == []
    assert st.urls == ["reference/gallery/rosa_rugosa/1.jpg", "reference/gallery/rosa_rugosa/4.jpg"]


def test_an_exempt_task_shows_its_cleared_input_photos_once_then_the_gallery(db, env):
    env["install"]({"reference/gallery/hordeum_vulgare/manifest.json": GALLERY[:1]})
    t = _seed(db, "Hordeum vulgare — MRI root")
    assert service.reference_images_for_task(db, t) == [
        {"url": "https://cdn/uploads/a.jpg", "credit": "reconstruction input photo"},
        {"url": "https://cdn/x/c.jpg", "credit": "reconstruction input photo"},
        {"url": "https://cdn/reference/gallery/hordeum_vulgare/1.jpg", "credit": "by A (cc-by)"},
    ]
    assert env["cleared"] == [1]
    assert env["names"] == ["uploads/b.jpg", "uploads/a.jpg", "x/c.jpg"]


def test_no_gallery_and_no_exemption_is_empty(db, env):
    env["install"]({})
    t = _seed(db, "Rosa rugosa — x")
    assert service.reference_images_for_task(db, t) == []


@pytest.mark.parametrize(
    ("raw", "fault"),
    [
        (b'[{"file": "1.jpg", "passed_qa": tr', "is not valid JSON"),
        ({"file": "1.jpg"}, "is a dict"),
    ],
)
def test_a_manifest_that_does_not_read_as_a_list_is_logged_and_not_cached(
    db, env, raw, fault, caplog
):
    """A gallery manifest that did not parse used to read as "no gallery", and `_gallery_manifest`
    is lru_cached, so the taxon's ballots showed no reference photos until the next deploy. A
    dict manifest was iterated by its keys and came out empty the same way. `_gallery_manifest`
    raises (uncached); raising out of here 500'd every ballot that drew the taxon, so the ballot
    shows no gallery and the manifest is logged at ERROR, naming it."""
    rel = "reference/gallery/rosa_rugosa/manifest.json"
    st = env["install"]({rel: raw})
    t = _seed(db, "Rosa rugosa — single-image → mesh")
    with pytest.raises(ValueError, match=rf"{rel}: gallery manifest {fault}"):
        service._gallery_manifest("rosa_rugosa")
    with caplog.at_level("ERROR", logger="app.service"):
        assert service.reference_images_for_task(db, t) == []
    assert any(
        r.levelname == "ERROR" and f"{rel}: gallery manifest {fault}" in r.getMessage()
        for r in caplog.records
    )
    st.manifests[rel] = GALLERY[:1]
    assert service.reference_images_for_task(db, t) == [
        {"url": "https://cdn/reference/gallery/rosa_rugosa/1.jpg", "credit": "by A (cc-by)"}
    ]


def test_an_unreadable_provenance_record_shows_no_input_photo_and_is_logged(
    db, env, monkeypatch, caplog
):
    """cleared_reference_images raises on a provenance record that does not parse (the release
    gates rely on that). On an exempt task's ballot that raise 500'd every ballot; it now shows
    no input photo (fail closed: none is shown uncleared), logs the record, and the gallery
    still shows."""

    def broken():
        raise reference_provenance.ReferenceProvenanceError(
            "data/reference/x_ref.json: provenance record is not valid JSON (boom)"
        )

    monkeypatch.setattr(reference_provenance, "cleared_reference_images", broken)
    env["install"]({"reference/gallery/hordeum_vulgare/manifest.json": GALLERY})
    t = _seed(db, "Hordeum vulgare — MRI → mesh")
    with caplog.at_level("ERROR", logger="app.service"):
        assert service.reference_images_for_task(db, t) == [
            {
                "url": "https://cdn/reference/gallery/hordeum_vulgare/1.jpg",
                "credit": "by A (cc-by)",
            },
            {"url": "https://cdn/reference/gallery/hordeum_vulgare/4.jpg", "credit": "iNaturalist"},
        ]
    assert any(
        r.levelname == "ERROR" and "x_ref.json: provenance record" in r.getMessage()
        for r in caplog.records
    )
