"""Exact values for `service.app_hidden_generator_ids`, the generators the app never shows.

Nothing read the set on known rows with each key set or empty, so which column each of the three
keys (generator slug, output source, paradigm) is matched against, and whether a key adds to the
set or replaces it, could change unseen. The config keys are set in each test; the set is
compared whole.
"""

from __future__ import annotations

import pytest

from app import config, service
from tests._service_db import cat, close_db, gen, new_db, out, task


@pytest.fixture
def db():
    s = new_db()
    yield s
    close_db(s)


def _seed(db):
    t = task(db, cat(db, "plants"))
    by_slug = gen(db, "hidden-slug", paradigm="image_recon")
    by_source = gen(db, "src-gen", paradigm="image_recon")
    by_paradigm = gen(db, "par-gen", paradigm="retrieval")
    shown = gen(db, "shown", paradigm="image_recon")
    out(db, t, by_slug, source="api:fal")
    out(db, t, by_source, source="found:xfrog")
    out(db, t, by_source, source="api:fal")
    out(db, t, by_paradigm, source="api:fal")
    # A source string equal to a hidden slug, and a slug equal to a hidden source, hide nothing.
    out(db, t, shown, source="hidden-slug")
    db.commit()
    return by_slug, by_source, by_paradigm, shown


def test_all_three_keys_add_up(db, monkeypatch):
    by_slug, by_source, by_paradigm, _shown = _seed(db)
    monkeypatch.setattr(config, "APP_HIDDEN_GENERATOR_SLUGS", frozenset({"hidden-slug", "nope"}))
    monkeypatch.setattr(config, "APP_HIDDEN_SOURCES", frozenset({"found:xfrog", "src-gen"}))
    monkeypatch.setattr(config, "APP_HIDDEN_PARADIGMS", frozenset({"retrieval"}))
    assert service.app_hidden_generator_ids(db) == {by_slug.id, by_source.id, by_paradigm.id}


@pytest.mark.parametrize("only", ["slug", "source", "paradigm"])
def test_each_key_alone(db, monkeypatch, only):
    by_slug, by_source, by_paradigm, _shown = _seed(db)
    monkeypatch.setattr(
        config,
        "APP_HIDDEN_GENERATOR_SLUGS",
        frozenset({"hidden-slug"}) if only == "slug" else frozenset(),
    )
    monkeypatch.setattr(
        config,
        "APP_HIDDEN_SOURCES",
        frozenset({"found:xfrog"}) if only == "source" else frozenset(),
    )
    monkeypatch.setattr(
        config,
        "APP_HIDDEN_PARADIGMS",
        frozenset({"retrieval"}) if only == "paradigm" else frozenset(),
    )
    expected = {"slug": by_slug.id, "source": by_source.id, "paradigm": by_paradigm.id}[only]
    assert service.app_hidden_generator_ids(db) == {expected}


def test_no_keys_hide_nothing(db, monkeypatch):
    _seed(db)
    for name in ("APP_HIDDEN_GENERATOR_SLUGS", "APP_HIDDEN_SOURCES", "APP_HIDDEN_PARADIGMS"):
        monkeypatch.setattr(config, name, frozenset())
    assert service.app_hidden_generator_ids(db) == set()
