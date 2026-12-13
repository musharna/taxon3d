"""Exact values for `service.vote_pool_excluded_generator_ids`, the generators kept off the human
vote roster.

Nothing read the set on known rows, so the allowlist's direction (excluded = NOT in it) and the
empty-allowlist "no scoping" case could change unseen. The allowlist is set in each test and the
set compared whole.
"""

from __future__ import annotations

import pytest
from sqlalchemy import text

from app import config, service
from app.database import _ensure_columns
from tests._service_db import close_db, gen, new_db


@pytest.fixture
def db():
    s = new_db()
    yield s
    close_db(s)


def test_generators_outside_the_allowlist_are_excluded(db, monkeypatch):
    gen(db, "recon", paradigm="image_recon")
    text = gen(db, "text", paradigm="text_native")
    blank = gen(db, "blank", paradigm="")
    gen(db, "llm", paradigm="procedural_llm")
    db.commit()
    monkeypatch.setattr(
        config, "ARENA_VOTE_PARADIGMS", frozenset({"image_recon", "procedural_llm"})
    )
    assert service.vote_pool_excluded_generator_ids(db) == {text.id, blank.id}


def test_a_null_paradigm_on_a_self_healed_database_is_excluded(db, monkeypatch):
    """`_ensure_columns` re-adds a missing `generator.paradigm` as `DEFAULT ''` with no NOT NULL,
    so a database healed that way can hold a NULL paradigm, which SQL `NOT IN` never matches."""
    db.commit()
    db.execute(text("DROP INDEX ix_generator_paradigm"))
    db.execute(text("ALTER TABLE generator DROP COLUMN paradigm"))
    db.commit()
    _ensure_columns(db.get_bind())
    recon = gen(db, "recon", paradigm="image_recon")
    null = gen(db, "null-par", paradigm="image_recon")
    db.commit()
    db.execute(text("UPDATE generator SET paradigm = NULL WHERE slug = 'null-par'"))
    db.commit()
    monkeypatch.setattr(config, "ARENA_VOTE_PARADIGMS", frozenset({"image_recon"}))
    assert service.vote_pool_excluded_generator_ids(db) == {null.id}
    assert recon.id not in service.vote_pool_excluded_generator_ids(db)


def test_an_empty_allowlist_excludes_nobody(db, monkeypatch):
    gen(db, "text", paradigm="text_native")
    db.commit()
    monkeypatch.setattr(config, "ARENA_VOTE_PARADIGMS", frozenset())
    assert service.vote_pool_excluded_generator_ids(db) == set()
