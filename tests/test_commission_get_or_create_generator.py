"""`commission.get_or_create_generator`, the arena entrant a commissioned model is filed under.

Its tests read the new row's paradigm and kind, so 7 of its 27 mutants survived mutmut (#195): the
new generator's description could change or go unseen. Each test
here gets a private in-memory database and compares every column of the generator returned and of
every generator stored. The two mutants left are equivalent: `kind=None` and no `kind` at all both
store the column's own default, "model".
"""

from __future__ import annotations

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app import commission
from app.models import Base, Generator


@pytest.fixture
def db():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        yield session
    engine.dispose()


def _row(gen: Generator) -> dict:
    return {
        "id": gen.id,
        "slug": gen.slug,
        "name": gen.name,
        "kind": gen.kind,
        "description": gen.description,
        "paradigm": gen.paradigm,
        "is_anonymous": gen.is_anonymous,
    }


def _stored(db) -> list[dict]:
    return [_row(g) for g in db.query(Generator).order_by(Generator.id)]


_NEW = {
    "id": 1,
    "slug": "openrouter-anthropic-claude-opus-4-8",
    "name": "anthropic/claude-opus-4.8",
    "kind": "model",
    "description": "commissioned via OpenRouter",
    "paradigm": "procedural_llm",
    "is_anonymous": True,
}


def test_a_new_model_is_born_a_procedural_llm_generator_with_an_id(db):
    gen = commission.get_or_create_generator(db, "anthropic/claude-opus-4.8")

    assert _row(gen) == _NEW  # flushed: it has its id before anything commits
    assert _stored(db) == [_NEW]


def test_a_caller_can_give_a_new_generator_another_paradigm(db):
    gen = commission.get_or_create_generator(db, "vendor/m", paradigm="agentic")

    assert _row(gen) == {
        "id": 1,
        "slug": "openrouter-vendor-m",
        "name": "vendor/m",
        "kind": "model",
        "description": "commissioned via OpenRouter",
        "paradigm": "agentic",
        "is_anonymous": True,
    }


def test_the_same_model_finds_its_row_again_and_another_model_gets_its_own(db):
    first = commission.get_or_create_generator(db, "anthropic/claude-opus-4.8")
    again = commission.get_or_create_generator(db, "anthropic/claude-opus-4.8")
    other = commission.get_or_create_generator(db, "x-ai/grok-4.20")

    assert again is first
    assert _row(other)["slug"] == "openrouter-x-ai-grok-4-20"
    assert [g["slug"] for g in _stored(db)] == [
        "openrouter-anthropic-claude-opus-4-8",
        "openrouter-x-ai-grok-4-20",
    ]


def test_an_existing_row_with_a_blank_paradigm_is_healed_and_otherwise_left_alone(db):
    db.add(Generator(slug="openrouter-vendor-m", name="Old name", description="kept", paradigm=""))
    db.flush()

    gen = commission.get_or_create_generator(db, "vendor/m", paradigm="agentic")

    assert _row(gen) == {
        "id": 1,
        "slug": "openrouter-vendor-m",
        "name": "Old name",
        "kind": "model",
        "description": "kept",
        "paradigm": "agentic",
        "is_anonymous": True,
    }
    assert len(_stored(db)) == 1


def test_an_existing_rows_deliberate_paradigm_is_never_overwritten(db):
    db.add(Generator(slug="openrouter-vendor-m", name="vendor/m", paradigm="agentic"))
    db.flush()

    gen = commission.get_or_create_generator(db, "vendor/m")

    assert gen.paradigm == "agentic"
    assert _stored(db)[0]["paradigm"] == "agentic"
    # beside it, a blank one is still healed to the default
    db.add(Generator(slug="openrouter-blank", name="blank", paradigm=""))
    db.flush()
    assert commission.get_or_create_generator(db, "blank").paradigm == "procedural_llm"
