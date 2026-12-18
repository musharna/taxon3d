"""app.morphology.seed_morphology when another seeder commits between its check and its insert.

seed_morphology read each subject's row and, finding none, added one, then committed once at
the end. Two runs of scripts/advise_inputs.py started together (the advisor seeds on every
run) both read "no row" for a subject, and the second to commit hit the UNIQUE constraint on
subject_slug: IntegrityError, and every row that run had added was rolled back with it. Each
test here plays the rival seeder in a second session, committed right after our call's first
read, which is the one window the old code could not survive.
"""

from __future__ import annotations

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from app import morphology
from app.models import Base, PlantMorphology


@pytest.fixture
def engine(tmp_path):
    eng = create_engine(f"sqlite:///{tmp_path / 'morph.db'}")
    Base.metadata.create_all(eng)
    try:
        yield eng
    finally:
        eng.dispose()


def _table(engine) -> dict[str, tuple[str, str]]:
    with Session(engine) as s:
        rows = s.execute(select(PlantMorphology)).scalars().all()
        return {r.subject_slug: (r.growth_form, r.notes) for r in rows}


def _with_rival_after_read(db: Session, rival, *, after: int = 1) -> None:
    """Run `rival()` (which commits through its own session) right after db's `after`-th
    query returns, so our call has already decided that subject has no row."""
    real_execute = db.execute
    reads = []

    def execute(*a, **kw):
        result = real_execute(*a, **kw)
        reads.append(True)
        if len(reads) == after:
            rows = result.scalars().all()  # consume before the rival writes
            rival()
            return _Rows(rows)
        return result

    db.execute = execute  # type: ignore[method-assign]


class _Rows:
    """The slice of a Result that seed_morphology reads, over rows already fetched."""

    def __init__(self, rows):
        self._rows = rows

    def scalar_one_or_none(self):
        assert len(self._rows) <= 1
        return self._rows[0] if self._rows else None


def test_a_rival_seeder_committing_first_does_not_crash_ours_and_nothing_is_counted(engine):
    first_slug = next(iter(morphology.SEED))

    def rival():
        with Session(engine) as other:
            assert morphology.seed_morphology(other) == len(morphology.SEED)

    with Session(engine) as db:
        _with_rival_after_read(db, rival)
        # The old code raised IntegrityError (UNIQUE constraint failed) here.
        assert morphology.seed_morphology(db) == 0

    table = _table(engine)
    assert table == {slug: (form, "") for slug, form in morphology.SEED.items()}
    assert first_slug in table


@pytest.mark.parametrize("position", range(len(morphology.SEED)))
@pytest.mark.parametrize("rival_form", [morphology.SUCCULENT, "seed"])
def test_a_rival_row_at_any_position_is_reconciled_and_the_other_inserts_survive(
    engine, position, rival_form
):
    """Another writer creates one subject (with a note) just after our read of it. Rows we
    inserted before it are kept (only the conflicting insert is undone), the rival row's note
    is kept, its form is set to the seed and counted only if it differed, and the rest are
    created."""
    slug, seed_form = list(morphology.SEED.items())[position]
    form = seed_form if rival_form == "seed" else rival_form
    assert rival_form == "seed" or form != seed_form

    def rival():
        with Session(engine) as other:
            other.add(PlantMorphology(subject_slug=slug, growth_form=form, notes="hand"))
            other.commit()

    with Session(engine) as db:
        _with_rival_after_read(db, rival, after=position + 1)
        created = len(morphology.SEED) - 1
        assert morphology.seed_morphology(db) == created + (form != seed_form)

    expected = {s: (f, "") for s, f in morphology.SEED.items()}
    expected[slug] = (seed_form, "hand")
    assert _table(engine) == expected


def test_an_insert_failing_for_another_reason_is_raised_not_swallowed(engine, monkeypatch):
    """Only a lost race is reconciled: an IntegrityError whose row is still absent afterwards
    (here growth_form NULL, which the column refuses) propagates."""
    from sqlalchemy.exc import IntegrityError

    monkeypatch.setattr(morphology, "SEED", {"broken": None})
    with Session(engine) as db:
        with pytest.raises(IntegrityError):
            morphology.seed_morphology(db)
    assert _table(engine) == {}


def test_positive_control_without_a_rival_every_row_is_created_and_counted(engine):
    with Session(engine) as db:
        assert morphology.seed_morphology(db) == len(morphology.SEED)
    assert _table(engine) == {slug: (form, "") for slug, form in morphology.SEED.items()}
