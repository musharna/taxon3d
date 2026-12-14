"""app.morphology.seed_morphology, pinned to the exact rows it leaves and the count it returns (#195).

The older test in test_morphology.py seeded the shared database twice and read two rows'
growth forms, so a mutmut run found 9 of the function's 21 mutants alive: no test read the
count it returns, so every change to it went unseen, and no test held a row whose form
differs from the seed, so whether such a row is rewritten (rather than one that already
matches) and the value written were never checked. Each test here gets a private SQLite
file and reads the table back through a second session, so a row that was only added to
the first session (never committed) is not seen.
"""

from __future__ import annotations

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from app import morphology
from app.models import Base, PlantMorphology

SEEDED = {
    "arabidopsis": "rosette",
    "maize": "graminoid",
    "soybean": "erect_herb",
    "tomato": "erect_herb",
    "rose": "shrub",
    "pinus": "tree_conifer",
}


@pytest.fixture
def engine(tmp_path):
    eng = create_engine(f"sqlite:///{tmp_path / 'morph.db'}")
    Base.metadata.create_all(eng)
    try:
        yield eng
    finally:
        eng.dispose()


def _table(engine) -> dict[str, tuple[str, str]]:
    """slug -> (growth_form, notes), read by a session that did not write them."""
    with Session(engine) as s:
        rows = s.execute(select(PlantMorphology)).scalars().all()
        return {r.subject_slug: (r.growth_form, r.notes) for r in rows}


def test_the_seed_table_is_the_six_recon_subjects():
    assert morphology.SEED == SEEDED


def test_an_empty_table_gets_every_seed_row_and_the_count_of_them(engine):
    with Session(engine) as db:
        assert morphology.seed_morphology(db) == 6

    assert _table(engine) == {slug: (form, "") for slug, form in SEEDED.items()}


def test_a_second_seed_changes_nothing_and_counts_nothing(engine):
    with Session(engine) as db:
        assert morphology.seed_morphology(db) == 6
    with Session(engine) as db:
        assert morphology.seed_morphology(db) == 0

    assert _table(engine) == {slug: (form, "") for slug, form in SEEDED.items()}


def test_a_changed_row_is_set_back_and_counted_and_its_notes_and_other_rows_are_kept(engine):
    """arabidopsis already right, maize and rose wrong (with notes), one subject outside
    the seed: 3 rows created + 2 changed = 5, and the extra row and every note survive."""
    with Session(engine) as db:
        db.add_all(
            [
                PlantMorphology(subject_slug="arabidopsis", growth_form="rosette", notes="ok"),
                PlantMorphology(subject_slug="maize", growth_form="tree_broadleaf", notes="m"),
                PlantMorphology(subject_slug="rose", growth_form="succulent", notes="r"),
                PlantMorphology(subject_slug="cactus", growth_form="succulent", notes="c"),
            ]
        )
        db.commit()

    with Session(engine) as db:
        assert morphology.seed_morphology(db) == 5

    assert _table(engine) == {
        "arabidopsis": ("rosette", "ok"),
        "maize": ("graminoid", "m"),
        "rose": ("shrub", "r"),
        "cactus": ("succulent", "c"),
        "soybean": ("erect_herb", ""),
        "tomato": ("erect_herb", ""),
        "pinus": ("tree_conifer", ""),
    }


def test_only_wrong_rows_are_counted_when_every_subject_exists(engine):
    with Session(engine) as db:
        db.add_all(
            [
                PlantMorphology(
                    subject_slug=slug,
                    growth_form="succulent" if slug in ("tomato", "pinus") else form,
                )
                for slug, form in SEEDED.items()
            ]
        )
        db.commit()

    with Session(engine) as db:
        assert morphology.seed_morphology(db) == 2

    assert _table(engine) == {slug: (form, "") for slug, form in SEEDED.items()}
