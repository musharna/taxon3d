"""Property tests for app.morphology: the taxonomy tables and seed_morphology's upsert.

Invariants checked:
- every seeded form has a STRATEGY recipe, every recipe is for a known growth form, and every
  recipe names one of the four documented recon modes with a usable resolution floor;
- from ANY starting plant_morphology table (any subset of the seeded subjects, any known form,
  any notes text, extra subjects outside the seed), one seed leaves every seeded subject on its
  seed form, keeps every note and every non-seed row exactly, and returns the number of rows it
  created or changed; a second seed changes nothing and returns 0.
Derandomized, like tests/test_property_fuzz.py, so a red run is reproducible.
"""

from __future__ import annotations

import dataclasses

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from app import morphology
from app.models import Base, PlantMorphology

PROPS = settings(
    max_examples=150,
    derandomize=True,
    database=None,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)

RECON_MODES = {"single", "multiview", "multiview_preferred", "multiview_required"}
FORMS = sorted(morphology.GROWTH_FORMS)
SLUGS = list(morphology.SEED)


# --- the tables ---------------------------------------------------------------------------


def test_every_seeded_form_has_a_recipe_and_every_recipe_is_a_known_form():
    assert set(morphology.SEED.values()) <= set(morphology.STRATEGY)
    assert set(morphology.STRATEGY) <= morphology.GROWTH_FORMS
    # The two reserved forms are the only ones without a recipe.
    assert morphology.GROWTH_FORMS - set(morphology.STRATEGY) == {
        morphology.TREE_BROADLEAF,
        morphology.SUCCULENT,
    }


def test_growth_form_names_fit_the_column_and_are_distinct():
    # plant_morphology.growth_form is String(32), and subject_slug is String(64).
    assert len(morphology.GROWTH_FORMS) == 8
    assert all(0 < len(f) <= 32 for f in morphology.GROWTH_FORMS)
    assert all(0 < len(s) <= 64 for s in morphology.SEED)


@pytest.mark.parametrize("form", sorted(morphology.STRATEGY))
def test_each_recipe_is_complete(form):
    entry = morphology.STRATEGY[form]
    assert entry.recon_mode in RECON_MODES
    assert isinstance(entry.min_px, int) and entry.min_px >= 1024
    for f in dataclasses.fields(entry):
        value = getattr(entry, f.name)
        if isinstance(value, str):
            assert value.strip(), f"{form}.{f.name} is blank"


def test_a_recipe_cannot_be_edited_in_place():
    entry = morphology.STRATEGY[morphology.ROSETTE]
    with pytest.raises(dataclasses.FrozenInstanceError):
        entry.recon_mode = "multiview"  # type: ignore[misc]
    assert entry.recon_mode == "single"


def test_the_rosette_recipe_is_single_image_as_the_module_docstring_says():
    # "top-down NVS views make a flat rosette droop, so rosette = single-preferred"
    assert morphology.STRATEGY[morphology.ROSETTE].recon_mode == "single"
    assert morphology.STRATEGY[morphology.TREE_CONIFER].recon_mode == "multiview_required"


# --- seed_morphology over arbitrary starting tables ----------------------------------------

_notes = st.text(max_size=40)  # any unicode, including empty
_seed_rows = st.dictionaries(
    st.sampled_from(SLUGS), st.tuples(st.sampled_from(FORMS), _notes), max_size=len(SLUGS)
)
_extra_rows = st.dictionaries(
    st.text(min_size=1, max_size=64).filter(lambda s: s not in morphology.SEED),
    st.tuples(st.sampled_from(FORMS), _notes),
    max_size=4,
)


def _fresh_engine():
    eng = create_engine("sqlite://")
    Base.metadata.create_all(eng)
    return eng


def _table(engine) -> dict[str, tuple[str, str]]:
    with Session(engine) as s:
        rows = s.execute(select(PlantMorphology)).scalars().all()
        return {r.subject_slug: (r.growth_form, r.notes) for r in rows}


@PROPS
@given(seed_rows=_seed_rows, extra_rows=_extra_rows)
def test_seed_from_any_table_converges_keeps_notes_and_counts_what_it_touched(
    seed_rows, extra_rows
):
    eng = _fresh_engine()
    try:
        start = {**seed_rows, **extra_rows}
        with Session(eng) as db:
            db.add_all(
                PlantMorphology(subject_slug=slug, growth_form=form, notes=notes)
                for slug, (form, notes) in start.items()
            )
            db.commit()

        missing = [s for s in SLUGS if s not in seed_rows]
        wrong = [s for s, (form, _) in seed_rows.items() if form != morphology.SEED[s]]

        with Session(eng) as db:
            assert morphology.seed_morphology(db) == len(missing) + len(wrong)

        expected = dict(extra_rows)
        for slug, form in morphology.SEED.items():
            expected[slug] = (form, seed_rows.get(slug, (form, ""))[1])
        assert _table(eng) == expected

        with Session(eng) as db:
            assert morphology.seed_morphology(db) == 0
        assert _table(eng) == expected
    finally:
        eng.dispose()
