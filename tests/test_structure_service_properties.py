"""Hypothesis property tests for app/structure_service.py.

The properties are the module's documented invariants: score_and_store never raises on what a
scorer hands back (it records the output's error instead), a stored row's status agrees with its
fidelity, a rescore's row depends on this run's card alone, and rescore_all accounts for every
output once. The scorer is always an injected fake; nothing reaches the network. Derandomized,
bounded and with no example database, as in tests/test_property_fuzz.py.
"""

from __future__ import annotations

import json
import math

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from sqlalchemy import delete, select

from app import structure_service
from app.database import SessionLocal, init_db
from app.models import Category, Generator, ModelOutput, OrganMetric, ReconTask, Task
from app.storage import get_storage


def _settings(n: int):
    return settings(
        max_examples=n,
        derandomize=True,
        database=None,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
    )


_IDS: list[int] = []


def setup_module(_module):
    init_db()
    get_storage().save("seed/ssp.glb", b"glTF-stub-bytes")
    with SessionLocal() as db:
        for key in ("a", "b"):
            cat = Category(slug=f"ssp-{key}", name="Plants")
            db.add(cat)
            db.flush()
            task = Task(category_id=cat.id, title=f"ssp-{key}", prompt="p")
            gen = Generator(slug=f"ssp-{key}", name=f"SSP-{key}")
            db.add_all([task, gen])
            db.flush()
            db.add(ReconTask(task_id=task.id, species_slug="zea_mays", species_name="Zea mays"))
            out = ModelOutput(
                task_id=task.id,
                generator_id=gen.id,
                asset_path="seed/ssp.glb",
                asset_format="glb",
                source="procedural:agrigen",
                meta_json="{}",
            )
            db.add(out)
            db.flush()
            _IDS.append(out.id)
        db.commit()


def teardown_module(_module):
    # rescore_all scores every output in the shared test database, so clear what it wrote
    # rather than leave other modules reading these fake cards (as test_score_structure_batch).
    with SessionLocal() as db:
        db.execute(delete(OrganMetric))
        db.commit()


def _fresh(db, *ids):
    """The outputs with no OrganMetric row, so each example starts from the same state."""
    db.execute(delete(OrganMetric).where(OrganMetric.output_id.in_(ids)))
    db.flush()
    return [db.get(ModelOutput, i) for i in ids]


_json = st.recursive(
    st.none()
    | st.booleans()
    | st.integers()
    | st.floats(allow_nan=True, allow_infinity=True)
    | st.text(max_size=8),
    lambda inner: st.lists(inner, max_size=3) | st.dictionaries(st.text(max_size=5), inner),
    max_leaves=6,
)

# Cards near the contract (so the valid paths are reached often) and far from it.
_cards = _json | st.fixed_dictionaries(
    {},
    optional={
        "species": _json
        | st.sampled_from(["zea_mays", "Zea mays", ""])
        | st.text(alphabet="z", min_size=63, max_size=66),
        "botanical_fidelity": _json | st.floats(0, 1) | st.integers(0, 1),
        "n_attributes": _json | st.integers(0, 40) | st.integers(2**31 - 2, 2**31 + 1),
        "attributes": _json | st.dictionaries(st.text(max_size=5), _json, max_size=3),
        "note": _json | st.text(max_size=12),
        "extra": _json,
    },
)

_RESULT = ("status", "botanical_fidelity", "n_attributes", "attributes", "note", "species_slug")


def _result(m: OrganMetric) -> tuple:
    return tuple(getattr(m, f) for f in _RESULT) + (m.detail,)


def _check_row(m: OrganMetric) -> None:
    assert m.status in {"scored", "no_reference", "error"}
    # The widths Postgres enforces and SQLite does not: n_attributes is a 4-byte INTEGER and
    # species_slug a VARCHAR(64), so a row past either would be refused at the flush there.
    assert isinstance(m.n_attributes, int) and 0 <= m.n_attributes < 2**31
    assert isinstance(json.loads(m.attributes), dict)
    assert isinstance(m.note, str) and isinstance(m.species_slug, str)
    assert len(m.species_slug) <= OrganMetric.__table__.c.species_slug.type.length
    if m.status == "scored":
        f = m.botanical_fidelity
        assert isinstance(f, float) and math.isfinite(f) and 0.0 <= f <= 1.0
        assert m.detail == ""
    elif m.status == "no_reference":
        assert m.botanical_fidelity is None and m.note and m.detail == ""
    else:
        assert m.botanical_fidelity is None and m.detail
        assert m.n_attributes == 0 and m.attributes == "{}" and m.note == ""


@_settings(200)
@given(card=_cards)
def test_any_card_is_stored_as_a_consistent_row_and_never_raises(card):
    """Whatever the scorer returns, score_and_store records one row whose status agrees with its
    fields, and the row survives the database round trip unchanged."""
    with SessionLocal() as db:
        (out,) = _fresh(db, _IDS[0])
        m = structure_service.score_and_store(db, out, scorer=lambda r: card)
        _check_row(m)
        before = _result(m)
        db.commit()
        db.expire_all()
        stored = db.execute(select(OrganMetric).where(OrganMetric.output_id == out.id)).scalar_one()
        _check_row(stored)
        assert _result(stored) == before


@_settings(80)
@given(first=_cards, second=_cards)
def test_a_rescore_depends_only_on_this_runs_card(first, second):
    """Scoring card A then card B leaves the same row as scoring B on a fresh output: nothing of
    an earlier run survives a later one, whichever of them was an error."""
    with SessionLocal() as db:
        a, b = _fresh(db, *_IDS)
        structure_service.score_and_store(db, a, scorer=lambda r: first)
        m_a = structure_service.score_and_store(db, a, scorer=lambda r: second)
        m_b = structure_service.score_and_store(db, b, scorer=lambda r: second)
        assert _result(m_a) == _result(m_b)
        db.rollback()


@_settings(80)
@given(
    message=st.text(max_size=30) | st.sampled_from([f"output {i}" for i in range(1, 40)]),
    raised=st.sampled_from([ValueError, RuntimeError, OSError]),
)
def test_an_unresolvable_record_is_always_named_by_its_output(message, raised):
    """Whatever resolve_record raises, the stored detail names this output: the message as is
    when it already starts with "output <id>:", else prefixed with it. Never raised."""
    import pytest

    mp = pytest.MonkeyPatch()
    try:
        with SessionLocal() as db:
            (out,) = _fresh(db, _IDS[0])

            def boom(_db, _o):
                raise raised(message)

            mp.setattr(structure_service, "resolve_record", boom)
            m = structure_service.score_and_store(db, out, scorer=lambda r: {})
            prefix = f"output {out.id}:"
            assert m.status == "error"
            expected = message if message.startswith(prefix) else f"{prefix} {message}"
            assert m.detail == expected
            db.rollback()
    finally:
        mp.undo()


@_settings(300)
@given(species=st.text(min_size=1, max_size=20))
def test_slug_is_a_fixpoint_and_has_no_spaces(species):
    slug = structure_service._slug(species)
    assert " " not in slug
    assert structure_service._slug(slug) == slug


@_settings(25)
@given(cards=st.lists(_cards, min_size=1, max_size=4))
def test_rescore_all_counts_every_output_once(cards):
    """rescore_all puts every non-gold output in exactly one of scored / errors / skipped, never
    raises on a card, and leaves at most one OrganMetric row per output."""
    it = iter(cards * 10_000)
    with SessionLocal() as db:
        detail = structure_service.rescore_all(db, scorer=lambda r: next(it))
        assert "disabled" not in detail
        assert detail["scored"] + detail["errors"] + detail["skipped"] == detail["outputs"]
        ids = [r for (r,) in db.execute(select(OrganMetric.output_id)).all()]
        assert len(ids) == len(set(ids))
        for m in db.execute(select(OrganMetric).where(OrganMetric.output_id.in_(_IDS))).scalars():
            _check_row(m)
