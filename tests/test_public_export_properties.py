"""Hypothesis properties of the public-export promotion boundary (app/public_export.py).

The module's invariants, stated once and searched for a counterexample:

* the two ownership/commercial predicates never both hold, and prefix membership decides them;
* a posture filter only narrows: its result is inside the input minus the gated set, never holds a
  hard-excluded source, and is a fixpoint (filtering twice changes nothing);
* redistribute is the stricter posture: whatever it keeps, display keeps;
* the fail-loud licence gate agrees with the filter: a set the redistribute filter kept never
  makes check_licenses raise;
* an unknown posture raises ValueError whatever the set holds;
* a gold row survives a posture iff every non-gold twin of its bytes would, in any row order.

Pure properties run on a stand-in `db` whose only method is `get`, which is all the output
filters and the licence gate call. The gold property needs real SQL (twins are found by query)
and runs on the per-test rolled-back session. Every test is derandomized and keeps no example
database, as in tests/test_property_fuzz.py.
"""

from __future__ import annotations

import uuid
from types import SimpleNamespace as NS

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from app import public_export as pe
from app.licensing import REDISTRIBUTABLE_LICENSES
from app.models import Category, Generator, ModelOutput, Task


def _settings(n: int, *extra_checks):
    return settings(
        max_examples=n,
        derandomize=True,
        database=None,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow, *extra_checks],
    )


FAST = _settings(300)
DB = _settings(40, HealthCheck.function_scoped_fixture)

POSTURES = ("redistribute", "display")

SOURCES = st.one_of(
    st.sampled_from(
        [
            None,
            "",
            "bio3d-arena",
            "commissioned",
            "agentic:anthropic/x",
            "procedural:lpy",
            "procedural:demeter",
            "procedural:agrigen",
            "procedural:helios",
            "api:fal:trellis",
            "recon:trellis-mv",
            "frontier:hunyuan",
            "frontier:partcrafter",
            "found:xfrog",
            "objaverse",
            "plant3d",
            "sketchfab",
        ]
    ),
    st.text(max_size=20),
)
LICENSES = st.one_of(
    st.sampled_from(
        [
            None,
            "",
            *sorted(REDISTRIBUTABLE_LICENSES),
            "cc-by 4.0",
            "by (Sketchfab, a-user)",
            "odbl-1.0",
            "CC-BY-NC-4.0",
            "by-nc",
            "CC-BY-ND-4.0",
            "TRELLIS terms",
            "XfrogPlants commercial",
        ]
    ),
    st.text(max_size=20),
)
ROWS = st.lists(st.tuples(SOURCES, LICENSES), max_size=12)


class _GetOnlyDB:
    """The output filters and check_licenses read rows by id and nothing else."""

    def __init__(self, rows):
        self._rows = {
            i: NS(id=i, source=s, license=lic, is_gold=False) for i, (s, lic) in enumerate(rows, 1)
        }

    def get(self, _model, oid):
        return self._rows.get(oid)

    @property
    def ids(self):
        return set(self._rows)


def _filtered(db, ids, posture, gated=frozenset()):
    inc = pe.IncludeSet(output_ids=set(ids))
    pe.filter_include_for_posture(db, inc, posture, set(gated))
    return inc.output_ids


# --- predicates ---------------------------------------------------------------------------


@FAST
@given(st.text(max_size=30))
def test_prefixes_decide_ownership_and_commerciality(suffix):
    for p in pe._OWN_OUTPUT_PREFIXES:
        assert pe.is_own_output(p + suffix)
        assert not pe.is_commercial_model(p + suffix)
    for p in pe._COMMERCIAL_MODEL_PREFIXES:
        assert pe.is_commercial_model(p + suffix)
        assert not pe.is_own_output(p + suffix)


@FAST
@given(SOURCES)
def test_own_and_commercial_are_disjoint(source):
    assert not (pe.is_own_output(source) and pe.is_commercial_model(source))


# --- output posture filter ----------------------------------------------------------------


@FAST
@given(ROWS, st.sampled_from(POSTURES), st.data())
def test_filter_only_narrows_and_is_a_fixpoint(rows, posture, data):
    db = _GetOnlyDB(rows)
    gated = data.draw(st.sets(st.sampled_from(sorted(db.ids)))) if db.ids else set()
    once = _filtered(db, db.ids, posture, gated)
    assert once <= db.ids - gated
    assert all(db.get(None, i).source not in pe.HARD_EXCLUDE_SOURCES for i in once)
    assert _filtered(db, once, posture, gated) == once


@FAST
@given(ROWS)
def test_redistribute_is_stricter_than_display(rows):
    db = _GetOnlyDB(rows)
    assert _filtered(db, db.ids, "redistribute") <= _filtered(db, db.ids, "display")


@FAST
@given(ROWS)
def test_redistribute_filter_satisfies_the_licence_gate(rows):
    db = _GetOnlyDB(rows)
    kept = _filtered(db, db.ids, "redistribute")
    pe.check_licenses(db, kept)  # must not raise
    assert all(not pe.is_commercial_model(db.get(None, i).source) for i in kept)


@FAST
@given(ROWS)
def test_licence_gate_names_the_lowest_bad_id(rows):
    """check_licenses raises iff some row is neither ours nor allowlisted, naming the lowest."""
    from app.licensing import normalize_license

    db = _GetOnlyDB(rows)
    bad = sorted(
        i
        for i in db.ids
        if not pe.is_own_output(db.get(None, i).source)
        and normalize_license(db.get(None, i).license) not in REDISTRIBUTABLE_LICENSES
    )
    if not bad:
        pe.check_licenses(db, db.ids)
        return
    with pytest.raises(pe.LicenseError) as ei:
        pe.check_licenses(db, db.ids)
    assert ei.value.output_id == bad[0]
    assert ei.value.license == db.get(None, bad[0]).license
    assert isinstance(ei.value, RuntimeError)


@FAST
@given(ROWS, st.text(max_size=15).filter(lambda p: p not in POSTURES), st.booleans())
def test_unknown_posture_always_raises(rows, posture, gate_everything):
    db = _GetOnlyDB(rows)
    gated = db.ids if gate_everything else set()
    for attr, fn in (
        ("output_ids", pe.filter_include_for_posture),
        ("gold_output_ids", pe.filter_gold_for_posture),
    ):
        inc = pe.IncludeSet(**{attr: set(db.ids)})
        with pytest.raises(ValueError, match="unknown posture"):
            fn(db, inc, posture, set(gated))
        assert getattr(inc, attr) == db.ids  # nothing narrowed before the refusal


# --- gold posture filter (real SQL: twins are found by asset_path) -------------------------


def _scaffold(db):
    tag = uuid.uuid4().hex[:10]
    cat = Category(slug=f"pep-{tag}", name="P")
    db.add(cat)
    db.flush()
    t = Task(category_id=cat.id, title=f"pep-{tag}", prompt="p")
    g = Generator(slug=f"pep-{tag}", name="g", kind="model")
    db.add_all([t, g])
    db.flush()
    return t, g


@DB
@given(
    twins=st.lists(st.tuples(SOURCES, LICENSES), max_size=4),
    posture=st.sampled_from(POSTURES),
    order=st.randoms(use_true_random=False),
)
def test_gold_survives_iff_every_twin_would(db_session, twins, posture, order):
    t, g = _scaffold(db_session)
    path = f"pep/{uuid.uuid4().hex}.glb"
    rows = list(twins)
    order.shuffle(rows)  # insertion order must not matter
    twin_ids = []
    for s, lic in rows:
        o = ModelOutput(
            task_id=t.id,
            generator_id=g.id,
            asset_path=path,
            asset_format="glb",
            source="" if s is None else s,
            license=lic,
        )
        db_session.add(o)
        db_session.flush()
        twin_ids.append(o.id)
    gold = ModelOutput(
        task_id=t.id,
        generator_id=g.id,
        asset_path=path,
        asset_format="glb",
        source="bio3d-arena",
        license=None,
        is_gold=True,
    )
    db_session.add(gold)
    db_session.flush()

    inc = pe.IncludeSet(gold_output_ids={gold.id})
    pe.filter_gold_for_posture(db_session, inc, posture, set())
    if twin_ids:
        expected = _filtered(db_session, twin_ids, posture) == set(twin_ids)
        lowest = db_session.get(ModelOutput, min(twin_ids))
        assert pe.effective_provenance(db_session, gold) == (lowest.source, lowest.license)
    else:  # aliases nothing: gated on its own (our own, unlicensed) provenance
        expected = True
        assert pe.effective_provenance(db_session, gold) == ("bio3d-arena", None)
    assert (gold.id in inc.gold_output_ids) is expected
