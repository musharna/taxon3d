"""Correctness review of app/public_export.py (2026-12-15).

Each regression test here was seen failing on the code before the fix, and sits beside a
positive control that the valid path still passes:

* an unknown posture was refused only when a candidate output reached the posture branch, so an
  empty, fully gated or fully hard-excluded set let a misspelt posture through silently;
* a gold row whose asset_path several non-gold rows share was gated by whichever twin the
  database returned first (no ORDER BY), so the verdict depended on row order and could pass
  bytes another row says are commercial or hard-excluded;
* the GoldPair loop in resolve_include_ids never asked whose bytes a gold row aliases, so a gold
  copy of a deny-listed or app-hidden generator's output shipped that generator's asset.
"""

from __future__ import annotations

import uuid

import pytest
from sqlalchemy import select, text

from app import public_export as pe
from app.models import Category, Generator, GoldPair, ModelOutput, Task


def _tag() -> str:
    return uuid.uuid4().hex[:10]


def _gen(db, slug=None, *, paradigm="", kind="model"):
    slug = slug or f"pe-{_tag()}"
    g = db.execute(select(Generator).where(Generator.slug == slug)).scalars().first()
    if g is None:
        g = Generator(slug=slug, name=slug, kind=kind, paradigm=paradigm)
        db.add(g)
        db.flush()
    return g


def _task(db, *, active=True):
    cat = Category(slug=f"pe-{_tag()}", name="Plant")
    db.add(cat)
    db.flush()
    t = Task(category_id=cat.id, title=f"pe-{_tag()}", prompt="p", active=active)
    db.add(t)
    db.flush()
    return t


def _out(db, task, gen, *, asset_path=None, source="plant3d", license_="CC0-1.0", is_gold=False):
    o = ModelOutput(
        task_id=task.id,
        generator_id=gen.id,
        asset_path=asset_path or f"pe/{_tag()}.glb",
        asset_format="glb",
        source=source,
        license=license_,
        is_gold=is_gold,
    )
    db.add(o)
    db.flush()
    return o


def _gold_of(db, task, twin_path):
    calib = _gen(db, f"calib-{_tag()}", kind="decoy")
    return _out(
        db, task, calib, asset_path=twin_path, source="bio3d-arena", license_=None, is_gold=True
    )


# --------------------------------------------------------------------------------------------
# 1. Unknown posture must be refused whatever the candidate set holds.
# --------------------------------------------------------------------------------------------

_FILTERS = [
    ("output_ids", pe.filter_include_for_posture),
    ("gold_output_ids", pe.filter_gold_for_posture),
]


@pytest.mark.parametrize("attr,fn", _FILTERS)
def test_unknown_posture_refused_on_an_empty_set(db_session, attr, fn):
    inc = pe.IncludeSet()
    with pytest.raises(ValueError, match="unknown posture 'redistrbute'"):
        fn(db_session, inc, "redistrbute", set())


@pytest.mark.parametrize("attr,fn", _FILTERS)
def test_unknown_posture_refused_when_every_candidate_is_gated(db_session, attr, fn):
    t = _task(db_session)
    o = _out(db_session, t, _gen(db_session), is_gold=(attr == "gold_output_ids"))
    inc = pe.IncludeSet(**{attr: {o.id}})
    with pytest.raises(ValueError, match="unknown posture"):
        fn(db_session, inc, "Display", {o.id})
    assert getattr(inc, attr) == {o.id}  # refused before narrowing anything


@pytest.mark.parametrize("attr,fn", _FILTERS)
def test_unknown_posture_refused_when_every_candidate_is_hard_excluded(db_session, attr, fn):
    t = _task(db_session)
    o = _out(db_session, t, _gen(db_session), source="found:xfrog", license_="commercial")
    if attr == "gold_output_ids":
        o = _gold_of(db_session, t, o.asset_path)
    inc = pe.IncludeSet(**{attr: {o.id}})
    with pytest.raises(ValueError, match="unknown posture"):
        fn(db_session, inc, "", set())


@pytest.mark.parametrize("attr,fn", _FILTERS)
@pytest.mark.parametrize("posture", ["display", "redistribute"])
def test_known_postures_accept_an_empty_set(db_session, attr, fn, posture):
    """Positive control: the up-front check refuses only an unknown posture."""
    inc = pe.IncludeSet()
    fn(db_session, inc, posture, set())
    assert getattr(inc, attr) == set()


# --------------------------------------------------------------------------------------------
# 2. A gold row is gated by EVERY non-gold twin sharing its asset_path, not the first returned.
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "posture,bad_source,bad_license",
    [
        ("redistribute", "api:fal:trellis", "TRELLIS terms"),  # commercial: barred here
        ("redistribute", "objaverse", "CC-BY-NC-4.0"),  # NC third-party: barred everywhere
        ("display", "objaverse", "CC-BY-NC-4.0"),
        ("redistribute", "found:xfrog", "commercial"),  # hard-excluded
        ("display", "found:xfrog", "commercial"),
    ],
)
def test_gold_dropped_when_any_twin_bars_it(db_session, posture, bad_source, bad_license):
    t = _task(db_session)
    path = f"pe/shared-{_tag()}.glb"
    # The permissive twin is inserted FIRST, so an unordered `.first()` returns it.
    _out(db_session, t, _gen(db_session), asset_path=path, source="plant3d", license_="CC0-1.0")
    _out(db_session, t, _gen(db_session), asset_path=path, source=bad_source, license_=bad_license)
    gold = _gold_of(db_session, t, path)
    inc = pe.IncludeSet(gold_output_ids={gold.id})
    pe.filter_gold_for_posture(db_session, inc, posture, set())
    assert inc.gold_output_ids == set()


@pytest.mark.parametrize("posture", ["display", "redistribute"])
def test_gold_kept_when_every_twin_passes(db_session, posture):
    """Positive control: two twins that both pass keep the gold row."""
    t = _task(db_session)
    path = f"pe/shared-{_tag()}.glb"
    _out(db_session, t, _gen(db_session), asset_path=path, source="plant3d", license_="CC0-1.0")
    _out(db_session, t, _gen(db_session), asset_path=path, source="commissioned", license_=None)
    gold = _gold_of(db_session, t, path)
    inc = pe.IncludeSet(gold_output_ids={gold.id})
    pe.filter_gold_for_posture(db_session, inc, posture, set())
    assert inc.gold_output_ids == {gold.id}


def test_gold_commercial_twin_beside_cc_twin_kept_for_display(db_session):
    """Display admits commercial-model recon, so a commercial + CC pair still passes there."""
    t = _task(db_session)
    path = f"pe/shared-{_tag()}.glb"
    _out(db_session, t, _gen(db_session), asset_path=path, source="plant3d", license_="CC0-1.0")
    _out(db_session, t, _gen(db_session), asset_path=path, source="api:fal:x", license_="terms")
    gold = _gold_of(db_session, t, path)
    inc = pe.IncludeSet(gold_output_ids={gold.id})
    pe.filter_gold_for_posture(db_session, inc, "display", set())
    assert inc.gold_output_ids == {gold.id}


def test_effective_provenance_does_not_depend_on_row_order(db_session):
    """Two twins: the answer is the lowest-id twin's, whatever order SQLite scans in.

    `PRAGMA reverse_unordered_selects` makes SQLite return an unordered SELECT in reverse, which
    is exactly the freedom another engine (Postgres) has; the control below shows it bites."""
    t = _task(db_session)
    path = f"pe/shared-{_tag()}.glb"
    first = _out(db_session, t, _gen(db_session), asset_path=path, source="plant3d")
    _out(db_session, t, _gen(db_session), asset_path=path, source="api:fal:x", license_="terms")
    gold = _gold_of(db_session, t, path)

    unordered = select(ModelOutput.id).where(
        ModelOutput.asset_path == path, ModelOutput.is_gold.is_(False)
    )
    try:
        db_session.execute(text("PRAGMA reverse_unordered_selects = ON"))
        # Control: the pragma really does reverse an unordered query on this table.
        assert db_session.execute(unordered).scalars().first() != first.id
        assert pe.effective_provenance(db_session, gold) == ("plant3d", "CC0-1.0")
    finally:
        db_session.execute(text("PRAGMA reverse_unordered_selects = OFF"))
    assert pe.effective_provenance(db_session, gold) == ("plant3d", "CC0-1.0")


# --------------------------------------------------------------------------------------------
# 3. resolve_include_ids: a gold row never carries a deny-listed / app-hidden generator's bytes.
# --------------------------------------------------------------------------------------------


def _gold_pair_on(db, task, twin_path):
    good = _gold_of(db, task, twin_path)
    bad = _gold_of(db, task, f"pe/decoy-{_tag()}.glb")
    db.add(GoldPair(task_id=task.id, good_output_id=good.id, bad_output_id=bad.id))
    db.flush()
    return good, bad


@pytest.mark.parametrize(
    "slug,paradigm",
    [
        ("helios", "procedural_expert"),  # PUBLIC_EXCLUDED_GENERATORS (and app-hidden)
        (None, "retrieval"),  # app-hidden by paradigm only
    ],
)
def test_gold_copy_of_excluded_generator_output_not_resolved(db_session, slug, paradigm):
    t = _task(db_session)
    allowed = _gen(db_session)
    _out(db_session, t, allowed)  # a real allowed output keeps the task non-trivial
    hidden = _gen(db_session, slug, paradigm=paradigm)
    twin = _out(db_session, t, hidden, source="procedural:helios", license_=None)
    good, bad = _gold_pair_on(db_session, t, twin.asset_path)

    inc = pe.resolve_include_ids(db_session, task_titles=[t.title], generator_slugs=[allowed.slug])
    assert good.id not in inc.gold_output_ids  # would ship the hidden generator's bytes
    assert bad.id in inc.gold_output_ids  # the decoy aliases nothing; only the bad row goes
    # ... and nothing downstream could have caught it: the twin's source is our own, so both
    # posture filters would keep the gold row.
    for posture in ("display", "redistribute"):
        probe = pe.IncludeSet(gold_output_ids={good.id})
        pe.filter_gold_for_posture(db_session, probe, posture, set())
        assert probe.gold_output_ids == {good.id}


def test_gold_copy_of_allowed_generator_output_resolved(db_session):
    """Positive control: a gold copy of an allowed generator's output still travels."""
    t = _task(db_session)
    allowed = _gen(db_session)
    twin = _out(db_session, t, allowed)
    good, bad = _gold_pair_on(db_session, t, twin.asset_path)
    inc = pe.resolve_include_ids(db_session, task_titles=[t.title], generator_slugs=[allowed.slug])
    assert {good.id, bad.id} <= inc.gold_output_ids
    assert twin.id in inc.output_ids


def test_gold_copy_dropped_when_any_twin_generator_is_hidden(db_session):
    """One allowed twin does not launder a second, hidden twin of the same bytes."""
    t = _task(db_session)
    allowed = _gen(db_session)
    path = f"pe/shared-{_tag()}.glb"
    _out(db_session, t, allowed, asset_path=path)
    _out(db_session, t, _gen(db_session, paradigm="retrieval"), asset_path=path)
    good, bad = _gold_pair_on(db_session, t, path)
    inc = pe.resolve_include_ids(db_session, task_titles=[t.title], generator_slugs=[allowed.slug])
    assert good.id not in inc.gold_output_ids
    assert bad.id in inc.gold_output_ids


# --------------------------------------------------------------------------------------------
# 4. check_licenses: an id with no row is not a licence failure; a bad row beside it still is.
# --------------------------------------------------------------------------------------------


def test_check_licenses_skips_a_vanished_id_but_not_a_bad_row(db_session):
    """A vanished id (deleted after resolve) ships nothing, so it cannot breach a licence. The
    export's row pass reads the table afresh, so skipping it here hides nothing."""
    t = _task(db_session)
    good = _out(db_session, t, _gen(db_session), source="plant3d", license_="CC0-1.0")
    bad = _out(db_session, t, _gen(db_session), source="objaverse", license_="CC-BY-NC-4.0")
    missing = bad.id + 10_000
    pe.check_licenses(db_session, {good.id, missing})  # positive control: no raise
    with pytest.raises(pe.LicenseError) as ei:
        pe.check_licenses(db_session, {good.id, missing, bad.id})
    assert (ei.value.output_id, ei.value.license) == (bad.id, "CC-BY-NC-4.0")
    assert str(ei.value) == f"output {bad.id}: non-redistributable license 'CC-BY-NC-4.0'"
