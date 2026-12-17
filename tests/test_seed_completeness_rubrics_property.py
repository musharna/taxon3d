"""Property tests for `scripts/seed_completeness_rubrics.py` (Hypothesis, derandomized).

Invariants, over generated task worlds and id lists (repeats, unknown ids, ids no integer key can
hold, tasks of covered and uncovered taxa, tasks that already carry a rubric of their own or of
another taxon):

- the summary files every distinct id exactly once, in first-seen order;
- after the call every listed covered task has exactly one rubric more than it had if it had
  none, and none more otherwise, and no unlisted task gains a rubric;
- a second call seeds nothing and reports every seeded task as "existing" (idempotence), also
  when it runs in the same session before the commit;
- every task reported "seeded" or "existing" is reachable by completeness under its title taxon;
- `taxon_for_task_title` returns the text before the first em dash, stripped, and is a fixpoint.

Each example runs on its own in-memory database opened with the app's session options (no
autoflush), so nothing leaks between examples or into the shared test database.
"""

from __future__ import annotations

from collections import Counter

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.completeness import enumerate_completeness_work
from app.database import _session_factory
from app.models import Base, Category, Generator, ModelOutput, Task, TraitRubric
from app.organ_inventory import ORGAN_INVENTORY
from scripts.seed_completeness_rubrics import (
    parse_task_ids,
    seed_scope_rubrics,
    taxon_for_task_title,
)

SETTINGS = settings(
    max_examples=150,
    derandomize=True,
    database=None,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)

COVERED = sorted(ORGAN_INVENTORY)
UNCOVERED = ["Testus nullus", "Rosa rugosa", "zea mays", ""]
TAXA = COVERED[:4] + UNCOVERED

# one task: its title taxon, and the taxon of the rubric it already has (None: no rubric)
task_spec = st.tuples(st.sampled_from(TAXA), st.none() | st.sampled_from(TAXA))
world = st.lists(task_spec, max_size=6)
# ids by position into the world, plus ids that name no task
extra_ids = st.sampled_from([0, -1, 10_000, 2**63 - 1, 2**63, -(2**63) - 1, 10**25])


def _build(specs):
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    opts = {k: v for k, v in _session_factory.kw.items() if k != "bind"}
    db = Session(engine, **opts)
    cat = Category(slug="c", name="C")
    gen = Generator(slug="g", name="G", paradigm="image_recon")
    db.add_all([cat, gen])
    db.flush()
    tasks = []
    for taxon, rubric_taxon in specs:
        t = Task(category_id=cat.id, title=f"{taxon} — recon", prompt="p")
        db.add(t)
        db.flush()
        db.add(ModelOutput(task_id=t.id, generator_id=gen.id, asset_path="x.glb"))
        if rubric_taxon is not None:
            db.add(TraitRubric(task_id=t.id, taxon=rubric_taxon))
        tasks.append((t.id, taxon, rubric_taxon))
    db.commit()
    return engine, db, tasks


def _counts(db) -> Counter:
    return Counter(tid for (tid,) in db.query(TraitRubric.task_id).all())


@SETTINGS
@given(data=st.data(), specs=world)
def test_seeding_invariants(data, specs):
    engine, db, tasks = _build(specs)
    try:
        if tasks:
            pick = st.sampled_from([tid for tid, _, _ in tasks]) | extra_ids
        else:
            pick = extra_ids
        ids = data.draw(st.lists(pick, max_size=12), label="ids")
        before = _counts(db)

        summary = seed_scope_rubrics(db, ids)
        db.commit()

        # every distinct id is filed exactly once, in first-seen order
        filed = (
            [t for t, _ in summary["seeded"]]
            + [t for t, _ in summary["existing"]]
            + [t for t, _, _ in summary["existing_other_taxon"]]
            + [t for t, _ in summary["skipped_no_inventory"]]
            + list(summary["missing_task"])
        )
        assert sorted(filed, key=ids.index) == list(dict.fromkeys(ids))
        for key in summary:
            col = [row if isinstance(row, int) else row[0] for row in summary[key]]
            assert col == sorted(col, key=ids.index), key

        # each category holds exactly the tasks the world says it should
        by_id = {tid: (taxon, rt) for tid, taxon, rt in tasks}
        listed = [tid for tid in dict.fromkeys(ids) if tid in by_id]
        expect = {"seeded": [], "existing": [], "existing_other_taxon": [], "skipped": []}
        for tid in listed:
            taxon, rt = by_id[tid]
            if taxon not in ORGAN_INVENTORY:
                expect["skipped"].append((tid, taxon))
            elif rt is None:
                expect["seeded"].append((tid, taxon))
            elif rt == taxon:
                expect["existing"].append((tid, taxon))
            else:
                expect["existing_other_taxon"].append((tid, taxon, rt))
        assert summary["seeded"] == expect["seeded"]
        assert summary["existing"] == expect["existing"]
        assert summary["existing_other_taxon"] == expect["existing_other_taxon"]
        assert summary["skipped_no_inventory"] == expect["skipped"]
        assert summary["missing_task"] == [t for t in dict.fromkeys(ids) if t not in by_id]

        # rows: one new rubric per seeded task, none anywhere else
        after = _counts(db)
        seeded_ids = {t for t, _ in summary["seeded"]}
        for tid, _, _ in tasks:
            assert after[tid] == before[tid] + (1 if tid in seeded_ids else 0)
        for tid, taxon in summary["seeded"]:
            row = db.query(TraitRubric).filter_by(task_id=tid).one()
            assert (row.taxon, row.traits_json) == (taxon, "[]")

        # "seeded" and "existing" mean completeness reaches the task under its title taxon
        for tid, taxon in summary["seeded"] + summary["existing"]:
            assert enumerate_completeness_work(db, [tid])[0]["taxon"] == taxon

        # idempotent: the same call again seeds nothing and adds no row
        again = seed_scope_rubrics(db, ids)
        db.commit()
        assert again["seeded"] == []
        assert again["existing"] == sorted(
            summary["existing"] + summary["seeded"], key=lambda r: ids.index(r[0])
        )
        assert _counts(db) == after
    finally:
        db.close()
        engine.dispose()


@SETTINGS
@given(specs=world, data=st.data())
def test_two_calls_before_the_commit_add_what_one_call_adds(specs, data):
    engine, db, tasks = _build(specs)
    try:
        ids = data.draw(st.lists(st.sampled_from([t for t, _, _ in tasks] or [1])), label="ids")
        first = seed_scope_rubrics(db, ids)
        second = seed_scope_rubrics(db, ids)  # same session, no commit between
        db.commit()
        assert second["seeded"] == []
        seeded = Counter(t for t, _ in first["seeded"])
        assert all(n == 1 for n in seeded.values())
        for tid in seeded:
            assert db.query(TraitRubric).filter_by(task_id=tid).count() == 1
    finally:
        db.close()
        engine.dispose()


em_free = st.text(st.characters(blacklist_characters="—"), max_size=30)


@settings(max_examples=300, derandomize=True, database=None, deadline=None)
@given(head=em_free, tail=st.text(max_size=30))
def test_taxon_is_the_stripped_text_before_the_first_em_dash(head, tail):
    assert taxon_for_task_title(f"{head}—{tail}") == head.strip()
    assert taxon_for_task_title(head) == head.strip()


@settings(max_examples=300, derandomize=True, database=None, deadline=None)
@given(title=st.text(max_size=60))
def test_taxon_for_task_title_is_a_fixpoint(title):
    taxon = taxon_for_task_title(title)
    assert "—" not in taxon
    assert taxon == taxon.strip()
    assert taxon_for_task_title(taxon) == taxon


@settings(max_examples=300, derandomize=True, database=None, deadline=None)
@given(ids=st.lists(st.integers(), max_size=10), pad=st.sampled_from(["", " ", "  ", "\t"]))
def test_parse_task_ids_round_trips_any_integer_list(ids, pad):
    text = ",".join(f"{pad}{i}{pad}" for i in ids)
    assert parse_task_ids(text) == sorted(set(ids))
    # and its output, written back out, parses to itself
    out = parse_task_ids(text)
    assert parse_task_ids(",".join(map(str, out))) == out


@settings(max_examples=300, derandomize=True, database=None, deadline=None)
@given(text=st.text(max_size=20))
def test_parse_task_ids_is_total_over_text(text):
    # either a sorted list of distinct ints, or a ValueError carrying the usage message
    try:
        out = parse_task_ids(text)
    except ValueError as e:
        assert str(e).startswith("--tasks takes comma-separated integer task ids; ")
    else:
        assert out == sorted(set(out))
        assert all(isinstance(i, int) for i in out)
