"""Property tests for `app.dataset`: the invariants its builders document, over generated input.

The text builders (`voter_pseudonym`, `license_rollup`, `render_license`, `render_datasheet`)
get arbitrary text. The two database readers (`build_preference_records`,
`dataset_composition`) get a generated corpus in a private in-memory SQLite database per
example, and are compared with an oracle computed from the corpus spec in plain Python, so
a filter that drifts (a gold pair, a withdrawn output, a retired task, another kingdom) shows
as a disagreement rather than as a plausible count.

Like `tests/test_property_fuzz.py`, every test is derandomized, bounded, and writes no
example database, so a run is the same run every time. Nothing here touches the network,
a GPU, Blender or a subprocess.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import re
from dataclasses import dataclass

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app import dataset
from app.kingdoms import KINGDOM_OF, KINGDOMS
from app.models import (
    Base,
    Category,
    Comparison,
    Criterion,
    Generator,
    ModelOutput,
    ReconTask,
    Task,
    TaskDifficulty,
    Vote,
)
from app.public_export import is_own_output


def _settings(n: int):
    return settings(
        max_examples=n,
        derandomize=True,
        database=None,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
    )


FAST = _settings(300)
SLOW = _settings(60)

# Every boundary `str.splitlines` splits on.
_BREAKS = "\n\r\x0b\x0c\x1c\x1d\x1e\x85  "
_HEADER = "Per-asset provenance (license | attribution | source):\n"

field_text = st.text(
    alphabet=st.one_of(st.characters(codec="utf-8"), st.sampled_from(list(_BREAKS + " |"))),
    max_size=40,
)
maybe_field = st.one_of(st.none(), field_text)
row = st.fixed_dictionaries(
    {},
    optional={"license": maybe_field, "attribution": maybe_field, "source": maybe_field},
)


# --------------------------------------------------------------------------- voter_pseudonym


@FAST
@given(st.text(alphabet=st.characters(codec="utf-8"), max_size=80))
def test_voter_pseudonym_is_a_fixed_width_sha256_prefix(session_id):
    p = dataset.voter_pseudonym(session_id)
    assert re.fullmatch(r"[0-9a-f]{16}", p)
    assert p == hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:16]
    assert p == dataset.voter_pseudonym(session_id)


def test_voter_pseudonym_known_value_and_distinct_cookies():
    # Pinned so a change of hash, encoding or width (which would unlink every published
    # export from the next one) fails here.
    assert dataset.voter_pseudonym("") == "e3b0c44298fc1c14"
    sids = [f"{i:032x}" for i in range(2000)]
    assert len({dataset.voter_pseudonym(s) for s in sids}) == len(sids)


# --------------------------------------------------------------------------- license_rollup


def _key(r: dict) -> tuple[str, str, str]:
    return (r.get("license") or "", r.get("attribution") or "", r.get("source") or "")


@FAST
@given(st.lists(row, max_size=12))
def test_license_rollup_is_the_sorted_distinct_null_safe_tuples(rows):
    roll = dataset.license_rollup(rows)
    keys = [(d["license"], d["attribution"], d["source"]) for d in roll]
    assert keys == sorted({_key(r) for r in rows})
    assert all(set(d) == {"license", "attribution", "source"} for d in roll)
    assert all(isinstance(v, str) for d in roll for v in d.values())
    # A fixpoint: rolling up a rollup changes nothing.
    assert dataset.license_rollup(roll) == roll


def test_license_rollup_of_nothing_is_empty():
    assert dataset.license_rollup([]) == []
    assert dataset.license_rollup([{}]) == [{"license": "", "attribution": "", "source": ""}]


# --------------------------------------------------------------------------- render_license


@FAST
@given(st.lists(row, max_size=10))
def test_render_license_writes_exactly_one_line_per_tuple(rows):
    roll = dataset.license_rollup(rows)
    text = dataset.render_license(roll)
    assert text.endswith("\n")
    head, body = text.split(_HEADER, 1)
    assert "Per-asset" not in head
    lines = body.splitlines()
    assert len(lines) == len(roll)
    assert all(line.startswith("- ") for line in lines)


@FAST
@given(st.lists(row, max_size=10))
def test_render_license_label_follows_the_ownership_predicate(rows):
    roll = dataset.license_rollup(rows)
    lines = dataset.render_license(roll).split(_HEADER, 1)[1].splitlines()
    for r, line in zip(roll, lines, strict=True):
        lic = dataset._one_line(r["license"])
        src = dataset._one_line(r["source"])
        if lic:
            expected = lic
        elif is_own_output(src):
            expected = "(bio3d-arena CC-BY-4.0)"
        else:
            expected = "(UNKNOWN — not cleared for redistribution)"
        assert line.startswith(f"- {expected} | ")
        assert line.endswith(f" | {src}")


@FAST
@given(st.lists(row, max_size=10))
def test_render_license_writes_single_line_fields_verbatim(rows):
    roll = [
        r
        for r in dataset.license_rollup(rows)
        if not any(c in _BREAKS for v in r.values() for c in v)
    ]
    lines = dataset.render_license(roll).split(_HEADER, 1)[1].splitlines()
    for r, line in zip(roll, lines, strict=True):
        assert f" | {r['attribution'] or '-'} | {r['source']}" in line


@FAST
@given(field_text)
def test_one_line_has_no_line_boundary_and_is_a_fixpoint(value):
    folded = dataset._one_line(value)
    assert not any(c in _BREAKS for c in folded)
    assert dataset._one_line(folded) == folded
    if not any(c in _BREAKS for c in value):
        assert folded == value


# --------------------------------------------------------------------------- render_datasheet

counts = st.fixed_dictionaries(
    {},
    optional={
        k: st.integers(min_value=0, max_value=10**9)
        for k in ("task", "generator", "model_output", "metric")
    },
)


@FAST
@given(
    st.text(alphabet=st.characters(codec="utf-8", exclude_characters=_BREAKS), max_size=20),
    st.fixed_dictionaries(
        {}, optional={"counts": counts, "sha256": st.from_regex(r"[0-9a-f]{64}", fullmatch=True)}
    ),
    st.lists(row, max_size=6),
)
def test_render_datasheet_states_the_manifest_it_was_given(version, manifest, rows):
    roll = dataset.license_rollup(rows)
    text = dataset.render_datasheet(version, manifest, roll)
    lines = text.split("\n")
    c = manifest.get("counts", {})
    assert lines[0] == f"# Taxon3D Benchmark — Datasheet ({version})"
    assert f"Content hash (bundle rows.json sha256): `{manifest.get('sha256', '')}`" in lines
    assert f"- Tasks: {c.get('task', 0)}" in lines
    assert f"- Generators: {c.get('generator', 0)}" in lines
    assert f"- 3D outputs: {c.get('model_output', 0)}" in lines
    assert f"- Objective metrics (chamfer/F-score): {c.get('metric', 0)}" in lines
    assert (
        f"See LICENSE. {len(roll)} distinct license/attribution tuples across the assets." in lines
    )
    assert text.endswith("\n")


# --------------------------------------------------------------------------- generated corpora

_CATEGORY_SLUGS = ("plants", "synthetic-plants", "fungi", "animals", "proteins")  # last: no kingdom
_SOURCES = (
    "api:tripo",
    "api:fal",
    "procedural:lpy",
    "bio3d-arena",
    "found:sketchfab",
    "commissioned",
    "",
    ":odd",
)


@dataclass
class Spec:
    tasks: list[tuple[int, bool, str | None, str | None]]  # category, active, tier, species
    outputs: list[tuple[int, int, bool, bool]]  # task, source, hidden, gold
    comparisons: list[tuple[int, int, int, bool, str | None, str]]  # task,a,b,gold,winner,sid


@st.composite
def specs(draw) -> Spec:
    tasks = draw(
        st.lists(
            st.tuples(
                st.integers(0, len(_CATEGORY_SLUGS) - 1),
                st.booleans(),
                st.sampled_from([None, "easy", "moderate", "hard", "untiered"]),
                st.sampled_from([None, "rosa", "boletus"]),
            ),
            min_size=1,
            max_size=5,
        )
    )
    outputs = draw(
        st.lists(
            st.tuples(
                st.integers(0, len(tasks) - 1),
                st.integers(0, len(_SOURCES) - 1),
                st.booleans(),
                st.booleans(),
            ),
            min_size=2,
            max_size=10,
        )
    )
    n = len(outputs)
    comparisons = draw(
        st.lists(
            st.tuples(
                st.integers(0, len(tasks) - 1),
                st.integers(0, n - 1),
                st.integers(0, n - 1),
                st.booleans(),
                st.sampled_from([None, "a", "b", "tie", "bad"]),
                st.text(alphabet=st.characters(codec="utf-8"), min_size=1, max_size=12),
            ),
            max_size=8,
        )
    )
    return Spec(tasks, outputs, comparisons)


@dataclass
class Built:
    db: Session
    categories: list[Category]
    tasks: list[Task]
    outputs: list[ModelOutput]
    comparisons: list[Comparison]


def _build(spec: Spec) -> Built:
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    db = Session(engine)
    cats = [Category(slug=s, name=s) for s in _CATEGORY_SLUGS]
    gens = [Generator(slug=f"gen-{i}", name=f"Gen {i}") for i in range(2)]
    crit = Criterion(slug="overall", name="Overall")
    db.add_all([*cats, *gens, crit])
    db.flush()
    tasks = []
    for i, (cat, active, tier, species) in enumerate(spec.tasks):
        t = Task(category_id=cats[cat].id, title=f"task-{i}", prompt="p", active=active)
        db.add(t)
        db.flush()
        if tier is not None:
            db.add(TaskDifficulty(task_id=t.id, tier=tier))
        if species is not None:
            db.add(ReconTask(task_id=t.id, species_slug=species))
        tasks.append(t)
    outputs = []
    for i, (task, source, hidden, gold) in enumerate(spec.outputs):
        o = ModelOutput(
            task_id=tasks[task].id,
            generator_id=gens[i % 2].id,
            asset_path=f"out-{i}.glb",
            source=_SOURCES[source],
            hidden_at=dt.datetime(2026, 1, 1) if hidden else None,
            is_gold=gold,
        )
        db.add(o)
        outputs.append(o)
    db.flush()
    comparisons = []
    for task, a, b, gold, winner, sid in spec.comparisons:
        c = Comparison(
            task_id=tasks[task].id,
            output_a_id=outputs[a].id,
            output_b_id=outputs[b].id,
            criterion_id=crit.id,
            session_id="shown",
            is_gold=gold,
        )
        db.add(c)
        db.flush()
        if winner is not None:
            db.add(Vote(comparison_id=c.id, winner=winner, session_id=sid))
        comparisons.append(c)
    db.flush()
    return Built(db, cats, tasks, outputs, comparisons)


def _close(b: Built) -> None:
    engine = b.db.get_bind()
    b.db.close()
    engine.dispose()


# --------------------------------------------------------------------------- build_preference_records


def _expected_comparisons(spec: Spec, built: Built, kingdom: str) -> set[int]:
    want = set()
    for c, (task, a, b, gold, winner, _sid) in zip(built.comparisons, spec.comparisons):
        if winner is None or gold:
            continue
        if spec.outputs[a][2] or spec.outputs[b][2]:  # hidden
            continue
        slug = _CATEGORY_SLUGS[spec.tasks[task][0]]
        if kingdom != "all" and KINGDOM_OF.get(slug) != kingdom:
            continue
        want.add(c.id)
    return want


@SLOW
@given(specs())
def test_preference_records_match_the_oracle_in_every_kingdom(spec):
    built = _build(spec)
    try:
        by_kingdom = {}
        for kingdom in ("all", *KINGDOMS):
            rec = dataset.build_preference_records(built.db, kingdom=kingdom)
            got = [v["comparison_id"] for v in rec["votes"]]
            assert rec["n_votes"] == len(got) == len(set(got))
            assert set(got) == _expected_comparisons(spec, built, kingdom)
            by_kingdom[kingdom] = set(got)
        # The kingdoms are disjoint, and together they are every record but those whose
        # category belongs to no kingdom.
        parts = [by_kingdom[k] for k in KINGDOMS]
        assert sum(map(len, parts)) == len(set().union(*parts))
        unmapped = {
            c.id
            for c, s in zip(built.comparisons, spec.comparisons)
            if _CATEGORY_SLUGS[spec.tasks[s[0]][0]] not in KINGDOM_OF
        }
        assert set().union(*parts) == by_kingdom["all"] - unmapped
    finally:
        _close(built)


@SLOW
@given(specs(), st.data())
def test_preference_records_scoped_by_ids_are_the_full_log_filtered(spec, data):
    built = _build(spec)
    try:
        full = dataset.build_preference_records(built.db)["votes"]
        pool = [c.id for c in built.comparisons] + [10**6]
        ids = data.draw(st.sets(st.sampled_from(pool)))
        scoped = dataset.build_preference_records(built.db, comparison_ids=ids)
        assert scoped["votes"] == [v for v in full if v["comparison_id"] in ids]
        assert scoped["n_votes"] == len(scoped["votes"])
    finally:
        _close(built)


@SLOW
@given(specs())
def test_preference_records_carry_no_credential_and_reveal_the_pair(spec):
    built = _build(spec)
    try:
        by_id = {c.id: (c, s) for c, s in zip(built.comparisons, spec.comparisons)}
        for v in dataset.build_preference_records(built.db)["votes"]:
            comp, (task, a, b, _gold, winner, sid) = by_id[v["comparison_id"]]
            assert v["session"] == dataset.voter_pseudonym(sid)
            assert v["winner"] == winner
            assert v["asset_a"] == f"out-{a}.glb" and v["asset_b"] == f"out-{b}.glb"
            assert v["generator_a"] == f"gen-{a % 2}" and v["generator_b"] == f"gen-{b % 2}"
            assert v["task"] == f"task-{task}"
            assert v["category"] == _CATEGORY_SLUGS[spec.tasks[task][0]]
            assert v["criterion"] == "overall"
            assert set(v) == {
                "comparison_id",
                "task",
                "category",
                "criterion",
                "generator_a",
                "generator_b",
                "asset_a",
                "asset_b",
                "winner",
                "session",
                "voted_at",
            }
    finally:
        _close(built)


def test_preference_records_drop_each_withheld_kind_beside_one_that_ships():
    """Table-driven: one comparison per reason a vote is withheld, beside one that ships."""
    spec = Spec(
        tasks=[(0, True, None, None), (2, True, None, None)],  # plants, fungi
        outputs=[(0, 0, False, False), (0, 1, False, False), (0, 2, True, False)],
        comparisons=[
            (0, 0, 1, False, "a", "voter-1"),  # ships
            (0, 0, 1, True, "b", "voter-2"),  # gold attention check
            (0, 0, 2, False, "a", "voter-3"),  # side b withdrawn
            (0, 2, 1, False, "b", "voter-4"),  # side a withdrawn
            (0, 0, 1, False, None, "voter-5"),  # shown, never voted
            (1, 0, 1, False, "tie", "voter-6"),  # fungi task
        ],
    )
    built = _build(spec)
    try:
        ids = [c.id for c in built.comparisons]
        all_ = dataset.build_preference_records(built.db)
        assert sorted(v["comparison_id"] for v in all_["votes"]) == [ids[0], ids[5]]
        assert all_["n_votes"] == 2
        plants = dataset.build_preference_records(built.db, kingdom="plants")["votes"]
        assert [v["comparison_id"] for v in plants] == [ids[0]]
        fungi = dataset.build_preference_records(built.db, kingdom=" Fungi ")["votes"]
        assert [v["comparison_id"] for v in fungi] == [ids[5]]
        # An unknown kingdom reads as "all", as on every other page.
        assert len(dataset.build_preference_records(built.db, kingdom="bacteria")["votes"]) == 2
        scoped = dataset.build_preference_records(built.db, comparison_ids={ids[5], ids[1]})
        assert [v["comparison_id"] for v in scoped["votes"]] == [ids[5]]
        assert dataset.build_preference_records(built.db, comparison_ids=set()) == {
            "n_votes": 0,
            "votes": [],
        }
    finally:
        _close(built)


# --------------------------------------------------------------------------- dataset_composition


def _visible(spec: Spec, scope: set[int] | None) -> list[tuple[int, int, bool, bool]]:
    out = []
    for o in spec.outputs:
        task, _src, hidden, gold = o
        cat, active, _tier, _sp = spec.tasks[task]
        if hidden or gold or not active:
            continue
        if scope is not None and cat not in scope:
            continue
        out.append(o)
    return out


def _check_bars(bars: list[dict], keys: list[str]) -> None:
    assert [b["key"] for b in bars] == keys
    total = sum(b["count"] for b in bars)
    for b in bars:
        assert b["count"] >= 0
        assert b["pct"] == (round(b["count"] / total * 100, 1) if total else 0.0)


@SLOW
@given(specs())
def test_dataset_composition_matches_the_oracle_in_every_scope(spec):
    built = _build(spec)
    try:
        cat_index = {c.id: i for i, c in enumerate(built.categories)}
        scopes: dict[str, set[int] | None] = {"all": None}
        for k in KINGDOMS:
            scopes[k] = {i for i, s in enumerate(_CATEGORY_SLUGS) if KINGDOM_OF.get(s) == k}
        scopes["empty"] = set()
        results = {}
        for name, scope in scopes.items():
            ids = None if scope is None else {built.categories[i].id for i in scope}
            got = dataset.dataset_composition(built.db, ids)
            assert {cat_index[i] for i in (ids or ())} == (scope or set())
            vis = _visible(spec, scope)

            assert got["n_outputs"] == len(vis)
            assert got["provenance_types"] == len({_SOURCES[o[1]] for o in vis})

            kingdom_counts = {k: 0 for k in KINGDOMS}
            tier_counts = {"easy": 0, "moderate": 0, "hard": 0}
            prov_counts: dict[str, int] = {}
            for task, src, _h, _g in vis:
                cat, _a, tier, _sp = spec.tasks[task]
                k = KINGDOM_OF.get(_CATEGORY_SLUGS[cat])
                if k:
                    kingdom_counts[k] += 1
                if tier in tier_counts:
                    tier_counts[tier] += 1
                prefix = (_SOURCES[src] or "unknown").split(":", 1)[0] or "unknown"
                prov_counts[prefix] = prov_counts.get(prefix, 0) + 1

            _check_bars(got["by_kingdom"], list(KINGDOMS))
            assert {b["key"]: b["count"] for b in got["by_kingdom"]} == kingdom_counts
            assert got["kingdoms_represented"] == sum(1 for v in kingdom_counts.values() if v)
            _check_bars(got["by_tier"], ["easy", "moderate", "hard"])
            assert {b["key"]: b["count"] for b in got["by_tier"]} == tier_counts

            prov = got["by_provenance"]
            assert {p["key"]: p["count"] for p in prov} == prov_counts
            assert sum(p["count"] for p in prov) == got["n_outputs"]
            assert [p["count"] for p in prov] == sorted((p["count"] for p in prov), reverse=True)
            assert got["provenance_types"] >= len(prov)
            for p in prov:
                assert p["pct"] == round(p["count"] / got["n_outputs"] * 100, 1)
                assert p["color"].startswith("var(--")

            species = {
                sp
                for cat, _a, _t, sp in spec.tasks
                if sp is not None and (scope is None or cat in scope)
            }
            assert got["ref_specimens"] == len(species)
            results[name] = got

        # Each kingdom's page counts that kingdom's outputs and no other's, and the three
        # pages together count what the all-kingdoms page puts in its kingdom bar.
        for k in KINGDOMS:
            bar = {b["key"]: b["count"] for b in results[k]["by_kingdom"]}
            assert all(v == 0 for key, v in bar.items() if key != k)
            assert results[k]["n_outputs"] == bar[k]
        all_bar = {b["key"]: b["count"] for b in results["all"]["by_kingdom"]}
        assert all_bar == {k: results[k]["n_outputs"] for k in KINGDOMS}
        assert results["empty"]["n_outputs"] == 0 and results["empty"]["ref_specimens"] == 0
    finally:
        _close(built)


def test_dataset_composition_output_in_a_category_with_no_kingdom():
    """An output of a live task whose category maps to no kingdom counts in n_outputs and the
    provenance bar, and in no kingdom's segment."""
    spec = Spec(
        tasks=[(4, True, "easy", None), (0, True, None, "rosa")],  # proteins, plants
        outputs=[(0, 0, False, False), (1, 2, False, False)],
        comparisons=[],
    )
    built = _build(spec)
    try:
        got = dataset.dataset_composition(built.db)
        assert got["n_outputs"] == 2
        assert got["kingdoms_represented"] == 1
        assert got["by_kingdom"] == [
            {"key": "plants", "count": 1, "pct": 100.0},
            {"key": "fungi", "count": 0, "pct": 0.0},
            {"key": "animals", "count": 0, "pct": 0.0},
        ]
        assert got["by_tier"][0] == {"key": "easy", "count": 1, "pct": 100.0}
        assert [(p["key"], p["count"]) for p in got["by_provenance"]] == [
            ("api", 1),
            ("procedural", 1),
        ]
    finally:
        _close(built)
