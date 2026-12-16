"""Hypothesis properties for `app.matchmaking`'s pair / quad / task selection.

Each property is checked against a brute-force oracle over small generated pools: every
output's paradigm (unicode included), generator, sampling count (zero, negative and very
large), gold flag, exclusion, and the session's voted pairs / seen quads are drawn. No
database is touched — `pick_pair` / `pick_quad` never use `db`, and `pick_task` is given a
stand-in whose query returns the generated tasks. Derandomized and bounded, with no example
database, so a run is the same run every time.

Invariants (from the module's docstrings):
  * pick_pair returns None iff no admissible pair exists; otherwise both outputs are non-gold,
    not excluded, same paradigm, from DIFFERENT generators, and not an already-voted pairing.
  * pick_pair serves the least-sampled group that still has a fresh pair, and within it the
    least-sampled fresh pair (its smaller count is the minimum over the group's fresh pairs).
  * pick_task's candidacy (`_fresh_pair_exists`) agrees exactly with pick_pair — a task it
    offers always yields a pair (else /api/next 404s intermittently).
  * pick_quad returns None iff no fresh 4-distinct-generator same-paradigm quad exists;
    otherwise it is one, from the least-sampled group that has one.
"""

from __future__ import annotations

import itertools
from types import SimpleNamespace as NS

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from app import matchmaking
from app.models import Generator, ModelOutput, Task

PROPS = settings(
    max_examples=300,
    derandomize=True,
    database=None,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)

PARADIGMS = st.sampled_from(["procedural", "text_native", "ïmage_récon", "形態", ""])
COUNTS = st.sampled_from([0, 0, 1, 2, 3, -1, 10**12])

# (paradigm, generator index, n_comparisons, is_gold, excluded)
SPEC = st.tuples(PARADIGMS, st.integers(0, 5), COUNTS, st.booleans(), st.booleans())
# Quads need >=4 generators in one paradigm, which a flat SPEC list almost never holds once
# Hypothesis shrinks it, so quad pools are drawn generator-first: 4-7 generators over two
# paradigms, 1-2 outputs each, mostly eligible — groups of 5+ generators (where a seen quad
# still leaves fresh ones) are then common.
MOSTLY_NO = st.sampled_from([False, False, False, True])


@st.composite
def quad_specs(draw):
    specs = []
    for gi in range(draw(st.integers(4, 7))):
        para = draw(st.sampled_from(["procedural", "procedural", "形態"]))
        for _ in range(draw(st.integers(1, 2))):
            specs.append((para, gi, draw(COUNTS), draw(MOSTLY_NO), draw(MOSTLY_NO)))
    return specs


def _build(specs, *, flushed_mask=None):
    """In-memory outputs from specs. A generator index maps to one Generator object whose
    paradigm is that of its first output (a generator has one paradigm)."""
    gens: dict[int, Generator] = {}
    outs = []
    for i, (para, gi, n, gold, _excl) in enumerate(specs):
        if gi not in gens:
            g = Generator(slug=f"g{gi}", name="g", kind="model", paradigm=para)
            g.id = 1000 + gi
            gens[gi] = g
        o = ModelOutput(generator=gens[gi], n_comparisons=n, asset_path="x.glb", is_gold=gold)
        if flushed_mask is None or flushed_mask[i]:
            o.generator_id = gens[gi].id
        o.id = i + 1
        outs.append(o)
    excluded = {o.id for o, s in zip(outs, specs) if s[4]}
    return outs, excluded


def _eligible(outs, excluded):
    return [o for o in outs if not o.is_gold and o.id not in excluded]


def _para(o):
    return o.generator.paradigm


def _gid(o):
    return o.generator.id


def _fresh_pairs(elig, voted):
    return [
        (a, b)
        for a, b in itertools.combinations(elig, 2)
        if _para(a) == _para(b) and _gid(a) != _gid(b) and frozenset((a.id, b.id)) not in voted
    ]


def _fresh_quads(elig, seen):
    return [
        q
        for q in itertools.combinations(elig, 4)
        if len({_para(o) for o in q}) == 1
        and len({_gid(o) for o in q}) == 4
        and frozenset(o.id for o in q) not in seen
    ]


def _group_min(elig, paradigm):
    return min(o.n_comparisons for o in elig if _para(o) == paradigm)


def _task(outs):
    t = Task(title="t", prompt="p", category_id=1)
    t.outputs = list(outs)
    return t


@st.composite
def pair_case(draw):
    specs = draw(st.lists(SPEC, max_size=9))
    flushed = draw(st.lists(st.booleans(), min_size=len(specs), max_size=len(specs)))
    outs, excluded = _build(specs, flushed_mask=flushed)
    all_pairs = [frozenset((a.id, b.id)) for a, b in itertools.combinations(outs, 2)]
    voted = draw(st.sets(st.sampled_from(all_pairs))) if all_pairs else set()
    return outs, excluded, voted


@st.composite
def quad_case(draw):
    specs = draw(st.one_of(st.lists(SPEC, max_size=9), quad_specs()))
    outs, excluded = _build(specs)
    elig = _eligible(outs, excluded)
    valid = _fresh_quads(elig, set())
    seen = (
        {frozenset(o.id for o in q) for q in draw(st.sets(st.sampled_from(valid)))}
        if valid
        else set()
    )
    return outs, excluded, seen


@PROPS
@given(pair_case())
def test_pick_pair_matches_brute_force_oracle(case):
    outs, excluded, voted = case
    elig = _eligible(outs, excluded)
    fresh = _fresh_pairs(elig, voted)
    got = matchmaking.pick_pair(
        None, _task(outs), exclude_fn=lambda o: o.id in excluded, voted_pairs=voted
    )
    if not fresh:
        assert got is None
        return
    assert got is not None
    a, b = got
    assert a in elig and b in elig and a is not b
    assert _para(a) == _para(b) and _gid(a) != _gid(b)
    assert frozenset((a.id, b.id)) not in voted
    # Least-sampled group among those that still have a fresh pair...
    fresh_paras = {_para(x) for x, _ in fresh}
    assert _group_min(elig, _para(a)) == min(_group_min(elig, p) for p in fresh_paras)
    # ...and the least-sampled fresh pair within it.
    in_group = [p for p in fresh if _para(p[0]) == _para(a)]
    best = min(min(x.n_comparisons, y.n_comparisons) for x, y in in_group)
    assert min(a.n_comparisons, b.n_comparisons) == best


@PROPS
@given(pair_case())
def test_pick_task_candidacy_agrees_with_pick_pair(case):
    """The parity pick_task relies on: a task counted pairable is one pick_pair can pair."""
    outs, excluded, voted = case
    elig = _eligible(outs, excluded)
    task = _task(outs)
    exists = matchmaking._fresh_pair_exists(elig, voted)
    got = matchmaking.pick_pair(
        None, task, exclude_fn=lambda o: o.id in excluded, voted_pairs=voted
    )
    assert exists == (got is not None) == bool(_fresh_pairs(elig, voted))

    db = NS(execute=lambda _stmt: NS(scalars=lambda: NS(all=lambda: [task])))
    picked = matchmaking.pick_task(db, exclude_fn=lambda o: o.id in excluded, voted_pairs=voted)
    assert picked is (task if exists else None)


@PROPS
@given(quad_case())
def test_pick_quad_matches_brute_force_oracle(case):
    outs, excluded, seen = case
    elig = _eligible(outs, excluded)
    fresh = _fresh_quads(elig, seen)
    got = matchmaking.pick_quad(
        None, _task(outs), exclude_fn=lambda o: o.id in excluded, seen_quads=seen
    )
    if not fresh:
        assert got is None
        return
    assert got is not None and len(got) == 4
    assert all(o in elig for o in got)
    assert len({o.id for o in got}) == 4
    assert len({_para(o) for o in got}) == 1
    assert len({_gid(o) for o in got}) == 4
    assert frozenset(o.id for o in got) not in seen
    p = _para(got[0])
    fresh_paras = {_para(q[0]) for q in fresh}
    assert _group_min(elig, p) == min(_group_min(elig, fp) for fp in fresh_paras)
    best = min(min(o.n_comparisons for o in q) for q in fresh if _para(q[0]) == p)
    assert min(o.n_comparisons for o in got) == best


@PROPS
@given(st.lists(SPEC, max_size=9))
def test_real_outputs_drops_exactly_the_gold_outputs(specs):
    outs, _ = _build(specs)
    assert matchmaking._real_outputs(_task(outs)) == [o for o in outs if not o.is_gold]


@PROPS
@given(st.lists(SPEC, max_size=9), st.lists(st.booleans(), min_size=9, max_size=9))
def test_gen_key_is_one_key_per_generator_whatever_the_flush_state(specs, flushed):
    outs, _ = _build(specs, flushed_mask=flushed)
    assert matchmaking._n_generators(outs) == len({_gid(o) for o in outs})
