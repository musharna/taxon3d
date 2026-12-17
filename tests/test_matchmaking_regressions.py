"""Regression tests from the 2026-12-15 correctness review of `app.matchmaking`.

Each failing case sits beside a positive control showing the valid path still works. All
fixtures are in-memory (no database): `pick_pair` / `pick_quad` never touch `db`.
"""

from __future__ import annotations

import itertools

from app import matchmaking
from app.models import Generator, ModelOutput, Task

_ids = itertools.count(10_000)


def _gen(paradigm: str = "procedural") -> Generator:
    g = Generator(slug=f"g{next(_ids)}", name="g", kind="model", paradigm=paradigm)
    g.id = next(_ids)
    return g


def _out(gen: Generator, n: int = 0, *, by_id: bool = True) -> ModelOutput:
    """An output of `gen`. `by_id=True` mirrors a persisted row (generator_id set);
    `by_id=False` mirrors a just-built row whose generator_id is filled only at flush."""
    o = ModelOutput(generator=gen, n_comparisons=n, asset_path="x.glb", is_gold=False)
    if by_id:
        o.generator_id = gen.id
    o.id = next(_ids)
    return o


def _task(outputs) -> Task:
    t = Task(title="t", prompt="p", category_id=1)
    t.outputs = list(outputs)
    return t


# ---- pick_quad: a seen least-sampled quad must not drop a group that still has a fresh one ----


def test_pick_quad_serves_a_fresh_quad_when_the_least_sampled_one_was_seen():
    """Five generators, the fifth heavily sampled. The least-sampled quad (gens 1-4) is seen,
    but {1,2,3,5}, {1,2,4,5}, ... are fresh, so the docstring's "None when no group yields a
    fresh 4-distinct-generator quad" says a quad must still be served. It used to drop the
    whole group after one seen quad and return None."""
    gens = [_gen() for _ in range(5)]
    outs = [_out(g, n=0) for g in gens[:4]] + [_out(gens[4], n=50)]
    task = _task(outs)
    seen = {frozenset(o.id for o in outs[:4])}
    for _ in range(30):
        quad = matchmaking.pick_quad(None, task, seen_quads=seen)
        assert quad is not None, "a fresh quad exists but none was served"
        assert frozenset(o.id for o in quad) not in seen
        assert outs[4] in quad  # every fresh quad must include the fifth generator
        assert len({o.generator_id for o in quad}) == 4


def test_pick_quad_serves_another_output_of_the_same_four_generators():
    """Four generators, one of which owns two outputs: two valid quads exist. With the
    least-sampled one seen, the other (swapping that generator's second output) is fresh."""
    gens = [_gen() for _ in range(4)]
    first = [_out(g, n=0) for g in gens]
    second = _out(gens[0], n=9)
    task = _task([*first, second])
    seen = {frozenset(o.id for o in first)}
    quad = matchmaking.pick_quad(None, task, seen_quads=seen)
    assert quad is not None
    assert frozenset(o.id for o in quad) == frozenset([second.id] + [o.id for o in first[1:]])


def test_pick_quad_positive_control_least_sampled_quad_when_nothing_seen():
    gens = [_gen() for _ in range(5)]
    outs = [_out(g, n=0) for g in gens[:4]] + [_out(gens[4], n=50)]
    task = _task(outs)
    for _ in range(20):
        quad = matchmaking.pick_quad(None, task)
        assert quad is not None
        assert frozenset(o.id for o in quad) == frozenset(o.id for o in outs[:4])


def test_pick_quad_none_once_every_quad_is_seen():
    gens = [_gen() for _ in range(5)]
    outs = [_out(g) for g in gens]
    task = _task(outs)
    seen = {frozenset(o.id for o in c) for c in itertools.combinations(outs, 4)}
    assert matchmaking.pick_quad(None, task, seen_quads=seen) is None


# ---- _gen_key: one generator must have one key, whether or not generator_id is flushed ----


def test_pick_pair_never_pairs_a_generator_with_itself_across_flushed_and_unflushed_outputs():
    """Two outputs of ONE generator: one with generator_id set, one carrying only the
    relationship (generator_id is filled at flush). `_gen_key` keyed the first on the id and
    the second on id(Generator object), so the same model counted as two and was served
    against itself — the (G, G) self-match the module exists to prevent."""
    g = _gen()
    task = _task([_out(g, by_id=True), _out(g, by_id=False)])
    for _ in range(20):
        assert matchmaking.pick_pair(None, task) is None
    assert not matchmaking._fresh_pair_exists(matchmaking._real_outputs(task), set())


def test_pick_pair_positive_control_two_generators_mixed_flush_state():
    g1, g2 = _gen(), _gen()
    a, b = _out(g1, by_id=True), _out(g2, by_id=False)
    task = _task([a, b])
    pair = matchmaking.pick_pair(None, task)
    assert pair is not None and {pair[0].id, pair[1].id} == {a.id, b.id}


# ---- _fresh_pair_exists with a voted set: same-generator pairs never count as fresh ----


def test_fresh_pair_exists_with_votes_skips_self_pairs_table():
    """Gens [A, A, B]: the only cross-model pairs are A1-B and A2-B. A1-A2 is never fresh."""
    ga, gb = _gen(), _gen()
    a1, a2, b = _out(ga), _out(ga), _out(gb)
    outs = [a1, a2, b]
    pair = lambda x, y: frozenset((x.id, y.id))  # noqa: E731
    cases = [
        ({pair(a1, b)}, True),  # A2-B still fresh
        ({pair(a1, b), pair(a2, b)}, False),  # only A1-A2 left, which is a self-match
        ({pair(a1, a2)}, True),  # voting a self pair (impossible in practice) frees nothing
    ]
    for voted, want in cases:
        assert matchmaking._fresh_pair_exists(outs, voted) is want, voted
        got = matchmaking.pick_pair(None, _task(outs), voted_pairs=voted)
        assert (got is not None) is want
