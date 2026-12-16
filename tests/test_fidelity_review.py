"""Correctness review of app.fidelity.fidelity_scorecard (2026-12-15).

Two defects, each with a regression test seen failing on the unfixed code beside a positive
control, then property tests over the board's invariants.

1. One non-finite score broke the whole board. `recon_client` reads the scorer's card with
   `resp.json()`, which accepts a bare `NaN`/`Infinity`, and Postgres stores a float NaN as
   NaN (SQLite turns it into NULL, which is why the DB-backed tests never saw it). The mean
   over a paradigm then became NaN, and `/api/fidelity.json` (Starlette's JSONResponse dumps
   with `allow_nan=False`) answered 500 for every taxon, not just the one row. Now the bad
   value is left out of its axis, logged at ERROR naming the output, and the rest renders.
2. Ties were broken by database row order. `best_model` was the first maximum in
   `completeness_rows` order and the paradigm rows of a taxon kept that order on a tie, but
   `completeness_rows` reads with no ORDER BY, so after a rescore (Postgres rewrites the
   updated tuple) the same data could name another best model or swap two rows' ranks. Ties
   are now broken by the lowest output id and by paradigm name.

Everything is in memory: the completeness rows and display names are monkeypatched on
`app.service` and the three tables sit behind a stand-in `db.query(Model).all()`.
"""

from __future__ import annotations

import json
import logging
import math
from types import SimpleNamespace as NS

import pytest
from fastapi.testclient import TestClient
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from app import fidelity, service
from app.models import Generator, Metric, TraitScore


class _DB:
    def __init__(self, tables):
        self._tables = tables

    def query(self, model):
        rows = self._tables[model]
        return NS(all=lambda: list(rows))


def _comp(output_id, taxon, generator_id, category, score):
    return {
        "output_id": output_id,
        "taxon": taxon,
        "generator_id": generator_id,
        "category": category,
        "score": score,
    }


def _board(monkeypatch, comp, *, gens, metrics=(), traits=(), names=None):
    db = _DB(
        {
            Generator: [NS(id=g, paradigm=p) for g, p in gens.items()],
            Metric: [NS(output_id=o, fscore=v) for o, v in metrics],
            TraitScore: [NS(output_id=o, botanical_accuracy=v) for o, v in traits],
        }
    )
    monkeypatch.setattr(service, "completeness_rows", lambda _db: list(comp))
    monkeypatch.setattr(
        service, "generator_display_names", lambda _db: dict(names or {g: f"G{g}" for g in gens})
    )
    return fidelity.fidelity_scorecard(db)


def _strict_json(board):
    # What Starlette's JSONResponse does with the route's return value.
    return json.dumps(board, allow_nan=False)


def _row(board, taxon, paradigm):
    block = next(t for t in board["taxa"] if t["taxon"] == taxon)
    return next(r for r in block["rows"] + block["reference"] if r["paradigm"] == paradigm)


ZEA = "Zea mays"
ARA = "Arabidopsis thaliana"
GENS = {1: "image_recon", 2: "image_recon", 3: "procedural_llm", 4: "capture_scan"}


# --- 1. a non-finite score is that output's problem, not the board's ------------------------


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("axis", ["geometry", "trait"])
def test_non_finite_axis_value_is_left_out_and_named(monkeypatch, caplog, bad, axis):
    comp = [
        _comp(1, ZEA, 1, "complete", 1.0),
        _comp(2, ZEA, 2, "complete", 0.5),
        _comp(3, ARA, 3, "complete", 0.75),  # another taxon: must render untouched
    ]
    good = [(1, 0.5), (3, 0.25)]
    values = good + [(2, bad)]
    kw = {"metrics": values} if axis == "geometry" else {"traits": values}
    with caplog.at_level(logging.ERROR, logger="app.fidelity"):
        board = _board(monkeypatch, comp, gens=GENS, **kw)

    _strict_json(board)  # the endpoint can answer at all
    cell = _row(board, ZEA, "image_recon")[axis]
    mean_key = "mean_fscore" if axis == "geometry" else "mean_accuracy"
    assert cell == {mean_key: 0.5, "n": 1}  # output 2 is not coverage
    assert _row(board, ARA, "procedural_llm")[axis] == {mean_key: 0.25, "n": 1}
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 1 and "output 2" in errors[0].getMessage()
    assert axis in errors[0].getMessage()


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_non_finite_completeness_score_is_left_out_and_named(monkeypatch, caplog, bad):
    comp = [
        _comp(1, ZEA, 1, "complete", 0.5),
        _comp(2, ZEA, 2, "complete", bad),
        _comp(3, ZEA, 3, "fragment", 0.25),
    ]
    with caplog.at_level(logging.ERROR, logger="app.fidelity"):
        board = _board(monkeypatch, comp, gens=GENS)

    _strict_json(board)
    row = _row(board, ZEA, "image_recon")
    # The category is still a read, so it still counts; the score is not a number.
    assert row["completeness"] == {"pct_complete": 1.0, "mean_score": 0.5, "n": 2}
    assert row["best_model"] == {"name": "G1", "score": 0.5}
    assert [r["paradigm"] for r in board["taxa"][0]["rows"]] == ["image_recon", "procedural_llm"]
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 1 and "output 2" in errors[0].getMessage()


def test_finite_scores_log_nothing_and_are_used_whole(monkeypatch, caplog):
    # Positive control: every value finite, including the 0.0 boundary, which is a real score.
    comp = [_comp(1, ZEA, 1, "complete", 0.0), _comp(2, ZEA, 2, "fragment", 1.0)]
    with caplog.at_level(logging.ERROR, logger="app.fidelity"):
        board = _board(
            monkeypatch, comp, gens=GENS, metrics=[(1, 0.0), (2, 1.0)], traits=[(1, 0.25)]
        )
    row = _row(board, ZEA, "image_recon")
    assert row["completeness"] == {"pct_complete": 0.5, "mean_score": 0.5, "n": 2}
    assert row["geometry"] == {"mean_fscore": 0.5, "n": 2}
    assert row["trait"] == {"mean_accuracy": 0.25, "n": 1}
    assert row["best_model"] == {"name": "G2", "score": 1.0}
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]


def test_api_fidelity_json_answers_with_one_nan_fscore(monkeypatch):
    # The route end to end, with the stored NaN Postgres would hand back (SQLite cannot hold one).
    from app import config
    from app.database import get_db
    from app.main import app

    monkeypatch.setattr(config, "INTERNAL_PAGES_ENABLED", True)
    db = _DB(
        {
            Generator: [NS(id=g, paradigm=p) for g, p in GENS.items()],
            Metric: [NS(output_id=1, fscore=0.5), NS(output_id=2, fscore=math.nan)],
            TraitScore: [],
        }
    )
    comp = [_comp(1, ZEA, 1, "complete", 1.0), _comp(2, ZEA, 2, "complete", 0.5)]
    monkeypatch.setattr(service, "completeness_rows", lambda _db: list(comp))
    monkeypatch.setattr(service, "generator_display_names", lambda _db: {1: "A", 2: "B"})
    monkeypatch.setitem(app.dependency_overrides, get_db, lambda: db)
    r = TestClient(app, raise_server_exceptions=False).get("/api/fidelity.json")
    assert r.status_code == 200, r.text
    row = _row(r.json(), ZEA, "image_recon")
    assert row["geometry"] == {"mean_fscore": 0.5, "n": 1}
    assert row["best_model"] == {"name": "A", "score": 1.0}


# --- 2. ties do not depend on the order the database returns rows in -----------------------


def test_best_model_tie_does_not_depend_on_row_order(monkeypatch):
    comp = [_comp(7, ZEA, 1, "complete", 1.0), _comp(5, ZEA, 2, "complete", 1.0)]
    forward = _board(monkeypatch, comp, gens=GENS)
    backward = _board(monkeypatch, list(reversed(comp)), gens=GENS)
    assert forward == backward
    # The lowest output id wins a tie: output 5, generator 2.
    assert _row(forward, ZEA, "image_recon")["best_model"] == {"name": "G2", "score": 1.0}


def test_best_model_without_a_tie_is_the_highest_score(monkeypatch):
    # Positive control: a strictly higher score wins wherever it is and whatever its id.
    comp = [_comp(1, ZEA, 1, "complete", 0.5), _comp(9, ZEA, 2, "complete", 0.75)]
    for order in (comp, list(reversed(comp))):
        board = _board(monkeypatch, order, gens=GENS)
        assert _row(board, ZEA, "image_recon")["best_model"] == {"name": "G2", "score": 0.75}


def test_paradigm_rank_tie_does_not_depend_on_row_order(monkeypatch):
    gens = {1: "procedural_llm", 2: "image_recon", 3: "retrieval"}
    comp = [
        _comp(1, ZEA, 1, "complete", 0.5),
        _comp(2, ZEA, 2, "complete", 0.5),
        _comp(3, ZEA, 3, "complete", 0.5),
    ]
    orders = [comp, list(reversed(comp)), [comp[1], comp[2], comp[0]]]
    boards = [_board(monkeypatch, o, gens=gens) for o in orders]
    assert boards[0] == boards[1] == boards[2]
    ranked = [r["paradigm"] for r in boards[0]["taxa"][0]["rows"]]
    assert ranked == ["image_recon", "procedural_llm", "retrieval"]


def test_paradigm_rank_without_a_tie_follows_completeness(monkeypatch):
    # Positive control: pct_complete first, then mean score; names never override them.
    gens = {1: "image_recon", 2: "procedural_llm", 3: "retrieval"}
    comp = [
        _comp(1, ZEA, 1, "fragment", 1.0),  # 0% complete, mean 1.0
        _comp(2, ZEA, 2, "complete", 0.25),  # 100%, mean 0.25
        _comp(3, ZEA, 3, "complete", 0.75),  # 100%, mean 0.75
    ]
    board = _board(monkeypatch, comp, gens=gens)
    ranked = [r["paradigm"] for r in board["taxa"][0]["rows"]]
    assert ranked == ["retrieval", "procedural_llm", "image_recon"]


# --- branches the DB-backed suite does not reach ---------------------------------------------


def test_rows_without_taxon_or_generator_are_skipped(monkeypatch):
    comp = [
        _comp(1, None, 1, "complete", 1.0),
        _comp(2, ZEA, None, "complete", 1.0),
        _comp(3, ZEA, 1, "fragment", 0.25),
    ]
    board = _board(monkeypatch, comp, gens=GENS)
    assert [t["taxon"] for t in board["taxa"]] == [ZEA]
    assert _row(board, ZEA, "image_recon")["n"] == 1


def test_only_skipped_rows_give_an_empty_board(monkeypatch):
    comp = [_comp(1, None, 1, "complete", 1.0), _comp(2, ZEA, 99, "complete", 1.0)]
    board = _board(monkeypatch, comp, gens=GENS)
    assert board["taxa"] == []
    assert [a["key"] for a in board["axes_meta"]] == ["completeness", "geometry", "trait"]


def test_unicode_taxa_sort_and_keep_their_names(monkeypatch):
    comp = [
        _comp(1, "Ötzi fern", 1, "complete", 1.0),
        _comp(2, "Abies 樅", 1, "complete", 1.0),
        _comp(3, "Zea mays", 1, "complete", 1.0),
    ]
    board = _board(monkeypatch, comp, gens=GENS)
    assert [t["taxon"] for t in board["taxa"]] == ["Abies 樅", "Zea mays", "Ötzi fern"]
    _strict_json(board)


# --- properties ------------------------------------------------------------------------------

PARADIGMS = ["image_recon", "procedural_llm", "retrieval", "capture_scan", ""]
CATEGORIES = ["complete", "partial-organism", "isolated-organ", "fragment", "malformed", ""]
SCORE = st.one_of(
    st.none(),
    st.floats(min_value=0.0, max_value=1.0),
    st.sampled_from([math.nan, math.inf, -math.inf]),
)


@st.composite
def _inputs(draw):
    gens = {g: draw(st.sampled_from(PARADIGMS)) for g in range(1, draw(st.integers(1, 6)) + 1)}
    n = draw(st.integers(0, 25))
    oids = draw(st.lists(st.integers(1, 10_000), min_size=n, max_size=n, unique=True))
    comp = [
        _comp(
            oid,
            draw(st.sampled_from([None, ZEA, ARA, "Ötzi"])),
            draw(st.one_of(st.none(), st.integers(1, 8))),  # 7, 8: not in the table
            draw(st.sampled_from(CATEGORIES)),
            draw(SCORE),
        )
        for oid in oids
    ]
    metrics = [(o, draw(SCORE)) for o in oids if draw(st.booleans())]
    traits = [(o, draw(SCORE)) for o in oids if draw(st.booleans())]
    return gens, comp, metrics, traits


PROPS = settings(
    max_examples=200,
    derandomize=True,
    database=None,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
)


def _finite(v):
    return v is not None and math.isfinite(v)


@PROPS
@given(_inputs(), st.randoms(use_true_random=False))
def test_board_invariants(monkeypatch, data, rnd):
    gens, comp, metrics, traits = data
    board = _board(monkeypatch, comp, gens=gens, metrics=metrics, traits=traits)

    # Serialisable as the JSON endpoint sends it, whatever the stored values are.
    _strict_json(board)

    # The input order never changes the answer.
    shuffled = list(comp)
    rnd.shuffle(shuffled)
    assert _board(monkeypatch, shuffled, gens=gens, metrics=metrics, traits=traits) == board

    by_oid = {c["output_id"]: c for c in comp}
    fs = dict(metrics)
    tr = dict(traits)
    kept = [
        c
        for c in comp
        if c["taxon"] is not None and c["generator_id"] is not None and gens.get(c["generator_id"])
    ]
    assert [t["taxon"] for t in board["taxa"]] == sorted({c["taxon"] for c in kept})

    seen = 0
    for block in board["taxa"]:
        assert all(r["paradigm"] != "capture_scan" for r in block["rows"])
        assert all(r["paradigm"] == "capture_scan" for r in block["reference"])
        assert len(block["reference"]) <= 1
        keys = [
            (-r["completeness"]["pct_complete"], -(r["completeness"]["mean_score"] or 0.0))
            for r in block["rows"]
        ]
        assert keys == sorted(keys)  # ranked by completeness
        for r in block["rows"] + block["reference"]:
            mine = [
                c
                for c in kept
                if c["taxon"] == block["taxon"] and gens[c["generator_id"]] == r["paradigm"]
            ]
            seen += len(mine)
            assert r["n"] == r["completeness"]["n"] == len(mine) > 0
            n_complete = sum(c["category"] == "complete" for c in mine)
            assert r["completeness"]["pct_complete"] == n_complete / len(mine)
            assert 0.0 <= r["completeness"]["pct_complete"] <= 1.0
            # n counts exactly the finite values; n > 0 iff the mean is a number in range.
            for axis, mean_key, src in (
                ("geometry", "mean_fscore", fs),
                ("trait", "mean_accuracy", tr),
            ):
                vals = [src[c["output_id"]] for c in mine if _finite(src.get(c["output_id"]))]
                assert r[axis]["n"] == len(vals)
                mean = r[axis][mean_key]
                assert (mean is None) == (not vals)
                if vals:
                    assert min(vals) - 1e-12 <= mean <= max(vals) + 1e-12
            scores = [c["score"] for c in mine if _finite(c["score"])]
            best = r["best_model"]
            if scores:
                assert best["score"] == max(scores)
                assert r["completeness"]["mean_score"] is not None
            else:
                assert best["score"] is None and r["completeness"]["mean_score"] is None
            winner = min(
                (c for c in mine if (c["score"] if _finite(c["score"]) else None) == best["score"]),
                key=lambda c: c["output_id"],
            )
            assert best["name"] == f"G{by_oid[winner['output_id']]['generator_id']}"
    assert seen == len(kept)  # every kept row is on the board exactly once
