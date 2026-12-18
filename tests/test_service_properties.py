"""Property tests for the invariants `app/service.py` promises, over generated inputs.

The exact tests (`tests/test_service_*_exact.py`) pin each function's output for chosen rows;
these check what must hold for ANY rows: a display label is unique, a record's games add up, a
rank follows the sort, a trend stays a rate, and a stored JSON column of any shape costs at most
its own row. Derandomized like `tests/test_property_fuzz.py`, so a failure is reproducible.
Database-backed properties use a private in-memory SQLite (`tests/_service_db.py`).
"""

from __future__ import annotations

import datetime as dt
import json
import logging
from types import SimpleNamespace

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from sqlalchemy import text

from app import config, reference_provenance, service
from app.models import CommissionAttempt, ModelScope
from app.scope import is_assessable
from tests._service_db import (
    T0,
    cat,
    close_db,
    crit,
    gen,
    new_db,
    out,
    task,
    vote,
)


def _settings(n: int):
    return settings(
        max_examples=n,
        derandomize=True,
        database=None,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
    )


FAST = _settings(300)
SLOW = _settings(40)

# Arbitrary JSON text: what a hand-edited row, a half-written tool output or another writer can
# leave in a JSON column.
_json_value = st.recursive(
    st.one_of(
        st.none(),
        st.booleans(),
        st.integers(-5, 10**6),
        st.floats(allow_nan=False, allow_infinity=False),
        st.text(max_size=8),
    ),
    lambda inner: st.one_of(
        st.lists(inner, max_size=3),
        st.dictionaries(
            st.sampled_from(["vertices", "input_image", "foliage", "x"]) | st.text(max_size=4),
            inner,
            max_size=3,
        ),
    ),
    max_leaves=6,
)
_json_text = st.one_of(_json_value.map(json.dumps), st.text(max_size=12))


# --------------------------------------------------------------------------------------------
# Pure helpers
# --------------------------------------------------------------------------------------------


_word = st.text(alphabet="abcXY ()-:", min_size=0, max_size=12)


@FAST
@given(name=_word, source=st.one_of(st.none(), _word, st.sampled_from(["api:x", "recon:y"])))
def test_split_provider_only_ever_splits_off_a_trailing_paren(name, source):
    base, prov = service._split_provider(name, source)
    if prov is None:
        assert base == name
    else:
        assert source.startswith(("api:", "recon:"))
        assert f"{base} ({prov})" == name
        assert base and prov


@FAST
@given(n=st.integers(-10, 100))
def test_firm_status_counts_down_to_the_threshold(n):
    got = service.firm_status(n)
    if n >= service.FIRM_VOTE_THRESHOLD:
        assert got == {"firm": True, "label": "firm"}
    else:
        remaining = service.FIRM_VOTE_THRESHOLD - n
        assert got["firm"] is False
        assert got["label"].startswith(f"{remaining} more vote")
        assert got["label"].endswith(" → firm")


@FAST
@given(games=st.lists(st.integers(-3, 60), max_size=12))
def test_next_firm_gap_is_the_smallest_gap_among_rated_unfirm_rows(games):
    got = service.next_firm_gap([{"n_games": g} for g in games])
    gaps = [service.FIRM_VOTE_THRESHOLD - g for g in games if 0 < g < service.FIRM_VOTE_THRESHOLD]
    assert got == (min(gaps) if gaps else None)
    if got is not None:
        assert 1 <= got < service.FIRM_VOTE_THRESHOLD


_score = st.floats(-5000, 5000, allow_nan=False).map(lambda x: round(x, 1))


@st.composite
def _board_rows(draw):
    rows = []
    for i in range(draw(st.integers(0, 8))):
        a, b, c = sorted(draw(st.tuples(_score, _score, _score)))
        rows.append({"generator_id": i, "bt_lower": a, "bt_score": b, "bt_upper": c})
    return rows


@FAST
@given(rows=_board_rows())
def test_finalize_rows_sorts_ranks_by_ci_and_bars_fit_the_axis(rows):
    got = service.finalize_rows([dict(r) for r in rows])
    assert sorted(r["generator_id"] for r in got) == [r["generator_id"] for r in rows]
    scores = [r["bt_score"] for r in got]
    assert scores == sorted(scores, reverse=True)
    # Rank (UB): 1 + the rows whose lower bound clears this row's upper bound. Only a row above
    # can do that, so a row's rank is at most its position + 1, and the top row is rank 1.
    for i, r in enumerate(got):
        assert r["rank"] == 1 + sum(1 for o in got if o["bt_lower"] > r["bt_upper"])
        assert 1 <= r["rank"] <= i + 1
    for r in got:
        assert 0.0 <= r["ci_left"] <= 100.0
        assert 0.0 <= r["ci_point"] <= 100.0
        assert r["ci_left"] <= r["ci_point"] + 0.1
        assert r["ci_left"] + r["ci_width"] <= 100.0 + 0.2  # each term rounded to 0.1
        assert r["ci_lo"] <= r["ci_hi"]


_verdicts = st.sampled_from(["present_correct", "present_incorrect", "absent", "not_assessable"])


@FAST
@given(
    labels=st.lists(
        st.tuples(
            st.integers(1, 4),
            st.sampled_from(["habit", "leaf_shape", "fruit_color"]),
            st.sampled_from(["habit", "leaf", "fruit"]),
            _verdicts,
        ),
        max_size=15,
    ),
    stored=st.dictionaries(
        st.tuples(st.integers(1, 4), st.sampled_from(["habit", "leaf_shape", "fruit_color"])),
        _verdicts,
        max_size=10,
    ),
    scopes=st.one_of(
        st.none(),
        st.dictionaries(
            st.integers(1, 4),
            st.fixed_dictionaries(
                {
                    "is_plant": st.booleans(),
                    "visible_parts": st.lists(st.sampled_from(["whole_plant", "fruit", "foliage"])),
                }
            ),
        ),
    ),
)
def test_calibration_pairs_account_for_every_label(labels, stored, scopes):
    by_class, stats = service.calibration_pairs_by_class(labels, stored, scope_by_output=scopes)
    kept = sum(len(h) for h, _m in by_class.values())
    assert kept + stats["unmatched"] + stats["dropped_vlm_na"] + stats["dropped_scope"] == len(
        labels
    )
    for h, m in by_class.values():
        assert len(h) == len(m)
        assert not set(m) & service.KAPPA_EXCLUDED_VERDICTS


class _FixedNow(dt.datetime):
    NOW = dt.datetime(2026, 6, 1, 12, 0, 0, tzinfo=dt.timezone.utc)

    @classmethod
    def now(cls, tz=None):  # noqa: ANN001
        return cls.NOW


@FAST
@given(secs=st.integers(-(10**6), 10**8), aware=st.booleans())
def test_relative_time_reads_the_elapsed_whole_unit(secs, aware):
    value = _FixedNow.NOW - dt.timedelta(seconds=secs)
    if not aware:
        value = value.replace(tzinfo=None)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(service, "dt", SimpleNamespace(datetime=_FixedNow, timezone=dt.timezone))
        got = service._relative_time(dt.datetime.fromisoformat(value.isoformat()))
    s = max(0, secs)
    if s < 60:
        assert got == "just now"
    elif s < 3600:
        assert got == f"{s // 60}m ago"
    elif s < 86400:
        assert got == f"{s // 3600}h ago"
    else:
        assert got == f"{s // 86400}d ago"


# --------------------------------------------------------------------------------------------
# Scope tallies, with the scan replaced by generated rows
# --------------------------------------------------------------------------------------------

_scope_row = st.tuples(
    st.integers(1, 4), st.integers(1, 4), st.sampled_from(["a", "b", "tie"]), st.integers(-9, 9)
)


@FAST
@given(rows=st.lists(_scope_row, max_size=20), ties=st.booleans())
def test_matches_for_scope_keeps_groups_parallel_and_splits_each_tie(rows, ties):
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(service, "_scope_rows", lambda *a, **k: rows)
        matches, groups = service._matches_for_scope(None, 1, include_ties=ties)
    n_tie = sum(1 for r in rows if r[2] == "tie")
    assert len(matches) == len(groups) == len(rows) - n_tie + (2 * n_tie if ties else 0)
    i = 0
    for a, b, w, g in rows:
        if w == "tie" and not ties:
            continue
        if w == "tie":
            assert matches[i : i + 2] == [(a, b), (b, a)] and groups[i : i + 2] == [g, g]
            i += 2
        else:
            assert matches[i] == ((a, b) if w == "a" else (b, a)) and groups[i] == g
            i += 1


@pytest.fixture
def db():
    s = new_db()
    yield s
    close_db(s)


@SLOW
@given(rows=st.lists(_scope_row, max_size=25), me=st.integers(1, 4))
def test_head_to_head_games_add_up_to_the_comparisons_against_each_opponent(db, rows, me):
    if db.query(service.Criterion).count() == 0:
        crit(db)
        db.commit()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(service, "_scope_rows", lambda *a, **k: rows)
        got = service.head_to_head_record(db, me)
    expected: dict[int, list[int]] = {}
    for a, b, w, _g in rows:
        if a == b or me not in (a, b):
            continue
        opp = b if a == me else a
        rec = expected.setdefault(opp, [0, 0, 0])
        if w == "tie":
            rec[2] += 1
        elif (w == "a") == (a == me):
            rec[0] += 1
        else:
            rec[1] += 1
    assert {r["opponent_id"]: [r["wins"], r["losses"], r["ties"]] for r in got} == expected
    for r in got:
        assert r["games"] == r["wins"] + r["losses"] + r["ties"] > 0
        assert 0.0 <= r["win_pct"] <= 1.0
    keys = [(-r["games"], -r["win_pct"], r["opponent_id"]) for r in got]
    assert keys == sorted(keys)


# --------------------------------------------------------------------------------------------
# Database-backed invariants
# --------------------------------------------------------------------------------------------


def _fresh(db):
    """Empty every table, so each generated example starts from an empty database."""
    db.rollback()
    db.execute(text("PRAGMA foreign_keys=OFF"))  # model_output and task reference each other
    for table in reversed(service.Generator.metadata.sorted_tables):
        db.execute(table.delete())
    db.commit()
    db.execute(text("PRAGMA foreign_keys=ON"))


# A small alphabet, so two slugs often share the tail after their first hyphen.
_slug_part = st.text(alphabet="ab", min_size=1, max_size=2)


@SLOW
@given(
    gens=st.lists(
        st.tuples(
            st.lists(_slug_part, min_size=1, max_size=3).map("-".join),
            st.sampled_from(["Rose", "Rose (fal)", "Rose (Replicate)", "Tulip", "Rose via fal"]),
            st.sampled_from([None, "api:fal", "recon:x", "sketchfab"]),
        ),
        max_size=8,
        unique_by=lambda g: g[0],
    )
)
def test_every_generator_gets_one_unique_display_label(db, gens):
    _fresh(db)
    t = task(db, cat(db, "plants"))
    ids = []
    for slug, name, source in gens:
        g = gen(db, slug, name)
        ids.append(g.id)
        if source is not None:
            out(db, t, g, source=source)
    db.commit()
    names = service.generator_display_names(db)
    assert sorted(names) == sorted(ids)
    assert len(set(names.values())) == len(names)


@SLOW
@given(parts=st.lists(_json_text, min_size=1, max_size=4))
def test_load_scopes_never_raises_and_every_scope_it_returns_can_be_assessed(db, parts):
    _fresh(db)
    t = task(db, cat(db, "plants"))
    g = gen(db, "g")
    for p in parts:
        db.add(ModelScope(output_id=out(db, t, g).id, judge_model="j", parts_json=p))
    db.commit()
    logging.disable(logging.ERROR)
    try:
        scopes = service.load_scopes(db)
    finally:
        logging.disable(logging.NOTSET)
    for s in scopes.values():
        assert isinstance(s["visible_parts"], list)
        assert all(isinstance(p, str) for p in s["visible_parts"])
        for trait in ({"key": "habit", "trait_class": "habit"}, {"key": "x", "trait_class": "y"}):
            assert is_assessable(s, trait) in (True, False)
    # A row is left out only if it is not a JSON list of strings.
    for p, oid in zip(parts, sorted(o.id for o in db.query(service.ModelOutput))):
        try:
            v = json.loads(p or "[]")
        except ValueError:
            v = None
        good = isinstance(v, list) and all(isinstance(x, str) for x in v)
        assert (oid in scopes) == good


@SLOW
@given(stats=st.lists(_json_text, min_size=1, max_size=4))
def test_procedural_scorecard_serves_every_row_whatever_its_mesh_stats(db, stats):
    _fresh(db)
    c = cat(db, "plants")
    bad = gen(db, "bad", "Bad", paradigm="procedural_llm")
    good = gen(db, "good", "Good", paradigm="procedural_llm")
    for s in stats:
        t = task(db, c)
        for g, st_json in ((bad, s), (good, '{"vertices": 3}')):
            db.add(
                CommissionAttempt(
                    task_id=t.id,
                    model_id=g.slug,
                    generator_id=g.id,
                    status="ok",
                    status_oneshot="ok",
                    rounds=1,
                    mesh_stats_json=st_json,
                    protocol="repair",
                )
            )
    db.commit()
    logging.disable(logging.ERROR)
    try:
        rows = {r["model"]: r for r in service.procedural_scorecard(db, judge_model="j")}
    finally:
        logging.disable(logging.NOTSET)
    assert rows["Good"]["median_verts"] == 3 and "median_verts_error" not in rows["Good"]
    b = rows["Bad"]
    assert (b["median_verts"] is None) == ("median_verts_error" in b)
    assert b["attempts"] == len(stats)


@SLOW
@given(metas=st.lists(_json_text, max_size=4))
def test_an_exempt_ballot_serves_whatever_its_outputs_meta_holds(db, metas):
    _fresh(db)
    t = task(db, cat(db, "plants"), "Hordeum vulgare — MRI root")
    g = gen(db, "g")
    for m in metas:
        out(db, t, g, meta_json=m)
    out(db, t, g, meta_json='{"input_image": "uploads/ok.jpg"}')
    db.commit()

    class _St:
        def exists(self, rel):
            return False

        def url_for(self, rel):
            return f"https://cdn/{rel}"

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(config, "INPUT_REFERENCE_EXEMPT_SLUGS", {"hordeum_vulgare"})
        mp.setattr(reference_provenance, "cleared_reference_images", lambda: {"ok.jpg"})
        mp.setattr(service, "get_storage", lambda: _St())
        service.reference_gallery_cache_clear()
        got = service.reference_images_for_task(db, t)
        service.reference_gallery_cache_clear()
    assert {"url": "https://cdn/uploads/ok.jpg", "credit": "reconstruction input photo"} in got
    assert all(isinstance(r["url"], str) for r in got)
    assert len({r["url"] for r in got}) == len(got)


@SLOW
@given(
    votes=st.lists(
        st.tuples(
            st.integers(0, 2),
            st.integers(0, 2),
            st.sampled_from(["a", "b", "tie", "bad"]),
            st.integers(0, 10_000),
        ),
        max_size=25,
    ),
    n_buckets=st.integers(1, 10),
)
def test_trend_series_is_a_carried_forward_rate_per_bucket(db, votes, n_buckets):
    _fresh(db)
    c = crit(db)
    t = task(db, cat(db, "plants"))
    outs = [out(db, t, gen(db, f"g{i}")) for i in range(3)]
    for a, b, w, minutes in votes:
        vote(db, outs[a], outs[b], c, w, created=T0 + dt.timedelta(minutes=minutes))
    db.commit()
    gids = [o.generator_id for o in outs]
    got = service.generator_trend_series(db, c.id, n_buckets=n_buckets)
    real = [v for v in votes if v[2] != "bad" and v[0] != v[1]]
    if not real:
        assert got == {}
        return
    for oid, series in got.items():
        n_games = sum(1 for a, b, _w, _m in real if oid in (gids[a], gids[b]))
        if n_games < 4:
            assert series == []
            continue
        assert len(series) == n_buckets
        seen = False
        for v in series:
            if v is None:
                assert not seen  # only leading buckets are empty
            else:
                seen = True
                assert 0.0 <= v <= 1.0
        assert seen
