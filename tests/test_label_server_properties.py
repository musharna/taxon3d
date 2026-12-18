"""Hypothesis property tests for the Mode-C labeler's label store and save route
(scripts/label_server.py).

The invariants: the store CSV round-trips every label for the sample, in sample order and
nothing else; a failed rewrite leaves the previous file byte for byte; next_unlabeled is the
first unlabeled row after `after` for any int; progress counts add up; merge_seed never
overwrites a label already held; and /api/save answers any JSON object with 200, 400, 404
or 409 (never a 500), with disk and memory agreeing afterwards.

Derandomized, bounded and with no example database, like tests/test_property_fuzz.py, so a
run is the same run every time. The route runs in-process through TestClient.
"""

from __future__ import annotations

import csv
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from scripts.label_server import (
    STORE_FIELDS,
    VOCAB,
    build_app,
    load_store,
    merge_seed,
    next_unlabeled,
    progress,
    write_store,
)


def _settings(n: int):
    return settings(
        max_examples=n,
        derandomize=True,
        database=None,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
    )


FAST = _settings(200)
SLOW = _settings(60)

# CSV-safe text: any Unicode the store's UTF-8 locale can encode, including commas, quotes
# and newlines that the csv module must quote. Surrogates cannot be written by any codec.
TEXT = st.text(st.characters(exclude_categories=("Cs",), exclude_characters="\x00"), max_size=12)
VERDICT = st.sampled_from(sorted(VOCAB))


@st.composite
def samples(draw, max_rows=8):
    """A sample with unique (output_id, trait_key) keys, as load_sample returns it."""
    keys = draw(
        st.lists(
            st.tuples(st.integers(-(2**40), 2**40), TEXT),
            max_size=max_rows,
            unique=True,
        )
    )
    return [
        {
            "output_id": oid,
            "trait_key": tk,
            "trait_class": draw(st.sampled_from(["color", "habit", "fruit"])),
            "taxon": draw(TEXT),
            "expected": draw(TEXT),
            "contact_sheet": "",
        }
        for oid, tk in keys
    ]


@st.composite
def sample_and_store(draw):
    rows = draw(samples())
    store = {}
    for r in rows:
        if draw(st.booleans()):
            store[(r["output_id"], r["trait_key"])] = {
                "human_verdict": draw(VERDICT),
                "note": draw(TEXT).strip(),
            }
    return rows, store


def _tmpdir():
    return tempfile.TemporaryDirectory()


@FAST
@given(sample_and_store())
def test_write_then_load_round_trips_every_label_in_sample_order(data):
    rows, store = data
    with _tmpdir() as d:
        p = Path(d) / "filled.csv"
        write_store(p, rows, store)
        assert load_store(p) == store
        with p.open(newline="") as f:
            reader = csv.DictReader(f)
            got = list(reader)
            assert reader.fieldnames == STORE_FIELDS
        want = [r for r in rows if (r["output_id"], r["trait_key"]) in store]
        assert [(int(g["output_id"]), g["trait_key"]) for g in got] == [
            (r["output_id"], r["trait_key"]) for r in want
        ]
        assert [g["taxon"] for g in got] == [r["taxon"] for r in want]
        assert sorted(x.name for x in Path(d).iterdir()) == ["filled.csv"]


@SLOW
@given(sample_and_store(), sample_and_store(), st.integers(0, 10))
def test_a_rewrite_that_fails_at_any_row_leaves_the_old_file(old, new, fail_at):
    rows, before_store = old
    _, grown = new
    with _tmpdir() as d:
        p = Path(d) / "filled.csv"
        write_store(p, rows, before_store)
        before = p.read_bytes()
        calls = {"n": 0}
        real = csv.DictWriter.writerow

        def flaky(self, rowdict):
            calls["n"] += 1
            if calls["n"] > fail_at:
                raise OSError(28, "No space left on device")
            return real(self, rowdict)

        csv.DictWriter.writerow = flaky
        try:
            write_store(p, rows, {**before_store, **grown})
            raised = False
        except OSError:
            raised = True
        finally:
            csv.DictWriter.writerow = real
        if raised:
            assert p.read_bytes() == before
        else:  # fewer rows than fail_at: the write went through whole
            assert load_store(p) == {
                k: v
                for k, v in {**before_store, **grown}.items()
                if k in {(r["output_id"], r["trait_key"]) for r in rows}
            }
        assert sorted(x.name for x in Path(d).iterdir()) == ["filled.csv"]


@FAST
@given(sample_and_store(), st.integers(-(2**31), 2**31))
def test_next_unlabeled_is_the_first_unlabeled_row_after(data, after):
    rows, store = data
    got = next_unlabeled(rows, store, after=after)
    expect = [
        i
        for i in range(len(rows))
        if i > after and (rows[i]["output_id"], rows[i]["trait_key"]) not in store
    ]
    assert got == (expect[0] if expect else None)


@FAST
@given(sample_and_store(), st.dictionaries(st.tuples(st.integers(), TEXT), st.just({})))
def test_progress_counts_add_up(data, extra):
    rows, store = data
    # labels for keys outside the sample never count
    keys = {(r["output_id"], r["trait_key"]) for r in rows}
    extra = {k: v for k, v in extra.items() if k not in keys}
    pr = progress(rows, {**extra, **store})
    per = pr["per_class"]
    assert pr["total"] == len(rows) == sum(v["total"] for v in per.values())
    assert pr["labeled"] == len(store) == sum(v["labeled"] for v in per.values())
    assert all(0 <= v["labeled"] <= v["total"] for v in per.values())
    assert set(per) == {r["trait_class"] for r in rows}


@SLOW
@given(sample_and_store(), st.lists(st.tuples(st.integers(-5, 5), TEXT, VERDICT), max_size=8))
def test_merge_seed_adds_only_new_sample_keys_and_never_overwrites(data, seed_rows):
    rows, store = data
    keys = {(r["output_id"], r["trait_key"]) for r in rows}
    # seed rows that hit sample keys as well as rows outside the sample
    seed_rows = seed_rows + [(oid, tk, "absent") for oid, tk in list(keys)[:3]]
    held = {k: dict(v) for k, v in store.items()}
    with _tmpdir() as d:
        seed = Path(d) / "seed.csv"
        with seed.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["output_id", "trait_key", "human_verdict"])
            w.writeheader()
            for oid, tk, v in seed_rows:
                w.writerow({"output_id": oid, "trait_key": tk, "human_verdict": v.upper()})
        added = merge_seed(store, seed, rows)
    assert added == len(store) - len(held)
    assert set(store) <= keys | set(held)
    for k, v in held.items():
        assert store[k] == v
    assert all(store[k]["human_verdict"] in VOCAB for k in store)


# --------------------------------------------------------------------------- #
# /api/save over arbitrary JSON objects                                       #
# --------------------------------------------------------------------------- #

JSON = st.recursive(
    st.none()
    | st.booleans()
    | st.integers()
    | st.floats(allow_nan=False, allow_infinity=False)
    | TEXT,
    lambda kids: st.lists(kids, max_size=3) | st.dictionaries(TEXT, kids, max_size=3),
    max_leaves=6,
)
ROWS = [
    {
        "output_id": i,
        "trait_key": k,
        "trait_class": "color",
        "taxon": "",
        "expected": "",
        "contact_sheet": "",
    }
    for i, k in [(1, "a"), (2, "b"), (3, "c")]
]


def _body(draw_value):
    return st.fixed_dictionaries(
        {},
        optional={
            "output_id": st.one_of(st.sampled_from([1, 2, 3, "1", " 2", 3.0, 4]), draw_value),
            "trait_key": st.one_of(st.sampled_from(["a", "b", "c", "z"]), draw_value),
            "verdict": st.one_of(
                st.sampled_from(sorted(VOCAB) + ["", " ABSENT ", "maybe"]), draw_value
            ),
            "note": st.one_of(TEXT, draw_value),
        },
    )


@SLOW
@given(st.lists(_body(JSON), min_size=1, max_size=5))
def test_save_never_500s_and_disk_matches_memory(bodies):
    with _tmpdir() as d:
        p = Path(d) / "filled.csv"
        store: dict = {}
        c = TestClient(build_app(ROWS, store, p), raise_server_exceptions=False)
        for body in bodies:
            before = {k: dict(v) for k, v in store.items()}
            r = c.post("/api/save", json=body)
            assert r.status_code in (200, 400, 404), (body, r.status_code, r.text)
            assert isinstance(r.json(), dict)
            if r.status_code != 200:
                assert store == before
            else:
                assert r.json()["progress"]["labeled"] == len(store)
            if p.exists():
                assert load_store(p) == store
            else:
                assert store == {}
