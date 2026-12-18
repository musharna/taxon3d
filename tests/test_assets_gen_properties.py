"""Hypothesis properties of app.assets_gen, the demo/seed GLB builder.

The invariants its docstring and callers rely on: the same (shape, seed) writes the same bytes
(``scripts/ingest_example.py`` re-registers a rebuilt GLB and expects no duplicate); the
provenance meta it returns matches the file (``app.seed`` stores it as ``meta_json``); every
build passes ingestion; a bad seed is refused before anything is written; and an overwrite
leaves exactly the new asset. Derandomized and bounded, no example database; nothing here
touches a GPU, Blender, a subprocess or the network.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

from app.assets_gen import build_asset
from app.ingest import validate_asset

KNOWN = ["cell", "flower", "root", "protein", "molecule"]

shapes = st.one_of(st.sampled_from(KNOWN), st.text(max_size=12))
seeds = st.integers(min_value=0, max_value=2**64)


def _settings(n: int):
    return settings(
        max_examples=n,
        derandomize=True,
        database=None,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
    )


@_settings(40)
@given(shape=shapes, seed=seeds)
def test_meta_matches_the_file_and_the_file_passes_ingest(shape, seed):
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "a.glb"
        meta = build_asset(shape, seed, out)
        stats = validate_asset(out.read_bytes(), "glb")
        assert meta == {
            "shape": shape,
            "seed": seed,
            "vertices": stats["vertices"],
            "generated": True,
        }
        assert stats["vertices"] > 0
        assert json.loads(json.dumps(meta)) == meta
        assert [p.name for p in Path(d).iterdir()] == ["a.glb"]


@_settings(30)
@given(shape=shapes, seed=seeds)
def test_same_shape_and_seed_write_the_same_bytes(shape, seed):
    with tempfile.TemporaryDirectory() as d:
        a, b = Path(d) / "a.glb", Path(d) / "sub" / "b.glb"
        assert build_asset(shape, seed, a) == build_asset(shape, seed, b)
        assert a.read_bytes() == b.read_bytes()


@_settings(30)
@given(shape=st.sampled_from([*KNOWN, "blob"]), s1=seeds, s2=seeds)
def test_different_seeds_write_different_geometry(shape, s1, s2):
    assume(s1 != s2)
    with tempfile.TemporaryDirectory() as d:
        a, b = Path(d) / "a.glb", Path(d) / "b.glb"
        build_asset(shape, s1, a)
        build_asset(shape, s2, b)
        assert a.read_bytes() != b.read_bytes()


@_settings(25)
@given(first=st.tuples(shapes, seeds), second=st.tuples(shapes, seeds))
def test_an_overwrite_leaves_exactly_the_new_asset(first, second):
    with tempfile.TemporaryDirectory() as d:
        out, fresh = Path(d) / "a.glb", Path(d) / "fresh" / "a.glb"
        build_asset(*first, out)
        build_asset(*second, out)
        build_asset(*second, fresh)
        assert out.read_bytes() == fresh.read_bytes()
        assert sorted(p.name for p in Path(d).iterdir()) == ["a.glb", "fresh"]


@_settings(60)
@given(seed=st.integers(max_value=-1))
def test_a_negative_seed_is_a_valueerror_and_writes_nothing(seed):
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "a.glb"
        with pytest.raises(ValueError):
            build_asset("cell", seed, out)
        assert list(Path(d).iterdir()) == []


not_an_int = st.one_of(
    st.none(),
    st.floats(allow_nan=True),
    st.text(),
    st.binary(),
    st.lists(st.integers(min_value=0, max_value=2**32), max_size=4),
    st.tuples(st.integers(min_value=0, max_value=9)),
    st.dictionaries(st.text(max_size=3), st.integers(), max_size=2),
)


@_settings(80)
@given(seed=not_an_int)
def test_a_seed_that_is_not_an_integer_is_a_typeerror_and_writes_nothing(seed):
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "a.glb"
        with pytest.raises(TypeError):
            build_asset("flower", seed, out)
        assert list(Path(d).iterdir()) == []
