"""Property tests for scripts/ingest_bakeoff.py.

`parse_bakeoff_name` is also the parser scripts/ingest_synthetic_plants.py uses, so its
invariants are stated here over arbitrary text. `main()`'s batch invariant (each file is its
own outcome: good files land, bad ones are named and only they are lost, and the exit code says
whether any was lost) is checked over generated mixes of good and bad files on the suite's
temp DB, with the scorer never reached (--no-rescore).

Derandomized, bounded, no example database: the same run every time.
"""

from __future__ import annotations

import importlib.util
import itertools
import json
import tempfile
import uuid
from pathlib import Path

import pytest
import trimesh
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from sqlalchemy import select

from app.database import SessionLocal, init_db
from app.models import Generator, ModelOutput

_spec = importlib.util.spec_from_file_location(
    "ingest_bakeoff", Path(__file__).resolve().parent.parent / "scripts" / "ingest_bakeoff.py"
)
ingest_bakeoff = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ingest_bakeoff)
parse = ingest_bakeoff.parse_bakeoff_name

FAST = settings(derandomize=True, database=None, max_examples=300, deadline=None)

# A field the grammar can round-trip: no "__" inside, and no "_" at either end (which would
# merge with the separator: "a_" + "__" + "b" is "a___b", read as "a" / "_b").
field = st.from_regex(r"[A-Za-z0-9é\-.](?:_?[A-Za-z0-9é\-.])*", fullmatch=True).filter(
    lambda s: len(s) <= 40
)
names = st.text(alphabet=st.sampled_from("ab_-.é0 \x00/"), max_size=30) | st.text(max_size=30)


@FAST
@given(names)
def test_parse_is_total_and_its_fields_are_clean(base):
    got = parse(base)
    if got is None:
        return
    species, method, photo = got
    assert species and method
    assert "__" not in species and "__" not in method
    assert photo is None or (photo and "__" not in photo)


@FAST
@given(names)
def test_parse_returns_none_exactly_when_species_or_method_is_missing(base):
    parts = base.split("__")
    malformed = len(parts) < 2 or not parts[0] or not parts[1]
    assert (parse(base) is None) == malformed


@FAST
@given(names)
def test_parsed_fields_rejoin_to_a_prefix_of_the_name(base):
    got = parse(base)
    if got is not None:
        assert base.startswith("__".join(f for f in got if f is not None))


@FAST
@given(field, field, st.none() | field)
def test_well_formed_names_round_trip(species, method, photo):
    base = "__".join([species, method] + ([photo] if photo else []))
    assert parse(base) == (species, method, photo)


# --- main(): one file's failure is that file's -----------------------------------------

SPECIES = "pinus_sylvestris"  # seeded by seed.seed_recon_benchmark
_sizes = itertools.count(1)
KINDS = ("good", "corrupt", "unparseable", "unknown_species", "not_a_file")


def _glb() -> bytes:
    n = next(_sizes)
    return trimesh.creation.box(extents=(1.0 + n * 1e-3, 1.5, 2.0 + n * 3e-4)).export(
        file_type="glb"
    )


@pytest.fixture(scope="module", autouse=True)
def _db():
    init_db()


@settings(
    derandomize=True,
    database=None,
    max_examples=15,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
@given(st.lists(st.sampled_from(KINDS), min_size=1, max_size=5))
def test_every_good_file_lands_and_only_bad_files_are_lost(kinds):
    method = f"bkp{uuid.uuid4().hex[:10]}"
    with tempfile.TemporaryDirectory() as d, pytest.MonkeyPatch.context() as mp:
        for i, kind in enumerate(kinds):
            photo = f"p{i}"
            if kind == "good":
                (Path(d) / f"{SPECIES}__{method}__{photo}.glb").write_bytes(_glb())
            elif kind == "corrupt":
                (Path(d) / f"{SPECIES}__{method}__{photo}.glb").write_bytes(b"glTF" + bytes(i))
            elif kind == "unparseable":
                (Path(d) / f"{photo}.glb").write_bytes(_glb())
            elif kind == "unknown_species":
                (Path(d) / f"no_such_species__{method}__{photo}.glb").write_bytes(_glb())
            else:
                (Path(d) / f"{SPECIES}__{method}__{photo}.glb").mkdir()
        mp.setattr("sys.argv", ["ingest_bakeoff.py", "--bakeoff-dir", d, "--no-rescore"])
        rc = ingest_bakeoff.main()

    bad = any(k in ("corrupt", "not_a_file") for k in kinds)
    assert rc == (1 if bad else 0)
    want = sorted(f"p{i}" for i, k in enumerate(kinds) if k == "good")
    with SessionLocal() as db:
        gen = db.execute(select(Generator).where(Generator.slug == method)).scalars().first()
        assert (gen is not None) == bool(want)  # no generator left behind by a bad file
        got = []
        if gen is not None:
            outs = db.execute(select(ModelOutput).where(ModelOutput.generator_id == gen.id))
            got = sorted(json.loads(o.meta_json)["photo"] for o in outs.scalars())
    assert got == want
