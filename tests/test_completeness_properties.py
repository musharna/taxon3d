"""Property tests (Hypothesis, derandomized) for the invariants of `app/completeness.py`.

* `derive` is a pure function of which inventory organs are `present`: its score is exactly the
  covered share of required part-types, its category follows the four documented rules, entries
  for unknown keys or other statuses change nothing, listing order of distinct keys changes
  nothing, marking one more organ present never lowers the score, and any malformed payload is a
  ValueError, never another exception.
* `_parse` turns any tool input into an `organs_present` list or a ValueError.
* `_build_messages` names every expected organ, the taxon, and carries the sheet byte-for-byte.
* `recon_reliability_flags` flags a taxon exactly when the gap of the exact rational means
  reaches the threshold, and lists rows by gap descending, then taxon.

No network: the VLM is never called. The flag property builds a private in-memory database per
example.
"""

from __future__ import annotations

import base64
from fractions import Fraction

import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.completeness import _build_messages, _parse, derive, recon_reliability_flags
from app.models import Base, Category, Completeness, Generator, ModelOutput, Task, TraitRubric
from app.organ_inventory import ORGAN_INVENTORY, Organ, TaxonInventory

CATEGORIES = {"fragment", "isolated-organ", "partial-organism", "complete"}


def _settings(n: int):
    return settings(
        max_examples=n,
        derandomize=True,
        database=None,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
    )


FAST = _settings(300)
SLOW = _settings(40)

STATUSES = ["present", "absent", "uncertain"]
_real_inventories = st.sampled_from(sorted(ORGAN_INVENTORY)).map(ORGAN_INVENTORY.__getitem__)


@st.composite
def _synthetic_inventories(draw):
    """Inventories the authored table does not have: unicode keys, any required mix."""
    keys = draw(st.lists(st.text(min_size=1, max_size=8), min_size=0, max_size=6, unique=True))
    organs = tuple(Organ(k, f"the {k}", draw(st.booleans()), draw(st.integers(1, 6))) for k in keys)
    return TaxonInventory(taxon=draw(st.text(max_size=20)), organs=organs)


inventories = st.one_of(_real_inventories, _synthetic_inventories())


@st.composite
def _checklists(draw):
    """(inventory, statuses for a subset of its organs, organs_present payload)."""
    inv = draw(inventories)
    statuses = {}
    for o in inv.organs:
        s = draw(st.one_of(st.none(), st.sampled_from(STATUSES)))
        if s is not None:
            statuses[o.key] = s
    payload = [{"key": k, "status": s} for k, s in statuses.items()]
    # Noise that must not count: keys outside the inventory, any status.
    noise_keys = st.text(max_size=8).filter(lambda k: k not in {o.key for o in inv.organs})
    for k in draw(st.lists(noise_keys, max_size=3, unique=True)):
        payload.append({"key": k, "status": draw(st.sampled_from(STATUSES))})
    payload = draw(st.permutations(payload))
    return inv, statuses, list(payload)


def _expected(inv: TaxonInventory, statuses: dict[str, str]) -> tuple[str, float]:
    required = [o for o in inv.organs if o.required]
    present = {o.key for o in inv.organs if statuses.get(o.key) == "present"}
    req_present = sum(1 for o in required if o.key in present)
    score = req_present / len(required) if required else 0.0
    if not present:
        return "fragment", score
    if req_present == len(required):
        return "complete", score
    if len(present) == 1:
        return "isolated-organ", score
    return "partial-organism", score


@FAST
@given(_checklists())
def test_derive_matches_the_documented_rules(case):
    inv, statuses, payload = case
    category, score = derive(inv, payload)
    assert (category, score) == _expected(inv, statuses)
    assert category in CATEGORIES
    assert 0.0 <= score <= 1.0


@FAST
@given(_checklists(), st.data())
def test_one_more_present_organ_never_lowers_the_score(case, data):
    inv, statuses, payload = case
    not_present = [o.key for o in inv.organs if statuses.get(o.key) != "present"]
    if not not_present:
        return
    key = data.draw(st.sampled_from(not_present))
    _cat, before = derive(inv, payload)
    after_payload = [p for p in payload if p["key"] != key] + [{"key": key, "status": "present"}]
    _cat2, after = derive(inv, after_payload)
    assert after >= before


@FAST
@given(_checklists())
def test_complement_notes_never_change_the_verdict(case):
    inv, _statuses, payload = case
    noted = [
        {**p, "complement": c}
        for p, c in zip(payload, ["full", "missing_some", "extra", "uncertain"] * len(payload))
    ]
    assert derive(inv, noted) == derive(inv, payload)


_json = st.recursive(
    st.one_of(st.none(), st.booleans(), st.integers(), st.floats(), st.text(max_size=6)),
    lambda inner: st.one_of(
        st.lists(inner, max_size=4), st.dictionaries(st.text(max_size=6), inner, max_size=4)
    ),
    max_leaves=12,
)
_entryish = st.one_of(
    _json,
    st.fixed_dictionaries({"key": _json}, optional={"status": _json, "complement": _json}),
)


@FAST
@given(inventories, st.one_of(_json, st.lists(_entryish, max_size=5)))
def test_derive_takes_any_payload_or_raises_value_error(inv, payload):
    try:
        category, score = derive(inv, payload)
    except ValueError:
        return
    assert category in CATEGORIES
    assert 0.0 <= score <= 1.0


class _Block:
    type = "tool_use"
    name = "record_completeness"

    def __init__(self, inp):
        self.input = inp


class _Resp:
    def __init__(self, inp):
        self.content = [_Block(inp)]


@FAST
@given(st.one_of(_json, st.dictionaries(st.sampled_from(["organs_present", "note"]), _json)))
def test_parse_takes_any_tool_input_or_raises_value_error(inp):
    try:
        out = _parse(_Resp(inp))
    except ValueError:
        return
    assert isinstance(out["organs_present"], list)
    assert set(out) == {"organs_present", "note"}


@FAST
@given(inventories, st.binary(max_size=64))
def test_the_prompt_names_every_organ_and_carries_the_sheet(inv, png):
    (msg,) = _build_messages(png, inv)
    text, image = msg["content"]
    assert inv.taxon in text["text"]
    for o in inv.organs:
        assert f"- {o.key}: {o.visual}" in text["text"]
        assert (f"(expect {o.complement})" in text["text"]) or o.complement == 1
    assert base64.b64decode(image["source"]["data"]) == png


# --- recon_reliability_flags against an exact rational oracle ---------------------------------

# Every real score is k/n for n required part-types (1..5); per-paradigm counts stay small.
_score = st.integers(1, 5).flatmap(lambda n: st.integers(0, n).map(lambda k: Fraction(k, n)))
_scores = st.lists(_score, min_size=0, max_size=5)
_taxa = st.dictionaries(
    st.sampled_from(["Alpha", "Beta", "Gamma", "Delta", "Ñandú", "Zea"]),
    st.tuples(_scores, _scores),
    max_size=4,
)
_threshold = st.integers(-10, 10).map(lambda k: Fraction(k, 10))


def _db_with(taxa) -> Session:
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    db = Session(engine)
    cat = Category(slug="c", name="C")
    recon = Generator(slug="r", name="R", paradigm="image_recon")
    text = Generator(slug="t", name="T", paradigm="text_native")
    db.add_all([cat, recon, text])
    db.flush()
    for taxon, (recon_scores, text_scores) in taxa.items():
        t = Task(category_id=cat.id, title=taxon, prompt="p")
        db.add(t)
        db.flush()
        db.add(TraitRubric(task_id=t.id, taxon=taxon))
        for gen, values in ((recon, recon_scores), (text, text_scores)):
            for s in values:
                o = ModelOutput(task_id=t.id, generator_id=gen.id, asset_path="x.glb")
                db.add(o)
                db.flush()
                db.add(Completeness(output_id=o.id, category="x", score=float(s)))
    db.commit()
    return db


_H = Fraction(1, 2)
_PLANT_07_03 = ([_H, _H, _H, 0, 0], [1, 1, 1, _H, 0])  # gap 0.7 - 0.3: 0.39999999999999997


@SLOW
@given(_taxa, _threshold)
# The two cases the random draw rarely reaches: a gap that is exactly the threshold but lands
# under it as a float, and two gaps tied exactly whose floats differ in the last place.
@example({"Alpha": _PLANT_07_03}, Fraction(2, 5))
@example({"Zea": ([_H], [1, Fraction(4, 5)]), "Alpha": _PLANT_07_03}, Fraction(0))
def test_flags_match_exact_rational_means(taxa, threshold):
    db = _db_with(taxa)
    try:
        rows = recon_reliability_flags(db, gap_threshold=float(threshold))
    finally:
        db.close()
    expected = {}
    for taxon, (recon, text) in taxa.items():
        if recon and text:
            gap = sum(text) / len(text) - sum(recon) / len(recon)
            expected[taxon] = (gap, gap >= threshold, len(recon), len(text))
    assert {r["taxon"] for r in rows} == set(expected)
    for r in rows:
        gap, flag, n_recon, n_text = expected[r["taxon"]]
        assert r["flag"] is flag
        assert r["gap"] == pytest.approx(float(gap))
        assert (r["n_recon"], r["n_text"]) == (n_recon, n_text)
    keys = [(-expected[r["taxon"]][0], r["taxon"]) for r in rows]
    assert keys == sorted(keys)
