"""Property tests for `app.spotlight`'s invariants (derandomized, as tests/test_property_fuzz.py).

- `derive_flags` never raises, and its flags follow from the metric by the rules its tests pin
  one example at a time: an unscored row has exactly the unscored flag; otherwise at most one
  band flag comes first, then coverage, then surface, each present exactly when its threshold
  is crossed, and ("ok", "scored") only when nothing else applies.
- `build_spotlight` lists every non-gold output of the subject's task exactly once, whatever its
  `meta_json` holds, and never raises over one: a card carries `meta_error` exactly when the
  record is not a JSON object with a string (or absent) `input_image`.
- `model_counts` gives every subject the number of cards its page lists (no badge for none),
  however tasks share titles and however gold and non-gold outputs are spread over them.
"""

from __future__ import annotations

import json
import math

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app import spotlight
from app.models import Base, Category, Generator, Metric, ModelOutput, Task
from app.storage import LocalStorageBackend


def _settings(n: int):
    return settings(
        max_examples=n,
        derandomize=True,
        database=None,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
    )


FAST = _settings(400)
SLOW = _settings(60)

# --- derive_flags --------------------------------------------------------------------------

# NaN and the infinities as their own branches: drawn from st.floats alone they are too rare for
# a derandomized run to meet beside status "ok".
_measure = st.one_of(
    st.none(),
    st.sampled_from([math.nan, math.inf, -math.inf, 0.5, 0.0]),
    st.floats(allow_nan=True, allow_infinity=True),
)
_status = st.sampled_from(["ok", "error", "skipped", "scored", "", "OK"])


@FAST
@given(status=_status, chamfer=_measure, lo=_measure, hi=_measure, cov=_measure, fs=_measure)
def test_derive_flags_follows_the_metric(status, chamfer, lo, hi, cov, fs):
    metric = Metric(
        output_id=1,
        status=status,
        chamfer=chamfer,
        gt_band_lo=lo,
        gt_band_hi=hi,
        coverage=cov,
        fscore=fs,
    )
    flags = spotlight.derive_flags(metric)
    assert flags == spotlight.derive_flags(metric)  # deterministic

    if status != "ok" or chamfer is None or math.isnan(chamfer):
        assert flags == [("unscored", "no objective score")]
        return

    expected = []
    if hi is not None and chamfer > hi:
        expected.append(("shape", "outside natural variation"))
    elif lo is not None and hi is not None and lo <= chamfer <= hi:
        expected.append(("ok", "within natural variation"))
    if cov is not None and cov < spotlight.COVERAGE_MIN:
        expected.append(("coverage", "missing geometry"))
    if fs is not None and fs < spotlight.FSCORE_MIN:
        expected.append(("surface", "low F-score@τ"))
    assert flags == (expected or [("ok", "scored")])


def test_derive_flags_of_no_metric_is_unscored():
    assert spotlight.derive_flags(None) == [("unscored", "no objective score")]


# --- build_spotlight / model_counts on a private database -----------------------------------

CDN = "https://cdn.test/assets"
SPOTS = [
    {
        "slug": slug,
        "task_title": title,
        "featured": True,
        "order": i,
        "blurb": "b",
        "reference_image": None,
    }
    for i, (slug, title) in enumerate([("alpha", "Alpha plant"), ("beta", "Beta plant")])
]

_json_leaf = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(-5, 5),
    st.floats(allow_nan=False, allow_infinity=False),
    st.text(max_size=8),
)
_json = st.recursive(
    _json_leaf,
    lambda inner: st.one_of(
        st.lists(inner, max_size=3),
        st.dictionaries(
            st.sampled_from(["input_image", "depiction", "render", "caveat", "dataset", "x"]),
            inner,
            max_size=4,
        ),
    ),
    max_leaves=8,
)
# What a meta_json column can hold: JSON of any shape, or text that is not JSON at all.
_meta_json = st.one_of(
    _json.map(json.dumps),
    st.text(max_size=12),
    st.just(""),
    st.just("{}"),
)


def _readable(meta_json: str) -> bool:
    try:
        meta = json.loads(meta_json or "{}")
    except ValueError:
        return False
    return isinstance(meta, dict) and isinstance(meta.get("input_image", ""), (str, type(None)))


def _fresh_db():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    return engine, Session(engine)


@SLOW
@given(metas=st.lists(_meta_json, max_size=6))
def test_every_output_gets_one_card_whatever_its_meta_json(monkeypatch, tmp_path, metas):
    monkeypatch.setattr(spotlight, "SPOTLIGHTS", SPOTS)
    monkeypatch.setattr(spotlight, "get_storage", lambda: LocalStorageBackend(tmp_path, CDN))
    engine, db = _fresh_db()
    try:
        cat = Category(slug="plants", name="Plants")
        gen = Generator(slug="g", name="G")
        db.add_all([cat, gen])
        db.flush()
        task = Task(category_id=cat.id, title="Alpha plant", prompt="p")
        db.add(task)
        db.flush()
        outs = []
        for i, meta_json in enumerate(metas):
            o = ModelOutput(
                task_id=task.id,
                generator_id=gen.id,
                asset_path=f"outputs/{i}.glb",
                meta_json=meta_json,
            )
            db.add(o)
            outs.append(o)
        db.flush()

        page = spotlight.build_spotlight(db, "alpha")
        cards = {m["id"]: m for m in page["models"]}
        assert sorted(cards) == sorted(o.id for o in outs)
        for o in outs:
            card = cards[o.id]
            assert ("meta_error" in card) == (not _readable(o.meta_json))
            if "meta_error" in card:
                assert card["meta_error"].startswith(f"output {o.id}: meta_json ")
                # nothing from an unreadable record is presented as provenance
                assert card["input_image_url"] is None and card["render"] == "mesh"
            elif card["input_image_url"] is not None:
                assert card["input_image_url"].startswith(f"{CDN}/")
        assert spotlight.model_counts(db) == ({"alpha": len(outs)} if outs else {})
    finally:
        db.close()
        engine.dispose()


# Each task: (which subject title it carries, [is_gold for each of its outputs]).
_tasks = st.lists(
    st.tuples(
        st.sampled_from(["Alpha plant", "Beta plant", "Another subject"]),
        st.lists(st.booleans(), max_size=4),
    ),
    max_size=5,
)


@SLOW
@given(tasks=_tasks)
def test_the_badge_always_equals_the_number_of_cards_on_the_page(monkeypatch, tmp_path, tasks):
    monkeypatch.setattr(spotlight, "SPOTLIGHTS", SPOTS)
    monkeypatch.setattr(spotlight, "get_storage", lambda: LocalStorageBackend(tmp_path, CDN))
    engine, db = _fresh_db()
    try:
        cat = Category(slug="plants", name="Plants")
        gen = Generator(slug="g", name="G")
        db.add_all([cat, gen])
        db.flush()
        for t_i, (title, golds) in enumerate(tasks):
            task = Task(category_id=cat.id, title=title, prompt="p")
            db.add(task)
            db.flush()
            for o_i, is_gold in enumerate(golds):
                db.add(
                    ModelOutput(
                        task_id=task.id,
                        generator_id=gen.id,
                        asset_path=f"outputs/{t_i}-{o_i}.glb",
                        is_gold=is_gold,
                    )
                )
        db.flush()

        counts = spotlight.model_counts(db)
        for spot in SPOTS:
            page = spotlight.build_spotlight(db, spot["slug"])
            # The page lists the oldest task with the title: its non-gold outputs.
            first = next((golds for title, golds in tasks if title == spot["task_title"]), None)
            if first is None:
                assert page is None
                assert spot["slug"] not in counts
                continue
            n = sum(1 for g in first if not g)
            assert len(page["models"]) == n
            assert counts.get(spot["slug"]) == (n or None)
    finally:
        db.close()
        engine.dispose()
