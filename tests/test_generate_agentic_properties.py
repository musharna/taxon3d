"""Property tests for scripts/generate_agentic.run_agentic_batch.

agentic.agentic_generate is replaced by a fake that returns a drawn status or raises, and the
session is a Mock, so these exercise the batch's own bookkeeping (crop filter, per-pair
dispatch, counting, failure isolation) over arbitrary rosters, taxa and outcomes. Derandomized,
as in tests/test_property_fuzz.py."""

from unittest import mock

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from app import commission
from scripts import generate_agentic as ga

PROPS = settings(
    max_examples=200,
    derandomize=True,
    database=None,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)

PRESEEDED = {"ok", "skipped_exists", "error", "invalid_mesh", "timeout"}
STATUSES = ["ok", "skipped_exists", "invalid_mesh", "timeout", "script_error", "error"]

names = st.text(min_size=0, max_size=12)
# An outcome per pair: a status string, or None meaning "agentic_generate raised".
outcomes = st.one_of(st.none(), st.sampled_from(STATUSES))


def _run(roster, taxon_tasks, outcome_of, crop=None):
    """Run the batch with a fake agentic_generate. Returns (counts, calls, db)."""
    calls = []

    def fake_generate(db, *, model_id, task_id, species, common, complete_fn, vision_fn, **kw):
        calls.append(
            {
                "model_id": model_id,
                "task_id": task_id,
                "species": species,
                "common": common,
                "complete": complete_fn("P"),
                "vision": vision_fn("Q", b"png"),
                "n_iters": kw["n_iters"],
            }
        )
        status = outcome_of(model_id, species, task_id)
        if status is None:
            raise RuntimeError("dispatch failed")
        return {"status": status, "n_iterations": 1}

    db = mock.Mock()
    with mock.patch.object(ga.agentic, "agentic_generate", fake_generate):
        counts = ga.run_agentic_batch(
            db,
            roster=roster,
            taxon_tasks=taxon_tasks,
            complete_fn=lambda m, p: f"{m}|{p}",
            vision_fn=lambda m, p, png: f"{m}|{p}|{png!r}",
            run_fn=None,
            render_fn=None,
            asset_dir="unused",
            n_iters=3,
            crop=crop,
        )
    return counts, calls, db


@PROPS
@given(
    roster=st.lists(names, max_size=4),
    taxa=st.lists(st.tuples(names, st.integers(-5, 10**12)), max_size=5),
    data=st.data(),
)
def test_every_pair_is_attempted_once_and_counted_once(roster, taxa, data):
    # Duplicates in the roster or taxa are separate attempts (agentic_generate itself is what
    # makes a repeat a skip), so outcomes are drawn per attempt, in call order.
    expected = [(m, s, t) for s, t in taxa for m in roster]  # taxon-major, roster order
    drawn = data.draw(st.lists(outcomes, min_size=len(expected), max_size=len(expected)))
    it = iter(drawn)

    counts, calls, db = _run(roster, taxa, lambda *_: next(it))
    assert [(c["model_id"], c["species"], c["task_id"]) for c in calls] == expected
    assert PRESEEDED <= counts.keys()
    assert sum(counts.values()) == len(expected)
    raised = drawn.count(None)
    assert counts["error"] == raised + drawn.count("error")
    for status in STATUSES:
        if status != "error":
            assert counts.get(status, 0) == drawn.count(status)
    # A failure is scoped to its pair: the session is rolled back once per raised pair, and
    # never for a pair that returned (even a non-ok one).
    assert db.rollback.call_count == raised


@PROPS
@given(
    roster=st.lists(names, min_size=1, max_size=3, unique=True),
    taxa=st.lists(st.tuples(names, st.integers(0, 100)), max_size=4),
)
def test_each_call_is_routed_to_its_own_model(roster, taxa):
    _, calls, _ = _run(roster, taxa, lambda *_: "ok")
    for c in calls:
        assert c["complete"] == f"{c['model_id']}|P"
        assert c["vision"] == f"{c['model_id']}|Q|b'png'"
        assert c["n_iters"] == 3
        assert c["common"] == commission.SPECIES_COMMON.get(c["species"], c["species"])


@PROPS
@given(
    species=st.lists(st.sampled_from(sorted(commission.SPECIES_COMMON)) | names, max_size=5),
    crop=st.one_of(st.none(), names),
)
def test_crop_is_a_case_insensitive_substring_filter(species, crop):
    taxa = [(s, i) for i, s in enumerate(species)]
    _, calls, _ = _run(["m/x"], taxa, lambda *_: "ok", crop=crop)
    kept = [s for s in species if not crop or crop.lower() in s.lower()]
    assert [c["species"] for c in calls] == kept


def test_crop_table():
    # Table-driven anchors for the property above, including the falsy-crop "no filter" case.
    taxa = [("Zea mays", 1), ("Oryza sativa", 2), ("Carassius auratus", 3)]
    for crop, want in [
        (None, ["Zea mays", "Oryza sativa", "Carassius auratus"]),
        ("", ["Zea mays", "Oryza sativa", "Carassius auratus"]),
        ("ZEA", ["Zea mays"]),
        ("sa", ["Oryza sativa"]),
        ("au", ["Carassius auratus"]),
        ("a", ["Zea mays", "Oryza sativa", "Carassius auratus"]),
        ("triticum", []),
    ]:
        _, calls, _ = _run(["m/x"], taxa, lambda *_: "ok", crop=crop)
        assert [c["species"] for c in calls] == want, crop


def test_empty_inputs_give_zeroed_preseeded_counts():
    for roster, taxa in [([], []), (["m/x"], []), ([], [("Zea mays", 1)])]:
        counts, calls, db = _run(roster, taxa, lambda *_: "ok")
        assert counts == dict.fromkeys(PRESEEDED, 0)
        assert calls == [] and db.rollback.call_count == 0
