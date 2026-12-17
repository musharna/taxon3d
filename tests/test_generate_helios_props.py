"""Property tests for `generate_helios.ingest_helios`: the batch report adds up, item by item.

Every batch is a generated list of OBJ paths, each with a scripted outcome (converts, has no
faces, conversion crashes, registration crashes, scoring crashes, or is not a path at all), a
generated limit, variant and caveat. The database and `ingest.register_output` are fakes, so
nothing touches the shared test DB, Blender or the scorer.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import scripts.generate_helios as gh
from app.mesh_convert import MeshConvertError

SETTINGS = settings(
    max_examples=300,
    derandomize=True,
    database=None,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)

OUTCOMES = ("ok", "skip", "convert_err", "register_err", "score_err", "not_a_path")
HOSTED = {"ok", "score_err"}
ERRORS = {"convert_err", "register_err", "not_a_path"}

# A stem Path().stem gives back unchanged: unicode letters/digits plus _ and -, never a dot.
stems = st.text(
    alphabet=st.characters(
        categories=("L", "Nd"), include_characters="_-", exclude_characters="./\\\x00"
    ),
    min_size=1,
    max_size=12,
)
items = st.lists(st.tuples(st.sampled_from(OUTCOMES), stems), max_size=14)
texts = st.text(max_size=20)


class _DB:
    def __init__(self):
        self.commits = 0
        self.rollbacks = 0

    def execute(self, _stmt):
        return SimpleNamespace(scalars=lambda: SimpleNamespace(first=lambda: SimpleNamespace(id=3)))

    def commit(self):
        self.commits += 1

    def rollback(self):
        self.rollbacks += 1


def _run(batch, *, limit, variant, caveat, score):
    """Build the paths for `batch`, run ingest_helios, return what every fake saw."""
    paths, outcome_of = [], {}
    for i, (outcome, stem) in enumerate(batch):
        if outcome == "not_a_path":
            paths.append(None)
        else:
            p = f"run/{i}/{stem}.obj"
            paths.append(p)
            outcome_of[p] = outcome

    converted, registered, scored = [], [], []

    def to_glb(path):
        converted.append(path)
        outcome = outcome_of[path]
        if outcome == "skip":
            raise MeshConvertError("no faces")
        if outcome == "convert_err":
            raise RuntimeError("blender crashed")
        return path.encode()

    def register_output(_db, **kw):
        if outcome_of[kw["data"].decode()] == "register_err":
            raise ValueError("corrupt row")
        out = SimpleNamespace(id=len(registered) + 1, path=kw["data"].decode())
        registered.append((kw, out))
        return out, True

    def score_fn(_db, out):
        scored.append(out.id)
        if outcome_of[out.path] == "score_err":
            raise RuntimeError("scorer down")

    db = _DB()
    with mock.patch.object(gh.ingest, "register_output", register_output):
        report = gh.ingest_helios(
            db,
            paths,
            to_glb=to_glb,
            score_fn=score_fn if score else None,
            variant=variant,
            limit=limit,
            caveat=caveat,
        )
    return SimpleNamespace(
        paths=paths,
        report=report,
        db=db,
        converted=converted,
        registered=registered,
        scored=scored,
    )


@st.composite
def batches(draw):
    batch = draw(items)
    limit = draw(st.none() | st.integers(min_value=0, max_value=len(batch) + 3))
    return batch, limit


@SETTINGS
@given(batches(), texts, st.none() | texts, st.booleans())
def test_report_accounts_for_every_processed_item(bl, variant, caveat, score):
    batch, limit = bl
    r = _run(batch, limit=limit, variant=variant, caveat=caveat, score=score)
    processed = batch if limit is None else batch[:limit]
    kinds = [o for o, _ in processed]
    # without a scorer, a would-be scoring failure is simply hosted
    hosted = sum(k in HOSTED for k in kinds)

    assert set(r.report) == {"hosted", "skipped", "errors", "by_variant"}
    assert r.report["hosted"] == hosted
    assert r.report["skipped"] == kinds.count("skip")
    assert r.report["errors"] == sum(k in ERRORS for k in kinds)
    assert r.report["hosted"] + r.report["skipped"] + r.report["errors"] == len(processed)
    assert r.report["by_variant"] == ({variant: hosted} if hosted else {})

    # only the first `limit` items are touched, in order, and only real paths are converted
    want_converted = [p for p in r.paths[: len(processed)] if p is not None]
    assert r.converted == want_converted

    # every hosted output is stamped with Helios provenance and titled by its file stem
    hosted_stems = [s for o, s in processed if o in HOSTED]
    assert [kw["title"] for kw, _ in r.registered] == hosted_stems
    for kw, out in r.registered:
        assert kw["generator_slug"] == "helios" and kw["ext"] == "glb"
        assert kw["meta"]["variant"] == variant
        assert kw["meta"]["depiction"] == "whole_plant" and kw["meta"]["render"] == "mesh"
        assert ("caveat" in kw["meta"]) == bool(caveat)
        if caveat:
            assert kw["meta"]["caveat"] == caveat
        assert out.source == "procedural:helios"
        assert out.license == gh.HELIOS_LICENSE
        assert out.external_url == gh.HELIOS_URL
        assert variant in out.attribution

    # one provenance commit per hosted object, plus one per successful score; a rollback after
    # every failed item and every failed score
    score_errs = kinds.count("score_err") if score else 0
    assert r.scored == ([out.id for _, out in r.registered] if score else [])
    assert r.db.commits == hosted + (kinds.count("ok") if score else 0)
    assert r.db.rollbacks == r.report["errors"] + score_errs


@SETTINGS
@given(items, st.integers(max_value=-1))
def test_negative_limit_is_refused_before_any_work(batch, limit):
    with pytest.raises(ValueError, match="limit"):
        _run(batch, limit=limit, variant="v", caveat=None, score=True)


@SETTINGS
@given(st.lists(stems, max_size=8), st.none() | st.integers(min_value=0, max_value=10))
def test_all_good_batch_hosts_min_of_len_and_limit(stem_list, limit):
    r = _run([("ok", s) for s in stem_list], limit=limit, variant="v", caveat="c", score=False)
    n = len(stem_list) if limit is None else min(len(stem_list), limit)
    assert r.report == {
        "hosted": n,
        "skipped": 0,
        "errors": 0,
        "by_variant": {"v": n} if n else {},
    }
    assert [Path(p).stem for p in r.converted] == stem_list[:n]
