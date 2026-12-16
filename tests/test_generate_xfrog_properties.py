"""Property tests for `scripts/generate_xfrog`: the `--stages` parser and the batch invariants of
`ingest_xfrog` (every item is counted exactly once, one bad item never costs the others).

No Blender, subprocess, scorer service or network: `to_glb` and `score_fn` are injected fakes.
Derandomized and bounded, with no example database, like tests/test_property_fuzz.py.
"""

from __future__ import annotations

import trimesh
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from sqlalchemy import select

from app.database import SessionLocal, init_db
from app.mesh_convert import MeshConvertError
from app.models import Category, Generator, ModelOutput, Task
from scripts.generate_xfrog import _parse_stages, ingest_xfrog

PROP_TASK = "xfrog property task — single-image → 3D reconstruction"


def _settings(n: int):
    return settings(
        max_examples=n,
        derandomize=True,
        database=None,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
    )


def setup_module(_m):
    init_db()
    db = SessionLocal()
    try:
        cat = db.query(Category).filter_by(slug="plants").first()
        if cat is None:
            cat = Category(slug="plants", name="Plants")
            db.add(cat)
            db.flush()
        if db.query(Task).filter_by(title=PROP_TASK).first() is None:
            db.add(Task(category_id=cat.id, title=PROP_TASK, prompt="p"))
        db.commit()
    finally:
        db.close()


# --- _parse_stages ---------------------------------------------------------------------------

_pad = st.sampled_from(["", " ", "  ", "\t"])


@_settings(300)
@given(st.lists(st.integers(-(10**12), 10**12), max_size=12), st.data())
def test_parse_stages_is_ordered_dedup_of_the_integers(stages, data):
    parts = [data.draw(_pad) + str(s) + data.draw(_pad) for s in stages]
    # Blank entries anywhere (",,", a trailing comma) are ignored, not an error.
    blanks = data.draw(st.lists(st.integers(0, len(parts)), max_size=3))
    for i in sorted(blanks, reverse=True):
        parts.insert(i, data.draw(_pad))
    got = _parse_stages(",".join(parts))

    expected: list[int] = []
    for s in stages:
        if s not in expected:
            expected.append(s)
    assert got == expected
    assert len(set(got)) == len(got)
    assert _parse_stages(",".join(map(str, got))) == got  # a fixpoint


def test_parse_stages_table():
    cases = [
        ("", []),
        (" , ,", []),
        ("2,5,8,10", [2, 5, 8, 10]),
        ("10,2,10,2", [10, 2]),
        (" 3 ,03, +3", [3]),
        ("-1,0", [-1, 0]),
        ("٣", [3]),  # int() accepts Unicode decimal digits; the FBX name then reads AG15_3
    ]
    for text, want in cases:
        assert _parse_stages(text) == want, text


def test_parse_stages_rejects_a_non_integer():
    for bad in ("a", "1,b", "2.5", "1;2"):
        try:
            _parse_stages(bad)
        except ValueError:
            continue
        raise AssertionError(f"{bad!r} parsed")


# --- ingest_xfrog batch invariants -----------------------------------------------------------

_OUTCOMES = ("ok", "unconvertible", "crash", "not_a_mesh")


def _box(seed: int) -> bytes:
    return trimesh.creation.box(extents=(1.0, 1.0 + seed / 997.0, 3.0)).export(file_type="glb")


@_settings(30)
@given(
    outcomes=st.lists(st.sampled_from(_OUTCOMES), max_size=6),
    limit=st.integers(0, 7),
    score_fails=st.booleans(),
    common=st.text(min_size=1, max_size=12),
    species=st.text(min_size=1, max_size=12),
    seed=st.integers(0, 10**6),
)
def test_every_item_counted_once_and_bad_items_stay_local(
    outcomes, limit, score_fails, common, species, seed
):
    items = [(f"/nonexistent/{i}.glb", 1000 + i) for i in range(len(outcomes))]
    by_path = dict(zip((p for p, _ in items), outcomes))
    converted: list[str] = []
    scored: list[int] = []

    def to_glb(path):
        converted.append(path)
        kind = by_path[path]
        if kind == "unconvertible":
            raise MeshConvertError("bad fbx")
        if kind == "crash":
            raise OSError("disk went away")
        if kind == "not_a_mesh":
            return b"not a glb"  # register_output's validation refuses it: an IngestError
        return _box(seed * 10 + int(path.rsplit("/", 1)[1].split(".")[0]))

    def score_fn(db_, out):
        scored.append(out.id)
        if score_fails:
            raise RuntimeError("scorer down")

    db = SessionLocal()
    try:
        report = ingest_xfrog(
            db,
            iter(items),  # any iterable, not only a list
            to_glb=to_glb,
            score_fn=score_fn,
            task_title=PROP_TASK,
            ag_code="AG99",
            species=species,
            common=common,
            limit=limit,
        )
        taken = outcomes[:limit]
        assert converted == [p for p, _ in items[:limit]]  # in order, never past the limit
        assert report["hosted"] == taken.count("ok")
        assert report["skipped"] == taken.count("unconvertible")
        assert report["errors"] == taken.count("crash") + taken.count("not_a_mesh")
        assert report["hosted"] + report["skipped"] + report["errors"] == len(taken)
        assert sum(report["by_variant"].values()) == report["hosted"]
        ok_stages = [s for (_p, s), k in zip(items[:limit], taken) if k == "ok"]
        assert report["by_variant"] == {f"xfrog-AG99-s{s}": 1 for s in ok_stages}
        assert len(scored) == report["hosted"]  # a failing scorer costs no hosted object

        for s in ok_stages:
            gen = db.execute(
                select(Generator).where(Generator.slug == f"xfrog-AG99-s{s}")
            ).scalar_one()
            outs = (
                db.execute(select(ModelOutput).where(ModelOutput.generator_id == gen.id))
                .scalars()
                .all()
            )
            assert outs and all(o.source == "found:xfrog" for o in outs)
            assert gen.paradigm == "retrieval"
            latest = max(outs, key=lambda o: o.id)
            assert latest.title == f"XfrogPlants {common} — growth stage {s}"
            assert f"{species} (AG99), growth stage {s}" in latest.attribution
    finally:
        db.close()


def test_missing_task_raises_before_any_conversion():
    called = []
    db = SessionLocal()
    try:
        try:
            ingest_xfrog(
                db,
                [("/x.glb", 1)],
                to_glb=lambda p: called.append(p),
                task_title="no such task — xfrog",
            )
        except RuntimeError as e:
            assert "no such task — xfrog" in str(e)
        else:
            raise AssertionError("missing task did not raise")
        assert called == []
    finally:
        db.close()


class _RollbackFails:
    """A session whose rollback raises, to drive ingest_xfrog's last-ditch handlers."""

    def __init__(self, db):
        self._db = db
        self.rollbacks = 0

    def rollback(self):
        self.rollbacks += 1
        raise RuntimeError("connection lost")

    def __getattr__(self, name):
        return getattr(self._db, name)


def test_a_failing_rollback_after_a_scorer_error_keeps_the_object_hosted():
    db = SessionLocal()
    try:
        wrapped = _RollbackFails(db)

        def score_fn(_db, _out):
            raise RuntimeError("scorer down")

        report = ingest_xfrog(
            wrapped,
            [("/a.glb", 2001)],
            to_glb=lambda _p: _box(2001),
            score_fn=score_fn,
            task_title=PROP_TASK,
            ag_code="AG98",
        )
        assert report == {
            "hosted": 1,
            "skipped": 0,
            "errors": 0,
            "by_variant": {"xfrog-AG98-s2001": 1},
        }
        assert wrapped.rollbacks == 1
    finally:
        db.close()


def test_a_failing_rollback_after_an_item_error_still_counts_it_and_goes_on():
    db = SessionLocal()
    try:
        wrapped = _RollbackFails(db)

        def to_glb(path):
            if path == "/bad.glb":
                raise OSError("unreadable")
            return _box(2002)

        report = ingest_xfrog(
            wrapped,
            [("/bad.glb", 2003), ("/good.glb", 2002)],
            to_glb=to_glb,
            task_title=PROP_TASK,
            ag_code="AG98",
        )
        assert report == {
            "hosted": 1,
            "skipped": 0,
            "errors": 1,
            "by_variant": {"xfrog-AG98-s2002": 1},
        }
        assert wrapped.rollbacks == 1
    finally:
        db.close()
