"""Property tests for `scripts/export_public.py`'s main invariants.

1. Referential closure: every foreign key in `rows.json` names a row that is in the bundle, or
   is NULL. The importer merges rows into a database that enforces FKs (Postgres), so a single
   dangling reference refuses the whole import.
2. The gallery copy ships only judged-and-passed photos, only from inside their own gallery,
   and its count and shipped manifests agree with the files on disk.
3. `_stamp_lod` leaves a JSON object carrying `lod: true`, keeping any object it was given, and
   refuses (naming the row, writing nothing) a meta that is not JSON or not an object.
4. Uncompressed staging is a byte-identical copy, and its byte counters say so.

Derandomized, no example database, so every run checks the same cases. The rows are transient
ORM objects served by an in-memory stand-in for the session, so no test here touches a database
and each example is cheap.
"""

from __future__ import annotations

import datetime as dt
import json
import tempfile
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from app import config, public_export
from app.models import (
    Admissibility,
    Category,
    Comparison,
    Completeness,
    Criterion,
    Generator,
    GoldPair,
    JudgeRating,
    KingdomJudgeRating,
    KingdomRating,
    Metric,
    ModelOutput,
    Rating,
    ReconTask,
    Task,
    TaskDifficulty,
    Vote,
)
from app.storage import LocalStorageBackend
from scripts import export_public
from scripts.export_public import (
    _filtered_rows,
    _row_to_dict,
    _stage_assets,
    _stamp_lod,
    copy_reference_gallery,
)


def _settings(n: int):
    return settings(
        max_examples=n,
        derandomize=True,
        database=None,
        deadline=None,
        suppress_health_check=[
            HealthCheck.too_slow,
            HealthCheck.data_too_large,
            HealthCheck.function_scoped_fixture,
        ],
    )


# --------------------------------------------------------------------------- referential closure


class _FakeDB:
    """Just enough of a Session for `_filtered_rows`: `execute(select(M)).scalars()`."""

    def __init__(self, rows_by_model: dict):
        self._rows = rows_by_model

    def execute(self, stmt):
        model = stmt.column_descriptions[0]["entity"]
        rows = list(self._rows.get(model, []))
        return type("R", (), {"scalars": lambda _self: iter(rows)})()


def _kballot_model():
    """`KBallot` when the export ships it; None on a tree where it does not exist yet."""
    from app.models import KBallot

    return KBallot


@st.composite
def corpus(draw):
    n_tasks = draw(st.integers(1, 3))
    n_gens = draw(st.integers(1, 3))
    cats = [Category(id=1, slug="c", name="c")]
    crits = [Criterion(id=1, slug="overall", name="Overall")]
    gens = [Generator(id=g, slug=f"g{g}", name=f"g{g}", kind="model") for g in range(1, n_gens + 1)]
    tasks = [
        Task(id=t, category_id=1, title=f"t{t}", prompt="p", reference_asset_id=None)
        for t in range(1, n_tasks + 1)
    ]
    out_specs = draw(
        st.lists(
            st.tuples(st.integers(1, n_tasks), st.integers(1, n_gens), st.booleans()),
            min_size=2,
            max_size=8,
        )
    )
    outs = [
        ModelOutput(id=i, task_id=t, generator_id=g, is_gold=gold, asset_path=f"{i}.glb")
        for i, (t, g, gold) in enumerate(out_specs, start=1)
    ]
    for t in tasks:  # some tasks point at a reference asset, possibly one that will not ship
        if draw(st.booleans()):
            t.reference_asset_id = draw(st.sampled_from(outs)).id

    by_task: dict[int, list[ModelOutput]] = {}
    for o in outs:
        by_task.setdefault(o.task_id, []).append(o)

    comps, votes, ballots = [], [], []
    KBallot = _kballot_model()
    next_comp = 1
    for t, members in by_task.items():
        if len(members) < 2:
            continue
        # Pairwise comparisons.
        for _ in range(draw(st.integers(0, 3))):
            a, b = draw(st.permutations(members))[:2]
            comps.append(
                Comparison(
                    id=next_comp, task_id=t, output_a_id=a.id, output_b_id=b.id,
                    criterion_id=1, session_id="s", ballot_id=None,
                )
            )  # fmt: skip
            next_comp += 1
        # K-ballots: best beats each other shown output, all sharing ballot_id.
        for _ in range(draw(st.integers(0, 2))):
            shown = draw(st.permutations(members))[: draw(st.integers(2, min(4, len(members))))]
            kb_id = len(ballots) + 1
            best = shown[0]
            ballots.append(
                KBallot(
                    id=kb_id, task_id=t, criterion_id=1, session_id="s",
                    output_ids_json=json.dumps([o.id for o in shown]),
                    best_output_id=best.id, resolved=True,
                )
            )  # fmt: skip
            for loser in shown[1:]:
                comps.append(
                    Comparison(
                        id=next_comp, task_id=t, output_a_id=best.id, output_b_id=loser.id,
                        criterion_id=1, session_id="s", ballot_id=kb_id,
                    )
                )  # fmt: skip
                next_comp += 1
    for c in comps:
        if draw(st.booleans()):
            votes.append(Vote(id=c.id, comparison_id=c.id, winner="a", session_id="s"))

    golds = [o for o in outs if o.is_gold]
    gold_pairs = []
    for i, (g, b) in enumerate(zip(golds[::2], golds[1::2]), start=1):
        if g.task_id == b.task_id:
            gold_pairs.append(
                GoldPair(id=i, task_id=g.task_id, good_output_id=g.id, bad_output_id=b.id)
            )

    per_gen = lambda M: [  # noqa: E731
        M(id=g.id, generator_id=g.id, criterion_id=1) for g in gens
    ]
    per_out = lambda M: [M(id=o.id, output_id=o.id) for o in outs]  # noqa: E731
    per_task = lambda M: [M(id=t.id, task_id=t.id) for t in tasks]  # noqa: E731
    rows = {
        Category: cats,
        Criterion: crits,
        Generator: gens,
        Task: tasks,
        ModelOutput: outs,
        KBallot: ballots,
        Comparison: comps,
        Vote: votes,
        Rating: per_gen(Rating),
        KingdomRating: per_gen(KingdomRating),
        JudgeRating: per_gen(JudgeRating),
        KingdomJudgeRating: per_gen(KingdomJudgeRating),
        Metric: per_out(Metric),
        GoldPair: gold_pairs,
        ReconTask: per_task(ReconTask),
        TaskDifficulty: per_task(TaskDifficulty),
        Admissibility: per_out(Admissibility),
        Completeness: per_out(Completeness),
    }

    # The include set as resolve_include_ids + the posture filters leave it: allowlisted tasks
    # and generators, non-gold outputs of both (a posture may drop any of them), and gold
    # outputs on included tasks whatever their generator.
    inc = public_export.IncludeSet()
    inc.task_ids = set(draw(st.sets(st.integers(1, n_tasks))))
    inc.generator_ids = set(draw(st.sets(st.integers(1, n_gens))))
    eligible = [
        o.id
        for o in outs
        if not o.is_gold and o.task_id in inc.task_ids and o.generator_id in inc.generator_ids
    ]
    inc.output_ids = {i for i in eligible if draw(st.booleans())}
    gold_eligible = [o.id for o in outs if o.is_gold and o.task_id in inc.task_ids]
    inc.gold_output_ids = {i for i in gold_eligible if draw(st.booleans())}
    return rows, inc


def _foreign_keys(model):
    return [(fk.parent.name, fk.column.table.name) for fk in model.__table__.foreign_keys]


@_settings(150)
@given(corpus())
def test_every_foreign_key_in_the_bundle_resolves(case):
    rows, inc = case
    tables = _filtered_rows(_FakeDB(rows), inc)
    shipped_ids = {name: {r["id"] for r in rs} for name, rs in tables.items()}
    for model in export_public.EXPORT_MODELS:
        name = model.__tablename__
        for col, target in _foreign_keys(model):
            for r in tables[name]:
                v = r.get(col)
                if v is None:
                    continue
                assert v in shipped_ids.get(target, set()), (
                    f"{name}.{col}={v} names a {target} row the bundle does not ship"
                )


@_settings(150)
@given(corpus())
def test_no_output_outside_the_include_set_ships(case):
    rows, inc = case
    tables = _filtered_rows(_FakeDB(rows), inc)
    allowed = inc.output_ids | inc.gold_output_ids
    assert {r["id"] for r in tables["model_output"]} <= allowed
    assert {r["id"] for r in tables["task"]} <= inc.task_ids
    # Every cached board row ranks an allowlisted generator, never one only a gold decoy dragged in.
    for name in ("rating", "kingdom_rating", "judge_rating", "kingdom_judge_rating"):
        assert {r["generator_id"] for r in tables[name]} <= inc.generator_ids


def test_export_models_list_parents_before_children():
    """The import merges tables in EXPORT_MODELS order; a child listed before its parent would
    be inserted first and refused by an FK-enforcing database.

    `task.reference_asset_id -> model_output -> task` is a cycle no order satisfies; it is left
    to the importer (see test_export_public_review.py's strict xfail on it)."""
    by_name = {m.__tablename__: m for m in export_public.EXPORT_MODELS}
    order = list(by_name)
    for i, model in enumerate(export_public.EXPORT_MODELS):
        name = model.__tablename__
        for _col, target in _foreign_keys(model):
            if target not in by_name or target == name:
                continue
            if name in {t for _c, t in _foreign_keys(by_name[target])}:
                continue  # a two-table cycle
            assert order.index(target) < i, f"{name} is listed before its parent {target}"


@pytest.mark.parametrize(
    "value, expected",
    [
        (dt.datetime(2026, 1, 2, 3, 4, 5), "2026-01-02T03:04:05"),
        (dt.datetime(2026, 1, 2, tzinfo=dt.timezone.utc), "2026-01-02T00:00:00+00:00"),
        (None, None),
        ("plain", "plain"),
        (3, 3),
    ],
)
def test_row_to_dict_serialises_datetimes(value, expected):
    r = Vote(id=1, comparison_id=2, winner="a", session_id="s", created=value)
    d = _row_to_dict(r)
    assert d["created"] == expected
    assert set(d) == {"id", "comparison_id", "winner", "session_id", "created"}


# --------------------------------------------------------------------------- gallery


_NAMES = st.sampled_from(
    [
        "1.jpg",
        "2.jpg",
        "sub/3.jpg",
        "../other/4.jpg",
        "../../escape.jpg",
        "/abs.jpg",
        "",
        ".",
        "missing.jpg",
    ]
)
_QA = st.sampled_from([True, False, "pending", None, 1, "missing"])
_LIC = st.sampled_from(["cc0", "cc-by", "all-rights-reserved", None])


@st.composite
def gallery_items(draw):
    items = []
    for name, qa, lic in draw(st.lists(st.tuples(_NAMES, _QA, _LIC), max_size=6)):
        it = {"file": name, "license": lic}
        if qa != "missing":
            it["passed_qa"] = qa
        items.append(it)
    return items


def _build_gallery(root: Path, galleries: dict[str, list[dict]]) -> None:
    gal = root / "reference" / "gallery"
    (gal / "other").mkdir(parents=True, exist_ok=True)
    (gal / "other" / "4.jpg").write_bytes(b"OTHER-TAXON")
    (root / "reference" / "escape.jpg").write_bytes(b"ESCAPE")
    (root.parent / "abs.jpg").write_bytes(b"ABS")
    for slug, items in galleries.items():
        d = gal / slug
        d.mkdir(parents=True, exist_ok=True)
        # "/abs.jpg" stands for an absolute path to a real file outside the gallery.
        for it in items:
            if it["file"] == "/abs.jpg":
                it["file"] = str(root.parent / "abs.jpg")
        (d / "manifest.json").write_text(json.dumps(items))
        for name in ("1.jpg", "2.jpg", "sub/3.jpg"):
            p = d / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(f"{slug}:{name}".encode())


@_settings(120)
@given(st.dictionaries(st.sampled_from(["rosa", "quercus"]), gallery_items(), max_size=2))
def test_gallery_ships_only_passed_photos_from_inside_their_gallery(galleries):
    with tempfile.TemporaryDirectory() as tmp, pytest.MonkeyPatch.context() as mp:
        root = Path(tmp) / "assets"
        _build_gallery(root, galleries)
        mp.setattr(config, "ASSET_DIR", root)
        out = Path(tmp) / "bundle"
        n = copy_reference_gallery(out, "display")

        shipped_root = out / "assets" / "reference" / "gallery"
        total = 0
        for slug in galleries:
            manifest = json.loads((shipped_root / slug / "manifest.json").read_text())
            total += len(manifest)
            for it in manifest:
                assert it["passed_qa"] is True
                f = (shipped_root / slug / it["file"]).resolve()
                assert f.is_relative_to((shipped_root / slug).resolve())
                assert f.read_bytes() == f"{slug}:{it['file']}".encode()
        assert n == total
        # Nothing escaped the gallery, and no other taxon's photo was smuggled in.
        for p in out.rglob("*"):
            if p.is_file():
                rel = p.relative_to(shipped_root)
                assert rel.parts[0] in galleries
                assert p.read_bytes() not in (b"OTHER-TAXON", b"ESCAPE", b"ABS")


# --------------------------------------------------------------------------- LOD stamp


_JSON = st.recursive(
    st.none() | st.booleans() | st.integers() | st.floats(allow_nan=False) | st.text(max_size=8),
    lambda inner: (
        st.lists(inner, max_size=3) | st.dictionaries(st.text(max_size=5), inner, max_size=3)
    ),
    max_leaves=8,
)


@_settings(300)
@given(st.one_of(st.none(), st.text(max_size=30), _JSON.map(json.dumps)))
def test_stamp_lod_always_leaves_an_object_with_the_flag(meta_json):
    row = {"id": 5, "meta_json": meta_json}
    try:
        before = json.loads(meta_json) if meta_json else {}
    except ValueError:
        before = None
    if not isinstance(before, dict):
        # Not JSON, or JSON that is not an object: refused naming the row, never overwritten.
        with pytest.raises(ValueError, match="output 5: "):
            _stamp_lod(row)
        assert row["meta_json"] == meta_json
        return
    _stamp_lod(row)
    meta = json.loads(row["meta_json"])
    assert isinstance(meta, dict) and meta["lod"] is True
    assert {k: v for k, v in meta.items() if k != "lod"} == {
        k: v for k, v in before.items() if k != "lod"
    }


# --------------------------------------------------------------------------- staging


_PATHS = st.lists(
    st.tuples(
        st.from_regex(r"[a-z]{1,6}(/[a-z]{1,6}){0,2}\.(glb|ply|nii|jpg)", fullmatch=True),
        st.binary(max_size=64),
    ),
    max_size=6,
    unique_by=lambda t: t[0],
)


@_settings(100)
@given(_PATHS)
def test_uncompressed_staging_is_a_byte_identical_copy(blobs):
    with tempfile.TemporaryDirectory() as tmp:
        store = LocalStorageBackend(Path(tmp) / "src")
        for rel, data in blobs:
            store.save(rel, data)
        rows = [{"asset_path": rel, "meta_json": "{}"} for rel, _ in blobs]
        out = Path(tmp) / "bundle"
        stats = _stage_assets(out, store, rows, compress=False, lod=False)
        for rel, data in blobs:
            assert (out / "assets" / rel).read_bytes() == data
        total = sum(len(d) for _, d in blobs)
        assert stats["bytes_before"] == stats["bytes_after"] == total
        assert stats["ratio"] == (1.0 if total else 0.0)
        assert stats["compressed"] == stats["skipped_not_glb"] == stats["lod_generated"] == 0
        assert all(r["meta_json"] == "{}" for r in rows)
