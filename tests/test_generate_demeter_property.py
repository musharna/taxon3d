"""Property tests for `scripts/generate_demeter.py` (Hypothesis, derandomized like
`tests/test_property_fuzz.py`).

Invariants:
- `obj_to_glb_yup` only rotates by quarter turns and translates: the output's axis extents are the
  input's (Demeter's +Z stem becomes +Y), the broad horizontal spread faces the camera (X >= Z),
  and the area-weighted centroid sits on the origin.
- `ingest_demeter`'s report accounts for every path it read, exactly once: hosted + skipped +
  errors is the number of paths under the limit, each hosted path is one stored row in input
  order, and a failing scorer never un-hosts an output.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import trimesh
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from sqlalchemy import select

from app.mesh_convert import MeshConvertError
from app.models import Generator, ModelOutput, Task
from scripts import generate_demeter as gd
from tests._service_db import cat, close_db, new_db


def _settings(n: int):
    return settings(
        max_examples=n,
        derandomize=True,
        database=None,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
    )


def _load_glb(glb: bytes) -> trimesh.Trimesh:
    return trimesh.load(trimesh.util.wrap_as_stream(glb), file_type="glb", force="mesh")


# --- obj_to_glb_yup ---------------------------------------------------------------------------

_dim = st.floats(min_value=0.05, max_value=20.0, allow_nan=False, allow_infinity=False)


@_settings(60)
@given(x=_dim, y=_dim, z=_dim)
def test_box_comes_out_upright_and_broad_side_to_camera(tmp_path, x, y, z):
    obj = tmp_path / "box.obj"
    trimesh.creation.box(extents=(x, y, z)).export(str(obj))
    out = _load_glb(gd.obj_to_glb_yup(str(obj)))
    ex = out.extents
    assert ex[1] == pytest.approx(z, rel=1e-5)  # Demeter's +Z stem is glTF +Y
    assert sorted([ex[0], ex[2]]) == pytest.approx(sorted([x, y]), rel=1e-5)
    assert ex[0] >= ex[2] - 1e-5 * max(x, y)  # broad horizontal spread along X (camera-facing)
    assert np.allclose(out.centroid, 0.0, atol=1e-5 * max(x, y, z))


_coord = st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False)
_tri = st.lists(_coord, min_size=9, max_size=9)


@_settings(60)
@given(tris=st.lists(_tri, min_size=1, max_size=6))
def test_any_triangle_soup_is_only_rotated_and_recentred(tmp_path, tris):
    lines = []
    for i, t in enumerate(tris):
        for k in range(3):
            lines.append("v {} {} {}".format(*t[3 * k : 3 * k + 3]))
        lines.append(f"f {3 * i + 1} {3 * i + 2} {3 * i + 3}")
    obj = tmp_path / "soup.obj"
    obj.write_text("\n".join(lines) + "\n")
    src = trimesh.load(str(obj), force="mesh")
    try:
        glb = gd.obj_to_glb_yup(str(obj))
    except MeshConvertError:
        # Only refused when trimesh itself kept no triangle.
        assert len(src.faces) == 0
        return
    out = _load_glb(glb)
    sx, sy, sz = src.extents
    ox, oy, oz = out.extents
    tol = 1e-4 * max(1.0, *src.extents)
    assert oy == pytest.approx(sz, abs=tol)
    assert sorted([ox, oz]) == pytest.approx(sorted([sx, sy]), abs=tol)
    assert ox >= oz - tol
    assert len(out.faces) == len(src.faces)
    assert np.allclose(out.centroid, 0.0, atol=tol)


# --- ingest_demeter ---------------------------------------------------------------------------

_GLBS = [
    trimesh.creation.box(extents=(0.3, 0.2, 1.0 + 0.01 * i)).export(file_type="glb")
    for i in range(8)
]
_outcome = st.sampled_from(["ok", "mce", "boom"])
_variant = st.text(alphabet=st.characters(blacklist_categories=("Cs",)), min_size=1, max_size=12)


@_settings(40)
@given(
    outcomes=st.lists(_outcome, max_size=8),
    limit=st.one_of(st.none(), st.integers(0, 10)),
    variant=_variant,
    caveat=st.one_of(st.none(), st.just(""), st.text(max_size=8)),
    score_fails=st.lists(st.booleans(), min_size=8, max_size=8),
)
def test_report_accounts_for_every_path_once(outcomes, limit, variant, caveat, score_fails):
    db = new_db()
    try:
        c = cat(db, "plants")
        db.add(Task(category_id=c.id, title=gd.MAIZE_TITLE, prompt="p"))
        db.commit()
        paths = [f"/nowhere/p{i}_{o}.obj" for i, o in enumerate(outcomes)]

        def to_glb(path):
            i = int(path.rsplit("/", 1)[1][1:].split("_")[0])
            if outcomes[i] == "mce":
                raise MeshConvertError("bad mesh")
            if outcomes[i] == "boom":
                raise RuntimeError("converter crashed")
            return _GLBS[i]

        scored = []

        def score_fn(_db, out):
            scored.append(out.title)
            if score_fails[len(scored) - 1]:
                raise RuntimeError("scorer down")

        report = gd.ingest_demeter(
            db,
            paths,
            to_glb=to_glb,
            score_fn=score_fn,
            variant=variant,
            caveat=caveat,
            limit=limit,
        )
        read = outcomes if limit is None else outcomes[:limit]
        hosted = [f"p{i}_ok" for i, o in enumerate(read) if o == "ok"]
        assert report == {
            "hosted": len(hosted),
            "skipped": read.count("mce"),
            "errors": read.count("boom"),
            "by_variant": {variant: len(hosted)} if hosted else {},
        }
        assert scored == hosted
        rows = list(db.execute(select(ModelOutput).order_by(ModelOutput.id)).scalars())
        assert [r.title for r in rows] == hosted
        for r in rows:
            meta = json.loads(r.meta_json)
            assert meta["variant"] == variant
            assert meta.get("caveat") == (caveat or None)
            assert r.source == "procedural:demeter"
            assert r.attribution == f"{gd.DEMETER_ATTRIBUTION} [{variant}]"
            assert r.license == gd.DEMETER_LICENSE
            assert r.external_url is None
        if hosted:
            gen = db.execute(select(Generator).where(Generator.slug == "demeter")).scalar_one()
            assert gen.paradigm == "procedural_expert"
    finally:
        close_db(db)
