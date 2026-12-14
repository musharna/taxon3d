"""Regression tests for the crashes in issue #194 (Hypothesis fuzzing of functions that take
externally derived data: vote logs, VLM tool-call payloads, GLB assets, uploaded filenames,
point-cloud arrays).

Each malformed input used to escape as a bare KeyError / AttributeError / TypeError /
IndexError / OverflowError from deep inside the function. Each test below pins the clear,
typed error (or the bounded result) that replaces it, and sits next to a positive control
showing the well-formed input still takes the normal path, so a fix that rejects everything
cannot pass."""

from __future__ import annotations

import io
import json
import math
import struct
import uuid
from types import SimpleNamespace as NS

import numpy as np
import pytest
import trimesh
from fastapi.testclient import TestClient

from app import hero_points
from app.completeness import _parse as parse_completeness
from app.completeness import derive
from app.input_grade import _parse_grade
from app.judge import parse_verdict
from app.organ_inventory import inventory_for
from app.points_convert import PointsConvertError, array_to_glb, stand_up_z
from app.ranking import bradley_terry, elo_update, expected_score, significance_matrix
from app.scope import parse_scope
from app.semantic import _parse as parse_semantic
from app.trait_sources import parse_extracted
from app.traits import parse_traits


def _resp(name: str, payload) -> NS:
    return NS(content=[NS(type="tool_use", name=name, input=payload)])


# ------------------------------------------------------------------ 1. ranking: unknown ids


@pytest.mark.parametrize("fit", [bradley_terry, significance_matrix])
@pytest.mark.parametrize("players,matches,unknown", [([1], [(0, 1)], 0), ([1], [(1, 2)], 2)])
def test_a_match_naming_an_unlisted_player_is_a_clear_error(fit, players, matches, unknown):
    with pytest.raises(ValueError, match=rf"not in players: \[{unknown}\]"):
        fit(players, matches, bootstrap=5)


@pytest.mark.parametrize("fit", [bradley_terry, significance_matrix])
def test_matches_among_listed_players_still_fit(fit):
    res = fit([1, 2], [(1, 2), (1, 2), (2, 1)], bootstrap=5)
    assert res.scores[1] > res.scores[2]


# ------------------------------------------------- 2. completeness.derive: malformed entries


@pytest.mark.parametrize("bad", [[{}], [None], [{"key": ["leg"]}], [{"status": "present"}], {}])
def test_derive_rejects_an_organ_entry_without_a_string_key(bad):
    inv = inventory_for("Canis lupus familiaris")
    with pytest.raises(ValueError, match="organs_present"):
        derive(inv, bad)


def test_derive_still_scores_a_well_formed_checklist():
    inv = inventory_for("Canis lupus familiaris")
    present = [{"key": o.key, "status": "present"} for o in inv.organs]
    assert derive(inv, present) == ("complete", 1.0)


# ------------------------------------------------------- 3. Elo: huge-but-finite rating gap


@pytest.mark.parametrize("a,b,expected", [(0.0, 200000.0, 0.0), (200000.0, 0.0, 1.0)])
def test_expected_score_is_bounded_for_a_huge_rating_gap(a, b, expected):
    assert expected_score(a, b) == pytest.approx(expected, abs=1e-12)
    ra, rb = elo_update(a, b, 1.0)
    assert math.isfinite(ra) and math.isfinite(rb)


@pytest.mark.parametrize("a,b", [(1000.0, 1000.0), (1200.0, 1000.0), (1000.0, 1400.0)])
def test_expected_score_matches_the_textbook_formula_in_range(a, b):
    assert expected_score(a, b) == pytest.approx(1.0 / (1.0 + 10.0 ** ((b - a) / 400.0)))


# --------------------------------------------------------- 4. hero_points: malformed glTF


def _glb(js, binb: bytes = b"") -> bytes:
    body = json.dumps(js).encode()
    body += b" " * (-len(body) % 4)
    return (
        struct.pack("<III", 0x46546C67, 2, 0)
        + struct.pack("<II", len(body), 0x4E4F534A)
        + body
        + struct.pack("<II", len(binb), 0x004E4942)
        + binb
    )


_POS = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32).tobytes()
_ACC = {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"}


@pytest.mark.parametrize(
    "js",
    [
        {"meshes": [None]},
        {"meshes": 3},
        {"meshes": [{"primitives": [1]}]},
        {"meshes": [{"primitives": [{"attributes": []}]}]},
        {"meshes": [{"primitives": [{"attributes": {"POSITION": 5}}]}], "accessors": [_ACC]},
        {
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
            "accessors": [{**_ACC, "type": ["VEC3"]}],
            "bufferViews": [{}],
        },
        {
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 0}]}],
            "accessors": [{**_ACC, "bufferView": 9}],
            "bufferViews": [{}],
        },
        [],
    ],
)
@pytest.mark.parametrize("reader", [hero_points.points_arrays, hero_points.mesh_arrays])
def test_a_malformed_gltf_json_is_a_malformed_glb_error(js, reader):
    with pytest.raises(ValueError, match="malformed GLB"):
        reader(_glb(js, _POS))


def test_a_triangle_index_past_the_vertices_is_a_malformed_glb_error():
    idx = np.array([0, 1, 7], np.uint32).tobytes()
    js = {
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        "accessors": [
            _ACC,
            {"bufferView": 1, "componentType": 5125, "count": 3, "type": "SCALAR"},
        ],
        "bufferViews": [{"byteOffset": 0}, {"byteOffset": len(_POS)}],
    }
    with pytest.raises(ValueError, match="malformed GLB: triangle index"):
        hero_points.mesh_arrays(_glb(js, _POS + idx))


def test_a_well_formed_glb_still_parses():
    js = {
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
        "accessors": [_ACC],
        "bufferViews": [{"byteOffset": 0}],
    }
    pts = hero_points.points_arrays(_glb(js, _POS))
    assert pts.shape == (3, 3) and pts[1, 0] == 1.0
    P, T = hero_points.mesh_arrays(_glb(js, _POS))
    assert P.shape == (3, 3) and T.tolist() == [[0, 1, 2]]
    # and a GLB written by trimesh itself, the producer the bake script reads
    box = trimesh.creation.box().export(file_type="glb")
    P, T = hero_points.mesh_arrays(box)
    assert len(P) >= 8 and T.shape[1] == 3 and T.max() < len(P)


# --------------------------------------------------------- 5. admin upload: bad filenames


def _admin_upload(filename: bytes, data: bytes):
    """POST /admin/output with `filename` sent byte-for-byte. httpx percent-encodes a NUL in a
    `files=` filename, so the multipart body is built by hand: a browser or curl sends it raw,
    and that raw byte is what reached the filesystem call. Returns (response, task_id)."""
    from app.database import SessionLocal
    from app.main import app
    from app.models import Generator, Task
    from tests.factories import a_category_id

    with SessionLocal() as db:
        g = Generator(slug=f"up-{uuid.uuid4().hex}", name="g", kind="model", paradigm="p")
        t = Task(title=f"up-{uuid.uuid4().hex[:8]}", prompt="p", category_id=a_category_id(db))
        db.add_all([g, t])
        db.commit()
        tid, gid = t.id, g.id
    b = uuid.uuid4().hex
    body = b"".join(
        f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
        for k, v in (("token", "test-token"), ("task_id", tid), ("generator_id", gid))
    )
    body += (
        f'--{b}\r\nContent-Disposition: form-data; name="file"; filename="'.encode()
        + filename
        + b'"\r\nContent-Type: application/octet-stream\r\n\r\n'
        + data
        + f"\r\n--{b}--\r\n".encode()
    )
    client = TestClient(app, raise_server_exceptions=False)
    r = client.post(
        "/admin/output",
        content=body,
        headers={"content-type": f"multipart/form-data; boundary={b}"},
        follow_redirects=False,
    )
    return r, tid


def _outputs_of(task_id: int) -> list:
    from app.database import SessionLocal
    from app.models import ModelOutput

    with SessionLocal() as db:
        return db.query(ModelOutput).filter_by(task_id=task_id).all()


_BOX = trimesh.creation.box().export(file_type="glb")


@pytest.mark.parametrize("filename", [b"evil\x00", b"evil.gl\x00b", b"x.glb/sub", b"notes.txt"])
def test_admin_upload_rejects_a_filename_that_is_not_a_renderable_asset(filename):
    r, tid = _admin_upload(filename, _BOX)
    assert r.status_code == 400, (r.status_code, r.text)
    assert _outputs_of(tid) == []  # nothing stored or recorded


def test_admin_upload_rejects_bytes_that_do_not_parse_as_the_format():
    r, tid = _admin_upload(b"asset.glb", b"not a glb")
    assert r.status_code == 400, r.text
    assert _outputs_of(tid) == []


def test_admin_upload_still_stores_a_real_glb():
    from app import config

    r, tid = _admin_upload(b"box.GLB", _BOX)
    assert r.status_code == 303, r.text
    [out] = _outputs_of(tid)
    assert out.asset_format == "glb" and out.asset_path.startswith("uploads/")
    assert (config.ASSET_DIR / out.asset_path).read_bytes() == _BOX


# ------------------------------------------------- 6 + 12. points_convert: shape, max_points


@pytest.mark.parametrize(
    "verts", [np.array([[0.0]]), np.array([]), np.zeros((4, 2)), np.zeros((0, 3))]
)
def test_stand_up_z_rejects_a_non_xyz_array(verts):
    with pytest.raises(PointsConvertError):
        stand_up_z(verts)


@pytest.mark.parametrize("max_points", [0, -1])
def test_array_to_glb_rejects_a_non_positive_max_points(max_points):
    with pytest.raises(PointsConvertError, match="max_points"):
        array_to_glb(np.zeros((1, 3)), max_points=max_points)


def test_points_convert_still_handles_a_real_cloud():
    up = stand_up_z(np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 2.0]]))
    assert up[:, 1].tolist() == [-1.0, 1.0]  # +Z became +Y, recentred
    pts = np.random.default_rng(0).normal(size=(50, 3))
    loaded = trimesh.load(io.BytesIO(array_to_glb(pts, max_points=10)), file_type="glb")
    assert sum(len(g.vertices) for g in loaded.geometry.values()) == 10


# --------------------------------------- 7-11. forced-tool-use parsers: payload shape


@pytest.mark.parametrize("payload", [True, 3, "winner", ["a"]])
def test_parse_verdict_rejects_a_non_object_input(payload):
    with pytest.raises(ValueError, match="record_verdict"):
        parse_verdict(_resp("record_verdict", payload))


@pytest.mark.parametrize("winner", [[], {}, ["a"]])
def test_parse_verdict_rejects_an_unhashable_winner(winner):
    with pytest.raises(ValueError, match="invalid winner"):
        parse_verdict(_resp("record_verdict", {"winner": winner}))


def test_parse_verdict_still_reads_a_valid_verdict():
    assert parse_verdict(_resp("record_verdict", {"winner": "a", "rationale": "r"})) == ("a", "r")


@pytest.mark.parametrize("payload", [{"visible_parts": 1}, {"visible_parts": "fruit"}, True])
def test_parse_scope_rejects_a_malformed_payload(payload):
    with pytest.raises(ValueError, match="record_scope"):
        parse_scope(_resp("record_scope", payload))


def test_parse_scope_still_reads_valid_parts():
    res = parse_scope(_resp("record_scope", {"is_plant": True, "visible_parts": ["fruit", "x"]}))
    assert res["visible_parts"] == ["fruit"]


_RUBRIC = [{"key": "k", "trait_class": "color"}]


@pytest.mark.parametrize(
    "payload",
    [True, {"traits": 1}, {"traits": [None]}, {"traits": [{"trait_key": "k", "verdict": []}]}],
)
def test_parse_traits_rejects_a_malformed_payload(payload):
    with pytest.raises(ValueError):
        parse_traits(_resp("record_traits", payload), _RUBRIC)


def test_parse_traits_ignores_an_unhashable_key_like_any_key_outside_the_rubric():
    rows = [{"trait_key": ["k"], "verdict": "absent"}, {"trait_key": "k", "verdict": "absent"}]
    out = parse_traits(_resp("record_traits", {"traits": rows}), _RUBRIC)
    assert [(r["trait_key"], r["verdict"]) for r in out] == [("k", "absent")]


def test_parse_traits_still_reads_valid_rows():
    rows = [{"trait_key": "k", "verdict": "absent"}, {"trait_key": "other", "verdict": "absent"}]
    out = parse_traits(_resp("record_traits", {"traits": rows}), _RUBRIC)
    assert [(r["trait_key"], r["trait_class"]) for r in out] == [("k", "color")]


def _extract(traits):
    return parse_extracted(
        _resp("record_extracted_traits", {"traits": traits}),
        "petals are bright red",
        citation="c",
        source_detail="d",
    )


@pytest.mark.parametrize(
    "entry",
    [
        {"trait_class": "color", "quote": "bright red"},  # no key: the issue's repro
        {"key": ["k"], "trait_class": "color", "quote": "bright red"},
        {"key": "k", "trait_class": ["color"], "quote": "bright red"},
        {"key": "k", "trait_class": "color", "quote": 5},
        None,
    ],
)
def test_parse_extracted_drops_an_entry_it_cannot_cite(entry):
    assert _extract([entry]) == []


def test_parse_extracted_keeps_a_complete_verbatim_entry():
    good = {"key": "petal_color", "trait_class": "color", "quote": "bright red", "expected": "red"}
    paraphrase = {**good, "key": "x", "quote": "scarlet petals"}  # not verbatim: dropped
    out = _extract([good, paraphrase])
    assert [t["key"] for t in out] == ["petal_color"]


def test_parse_extracted_rejects_a_non_object_input():
    with pytest.raises(ValueError, match="record_extracted_traits"):
        parse_extracted(
            _resp("record_extracted_traits", True), "t", citation="c", source_detail="d"
        )


# Same root cause in the parsers the fuzzer did not reach: each trusted `block.input`.
@pytest.mark.parametrize(
    "parse,name",
    [
        (parse_completeness, "record_completeness"),
        (parse_semantic, "record_admissibility"),
        (_parse_grade, "record_input_grade"),
    ],
)
def test_other_tool_parsers_reject_a_non_object_input(parse, name):
    with pytest.raises(ValueError, match=name):
        parse(_resp(name, True))


def test_other_tool_parsers_still_read_a_valid_payload():
    c = parse_completeness(
        _resp("record_completeness", {"organs_present": [{"key": "a", "status": "present"}]})
    )
    assert c["organs_present"] == [{"key": "a", "status": "present"}]
    assert parse_semantic(_resp("record_admissibility", {"verdict": "ok"}))["verdict"] == "ok"
    from app.morphology import GROWTH_FORMS

    gf = sorted(GROWTH_FORMS)[0]
    grade = {
        "growth_form": gf,
        "verdict": "good",
        "background_ok": True,
        "view_matches_recipe": True,
        "fill_ok": True,
    }
    assert _parse_grade(_resp("record_input_grade", grade))["growth_form"] == gf


def test_parse_grade_rejects_a_missing_flag_or_unhashable_growth_form():
    from app.morphology import GROWTH_FORMS

    gf = sorted(GROWTH_FORMS)[0]
    grade = {"growth_form": gf, "verdict": "good", "background_ok": True}
    grade["view_matches_recipe"] = True
    with pytest.raises(ValueError, match="missing"):
        _parse_grade(_resp("record_input_grade", grade))  # no fill_ok
    with pytest.raises(ValueError, match="invalid growth_form"):
        _parse_grade(_resp("record_input_grade", {**grade, "fill_ok": True, "growth_form": [gf]}))


class _Client:
    """Anthropic-like client whose one tool_use block, for the tool the request forced, carries
    `payload` as its input."""

    def __init__(self, payload):
        self._payload = payload
        self.messages = self

    def create(self, **kw):
        name = kw["tool_choice"]["name"]
        return NS(content=[NS(type="tool_use", name=name, input=self._payload)])


@pytest.mark.parametrize("which", ["composition", "subject"])
def test_reference_qa_rejects_a_non_object_input(which):
    from app import reference_qa

    fn = getattr(reference_qa, f"assess_{which}")
    with pytest.raises(ValueError, match=f"record_{which}: tool input is bool"):
        fn(_Client(True), b"\xff\xd8\xff jpeg", taxon="Rosa", common="rose")


def test_reference_qa_still_reads_a_valid_payload():
    from app import reference_qa

    c = reference_qa.assess_composition(
        _Client({"shows": "isolated_part", "note": "n"}), b"\xff\xd8\xff", taxon="R", common="r"
    )
    assert c == {"isolated": True, "note": "n"}
    s = reference_qa.assess_subject(
        _Client({"verdict": "match", "subject": "Rosa"}), b"\xff\xd8\xff", taxon="R", common="r"
    )
    assert s["ok"] is True and s["subject"] == "Rosa"
