"""Property tests for the invariants `app/routes/vote.py` promises.

* A ballot's LOD tier is all-or-none (`_uniform_lod_urls`), and reading the flag never raises,
  whatever text `meta_json` holds.
* The anonymized payloads never carry an output's asset path or generator id.
* `If-None-Match` matching is RFC 9110's weak comparison over a list or `*`.
* No integer id from a request body or media URL answers 500.
* A hidden output is withheld from everyone without the admin token, and nothing else is.
* `?set=` routing: only the two named modes leave the pairwise default.

Derandomized, like tests/test_property_fuzz.py, so a failure reproduces on the next run.
"""

from __future__ import annotations

import datetime as dt
import json
import uuid

from fastapi.testclient import TestClient
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from app.database import SessionLocal, init_db
from app.main import SESSION_COOKIE, app
from app.models import Category, Comparison, Criterion, ModelOutput, Task
from app.routes import vote as vote_mod
from app.routes.admin import ADMIN_COOKIE


def setup_module(_m):
    init_db()


def _settings(n: int):
    return settings(
        max_examples=n,
        derandomize=True,
        database=None,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
    )


FAST = _settings(300)
SLOW = _settings(40)

_json_scalars = st.none() | st.booleans() | st.integers() | st.floats(allow_nan=False) | st.text()
_json_values = st.recursive(
    _json_scalars,
    lambda inner: (
        st.lists(inner, max_size=4) | st.dictionaries(st.text(max_size=8), inner, max_size=4)
    ),
    max_leaves=10,
)
_meta_texts = st.one_of(
    st.none(),
    st.text(max_size=40),
    _json_values.map(json.dumps),
    st.dictionaries(st.sampled_from(["lod", "x", "untextured"]), _json_values, max_size=3).map(
        json.dumps
    ),
)
_formats = st.sampled_from(["glb", "gltf", "ply", "pdb", "GLB", ""])


def _output(oid: int, fmt: str, meta: str | None) -> ModelOutput:
    return ModelOutput(id=oid, asset_format=fmt, meta_json=meta)


def _expected_lod(fmt: str, meta: str | None) -> bool:
    if fmt != "glb":
        return False
    try:
        parsed = json.loads(meta or "{}")
    except ValueError:
        return False
    return isinstance(parsed, dict) and bool(parsed.get("lod"))


# --------------------------------------------------------------------------------- LOD tiering


@FAST
@given(fmt=_formats, meta=_meta_texts, oid=st.integers(min_value=1, max_value=2**31 - 1))
def test_lod_url_is_total_and_reads_only_a_truthy_object_flag(fmt, meta, oid):
    got = vote_mod._arena_lod_url(_output(oid, fmt, meta))
    assert got == (f"/media/o/{oid}.lod.glb" if _expected_lod(fmt, meta) else None)


@FAST
@given(st.lists(st.tuples(_formats, _meta_texts), max_size=6))
def test_ballot_lod_tier_is_all_or_none(specs):
    outs = [_output(i + 1, f, m) for i, (f, m) in enumerate(specs)]
    urls = vote_mod._uniform_lod_urls(outs)
    assert len(urls) == len(outs)
    if all(_expected_lod(f, m) for f, m in specs):
        assert urls == [f"/media/o/{o.id}.lod.glb" for o in outs]
    else:
        assert urls == [None] * len(outs)


# ------------------------------------------------------------------------- anonymized payloads


_paths = st.text(
    alphabet=st.characters(min_codepoint=0x21, max_codepoint=0x2FF, exclude_characters='"\\'),
    min_size=1,
    max_size=30,
)


@FAST
@given(
    path_a=_paths,
    path_b=_paths,
    fmt=st.sampled_from(["glb", "ply"]),
    gid_a=st.integers(min_value=10**6, max_value=10**7),
    gid_b=st.integers(min_value=10**6, max_value=10**7),
    source=st.sampled_from([None, "bio3d-arena", "api:tripo", "objaverse", "infinigen"]),
)
def test_payloads_never_carry_the_asset_path_or_generator(
    path_a, path_b, fmt, gid_a, gid_b, source
):
    marker = "SECRETPATH"
    a = ModelOutput(
        id=11,
        asset_format=fmt,
        asset_path=f"gold/{marker}{path_a}",
        generator_id=gid_a,
        source=source,
        meta_json="{}",
    )
    b = ModelOutput(
        id=12,
        asset_format=fmt,
        asset_path=f"x/{marker}{path_b}",
        generator_id=gid_b,
        source=source,
        meta_json="{}",
    )
    cat = Category(name="C")
    task = Task(title="T", prompt="P")
    task.category = cat
    payload = vote_mod._serialize(
        Comparison(id=5), task, Criterion(slug="overall", name="Overall"), a, b
    )
    single = [vote_mod._serialize_output(o, None) for o in (a, b)]
    for blob in (payload, *single):
        text = json.dumps(blob)
        assert marker not in text
        assert "generator" not in text
        assert str(gid_a) not in text and str(gid_b) not in text
    assert payload["a"]["url"] == f"/media/o/11.{fmt}"
    assert payload["b"]["url"] == f"/media/o/12.{fmt}"
    assert [s["url"] for s in single] == [f"/media/o/11.{fmt}", f"/media/o/12.{fmt}"]


# ----------------------------------------------------------------------------- If-None-Match


_opaque = st.text(
    alphabet=st.characters(min_codepoint=0x23, max_codepoint=0x7E, exclude_characters=","),
    min_size=1,
    max_size=20,
)
_ws = st.sampled_from(["", " ", "  ", "\t"])


@FAST
@given(
    ours=_opaque,
    others=st.lists(_opaque, max_size=4),
    pos=st.integers(min_value=0, max_value=4),
    weak_ours=st.booleans(),
    weak_hdr=st.booleans(),
    ws=_ws,
)
def test_if_none_match_matches_our_tag_anywhere_in_the_list_weakly(
    ours, others, pos, weak_ours, weak_hdr, ws
):
    etag = ("W/" if weak_ours else "") + f'"{ours}"'
    tags = [f'"{o}"' for o in others if o != ours]
    tags.insert(min(pos, len(tags)), ("W/" if weak_hdr else "") + f'"{ours}"')
    assert vote_mod._etag_matches(f"{ws},{ws}".join(tags), etag) is True


@FAST
@given(ours=_opaque, others=st.lists(_opaque, max_size=4), weak=st.booleans())
def test_if_none_match_without_our_tag_does_not_match(ours, others, weak):
    tags = [("W/" if weak else "") + f'"{o}"' for o in others if o != ours]
    assert vote_mod._etag_matches(", ".join(tags), f'"{ours}"') is False


def test_if_none_match_table():
    cases = [
        (None, '"a"', False),
        ("", '"a"', False),
        ("*", '"a"', True),
        (" * ", '"a"', True),
        ('"a"', '"a"', True),
        ('W/"a"', '"a"', True),
        ('"a"', 'W/"a"', True),
        ('"b", "a"', '"a"', True),
        ("a", '"a"', False),  # unquoted is not the same entity-tag
        ('"ab"', '"a"', False),
        ('"a", *', '"b"', False),  # `*` only means "any" as the whole header
    ]
    for header, etag, want in cases:
        assert vote_mod._etag_matches(header, etag) is want, (header, etag)


# --------------------------------------------------------------------------- request ids


@FAST
@given(st.integers())
def test_storable_id_is_exactly_the_int32_range(v):
    assert vote_mod._storable_id(v) is (-(2**31) <= v <= 2**31 - 1)


_any_id = st.one_of(
    st.integers(min_value=-(2**70), max_value=2**70),
    st.sampled_from([0, -1, 2**31 - 1, 2**31, 2**63 - 1, 2**63, -(2**63) - 1]),
)


@SLOW
@given(cid=_any_id, bid=_any_id, oid=_any_id)
def test_no_request_id_answers_500(cid, bid, oid):
    c = TestClient(app)
    c.cookies.set(SESSION_COOKIE, uuid.uuid4().hex)
    r = c.post("/api/vote", json={"comparison_id": cid, "winner": "a"})
    assert r.status_code in (403, 404, 409), r.text
    r = c.post("/api/kvote", json={"ballot_id": bid, "best_output_id": None})
    assert r.status_code in (403, 404, 409), r.text
    for url in (f"/media/o/{oid}.glb", f"/media/o/{oid}.lod.glb"):
        r = c.get(url)
        assert r.status_code in (200, 304, 404), (url, r.status_code)


# ------------------------------------------------------------------------------ withholding


@FAST
@given(
    hidden=st.booleans(),
    token=st.one_of(st.none(), st.text(max_size=20), st.just("test-token")),
)
def test_withheld_is_hidden_and_not_admin(hidden, token):
    from app.routes.admin import is_admin_token

    o = ModelOutput(hidden_at=dt.datetime(2026, 1, 1) if hidden else None)
    assert vote_mod._withheld(o, token) is (hidden and not is_admin_token(token))


def test_hidden_output_is_404_without_the_cookie_and_served_with_it():
    from app import config
    from app.models import Generator

    tag = uuid.uuid4().hex[:10]
    rel = f"vrp/{tag}.glb"
    (config.ASSET_DIR / rel).parent.mkdir(parents=True, exist_ok=True)
    (config.ASSET_DIR / rel).write_bytes(b"glTF-hidden")
    with SessionLocal() as db:
        cat = Category(slug=f"vrp-{tag}", name=f"VRP {tag}")
        g = Generator(slug=f"vrp-{tag}", name=f"VRP {tag}")
        db.add_all([cat, g])
        db.flush()
        task = Task(category_id=cat.id, title="t", prompt="p")
        db.add(task)
        db.flush()
        o = ModelOutput(
            task_id=task.id, generator_id=g.id, asset_path=rel, hidden_at=dt.datetime(2026, 1, 1)
        )
        db.add(o)
        db.commit()
        oid = o.id
    try:
        anon = TestClient(app).get(f"/media/o/{oid}.glb")
        assert anon.status_code == 404 and anon.json() == {"detail": "Unknown output"}
        admin = TestClient(app)
        admin.cookies.set(ADMIN_COOKIE, "test-token")
        r = admin.get(f"/media/o/{oid}.glb")
        assert r.status_code == 200 and r.content == b"glTF-hidden"
    finally:
        (config.ASSET_DIR / rel).unlink(missing_ok=True)


# ------------------------------------------------------------------------------- ?set= routing


@FAST
@given(
    mode=st.one_of(
        st.none(),
        st.text(max_size=12),
        st.sampled_from(["pair", "kwise", "calibration", "KWISE", " kwise"]),
    )
)
def test_only_the_two_named_modes_leave_the_pairwise_default(mode):
    calls = []
    orig = (
        vote_mod._build_calibration_comparison,
        vote_mod._build_kwise_comparison,
        vote_mod._build_comparison,
        vote_mod.integrity.should_serve_gold,
    )
    vote_mod._build_calibration_comparison = lambda db, sid: calls.append("calibration")
    vote_mod._build_kwise_comparison = lambda *a, **k: calls.append("kwise")
    vote_mod._build_comparison = lambda *a, **k: calls.append("pair")
    vote_mod.integrity.should_serve_gold = lambda *a: False
    try:
        with SessionLocal() as db:
            vote_mod._build_ballot(db, "routing-" + uuid.uuid4().hex, mode=mode)
    finally:
        (
            vote_mod._build_calibration_comparison,
            vote_mod._build_kwise_comparison,
            vote_mod._build_comparison,
            vote_mod.integrity.should_serve_gold,
        ) = orig
    want = mode if mode in ("calibration", "kwise") else "pair"
    assert calls == [want]
