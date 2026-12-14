"""Hypothesis property tests over the entry points a user, a CLI or an HTTP client reaches.

Each test states a property the code documents (a round trip, a fixpoint, a bound, "malformed
input is a ValueError" / "fails open") and lets Hypothesis look for an input that breaks it. The
2026-12-14 pass that wrote this file found six such inputs; each one's fix carries its own
minimal regression test beside it (tests/test_admin_token_non_ascii.py,
tests/test_dbguard.py, tests/test_glb_json_shape.py, tests/test_reference_qa_no_tool_block.py,
tests/test_licensing.py, tests/test_backfill_licenses.py). This file keeps the properties, so a
new parser or reader that breaks one fails here.

Nothing here touches a GPU, Blender, a subprocess or the network: the VLM parsers get
hand-built responses, the routes run in-process through TestClient. Every test is derandomized,
bounded, and writes no example database, so a run is the same run every time (the whole file
takes a few seconds).
"""

from __future__ import annotations

import json
import re
import struct
from types import SimpleNamespace as NS

import numpy as np
import pytest
from fastapi.testclient import TestClient
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from sqlalchemy.engine import make_url

from app import config, integrity
from app.calibration import canonical_label, cohens_kappa
from app.completeness import _parse as parse_completeness
from app.completeness_validation import agreement
from app.config import normalize_database_url
from app.dbguard import redact_url
from app.envfile import parse_env_file
from app.hero_points import mesh_arrays, points_arrays
from app.indexnow import batches
from app.ingest import IngestError, validate_asset
from app.input_grade import _parse_grade
from app.judge import parse_verdict
from app.kingdoms import KINGDOMS, normalize_kingdom
from app.licensing import REDISTRIBUTABLE_LICENSES, normalize_license
from app.main import ADMIN_COOKIE, app
from app.mesh_compress import structural_signature
from app.mesh_lod import lod_path, triangle_count
from app.paradigms import classify_paradigm, is_valid_paradigm
from app.points_convert import PointsConvertError, array_to_glb
from app.ranking import elo_update, expected_score, rank_by_ci
from app.reference_qa import assess_composition, assess_subject, photo_identity
from app.scope import SCOPE_PARTS, is_assessable, parse_scope, required_parts
from app.semantic import _parse as parse_semantic
from app.sourcing import classify_license, public_safe
from app.study import campaign_label
from app.texture_audit import is_geometry_only_glb
from app.texture_downscale import downscale_glb
from app.trait_sources import parse_extracted
from app.traits import parse_traits


def _settings(n: int):
    return settings(
        max_examples=n,
        derandomize=True,
        database=None,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
    )


FAST = _settings(300)
SLOW = _settings(60)

# Arbitrary JSON: what a truncated or malformed tool call, or a hostile file, can carry.
_leaf = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(-3, 70),
    st.floats(allow_nan=False, allow_infinity=False),
    st.text(max_size=6),
)


def _json(keys: list[str]):
    return st.recursive(
        _leaf,
        lambda inner: st.one_of(
            st.lists(inner, max_size=3),
            st.dictionaries(
                st.one_of(st.sampled_from(keys), st.text(max_size=4)), inner, max_size=4
            ),
        ),
        max_leaves=14,
    )


# ------------------------------------------------------------------ text normalizers


@FAST
@given(st.text())
def test_parse_env_file_is_total_and_returns_str_pairs(text):
    pairs = parse_env_file(text)
    assert all(isinstance(k, str) and isinstance(v, str) for k, v in pairs.items())


@FAST
@given(
    st.dictionaries(
        st.from_regex(r"[A-Z_][A-Z0-9_]{0,10}", fullmatch=True),
        st.from_regex(r"[A-Za-z0-9/:._-]{0,20}", fullmatch=True),
    )
)
def test_parse_env_file_round_trips_rendered_pairs(env):
    text = "\n".join(
        f"export {k}={v}" if i % 2 else f'{k}="{v}"' for i, (k, v) in enumerate(env.items())
    )
    assert parse_env_file(text) == env


# Labels as they arrive: license tokens, separators and a trailing note, in any order and case.
_LICENSE_TOKENS = ["by", "sa", "nc", "nd", "cc", "cc0", "4.0", "1.0", "\u017fa", "public", "domain"]
_license_label = st.lists(
    st.one_of(
        st.sampled_from(_LICENSE_TOKENS).map(lambda t: t.upper() if len(t) % 2 else t),
        st.sampled_from([" ", "-", "_", "  "]),
        st.sampled_from([" (Sketchfab, a-user)", "(note\nacross lines)", "()"]),
    ),
    max_size=6,
).map("".join)


@FAST
@given(st.one_of(st.none(), st.text(), _license_label))
def test_normalize_license_is_a_fixpoint(raw):
    once = normalize_license(raw)
    assert once is None or (isinstance(once, str) and once)
    assert normalize_license(once) == once


@FAST
@given(st.sampled_from(sorted(REDISTRIBUTABLE_LICENSES)), st.randoms(use_true_random=False))
def test_every_allowlisted_id_survives_any_casing_and_spacing(spdx, rnd):
    mangled = "".join(c.upper() if rnd.random() < 0.5 else c.lower() for c in spdx)
    mangled = mangled.replace("-", rnd.choice(["-", " ", "_", "  "]))
    assert normalize_license(mangled) == spdx


@FAST
@given(st.text(alphabet="bBcCyYsSaAnNdD0124.-_ ", max_size=20))
def test_a_label_naming_nc_or_nd_is_never_allowlisted(raw):
    tokens = set(re.split(r"[^a-z0-9]+", raw.lower()))
    if tokens & {"nc", "nd"}:
        assert normalize_license(raw) not in REDISTRIBUTABLE_LICENSES


@FAST
@given(st.one_of(st.none(), st.text(max_size=40)))
def test_sourcing_public_safe_implies_hosted(raw):
    assert classify_license(raw) in ("host", "exclude")
    assert not public_safe(raw) or classify_license(raw) == "host"


@FAST
@given(st.one_of(st.none(), st.text(max_size=20)))
def test_normalize_kingdom_is_closed_and_idempotent(raw):
    k = normalize_kingdom(raw)
    assert k in (*KINGDOMS, "all")
    assert normalize_kingdom(k) == k


@FAST
@given(st.text(max_size=60))
def test_normalize_database_url_is_idempotent(url):
    once = normalize_database_url(url)
    assert normalize_database_url(once) == once


@FAST
@given(
    st.sampled_from(["postgresql", "postgresql+psycopg", "mysql+pymysql"]),
    st.text(max_size=12),
    st.text(max_size=12),
    st.text(max_size=12),
    st.text(max_size=8),
    st.booleans(),
)
def test_redact_url_hides_exactly_the_password_sqlalchemy_reads(scheme, user, pw, host, db, has_pw):
    url = f"{scheme}://{user}:{pw}@{host}/{db}" if has_pw else f"{scheme}://{user}@{host}/{db}"
    try:
        password = make_url(url).password
    except Exception:  # noqa: BLE001 - a URL SQLAlchemy cannot read is not one it would send
        return
    shown = redact_url(url)
    if password is None:
        assert shown == url
    else:
        assert make_url(shown).password == "***"


@FAST
@given(st.one_of(st.none(), st.text(max_size=50)))
def test_campaign_label_is_bounded_and_idempotent(raw):
    label = campaign_label(raw)
    assert label is None or (1 <= len(label) <= 40 and campaign_label(label) == label)


@FAST
@given(st.text(max_size=30))
def test_lod_path_is_idempotent(path):
    once = lod_path(path)
    assert lod_path(once) == once


@FAST
@given(st.one_of(st.none(), st.text(max_size=60)))
def test_photo_identity_is_namespaced_or_none(url):
    ident = photo_identity(url)
    assert ident is None or ident.startswith(("inat:", "wikimedia:"))


@FAST
@given(st.text(max_size=20), st.text(max_size=8), st.sets(st.text(max_size=15), max_size=3))
def test_classify_paradigm_returns_a_valid_paradigm_or_none(slug, kind, sources):
    p = classify_paradigm(slug, kind, sources)
    assert p is None or is_valid_paradigm(p)


@FAST
@given(st.lists(st.text(max_size=5), max_size=30))
def test_indexnow_batches_concatenate_to_the_input(urls):
    assert [u for b in batches(urls) for u in b] == urls


# ------------------------------------------------------------------ statistics

_finite = st.floats(min_value=-1e6, max_value=1e6, allow_nan=False)


@FAST
@given(_finite, _finite, st.floats(0, 1))
def test_elo_is_a_bounded_zero_sum_update(a, b, score):
    e = expected_score(a, b)
    assert 0.0 <= e <= 1.0
    assert expected_score(b, a) == pytest.approx(1.0 - e, abs=1e-9)
    na, nb = elo_update(a, b, score)
    assert na + nb == pytest.approx(a + b, rel=1e-9, abs=1e-6)


@FAST
@given(st.lists(st.tuples(_finite, st.floats(0, 1e3)), max_size=12))
def test_rank_by_ci_ranks_are_in_range(intervals):
    bounds = [(lo, lo + width) for lo, width in intervals]
    ranks = rank_by_ci(bounds)
    assert len(ranks) == len(bounds) and all(1 <= r <= len(bounds) for r in ranks)


@FAST
@given(st.lists(st.tuples(st.sampled_from("abcd"), st.sampled_from("abcd")), max_size=25))
def test_cohens_kappa_is_symmetric_and_at_most_one(pairs):
    a, b = [x for x, _ in pairs], [y for _, y in pairs]
    k = cohens_kappa(a, b)
    if not pairs:
        assert k is None
        return
    assert k <= 1.0 + 1e-9
    assert cohens_kappa(b, a) == pytest.approx(k)
    assert cohens_kappa(a, a) == 1.0


@FAST
@given(st.sampled_from(["a", "b", "tie", "bad"]), st.integers(), st.integers())
def test_canonical_label_ignores_slot_order(winner, x, y):
    if x == y:
        return
    swapped = {"a": "b", "b": "a"}.get(winner, winner)
    assert canonical_label(winner, x, y) == canonical_label(swapped, y, x)


_CATS = st.sampled_from(["fragment", "isolated-organ", "partial-organism", "malformed", "complete"])


@FAST
@given(st.dictionaries(st.integers(0, 20), _CATS), st.dictionaries(st.integers(0, 20), _CATS))
def test_agreement_accounts_for_every_ground_truth_row(pred, gt):
    res = agreement(pred, gt)
    assert res["n"] + res["dropped"] == len(gt)
    assert res["isolated_recall"] is None or 0.0 <= res["isolated_recall"] <= 1.0


_trait = st.dictionaries(
    st.sampled_from(["key", "expected", "visual", "trait_class"]),
    _json(["leaf", "fruit"]),
    max_size=4,
)


@FAST
@given(
    st.one_of(
        st.none(),
        st.fixed_dictionaries(
            {},
            optional={
                "is_plant": st.booleans(),
                "visible_parts": st.lists(st.sampled_from(SCOPE_PARTS)),
            },
        ),
    ),
    _trait,
)
def test_scope_parts_are_in_vocabulary_and_more_visible_parts_never_hurt(scope, trait):
    assert required_parts(trait) <= set(SCOPE_PARTS)
    if is_assessable(scope, trait) and scope is not None:
        more = {**scope, "visible_parts": list(SCOPE_PARTS)}
        assert is_assessable(more, trait)


# ------------------------------------------------------------------ VLM tool-call parsers


def _resp(name: str, payload) -> NS:
    return NS(content=[NS(type="tool_use", name=name, input=payload)])


_TOOL_KEYS = [
    "winner", "rationale", "is_plant", "visible_parts", "traits", "trait_key", "verdict",
    "key", "trait_class", "expected", "quote", "organs_present", "note", "growth_form",
    "background_ok", "view_matches_recipe", "fill_ok", "shows", "subject",
]  # fmt: skip
_RUBRIC = [
    {"key": "leaf_shape", "trait_class": "organ_shape"},
    {"key": "habit", "trait_class": "habit"},
]

_PARSERS = {
    "record_verdict": parse_verdict,
    "record_scope": parse_scope,
    "record_traits": lambda r: parse_traits(r, _RUBRIC),
    "record_extracted_traits": lambda r: parse_extracted(
        r, "Leaves ovate. Habit erect.", citation="c", source_detail="d"
    ),
    "record_completeness": parse_completeness,
    "record_admissibility": parse_semantic,
    "record_input_grade": _parse_grade,
}


@FAST
@given(st.sampled_from(sorted(_PARSERS)), _json(_TOOL_KEYS))
def test_a_tool_call_parser_answers_or_raises_valueerror(tool, payload):
    try:
        _PARSERS[tool](_resp(tool, payload))
    except ValueError:
        pass


class _Client:
    """Answers any request with `content`, as the Anthropic client's messages.create would."""

    def __init__(self, content: list):
        self.messages = NS(create=lambda **_kw: NS(content=content))


@SLOW
@given(
    st.sampled_from(["composition", "subject"]),
    st.lists(
        st.one_of(
            st.builds(NS, type=st.just("text"), text=st.text(max_size=5)),
            st.builds(
                NS,
                type=st.just("tool_use"),
                name=st.sampled_from(["record_composition", "record_subject", "record_verdict"]),
                input=_json(_TOOL_KEYS),
            ),
        ),
        max_size=3,
    ),
)
def test_reference_qa_answers_or_raises_valueerror(which, content):
    fn = assess_composition if which == "composition" else assess_subject
    try:
        out = fn(_Client(content), b"\xff\xd8\xff", taxon="Rosa", common="rose")
    except ValueError:
        return
    assert isinstance(out, dict)


# ------------------------------------------------------------------ GLB readers

_GLTF_KEYS = [
    "meshes", "primitives", "attributes", "POSITION", "COLOR_0", "indices", "mode", "accessors",
    "count", "bufferView", "bufferViews", "byteOffset", "byteLength", "buffer", "buffers",
    "images", "materials", "pbrMetallicRoughness", "baseColorFactor", "textures", "type",
    "componentType",
]  # fmt: skip


def _glb(doc, blob: bytes = b"\x00" * 64) -> bytes:
    raw = json.dumps(doc).encode()
    raw += b" " * (-len(raw) % 4)
    chunks = struct.pack("<II", len(raw), 0x4E4F534A) + raw
    chunks += struct.pack("<II", len(blob), 0x004E4942) + blob
    return b"glTF" + struct.pack("<II", 2, 12 + len(chunks)) + chunks


@FAST
@given(_json(_GLTF_KEYS))
def test_every_glb_reader_refuses_a_malformed_json_chunk_by_name(doc):
    glb = _glb(doc)
    assert is_geometry_only_glb(glb) in (True, False)  # documented to fail open
    for reader in (structural_signature, triangle_count, downscale_glb, points_arrays, mesh_arrays):
        try:
            reader(glb)
        except ValueError:
            pass


@FAST
@given(st.binary(max_size=200))
def test_every_glb_reader_refuses_arbitrary_bytes(data):
    assert is_geometry_only_glb(data) in (True, False)
    for reader in (structural_signature, triangle_count, downscale_glb, points_arrays, mesh_arrays):
        try:
            reader(data)
        except ValueError:
            pass


@SLOW
@given(
    st.lists(st.tuples(_finite, _finite, _finite), max_size=20),
    st.integers(-2, 30),
    st.sampled_from([None, "z"]),
)
def test_array_to_glb_round_trips_through_the_points_reader(verts, max_points, up_axis):
    try:
        glb = array_to_glb(
            np.array(verts, dtype=float).reshape(-1, 3), max_points=max_points, up_axis=up_axis
        )
    except PointsConvertError:
        assert not verts or max_points < 1
        return
    assert len(points_arrays(glb)) == min(len(verts), max_points)


@SLOW
@given(
    st.lists(st.text(max_size=40), max_size=8),
    st.sampled_from(["sdf", "mol", "pdb", "ent", "cif", "mmcif", "SDF", "xyz"]),
)
def test_validate_asset_text_formats_answer_or_raise_ingesterror(lines, ext):
    try:
        stats = validate_asset("\n".join(lines).encode(), ext)
    except IngestError:
        return
    assert stats["kind"] == "molecular"


# ------------------------------------------------------------------ HTTP

_client = TestClient(app)


@SLOW
@given(st.text(min_size=1, max_size=20))
def test_admin_login_refuses_any_wrong_token_without_a_server_error(token):
    integrity.reset_rate_limits()
    r = _client.post(
        "/admin/login", data={"token": token, "next": "/admin"}, follow_redirects=False
    )
    if token == config.ADMIN_TOKEN:
        assert r.status_code == 303
    else:
        assert r.status_code == 401 and ADMIN_COOKIE not in r.cookies


@SLOW
@given(st.text(alphabet=st.characters(min_codepoint=0x20, max_codepoint=0xFF), max_size=20))
def test_kingdom_cookie_never_breaks_a_page(cookie):
    integrity.reset_rate_limits()
    r = TestClient(app).get(
        "/leaderboard", headers={"cookie": f"bio3d_kingdom={cookie}".encode("latin-1")}
    )
    assert r.status_code < 500
