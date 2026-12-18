"""Property tests for `texture_audit`'s invariants (Hypothesis, derandomized, no example database).

`tests/test_property_fuzz.py` feeds every GLB reader the same arbitrary JSON, but its leaves are
finite floats and small integers, so the NaN, Infinity and 400-digit channels that Python's json
reads from a file never reached `_is_achromatic` there. The leaves here include them.

Invariants, each from the module or function docstring:

* `is_geometry_only_glb` is total: any bytes, any JSON document, answers a bool (fail open).
* The answer for a well-shaped document equals a direct reading of the docstring: an image, or
  a COLOR_0 on any primitive, is colour; otherwise flagged iff every material is achromatic,
  and a file with no materials is flagged.
* `_is_achromatic` does not depend on the order of R, G and B, nor on alpha, and a grey
  (R == G == B) is achromatic whatever its level.
* The answer does not depend on the order of the materials, and adding a chromatic material
  always clears the flag.
"""

from __future__ import annotations

import json
import math
import struct

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from app.texture_audit import _ACHROMATIC_TOLERANCE, _is_achromatic, is_geometry_only_glb

PROPS = settings(
    max_examples=300,
    derandomize=True,
    database=None,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)


def _glb_from_text(text: str) -> bytes:
    raw = text.encode("utf-8")
    raw += b" " * ((4 - len(raw) % 4) % 4)
    return (
        b"glTF"
        + struct.pack("<II", 2, 12 + 8 + len(raw))
        + struct.pack("<II", len(raw), 0x4E4F534A)
        + raw
    )


def _glb(doc) -> bytes:
    return _glb_from_text(json.dumps(doc))  # allow_nan: writes NaN / Infinity as Python reads them


# A channel as a file can carry it: finite numbers in and out of [0, 1], the non-finite floats
# and too-big integers Python's json accepts, booleans, numeric and non-numeric strings, null.
_channel = st.one_of(
    st.floats(0.0, 1.0),
    st.floats(allow_nan=True, allow_infinity=True),
    st.integers(-(10**400), 10**400),
    st.integers(-3, 3),
    st.booleans(),
    st.sampled_from(["0.5", "1", "red", ""]),
    st.none(),
)
_factor = st.one_of(
    st.lists(_channel, min_size=0, max_size=5),
    st.none(),
    st.text(max_size=3),
    st.dictionaries(st.text(max_size=2), _channel, max_size=2),
)
_material = st.one_of(
    st.builds(lambda f: {"pbrMetallicRoughness": {"baseColorFactor": f}}, _factor),
    st.just({}),
    st.just({"pbrMetallicRoughness": {}}),
)

_leaf = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(-(10**400), 10**400),
    st.floats(allow_nan=True, allow_infinity=True),
    st.text(max_size=6),
)
_KEYS = [
    "images",
    "materials",
    "meshes",
    "primitives",
    "attributes",
    "COLOR_0",
    "pbrMetallicRoughness",
    "baseColorFactor",
]
_any_json = st.recursive(
    _leaf,
    lambda inner: st.one_of(
        st.lists(inner, max_size=4),
        st.dictionaries(st.one_of(st.sampled_from(_KEYS), st.text(max_size=3)), inner, max_size=4),
    ),
    max_leaves=20,
)


def _unit_rgb():
    return st.tuples(st.floats(0.0, 1.0), st.floats(0.0, 1.0), st.floats(0.0, 1.0))


# ------------------------------------------------------------------ totality


@PROPS
@given(_any_json)
def test_any_json_document_answers_a_bool(doc):
    assert is_geometry_only_glb(_glb(doc)) in (True, False)


@PROPS
@given(st.lists(_material, max_size=4), st.booleans())
def test_any_material_list_answers_a_bool(materials, with_mesh):
    doc = {"materials": materials}
    if with_mesh:
        doc["meshes"] = [{"primitives": [{"attributes": {"POSITION": 0}}]}]
    assert is_geometry_only_glb(_glb(doc)) in (True, False)


@PROPS
@given(st.binary(max_size=64))
def test_any_bytes_answer_a_bool(data):
    assert is_geometry_only_glb(data) in (True, False)
    assert is_geometry_only_glb(b"glTF" + data) in (True, False)


# ------------------------------------------------------------------ the documented predicate


def _reference_achromatic(material: dict) -> bool:
    """The module docstring, read directly, for numeric channels: R, G, B within the tolerance;
    a missing or short factor is the white default, and a channel that is not a finite float
    tints nothing."""
    factor = material.get("pbrMetallicRoughness", {}).get("baseColorFactor")
    if not isinstance(factor, list) or len(factor) < 3:
        return True
    try:
        rgb = [float(c) for c in factor[:3]]
    except OverflowError:
        return True
    if not all(math.isfinite(c) for c in rgb):
        return True
    return max(rgb) - min(rgb) < _ACHROMATIC_TOLERANCE


_numeric_channel = st.one_of(
    st.floats(0.0, 1.0),
    st.floats(allow_nan=True, allow_infinity=True),
    st.integers(-(10**400), 10**400),
)
_numeric_material = st.one_of(
    st.builds(
        lambda f: {"pbrMetallicRoughness": {"baseColorFactor": f}},
        st.lists(_numeric_channel, min_size=3, max_size=4),
    ),
    st.just({}),
)


@PROPS
@given(
    st.lists(_numeric_material, max_size=4),
    st.booleans(),
    st.booleans(),
    st.integers(0, 3),
)
def test_well_shaped_documents_match_the_documented_predicate(
    materials, has_image, has_colour_attr, n_bare_prims
):
    prims = [{"attributes": {"POSITION": 0}} for _ in range(n_bare_prims)]
    if has_colour_attr:
        prims.append({"attributes": {"POSITION": 0, "COLOR_0": 1}})
    doc = {"asset": {"version": "2.0"}, "materials": materials, "meshes": [{"primitives": prims}]}
    if has_image:
        doc["images"] = [{"uri": "t.png"}]

    if has_image or has_colour_attr:
        expected = False
    elif not materials:
        expected = True
    else:
        expected = all(_reference_achromatic(m) for m in materials)
    assert is_geometry_only_glb(_glb(doc)) is expected


@PROPS
@given(st.lists(_material, max_size=4))
def test_an_image_or_a_colour_attribute_is_always_colour(materials):
    base = {"materials": materials}
    assert is_geometry_only_glb(_glb({**base, "images": [{}]})) is False
    with_attr = {**base, "meshes": [{"primitives": [{"attributes": {"COLOR_0": 0}}]}]}
    assert is_geometry_only_glb(_glb(with_attr)) is False


# ------------------------------------------------------------------ _is_achromatic symmetries


def _mat(factor) -> dict:
    return {"pbrMetallicRoughness": {"baseColorFactor": factor}}


_PERMS = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]


@PROPS
@given(st.tuples(_channel, _channel, _channel), _channel)
def test_the_answer_does_not_depend_on_channel_order(rgb, alpha):
    answers = {_is_achromatic(_mat([rgb[i] for i in p] + [alpha])) for p in _PERMS}
    assert len(answers) == 1, (rgb, answers)


@PROPS
@given(_unit_rgb(), st.floats(0.0, 1.0), st.floats(0.0, 1.0))
def test_alpha_is_not_read(rgb, a1, a2):
    assert _is_achromatic(_mat([*rgb, a1])) is _is_achromatic(_mat([*rgb, a2]))
    assert _is_achromatic(_mat([*rgb, a1])) is _is_achromatic(_mat(list(rgb)))


@PROPS
@given(st.floats(-1e300, 1e300))
def test_every_grey_is_achromatic(level):
    assert _is_achromatic(_mat([level, level, level, 1.0])) is True


@PROPS
@given(_unit_rgb())
def test_a_unit_colour_is_chromatic_exactly_when_its_spread_reaches_the_tolerance(rgb):
    expected = max(rgb) - min(rgb) < _ACHROMATIC_TOLERANCE
    assert _is_achromatic(_mat([*rgb, 1.0])) is expected


# ------------------------------------------------------------------ material-list invariants


@PROPS
@given(st.lists(_material, min_size=1, max_size=5), st.randoms(use_true_random=False))
def test_the_answer_does_not_depend_on_material_order(materials, rnd):
    shuffled = list(materials)
    rnd.shuffle(shuffled)
    assert is_geometry_only_glb(_glb({"materials": materials})) is is_geometry_only_glb(
        _glb({"materials": shuffled})
    )


@PROPS
@given(st.lists(_material, max_size=4), st.integers(0, 4))
def test_adding_a_chromatic_material_always_clears_the_flag(materials, at):
    red = _mat([0.9, 0.1, 0.1, 1.0])
    with_red = materials[:at] + [red] + materials[at:]
    assert is_geometry_only_glb(_glb({"materials": with_red})) is False


@PROPS
@given(st.lists(_material, min_size=1, max_size=4), st.floats(0.0, 1.0))
def test_adding_a_grey_material_never_changes_a_non_empty_answer(materials, level):
    before = is_geometry_only_glb(_glb({"materials": materials}))
    after = is_geometry_only_glb(_glb({"materials": [*materials, _mat([level] * 3 + [1.0])]}))
    assert after is before


# ------------------------------------------------------------------ container framing


@PROPS
@given(st.lists(_numeric_material, max_size=3), st.binary(max_size=32))
def test_a_trailing_bin_chunk_does_not_change_the_answer(materials, payload):
    glb = _glb({"materials": materials})
    payload += b"\x00" * ((4 - len(payload) % 4) % 4)
    with_bin = glb + struct.pack("<II", len(payload), 0x004E4942) + payload
    assert is_geometry_only_glb(with_bin) is is_geometry_only_glb(glb)
