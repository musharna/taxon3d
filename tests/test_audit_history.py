"""History audit: one regression test per bug this repository has already fixed once.

Each test names the commit (and the LESSONS.md line, where there is one) that fixed the bug,
feeds the function the input that used to break it, and compares the result with an exact value.
Every test also runs the valid path beside it (the positive control), so a test that passed only
because the function stopped working would fail.

Tests marked `xfail(strict=True)` are bugs that are still in the code: siblings of a fixed bug
that the fix did not reach. They fail today; when the bug is fixed they pass, and strict xfail
turns that into a failure so the marker is removed with the fix.

Nothing here reaches a network, a paid API, Blender, a GPU or a subprocess: every such call is
replaced by a stand-in that records what it was sent.
"""

from __future__ import annotations

import io
import json
import struct
import subprocess
from types import SimpleNamespace as NS

import numpy as np
import pytest

# --------------------------------------------------------------------------- shared stand-ins


def _glb(gltf: dict, bin_chunk: bytes | None = b"") -> bytes:
    """A binary glTF with `gltf` as its JSON chunk and, unless None, `bin_chunk` as its BIN."""
    raw = json.dumps(gltf, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 4)
    chunks = struct.pack("<II", len(raw), 0x4E4F534A) + raw
    if bin_chunk is not None:
        body = bin_chunk + b"\x00" * (-len(bin_chunk) % 4)
        chunks += struct.pack("<II", len(body), 0x004E4942) + body
    return b"glTF" + struct.pack("<II", 2, 12 + len(chunks)) + chunks


def _tool(name: str, payload) -> NS:
    """A forced-tool response with one tool_use block, as the Anthropic SDK returns it."""
    return NS(content=[NS(type="tool_use", name=name, input=payload)])


def _png(size=(4, 4), mode="RGB", color=(10, 200, 30), **save) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.new(mode, size, color).save(buf, "PNG", **save)
    return buf.getvalue()


# --------------------------------------------------------------------------- licensing


def test_normalize_license_is_a_fixpoint_9aba8d7():
    """9aba8d7 / LESSONS 2026-12-14 (a normalizer that is not a fixpoint): the Objaverse short
    code was matched before the label was cleaned, so 'by (Sketchfab, a-user)' came out 'BY' and
    only a second pass gave CC-BY-4.0, changing a backfilled row's gate answer on a re-run."""
    from app.licensing import normalize_license

    assert normalize_license("by (Sketchfab, a-user)") == "CC-BY-4.0"
    assert normalize_license("by_sa") == "CC-BY-SA-4.0"
    assert normalize_license("by\n(Sketchfab,\nsomeone)") == "CC-BY-4.0"
    # positive control: clean labels, and every result normalizes to itself
    assert normalize_license("CC BY 4.0") == "CC-BY-4.0"
    assert normalize_license(None) is None
    for raw in ("by (Sketchfab, a-user)", "by_sa", "CC BY 4.0", "cc0", "Public Domain"):
        once = normalize_license(raw)
        assert normalize_license(once) == once


def test_every_allowlisted_license_survives_the_gate_6146dcd():
    """6146dcd / LESSONS 2026-12-14 (an allowlist entry the normalizer cannot produce):
    normalizing uppercased, so the allowlisted 'ODbL-1.0' came back 'ODBL-1.0' and never
    passed `normalize_license(x) in REDISTRIBUTABLE_LICENSES`."""
    from app.licensing import REDISTRIBUTABLE_LICENSES, normalize_license

    assert normalize_license("odbl-1.0") == "ODbL-1.0"
    assert normalize_license("ODBL 1.0") == "ODbL-1.0"
    for lic in REDISTRIBUTABLE_LICENSES:
        assert normalize_license(lic) == lic
        assert normalize_license(lic.lower()) in REDISTRIBUTABLE_LICENSES
    # positive control: a label outside the allowlist is uppercased, not admitted
    assert normalize_license("Some-License 2") == "SOME-LICENSE-2"
    assert "SOME-LICENSE-2" not in REDISTRIBUTABLE_LICENSES


# --------------------------------------------------------------------------- secrets / admin


def test_redact_url_hides_the_password_sqlalchemy_reads_b0c11ec():
    """b0c11ec / LESSONS 2026-12-14 (a redaction narrower than the parser it shadows): an empty
    username or an Azure-style 'user@server' login printed the password in clear."""
    from sqlalchemy.engine import make_url

    from app.dbguard import redact_url

    for url in ("postgresql://:s3cret@h:5432/db", "postgresql://arena@srv:s3cret@h/db"):
        red = redact_url(url)
        assert "s3cret" not in red
        assert make_url(url).password == "s3cret"  # the oracle the regex must agree with
        assert make_url(red).password == "***"
    assert redact_url("postgresql://:s3cret@h:5432/db") == "postgresql://:***@h:5432/db"
    assert redact_url("postgresql://arena@srv:s3cret@h/db") == "postgresql://arena@srv:***@h/db"
    # positive control: the plain form, and a URL with no password left alone
    assert redact_url("postgresql://arena:s3cret@h/db") == "postgresql://arena:***@h/db"
    assert redact_url("sqlite:///tmp/x.db") == "sqlite:///tmp/x.db"


def test_a_non_ascii_admin_token_is_a_refusal_not_a_crash_3069944(monkeypatch):
    """3069944 / LESSONS 2026-12-14 (a constant-time compare that is not total):
    `hmac.compare_digest` raises TypeError on non-ASCII str, so one such character in the
    login form, header or cookie was a 500."""
    from app import config
    from app.routes import admin

    monkeypatch.setattr(config, "ADMIN_TOKEN", "test-token")
    with pytest.raises(admin.HTTPException) as e:
        admin._require_admin("tökén")
    assert (e.value.status_code, e.value.detail) == (401, "Invalid or missing admin token")
    admin._require_admin("test-token")  # positive control: no exception
    assert admin.is_admin_token("tést-token") is False
    assert admin.is_admin_token("\ud800") is False  # a lone surrogate, not encodable as-is
    assert admin.is_admin_token("") is False
    assert admin.is_admin_token(None) is False
    # positive control: the right token passes, and a non-ASCII secret compares too
    assert admin.is_admin_token("test-token") is True
    monkeypatch.setattr(config, "ADMIN_TOKEN", "clé-secrète")
    assert admin.is_admin_token("clé-secrète") is True


# --------------------------------------------------------------------------- VLM payloads


def test_forced_tool_input_names_the_missing_tool_55a5db7():
    """55a5db7 / LESSONS 2026-12-14 (a lookup that ends in StopIteration): a bare `next()` over
    the blocks raised a message-less StopIteration, and took another tool's block for this one."""
    from app.tool_payload import forced_tool_input

    with pytest.raises(ValueError) as e:
        forced_tool_input(NS(content=[NS(type="text", text="I refuse")]), "record_subject")
    assert str(e.value) == "no record_subject tool_use block in response"
    with pytest.raises(ValueError) as e:
        forced_tool_input(_tool("record_other", {"x": 1}), "record_subject")
    assert str(e.value) == "no record_subject tool_use block in response"
    # positive control: the named block is found after a decoy
    resp = NS(
        content=[
            NS(type="tool_use", name="record_other", input={"x": 1}),
            NS(type="tool_use", name="record_subject", input={"ok": True}),
        ]
    )
    assert forced_tool_input(resp, "record_subject") == {"ok": True}


def test_tool_input_refuses_a_truthy_non_object_6fe53be():
    """6fe53be / LESSONS 2026-12-08 (trusted payload shape, #194): `block.input or {}` let a
    truthy non-dict through to `.get()`, a bare AttributeError naming nothing."""
    from app.tool_payload import list_field, tool_input

    for bad, kind in ((True, "bool"), (3, "int"), ("x", "str"), ([1], "list")):
        with pytest.raises(ValueError) as e:
            tool_input(NS(input=bad), "record_x")
        assert str(e.value) == f"record_x: tool input is {kind}, not an object"
    with pytest.raises(ValueError) as e:
        list_field({"traits": "abc"}, "traits", "record_x")
    assert str(e.value) == "record_x: 'traits' is str, not an array"
    # positive control
    assert tool_input(NS(input={"a": 1}), "record_x") == {"a": 1}
    assert tool_input(NS(input=None), "record_x") == {}
    assert list_field({"traits": [1, 2]}, "traits", "record_x") == [1, 2]
    assert list_field({}, "traits", "record_x") == []


def _grade(**over):
    d = {
        "growth_form": "rosette",
        "background_ok": True,
        "view_matches_recipe": False,
        "fill_ok": True,
        "verdict": "good",
        "reasons": "fine",
    }
    d.update(over)
    return _tool("record_input_grade", d)


def test_a_grade_flag_must_be_a_json_boolean_d0412ab():
    """d0412ab / LESSONS 2026-12-10 (truthiness read as an answer): `bool()` turned the string
    "false" into a yes and a null into a no the grader never gave."""
    from app.input_grade import _parse_grade

    for bad, kind in (("false", "str"), ("no", "str"), (None, "NoneType"), (0, "int")):
        with pytest.raises(ValueError) as e:
            _parse_grade(_grade(fill_ok=bad))
        assert str(e.value) == f"record_input_grade: 'fill_ok' is {kind}, not a boolean"
    # positive control: real booleans come back as themselves, type and all
    got = _parse_grade(_grade())
    assert got == {
        "growth_form": "rosette",
        "background_ok": True,
        "view_matches_recipe": False,
        "fill_ok": True,
        "verdict": "good",
        "reasons": "fine",
    }
    assert type(got["view_matches_recipe"]) is bool


def test_a_trait_rationale_that_is_not_a_string_is_refused_0699673():
    """0699673 / LESSONS 2026-12-11 (a field passed through unchecked): a dict rationale reached
    TraitVerdict's NOT NULL text column and failed the insert with a binding error."""
    from app.traits import parse_traits

    rubric = [
        {"key": "leaf_shape", "trait_class": "organ_shape"},
        {"key": "leaf_margin", "trait_class": "organ_shape"},
    ]
    bad = _tool(
        "record_traits",
        {"traits": [{"trait_key": "leaf_shape", "verdict": "absent", "rationale": {"a": 1}}]},
    )
    with pytest.raises(ValueError) as e:
        parse_traits(bad, rubric)
    assert str(e.value) == "record_traits: rationale for 'leaf_shape' is dict, not a string"
    # positive control: a string and a null rationale parse (on two traits: parse_traits keeps
    # only the first verdict for a repeated trait_key, one per trait as uq_trait_verdict holds)
    ok = _tool(
        "record_traits",
        {
            "traits": [
                {"trait_key": "leaf_shape", "verdict": "absent", "rationale": "none seen"},
                {"trait_key": "leaf_margin", "verdict": "present_correct", "rationale": None},
                {"trait_key": "not_in_rubric", "verdict": "absent", "rationale": "x"},
            ]
        },
    )
    assert parse_traits(ok, rubric) == [
        {
            "trait_key": "leaf_shape",
            "trait_class": "organ_shape",
            "verdict": "absent",
            "rationale": "none seen",
        },
        {
            "trait_key": "leaf_margin",
            "trait_class": "organ_shape",
            "verdict": "present_correct",
            "rationale": "",
        },
    ]


def test_an_extracted_trait_with_no_expected_value_is_dropped_32080b0():
    """32080b0 / LESSONS 2026-12-10 (a screen that skipped one field): `expected` was passed on
    unread, so a list, number or missing value crashed the rubric build downstream."""
    from app.trait_sources import parse_extracted

    text = "Leaves are ovate with serrate margins."
    base = {"key": "leaf_shape", "trait_class": "organ_shape", "quote": "Leaves are ovate"}
    entries = [
        dict(base, key="k_list", expected=["ovate"]),
        dict(base, key="k_num", expected=3),
        dict(base, key="k_none"),
        dict(base, key="k_empty", expected=""),
        dict(base, key="k_good", expected="ovate"),
    ]
    got = parse_extracted(
        _tool("record_extracted_traits", {"traits": entries}),
        text,
        citation="doi:1",
        source_detail="doi:1",
    )
    # positive control: the one well-formed entry is kept, whole
    assert got == [
        {
            "key": "k_good",
            "trait_class": "organ_shape",
            "type": "categorical",
            "expected": "ovate",
            "visual": True,
            "citation": "doi:1",
            "source_detail": "doi:1",
            "quote": "Leaves are ovate",
        }
    ]


def test_the_literature_cap_counts_publications_read_549602d():
    """549602d / LESSONS 2026-12-10 (a cap cut before the filter): results were sliced to
    max_pubs before unusable ones were passed over, so each unusable one cost a reading."""
    from app.trait_sources import literature_grounded_traits

    pubs = [{"title": f"p{i}", "doi": f"d{i}"} for i in range(6)]
    texts = {"d0": "", "d1": None, "d2": "t2", "d3": "t3", "d4": "t4", "d5": "t5"}
    resolved, calls = [], []

    def resolve(pub):
        resolved.append(pub["doi"])
        return texts[pub["doi"]]

    class Client:
        class messages:  # noqa: N801
            @staticmethod
            def create(**kw):
                calls.append(kw["messages"][0]["content"])
                return NS(content=[])

    literature_grounded_traits(
        "Rosa", search_fn=lambda t: pubs, resolve_fn=resolve, llm_client=Client, max_pubs=2
    )
    # two unusable results do not use up the cap: the next two with text are read, then stop
    assert resolved == ["d0", "d1", "d2", "d3"]
    assert len(calls) == 2


def test_a_composition_call_with_no_verdict_fails_the_check_d805e73():
    """d805e73 / LESSONS 2026-12-09 (absence read as approval): `isolated` was
    `shows == "isolated_part"`, so a call with no verdict read as the whole organism."""
    from app import reference_qa

    sent = []

    def client_for(payload):
        def create(**kw):
            sent.append(kw["tool_choice"])
            return _tool("record_composition", payload)

        return NS(messages=NS(create=create))

    png = _png()
    for payload in ({}, {"shows": "maybe"}, {"shows": None, "note": "n"}):
        got = reference_qa.assess_composition(client_for(payload), png, taxon="T", common="t")
        assert got["isolated"] is True
    # positive control: only an explicit whole_organism passes
    got = reference_qa.assess_composition(
        client_for({"shows": "whole_organism", "note": "plant in soil"}), png, taxon="T", common="t"
    )
    assert got == {"isolated": False, "note": "plant in soil"}
    assert sent[-1] == {"type": "tool", "name": "record_composition"}


def test_a_qa_check_with_no_verdict_fails_the_photo_4158b8e():
    """4158b8e / LESSONS 2026-12-10 (absence read as approval): species, subject and independence
    were read through `.get("ok", True)` and composition through a bare `.get("isolated")`."""
    from app.reference_qa import qa_reference_image

    assert qa_reference_image(composition={}) == {
        "passed": False,
        "reasons": ["isolated part, not the whole organism (VLM composition)"],
    }
    assert qa_reference_image(species={"top": "X"})["passed"] is False
    assert qa_reference_image(subject={})["passed"] is False
    assert qa_reference_image(independence={})["passed"] is False
    # positive control: checks that say yes pass, and checks not run are not judged
    assert qa_reference_image(
        composition={"isolated": False},
        species={"ok": True},
        subject={"ok": True},
        independence={"ok": True},
    ) == {"passed": True, "reasons": []}
    assert qa_reference_image() == {"passed": True, "reasons": []}


# --------------------------------------------------------------------------- GLB readers


def test_triangle_count_reads_no_accessor_at_a_negative_index_6c61cfd():
    """6c61cfd / LESSONS 2026-12-10 (a range check with one bound): `idx < len(accessors)` let
    `"indices": -1` count the LAST accessor as this primitive's triangles, so check_lod waived
    its floor for a 100,000-triangle source it read as 30."""
    from app.mesh_lod import triangle_count

    gltf = {
        "accessors": [{"count": 36}, {"count": 300000}],
        "meshes": [{"primitives": [{"indices": -1, "attributes": {"POSITION": 0}}]}],
    }
    # the negative index names nothing, so the primitive falls back to its POSITION accessor
    assert triangle_count(_glb(gltf)) == 12
    gltf["meshes"][0]["primitives"][0]["attributes"]["POSITION"] = -2
    assert triangle_count(_glb(gltf)) == 0
    # positive control: a valid index is read
    gltf["meshes"][0]["primitives"][0]["indices"] = 1
    assert triangle_count(_glb(gltf)) == 100000


def test_every_glb_reader_refuses_a_malformed_json_chunk_by_name_d4fd0d4():
    """d4fd0d4 / LESSONS 2026-12-14 (a fix kept private to the module that crashed): four GLB
    readers kept indexing the JSON as the schema promised and crashed on the same documents
    #194 fixed in hero_points."""
    from app import mesh_compress, mesh_lod, texture_audit, texture_downscale

    bad = _glb({"meshes": [{"primitives": "nope"}], "images": {"a": 1}, "accessors": [1]})
    for reader in (
        mesh_compress.structural_signature,
        mesh_lod.triangle_count,
        texture_downscale.downscale_glb,
    ):
        # gltf_shape.MalformedGLB, a ValueError the public export already names the asset on
        with pytest.raises(ValueError) as e:
            reader(bad)
        assert type(e.value).__name__ == "MalformedGLB"
        assert str(e.value).startswith("malformed GLB: ")
    assert texture_audit.is_geometry_only_glb(bad) is False  # fails open, by design
    # positive control: a well-formed document is read
    good = _glb(
        {
            "accessors": [{"count": 3}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
        }
    )
    assert mesh_compress.structural_signature(good) == {
        "meshes": 1,
        "materials": 0,
        "textures": 0,
        "images": 0,
        "attributes": ("POSITION",),
    }
    assert mesh_lod.triangle_count(good) == 1
    assert texture_audit.is_geometry_only_glb(good) is True


def _points_glb(count: int, n_real: int = 3) -> bytes:
    pts = np.arange(n_real * 3, dtype=np.float32).tobytes()
    return _glb(
        {
            "accessors": [{"bufferView": 0, "componentType": 5126, "count": count, "type": "VEC3"}],
            "bufferViews": [{"buffer": 0, "byteLength": len(pts)}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "mode": 0}]}],
        },
        pts,
    )


def test_an_accessor_that_outruns_the_bin_chunk_is_malformed_1a8cc4e():
    """1a8cc4e / LESSONS 2026-12-10 (checked the type, not the range): a count too large for a
    C integer raised numpy's OverflowError, a smaller overrun a ValueError naming nothing."""
    from app import hero_points

    with pytest.raises(hero_points.MalformedGLB) as e:
        hero_points.points_arrays(_points_glb(2**62))
    assert str(e.value) == (
        f"malformed GLB: accessors[0] needs {2**62 * 12} bytes from byte 0 of a 36-byte BIN chunk"
    )
    with pytest.raises(hero_points.MalformedGLB) as e:
        hero_points.points_arrays(_points_glb(4))
    assert str(e.value) == (
        "malformed GLB: accessors[0] needs 48 bytes from byte 0 of a 36-byte BIN chunk"
    )
    # positive control: the count the chunk holds reads exactly
    got = hero_points.points_arrays(_points_glb(3))
    assert got.tolist() == [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]]


def _texture_glb(images, views, blob, buffers=None):
    gltf = {"images": images, "bufferViews": views}
    if buffers is not None:
        gltf["buffers"] = buffers
    return _glb(gltf, blob)


def test_downscale_skips_an_image_whose_index_names_no_view_920d591():
    """920d591 / LESSONS 2026-12-10 (a range check with one end): `-1` passed and named the last
    view, so an image was relabelled image/webp and counted resized while no bytes changed."""
    from app.texture_downscale import downscale_glb

    big = _png((32, 32))
    glb = _texture_glb(
        [{"bufferView": -1, "mimeType": "image/png"}, {"bufferView": 0, "mimeType": "image/png"}],
        [{"buffer": 0, "byteOffset": 0, "byteLength": len(big)}],
        big,
    )
    out, stats = downscale_glb(glb, max_dim=8)
    assert (stats["resized"], stats["skipped"]) == (1, 1)
    images = json.loads(out[20 : 20 + struct.unpack("<I", out[12:16])[0]])["images"]
    assert images == [
        {"bufferView": -1, "mimeType": "image/png"},  # untouched
        {"bufferView": 0, "mimeType": "image/webp"},  # positive control: rewritten
    ]
    for bad in (-1, -3, "0", 1.0, True, 99):
        glb = _texture_glb(
            [{"bufferView": bad}], [{"buffer": 0, "byteOffset": 0, "byteLength": len(big)}], big
        )
        assert downscale_glb(glb, max_dim=8) == (
            glb,
            {"resized": 0, "skipped": 1, "bytes_saved": 0},
        )


def _decode_view(glb: bytes, view_index: int):
    from PIL import Image

    jlen = struct.unpack("<I", glb[12:16])[0]
    gltf = json.loads(glb[20 : 20 + jlen])
    blob = glb[20 + jlen + 8 :]
    v = gltf["bufferViews"][view_index]
    return Image.open(io.BytesIO(blob[v["byteOffset"] : v["byteOffset"] + v["byteLength"]]))


def test_downscale_keeps_transparency_kept_in_a_trns_chunk_81d8ef8():
    """81d8ef8 / LESSONS 2026-12-10 (looked for in one of the places it is kept): RGBA was chosen
    by looking for an "A" band, so a palette PNG's tRNS alpha came back solid."""
    from PIL import Image

    from app.texture_downscale import downscale_glb

    pal = Image.new("P", (32, 32), 0)
    pal.putpalette([255, 0, 0, 0, 255, 0] + [0] * 762)
    buf = io.BytesIO()
    pal.save(buf, "PNG", transparency=0)  # index 0 (all pixels) fully see-through
    see_through = buf.getvalue()
    opaque = _png((32, 32))
    for src, mode, alpha in ((see_through, "RGBA", 0), (opaque, "RGB", None)):
        glb = _texture_glb([{"bufferView": 0}], [{"byteLength": len(src)}], src)
        out, stats = downscale_glb(glb, max_dim=8)
        assert stats["resized"] == 1
        im = _decode_view(out, 0)
        assert (im.size, im.mode) == ((8, 8), mode)
        if alpha is not None:
            assert im.getchannel("A").getextrema() == (alpha, alpha)


def test_downscale_bytes_saved_is_the_difference_in_file_size_9464c60():
    """9464c60 / LESSONS 2026-12-10 (one number read of three): bytes_saved left the JSON chunk
    and both chunk headers out of the new file's size, overstating every saving."""
    from app.texture_downscale import downscale_glb

    rng = np.random.default_rng(0)
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)).save(buf, "PNG")
    big = buf.getvalue()
    glb = _texture_glb([{"bufferView": 0}], [{"byteLength": len(big)}], big, [{"byteLength": 0}])
    out, stats = downscale_glb(glb, max_dim=8)
    assert stats == {"resized": 1, "skipped": 0, "bytes_saved": len(glb) - len(out)}
    assert stats["bytes_saved"] > 0


def test_downscale_leaves_a_view_in_another_buffer_alone_d24bad6():
    """d24bad6 / LESSONS 2026-12-12 (one buffer assumed of a format that allows many): a view in
    a side-file buffer was moved to a chunk offset and filled with the chunk's bytes."""
    from app.texture_downscale import downscale_glb

    big = _png((32, 32))
    views = [
        {"buffer": 0, "byteOffset": 0, "byteLength": len(big)},
        {"buffer": 1, "byteOffset": 0, "byteLength": 16},  # same offset, another file
    ]
    images = [{"bufferView": 0}, {"bufferView": 1}]
    glb = _texture_glb(images, views, big, [{"byteLength": len(big)}, {"uri": "side.bin"}])
    out, stats = downscale_glb(glb, max_dim=8)
    jlen = struct.unpack("<I", out[12:16])[0]
    gltf = json.loads(out[20 : 20 + jlen])
    assert (stats["resized"], stats["skipped"]) == (1, 1)
    assert gltf["bufferViews"][1] == {"buffer": 1, "byteOffset": 0, "byteLength": 16}
    assert gltf["buffers"][1] == {"uri": "side.bin"}
    # positive control: the chunk's own view was rewritten and the buffer resized to match
    assert gltf["bufferViews"][0]["byteOffset"] == 0
    assert gltf["buffers"][0]["byteLength"] == gltf["bufferViews"][0]["byteLength"]
    assert _decode_view(out, 0).size == (8, 8)


# --------------------------------------------------------------------------- subprocess / Blender


def test_run_bpy_raises_harness_error_when_blender_cannot_start_fc6ded8(monkeypatch, tmp_path):
    """fc6ded8 / LESSONS 2026-12-10 (a harness failure returned as a result): a command that
    could not be started came back as status "error", the shape of the model's own failure, and
    was handed back to the model to "repair" and recorded against its pass@1."""
    from app import commission

    calls = []

    def missing(cmd, **kw):
        calls.append(cmd)
        raise FileNotFoundError(2, "No such file or directory")

    monkeypatch.setattr(commission.subprocess, "run", missing)
    with pytest.raises(commission.HarnessError) as e:
        commission.run_bpy("pass", out_glb=tmp_path / "o.glb", sandbox_prefix=["heavy-run"])
    assert str(e.value) == (
        "cannot execute ['heavy-run', 'blender'] — [Errno 2] No such file or directory. "
        "The model's script never ran: this is OUR sandbox, not the model, so there is nothing "
        "to record."
    )
    assert calls[0][:3] == ["heavy-run", "blender", "--background"]

    # positive control: the model's own traceback is a result, not a harness error
    def model_failed(cmd, **kw):
        return subprocess.CompletedProcess(cmd, commission.EXIT_MODEL_ERROR, "", "Traceback: boom")

    monkeypatch.setattr(commission.subprocess, "run", model_failed)
    got = commission.run_bpy("raise SystemExit", out_glb=tmp_path / "o.glb")
    assert (got["status"], got["stderr"], got["glb_path"], got["mesh_stats"]) == (
        "script_error",
        "Traceback: boom",
        None,
        {},
    )


def test_is_valid_mesh_counts_only_triangle_meshes_d29f706(tmp_path):
    """d29f706 / LESSONS 2026-12-12 (a type assumed of every element): POINTS and LINES load as a
    PointCloud and a Path3D, which have no `.faces`, so is_valid_mesh raised AttributeError and
    run_batch filed it as a dispatch failure."""
    import trimesh

    from app.commission import is_valid_mesh

    pts = tmp_path / "pts.glb"
    pts.write_bytes(trimesh.PointCloud(np.eye(3)).export(file_type="glb"))
    assert is_valid_mesh(pts) == (False, {"meshes": 0, "vertices": 0, "faces": 0})
    both = tmp_path / "both.glb"
    scene = trimesh.Scene([trimesh.PointCloud(np.eye(3)), trimesh.creation.box()])
    both.write_bytes(scene.export(file_type="glb"))
    # positive control: the box beside the points is counted, and only the box
    assert is_valid_mesh(both) == (True, {"meshes": 1, "vertices": 8, "faces": 12})


# --------------------------------------------------------------------------- volumes and points


def _slices(d, names_values):
    import tifffile

    d.mkdir()
    for name, value in names_values:
        tifffile.imwrite(str(d / name), np.full((2, 2), value, dtype=np.uint8))


def test_slice_directory_reads_in_natural_name_order_fa539ea(tmp_path):
    """fa539ea / LESSONS 2026-12-10 (a branch no test entered): slices were sorted as text, so
    `s10.tif` came before `s2.tif` and every .tif before any .tiff, and `.TIF` was refused."""
    from app.volume_convert import _load_volume

    _slices(tmp_path / "v", [("s10.TIF", 10), ("s2.tif", 2), ("s1.tiff", 1), ("notes.txt", 0)])
    vol, spacing = _load_volume(str(tmp_path / "v"))
    assert [int(vol[i, 0, 0]) for i in range(vol.shape[0])] == [1, 2, 10]
    assert (vol.shape, vol.dtype, spacing) == ((3, 2, 2), np.float32, (1.0, 1.0, 1.0))


def test_a_nifti_that_is_not_a_3d_volume_is_refused_1779bd9(tmp_path):
    """1779bd9 / LESSONS 2026-12-10: a 2-D .nii went on to marching cubes as it was."""
    import nibabel as nib

    from app.volume_convert import VolumeConvertError, _load_volume

    flat = tmp_path / "flat.nii"
    nib.save(nib.Nifti1Image(np.zeros((4, 4), dtype=np.float32), np.eye(4)), str(flat))
    with pytest.raises(VolumeConvertError) as e:
        _load_volume(str(flat))
    assert str(e.value) == f"{flat}: expected a 3-D NIfTI volume, got shape (4, 4)"
    # positive control: a 3-D volume loads with its voxel spacing
    vol3 = tmp_path / "v.nii"
    nib.save(
        nib.Nifti1Image(np.ones((2, 3, 4), dtype=np.float32), np.diag([2, 3, 4, 1])), str(vol3)
    )
    arr, spacing = _load_volume(str(vol3))
    assert (arr.shape, spacing) == ((2, 3, 4), (2.0, 3.0, 4.0))


def _cube_volume(tmp_path):
    import tifffile

    vol = np.zeros((6, 6, 6), dtype=np.uint8)
    vol[2:4, 2:4, 2:4] = 200
    p = tmp_path / "cube.tif"
    tifffile.imwrite(str(p), vol)
    return str(p)


def test_a_scan_surface_faces_outward_e3057f8(tmp_path):
    """e3057f8 / LESSONS 2026-12-10 (a mesh checked only for having faces): triangles were wound
    the way scikit-image lists them, clockwise from outside, so the viewer drew the scan inside
    out. trimesh's signed volume is positive only for outward-facing winding."""
    import trimesh

    from app.volume_convert import volume_to_glb

    glb = volume_to_glb(_cube_volume(tmp_path), threshold=100.0)
    mesh = trimesh.load(io.BytesIO(glb), file_type="glb", force="mesh", process=False)
    assert mesh.volume > 0
    assert len(mesh.faces) > 0


def test_a_face_budget_below_one_is_refused_d83d6c0(tmp_path):
    """d83d6c0 + 19d273a / LESSONS 2026-12-10: a budget of 0 came back as the decimator's own
    ValueError, and a budget that left no faces as a GLB with no mesh in it."""
    from app.volume_convert import VolumeConvertError, volume_to_glb

    src = _cube_volume(tmp_path)
    for budget in (0, -5):
        with pytest.raises(VolumeConvertError) as e:
            volume_to_glb(src, threshold=100.0, max_faces=budget)
        assert str(e.value) == f"{src}: max_faces={budget} leaves no surface"
    # positive control: the default budget gives a real surface
    assert volume_to_glb(src, threshold=100.0)[:4] == b"glTF"


def test_a_records_npy_is_refused_by_its_shape_6ca39f7(tmp_path):
    """6ca39f7 / LESSONS 2026-12-13 (cast before the check): an (N,) array of x/y/z records
    raised numpy's TypeError instead of the PointsConvertError the docstring promises."""
    from app.points_convert import PointsConvertError, npy_to_glb

    rec = tmp_path / "rec.npy"
    np.save(rec, np.zeros(4, dtype=[("x", "f4"), ("y", "f4"), ("z", "f4")]))
    with pytest.raises(PointsConvertError) as e:
        npy_to_glb(str(rec))
    assert str(e.value) == f"{rec}: expected (N,3) array, got shape (4,)"
    # positive control
    ok = tmp_path / "ok.npy"
    np.save(ok, np.eye(3))
    assert npy_to_glb(str(ok))[:4] == b"glTF"


def _glb_attributes(glb: bytes) -> set[str]:
    jlen = struct.unpack("<I", glb[12:16])[0]
    gltf = json.loads(glb[20 : 20 + jlen])
    return {a for m in gltf["meshes"] for p in m["primitives"] for a in p["attributes"]}


def test_a_mesh_with_no_colour_gives_points_with_no_colour_8075f69(tmp_path):
    """8075f69 / LESSONS 2026-12-11 (a library default read as data): a mesh's colours came from
    trimesh's vertex_colors, which is its default grey (102,102,102) when the file has none."""
    import trimesh

    from app.points_convert import points_to_glb

    plain = tmp_path / "plain.ply"
    plain.write_bytes(trimesh.creation.box().export(file_type="ply"))
    assert _glb_attributes(points_to_glb(str(plain))) == {"POSITION"}
    # positive control: a mesh that does carry vertex colours keeps them
    box = trimesh.creation.box()
    box.visual.vertex_colors = np.tile([[200, 10, 10, 255]], (len(box.vertices), 1))
    coloured = tmp_path / "coloured.ply"
    coloured.write_bytes(box.export(file_type="ply"))
    assert _glb_attributes(points_to_glb(str(coloured))) == {"POSITION", "COLOR_0"}


# --------------------------------------------------------------------------- paid image APIs


def test_retry_after_is_ascii_digits_and_capped_c33bff5_ce2da6b(monkeypatch):
    """c33bff5 + ce2da6b / LESSONS 2026-12-10 (a stub that dropped what it was handed): "²"
    passed `str.isdigit()` and `float()` raised ValueError; "3600" held the request an hour on
    every retry, and a value past time.sleep's range raised OverflowError."""
    from app import image3d

    slept = []
    monkeypatch.setattr(image3d.time, "sleep", slept.append)

    def scripted(*codes_headers):
        queue = list(codes_headers)
        return lambda: NS(status_code=queue[0][0], headers=queue.pop(0)[1])

    got = image3d._send_with_retry(
        scripted(
            (429, {"Retry-After": "²"}),
            (429, {"Retry-After": "3600"}),
            (503, {"Retry-After": "9" * 400}),
            (429, {"Retry-After": "7"}),
            (200, {}),
        ),
        base_delay=2.0,
    )
    assert got.status_code == 200
    # "²" falls back to the backoff (2 * 2**0); the rest are capped at 60; "7" is honoured
    assert slept == [2.0, 60.0, 60.0, 7.0]


def test_a_failed_nvs_view_download_raises_1109d8f(monkeypatch):
    """1109d8f / LESSONS 2026-12-13 (a status read on every download but one): an expired view
    URL's 404 page was kept as a view image and cached for the paid multi-view recon."""
    import httpx

    from app import image3d

    monkeypatch.setattr(image3d.time, "sleep", lambda s: None)
    seen = []

    def handler(request):
        seen.append(str(request.url))
        if request.url.path == "/pred":
            return httpx.Response(
                200,
                json={
                    "status": "succeeded",
                    "output": ["https://x.test/gone.png", "https://x.test/ok.png"],
                },
            )
        if request.url.path == "/gone.png":
            return httpx.Response(404, content=b"<html>Not Found</html>")
        return httpx.Response(200, content=b"PNGDATA")

    t = image3d.NvsReplicateTransport(httpx.Client(transport=httpx.MockTransport(handler)))
    with pytest.raises(httpx.HTTPStatusError) as e:
        t.poll({"get_url": "https://x.test/pred"}, "k")
    assert e.value.response.status_code == 404

    # positive control: a prediction whose every view downloads returns the bytes
    def ok_handler(request):
        if request.url.path == "/pred":
            return httpx.Response(
                200, json={"status": "succeeded", "output": "https://x.test/ok.png"}
            )
        return httpx.Response(200, content=b"PNGDATA")

    t = image3d.NvsReplicateTransport(httpx.Client(transport=httpx.MockTransport(ok_handler)))
    assert t.poll({"get_url": "https://x.test/pred"}, "k") == ("succeeded", [b"PNGDATA"])


# --------------------------------------------------------------------------- boards (private DB)


@pytest.fixture
def mem_db(monkeypatch):
    """A private in-memory database (tests/_service_db.py) with the config the boards read
    pinned, so no other module's rows or environment move a number here."""
    from app import config, service
    from tests._service_db import close_db, new_db
    from tests._service_judge_fixtures import plain_config

    plain_config(monkeypatch)
    monkeypatch.setattr(config, "BT_BOOTSTRAP", 0)
    monkeypatch.setattr(config, "TRUST_THRESHOLD", 0.5)
    monkeypatch.setattr(config, "EXCLUDED_COHORTS", frozenset())
    monkeypatch.setattr(service, "mode_a_excluded_generator_ids", lambda d: set())
    monkeypatch.setattr(service, "_perceptual_cache", {})
    s = new_db()
    yield s
    close_db(s)


def _delete_generator(db, gid):
    from sqlalchemy import text

    from tests._service_db import fk_off

    db.commit()
    fk_off(db)
    db.execute(text("DELETE FROM generator WHERE id = :i"), {"i": gid})
    db.commit()


def test_a_judge_vote_on_a_deleted_generator_is_skipped_6d145e5(mem_db):
    """6d145e5 / LESSONS 2026-12-12 (an attribute read off a lookup that can miss):
    `.paradigm` was read straight off `db.get(Generator, ...)`, so an output whose generator row
    is gone raised AttributeError and took down every VLM-judge board for the scope."""
    from app import service
    from tests._service_db import cat, crit, gen, judge_vote, out, task

    db = mem_db
    t = task(db, cat(db, "plants"))
    g1, g2, g3 = gen(db, "g1"), gen(db, "g2"), gen(db, "g3")
    o1, o2, o3 = out(db, t, g1), out(db, t, g2), out(db, t, g3)
    c = crit(db)
    judge_vote(db, o3, o1, c, "a")  # side a will be gone
    judge_vote(db, o2, o3, c, "b")  # side b will be gone
    judge_vote(db, o1, o2, c, "a")  # positive control: a live pair
    ids = (g1.id, g2.id, g3.id)
    _delete_generator(db, ids[2])
    assert service._judge_matches_for_scope(db, c.id, "multi4") == [(ids[0], ids[1])]


def _tiered_world(db):
    from app.models import TaskDifficulty
    from tests._service_db import cat, crit, gen, out, task

    t = task(db, cat(db, "plants"))
    db.add(TaskDifficulty(task_id=t.id, tier="easy"))
    gs = [gen(db, f"g{i}") for i in range(3)]
    outs = [out(db, t, g) for g in gs]
    return t, gs, outs, crit(db)


def test_the_tier_ranking_skips_deleted_generators_and_self_matches_281e52b_beab371(mem_db):
    """281e52b + beab371 / LESSONS 2026-12-12: a judge vote whose generator row was gone read
    as paradigm None and was fitted (a TypeError sorting None beside a live paradigm), and a
    model beating itself reached the fit and its game count."""
    from app import service
    from tests._service_db import judge_vote, out

    db = mem_db
    t, (g0, g1, g2), (o0, o1, o2), c = _tiered_world(db)
    judge_vote(db, o0, o1, c, "a")  # positive control: a live pair
    judge_vote(db, o0, out(db, t, g0), c, "a")  # g0 against itself
    judge_vote(db, o2, o0, c, "a")  # g2 will be deleted
    _delete_generator(db, g2.id)
    tiers = service.tier_perceptual_ranking(db)
    easy = next(b for b in tiers if b["tier"] == "easy")
    assert easy["n_matches"] == 1
    assert [(r["generator"], r["n_games"], r["rank"]) for r in easy["rows"]] == [
        ("G0", 1, 1),
        ("G1", 1, 2),
    ]
    assert {r["generator"] for b in tiers for r in b["rows"]} == {"G0", "G1"}


def test_the_trend_skips_a_deleted_generator_not_a_null_paradigm_e8380cf_e8e6baf(mem_db):
    """e8380cf + e8e6baf / LESSONS 2026-12-12 (a missing row read as a real value; a sentinel
    real data can hold): a deleted generator read as paradigm "" and later as None, so its votes
    reached the sparkline while the fit skipped them, and then live NULL-paradigm generators'
    votes were dropped."""
    from app import service
    import datetime as dt

    from tests._service_db import T0, cat, crit, gen, out, task, vote

    from sqlalchemy import text

    from app.database import _ensure_columns

    db = mem_db
    # A healed database: `_ensure_columns` re-adds generator.paradigm without NOT NULL.
    db.execute(text("DROP INDEX ix_generator_paradigm"))
    db.execute(text("ALTER TABLE generator DROP COLUMN paradigm"))
    db.commit()
    _ensure_columns(db.get_bind())
    t = task(db, cat(db, "plants"))
    a, b = gen(db, "a"), gen(db, "b")
    untagged, gone = gen(db, "u", paradigm=""), gen(db, "gone", paradigm="")
    db.execute(text("UPDATE generator SET paradigm = NULL WHERE slug IN ('a', 'b')"))
    oa, ob, ou, og = out(db, t, a), out(db, t, b), out(db, t, untagged), out(db, t, gone)
    c = crit(db)
    for h, w in enumerate("aaba"):
        vote(db, oa, ob, c, w, created=T0 + dt.timedelta(hours=h))
    for h in range(4):
        vote(db, ou, og, c, "a", created=T0 + dt.timedelta(hours=h))
    ida, idb, idu = a.id, b.id, untagged.id
    _delete_generator(db, gone.id)
    series = service.generator_trend_series(db, c.id, n_buckets=2)
    # positive control: the live NULL-paradigm pair keeps its series; the deleted side's
    # votes are gone, so `u` has no games and no series at all
    assert series == {ida: [1.0, 0.5], idb: [0.0, 0.5]}  # buckets [0h,1.5h) and [1.5h,3h]
    assert idu not in series


def _bt_world(db):
    from tests._service_db import cat, crit, gen, out, task, vote, voter

    plants = cat(db, "plants")
    t = task(db, plants)
    a, b = gen(db, "alpha"), gen(db, "beta")
    oa, ob = out(db, t, a), out(db, t, b)
    c = crit(db)
    voter(db, "s1", trust=1.0)
    for w in ("a", "a", "b"):
        vote(db, oa, ob, c, w)
    db.commit()
    return plants, c, oa, ob


def test_the_verified_board_prints_whole_vote_counts_9f57eaf(mem_db):
    """9f57eaf / LESSONS 2026-12-09 (a type `==` cannot see): the fit tallies games as floats
    and the Verified board passed the tally on, printing "3.0" votes and "27.0 more votes"."""
    from app import service
    from app.models import User, VoterSession

    db = mem_db
    plants, c, oa, ob = _bt_world(db)
    user = User(hf_id="hf-1", username="u1")
    db.add(user)
    db.flush()
    db.get(VoterSession, "s1").user_id = user.id
    db.commit()
    rows = service._verified_leaderboard_rows_uncached(db, "overall", "all", category_ids=None)
    assert [str(r["n_games"]) for r in rows] == ["3", "3"]
    assert service.firm_status(rows[0]["n_games"])["label"] == "27 more votes → firm"


@pytest.mark.xfail(
    strict=True,
    reason="service.kingdom_leaderboard_rows passes the fit's float n_games through, so the "
    "live kingdom board prints '3.0' votes (sibling of 9f57eaf)",
)
def test_the_live_kingdom_board_prints_whole_vote_counts(mem_db):
    """Sibling of 9f57eaf, still open: service.py:785. `main._leaderboard_rows` calls this on
    a kingdom cache miss and whenever a `?category=` narrows a kingdom, and leaderboard.html
    prints `{{ r.n_games }}` as it comes: "3.0" in the Votes column and "27.0 more votes →
    firm" in Status, where the cached kingdom board prints 3 and 27."""
    from app import service

    db = mem_db
    plants, c, oa, ob = _bt_world(db)
    rows = service.kingdom_leaderboard_rows(db, "overall", {plants.id})
    assert [r["slug"] for r in rows] == ["alpha", "beta"]  # positive control: both rows
    assert [str(r["n_games"]) for r in rows] == ["3", "3"]
    assert service.firm_status(rows[0]["n_games"])["label"] == "27 more votes → firm"


@pytest.mark.xfail(
    strict=True,
    reason="service.kingdom_judge_leaderboard_rows passes the fit's float n_games through, so "
    "the live kingdom judge board prints '2.0' (sibling of 9f57eaf)",
)
def test_the_live_kingdom_judge_board_prints_whole_vote_counts(mem_db):
    """Sibling of 9f57eaf, still open: service.py:1348. `main._kingdom_judge_leaderboard_rows`
    falls back to it on a cache miss or a `?category=` within the kingdom, and
    _leaderboard_judge.html prints `{{ r.n_games }}` as it comes."""
    from app import service
    from tests._service_db import cat, crit, gen, judge_vote, out, task

    db = mem_db
    plants = cat(db, "plants")
    t = task(db, plants)
    a, b = gen(db, "alpha"), gen(db, "beta")
    oa, ob = out(db, t, a), out(db, t, b)
    c = crit(db)
    judge_vote(db, oa, ob, c, "a")
    judge_vote(db, ob, oa, c, "b")
    db.commit()
    rows = service.kingdom_judge_leaderboard_rows(db, "overall", "multi4", {plants.id})
    assert [r["generator"] for r in rows] == ["ALPHA", "BETA"]  # positive control
    assert [str(r["n_games"]) for r in rows] == ["2", "2"]


def test_all_kingdoms_composition_leaves_out_retired_tasks_26b3c01(mem_db):
    """26b3c01 / LESSONS 2026-12-09 (a filter only one scope applied): outputs were limited to
    active tasks only when a kingdom was chosen, so /dataset's all-kingdoms numbers counted
    retired tasks everywhere but the kingdom bar."""
    from app import dataset
    from tests._service_db import cat, gen, out, task

    db = mem_db
    plants = cat(db, "plants")
    live, retired = task(db, plants), task(db, plants, active=False)
    g = gen(db, "g")
    out(db, live, g, source="api:fal")
    out(db, retired, g, source="procedural:helios")
    db.commit()
    everything = dataset.dataset_composition(db, None)
    assert (everything["n_outputs"], everything["provenance_types"]) == (1, 1)
    assert sum(b["count"] for b in everything["by_kingdom"]) == 1
    # positive control: the plants view agrees with the all-kingdoms view
    assert dataset.dataset_composition(db, {plants.id})["n_outputs"] == 1


def test_a_models_section_links_only_to_a_board_that_exists_81a13e9():
    """81a13e9 / LESSONS 2026-12-13 (a link built by a looser rule than the route it points at):
    a generator with an unregistered paradigm got a "view the board" link that 404s."""
    from app import main, paradigms

    known = paradigms.PARADIGMS[0]
    cards = [
        {"paradigm": "not-a-registered-paradigm", "votes": 1},
        {"paradigm": known, "votes": 1},
        {"paradigm": None, "votes": 1},
    ]
    urls = {s["paradigm"]: s["board_url"] for s in main._model_sections(cards, show_all=True)}
    assert urls == {
        known: f"/leaderboard/{known}",  # positive control
        "not-a-registered-paradigm": None,
        None: None,
    }


# --------------------------------------------------------------------------- fail loud (#311)


def test_a_broken_open_clip_install_is_not_read_as_absent_0573aaa(monkeypatch):
    """0573aaa / LESSONS 2026-12-14 (a failure read as an empty value): `except Exception` read a
    broken install (torch's CUDA libraries failing to load) as "not installed", so callers
    skipped the species check."""
    import builtins

    from app import species_id

    real_import = builtins.__import__
    failure = {}

    def fake_import(name, *a, **kw):
        if name == "open_clip":
            raise failure["exc"]
        return real_import(name, *a, **kw)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    failure["exc"] = OSError("libcudart.so.12: cannot open shared object file")
    with pytest.raises(OSError) as e:
        species_id.available()
    assert str(e.value) == "libcudart.so.12: cannot open shared object file"
    # positive control: a real absence is False
    failure["exc"] = ImportError("No module named 'open_clip'")
    assert species_id.available() is False


def test_a_missing_static_asset_raises_bf85cde():
    """bf85cde / LESSONS 2026-12-14: a static file that did not exist rendered a bare URL that
    404'd in every visitor's browser while the page looked fine."""
    from app import web_common

    with pytest.raises(FileNotFoundError) as e:
        web_common._asset_url("/does/not/exist.js")
    # The error names the path it looked for (in its message: _asset_url builds the error
    # itself, since it also refuses a directory or a path outside app/static, not just a miss).
    assert str(e.value) == f"no static asset at {web_common._STATIC_DIR / 'does/not/exist.js'}"
    # positive control: a real file gets its mtime as the cache-busting version
    real = next(p for p in sorted(web_common._STATIC_DIR.rglob("*.css")))
    rel = real.relative_to(web_common._STATIC_DIR).as_posix()
    assert web_common._asset_url("/" + rel) == f"/static/{rel}?v={int(real.stat().st_mtime)}"


class _Store:
    """A storage backend whose `exists` and `read` answer as scripted."""

    def __init__(self, files: dict, broken=()):
        self.files, self.broken = files, set(broken)

    def exists(self, rel):
        return rel in self.files or rel in self.broken

    def read(self, rel):
        if rel in self.broken:
            raise PermissionError(f"403 Forbidden: {rel}")
        return self.files[rel]


def test_a_structure_sidecar_storage_cannot_read_raises_5df1edc():
    """5df1edc / LESSONS 2026-12-14: a storage 403 on a sidecar that IS there read as "no
    sidecar", and the output was scored against the seed record instead."""
    from app.structure_records import _sidecar_rel_path, load_sidecar

    rel = _sidecar_rel_path("o/rose.glb")
    with pytest.raises(PermissionError) as e:
        load_sidecar(_Store({}, broken={rel}), "o/rose.glb")
    assert str(e.value) == f"403 Forbidden: {rel}"
    # positive control: absent is None, present is the record verbatim
    assert load_sidecar(_Store({}), "o/rose.glb") is None
    rec = {"species": "rosa", "organs": []}
    assert load_sidecar(_Store({rel: json.dumps(rec).encode()}), "o/rose.glb") == rec


def test_a_provenance_record_that_does_not_parse_raises_e6bbbe7(monkeypatch, tmp_path):
    """e6bbbe7 / LESSONS 2026-12-14: a record that did not parse was skipped, reporting the photo
    as having no provenance record at all, and nothing named the file at fault."""
    from app import config, reference_provenance

    ref = tmp_path / "reference"
    ref.mkdir()
    monkeypatch.setattr(config, "ASSET_DIR", tmp_path)
    good = {
        "subject": "Rosa",
        "file": "rose_ref.jpg",
        "source": "commons",
        "author": "A",
        "attribution": "A, CC BY 4.0",
        "title": "Rose",
        "license": "CC BY 4.0",
    }
    good.update({k: "x" for k in reference_provenance._REQUIRED if k not in good})
    (ref / "rose_ref.json").write_text(json.dumps(good))
    # positive control: a valid record clears its file
    assert reference_provenance.cleared_reference_images() == {"rose_ref.jpg"}
    (ref / "tomato_ref.json").write_text('{"subject": "Sol')
    with pytest.raises(reference_provenance.ReferenceProvenanceError) as e:
        reference_provenance.cleared_reference_images()
    assert str(e.value).startswith(
        f"{ref / 'tomato_ref.json'}: provenance record is not valid JSON"
    )
    (ref / "tomato_ref.json").write_text("[1]")
    with pytest.raises(reference_provenance.ReferenceProvenanceError) as e:
        reference_provenance.cleared_reference_images()
    assert str(e.value) == f"{ref / 'tomato_ref.json'}: provenance record is a list, not an object"


def test_a_recon_input_sidecar_that_does_not_parse_raises_51a61c1(tmp_path):
    """51a61c1 / LESSONS 2026-12-14: an unreadable sidecar was skipped, dropping its photo from
    the recon-input exclusion set, which is the circular direction."""
    from app.reference_qa import recon_input_photo_ids

    url = "https://upload.wikimedia.org/wikipedia/commons/a/ab/Rosa_canina.jpg"
    (tmp_path / "rose_ref.json").write_text(json.dumps({"source_url": url}))
    assert recon_input_photo_ids(tmp_path) == {"wikimedia:Rosa_canina.jpg"}  # positive control
    (tmp_path / "tomato_ref.json").write_text("not json")
    with pytest.raises(ValueError) as e:
        recon_input_photo_ids(tmp_path)
    assert str(e.value).startswith(
        f"{tmp_path / 'tomato_ref.json'}: recon-input sidecar is not valid JSON ("
    )
    (tmp_path / "tomato_ref.json").write_text('"a string"')
    with pytest.raises(ValueError) as e:
        recon_input_photo_ids(tmp_path)
    assert (
        str(e.value)
        == f"{tmp_path / 'tomato_ref.json'}: recon-input sidecar is a str, not an object"
    )


def test_an_unparseable_untextured_flag_is_that_outputs_failure_5e34b72_7befb13(caplog):
    """5e34b72 + 7befb13 / LESSONS 2026-12-14 (a fail-loud raise placed inside a pass over every
    row): an unparseable meta_json first read as "not flagged" (a grey blob stayed in the vote
    pool), then raised inside passes over every output and 500'd every Mode-A leaderboard."""
    from app import sourcing

    bad = NS(id=7, meta_json='{"untextured": tr')
    with pytest.raises(sourcing.UnreadableOutputMeta) as e:
        sourcing.is_untextured_output(bad)
    assert str(e.value).startswith("output 7: meta_json is not valid JSON (")
    with caplog.at_level("ERROR", logger="app.sourcing"):
        assert sourcing.untextured_flag(bad) is None
    assert [r.levelname for r in caplog.records] == ["ERROR"]
    # positive control: readable rows answer both ways
    assert sourcing.untextured_flag(NS(id=8, meta_json='{"untextured": true}')) is True
    assert sourcing.untextured_flag(NS(id=9, meta_json="{}")) is False
    assert sourcing.untextured_flag(NS(id=10, meta_json="")) is False


@pytest.mark.parametrize(
    ("raw", "kind"), [("null", "NoneType"), ("[1]", "list"), ('"x"', "str"), ("3", "int")]
)
def test_a_non_object_untextured_meta_is_that_outputs_failure(raw, kind, caplog):
    """276581c: app/sourcing.py called `meta.get(...)` on whatever `json.loads` returned, and
    `untextured_flag` catches only `UnreadableOutputMeta`, so an output whose meta_json was the
    JSON text "null" (or any non-object) raised a bare AttributeError, naming no output, out of
    every pass that calls it: the vote pool, the Mode-A exclusion set behind every leaderboard,
    the completeness work list, the admissibility pool. A non-object is now the same unreadable
    row as unparseable text: logged at ERROR naming the output, and left out (None)."""
    from app import sourcing

    with caplog.at_level("ERROR", logger="app.sourcing"):
        assert sourcing.untextured_flag(NS(id=7, meta_json=raw)) is None
    assert [r.getMessage() for r in caplog.records] == [
        f"output 7: meta_json is a {kind}, not an object; "
        "left out of this pass until the row is repaired"
    ]
    # positive control: an object answers both ways, with nothing logged
    caplog.clear()
    assert sourcing.untextured_flag(NS(id=8, meta_json='{"untextured": true}')) is True
    assert sourcing.untextured_flag(NS(id=9, meta_json='{"untextured": false}')) is False
    assert caplog.records == []


def test_a_corrupt_dedup_row_raises_naming_it_3a37ddb_294b0fc(mem_db, monkeypatch, tmp_path):
    """3a37ddb + 294b0fc / LESSONS 2026-12-14: an existing output whose meta_json did not parse
    was skipped, so the same bytes were stored and registered a second time; a NULL or
    non-object one escaped as a bare TypeError/AttributeError naming no output."""
    import trimesh

    from app import config, ingest
    from app.models import ModelOutput
    from tests._service_db import cat, task

    monkeypatch.setattr(config, "ASSET_DIR", tmp_path)
    db = mem_db
    t = task(db, cat(db, "plants"))
    data = trimesh.creation.box().export(file_type="glb")

    def register():
        return ingest.register_output(db, t.id, "g-dedup", data, ext="glb", paradigm="text_native")

    first, created = register()
    db.commit()
    again, created_again = register()  # positive control: the same bytes dedup
    assert (created, created_again, again.id) == (True, False, first.id)
    digest = ingest.sha256(data)
    for raw, says in (
        ("null", "meta_json is a NoneType, not an object"),
        ('{"sha256": "trunc', "meta_json is not valid JSON"),
    ):
        first.meta_json = raw
        db.commit()
        with pytest.raises(ValueError) as e:
            register()
        assert str(e.value).startswith(f"output {first.id}: {says}")
        assert f"(sha256 {digest})" in str(e.value)
        db.rollback()
        assert db.query(ModelOutput).filter_by(task_id=t.id).count() == 1


def test_a_recon_card_with_no_metrics_block_is_an_error_b047c92(mem_db, monkeypatch):
    """b047c92 / LESSONS 2026-12-14: `card.get("metrics") or {}` stored a scorer error body as
    an `ok` row, counted as scored, its null pins offered as the task's confounds."""
    from app import recon_service
    from tests._service_db import cat, gen, out, task

    db = mem_db
    o = out(db, task(db, cat(db, "plants")), gen(db, "g"))
    monkeypatch.setattr(recon_service, "get_storage", lambda: NS(read=lambda rel: b"glb"))
    m = recon_service.score_and_store(db, o, scorer=lambda glb, slug: {"error": "boom"})
    assert (m.status, m.detail) == ("error", "scorer card has no metrics block (keys: ['error'])")
    # positive control
    card = {"metrics": {"chamfer": 0.25, "fscore_at_tau": 0.5, "params": {"tau": 0.1}}}
    m = recon_service.score_and_store(db, o, scorer=lambda glb, slug: card)
    assert (m.status, m.detail, m.chamfer, m.fscore, m.tau) == ("ok", "", 0.25, 0.5, 0.1)


def test_a_structure_card_with_no_fidelity_and_no_note_is_an_error_3407f61_0dda2ab(
    mem_db, monkeypatch
):
    """3407f61 + 0dda2ab / LESSONS 2026-12-14: a card with neither fidelity nor note (an error
    body) was stored as an honest `no_reference` and showed "—"; and an organ record that
    could not be resolved raised out of the batch and aborted rescore_all."""
    from app import structure_service
    from tests._service_db import cat, gen, out, task

    db = mem_db
    o = out(db, task(db, cat(db, "plants")), gen(db, "g"), source="procedural:helios")
    monkeypatch.setattr(structure_service, "resolve_record", lambda db, o: ({"species": "x"}, "x"))
    m = structure_service.score_and_store(db, o, scorer=lambda rec: {"detail": "oops"})
    assert (m.status, m.detail, m.botanical_fidelity) == (
        "error",
        "structure scorer card has neither botanical_fidelity nor a note (keys: ['detail'])",
        None,
    )

    def unresolvable(db, o):
        raise ValueError("sidecar unreadable")

    monkeypatch.setattr(structure_service, "resolve_record", unresolvable)
    m = structure_service.score_and_store(db, o, scorer=lambda rec: {})
    assert (m.status, m.detail) == ("error", f"output {o.id}: sidecar unreadable")
    # positive control: a null fidelity WITH a note is the honest N/A
    monkeypatch.setattr(structure_service, "resolve_record", lambda db, o: ({"species": "x"}, "x"))
    m = structure_service.score_and_store(
        db, o, scorer=lambda rec: {"botanical_fidelity": None, "note": "no reference"}
    )
    assert (m.status, m.note, m.detail) == ("no_reference", "no reference", "")


def test_a_revise_round_that_fails_on_our_side_records_nothing_e781606(mem_db, tmp_path):
    """e781606: a failed render, vision dispatch or HarnessError in a revise round stored the
    one-shot mesh as the model's agentic result and burned the pair (a re-run said
    skipped_exists)."""
    from app import agentic
    from app.models import ModelOutput
    from tests._service_db import cat, task

    db = mem_db
    t = task(db, cat(db, "plants"))
    db.commit()

    def run_fn(script, out_glb):
        open(out_glb, "wb").write(b"glTF-mesh")
        return {"status": "ok", "glb_path": out_glb, "mesh_stats": {"vertices": 8}}

    def broken_render(path):
        raise RuntimeError("renderer crashed")

    kw = dict(
        model_id="m/x",
        task_id=t.id,
        species="Rosa",
        common="rose",
        complete_fn=lambda p: "```python\npass\n```",
        vision_fn=lambda p, png: "```python\npass\n```",
        run_fn=run_fn,
        asset_dir=tmp_path,
        n_iters=2,
    )
    with pytest.raises(RuntimeError) as e:
        agentic.agentic_generate(db, render_fn=broken_render, **kw)
    assert str(e.value) == "renderer crashed"
    assert db.query(ModelOutput).filter_by(task_id=t.id).count() == 0
    # positive control: the pair was not burned, and a working round records one output
    got = agentic.agentic_generate(db, render_fn=lambda p: b"png", **kw)
    assert got["status"] != "skipped_exists"
    assert db.query(ModelOutput).filter_by(task_id=t.id).count() == 1


def test_a_session_cannot_reserve_past_its_pending_cap_8267fdb(mem_db):
    """8267fdb / LESSONS 2026-12-14 (a cap checked, then acted on after an await): the pending
    cap counted rows, awaited the upload and inserted later, so a burst from one session all
    read the same stale count. The slot is now claimed by one INSERT ... SELECT."""
    from app import submissions
    from app.models import Submission
    from tests._service_db import cat, task

    db = mem_db
    t = task(db, cat(db, "plants"))
    db.commit()
    slots = [submissions.reserve_slot(db, "sess-a", t.id, cap=2) for _ in range(3)]
    assert slots[2] is None
    assert all(isinstance(s, int) for s in slots[:2]) and slots[0] != slots[1]
    # positive control: another session has its own cap, and a released slot is free again
    assert isinstance(submissions.reserve_slot(db, "sess-b", t.id, cap=2), int)
    submissions.release_slot(db, slots[0])
    assert isinstance(submissions.reserve_slot(db, "sess-a", t.id, cap=2), int)
    assert db.query(Submission).filter_by(session_id="sess-a").count() == 2


def test_submitter_meta_cannot_restate_server_provenance_2dfd2a0(mem_db, monkeypatch, tmp_path):
    """2dfd2a0 / LESSONS 2026-12-14: submitter `meta` overwrote the server's own provenance keys
    (sha256, geometry stats) that the moderator reads, and a non-object `meta` was a 500 after
    the upload was stored."""
    import trimesh
    from fastapi import HTTPException

    from app import config, ingest, submissions
    from app.routes.research import _parse_meta
    from tests._service_db import cat, task

    monkeypatch.setattr(config, "ASSET_DIR", tmp_path)
    db = mem_db
    t = task(db, cat(db, "plants"))
    data = trimesh.creation.box().export(file_type="glb")
    sub = submissions.create_submission(
        db,
        t.id,
        "community-x",
        data,
        meta={"sha256": "forged", "submitted": False, "vertices": 1, "note": "mine"},
    )
    assert json.loads(sub.meta_json) == {
        "note": "mine",
        "sha256": ingest.sha256(data),
        "submitted": True,
        "kind": "mesh",
        "vertices": 8,
        "meshes": 1,
    }
    for raw in ("[1]", '"x"', "3"):
        with pytest.raises(HTTPException) as e:
            _parse_meta(raw)
        assert (e.value.status_code, e.value.detail) == (400, "meta must be a JSON object")
    # positive control
    assert _parse_meta('{"a": 1}') == {"a": 1}
    assert _parse_meta("") == {} and _parse_meta("null") == {}


def test_the_input_subject_flag_reason_fits_its_column_00c1df6(mem_db, monkeypatch):
    """00c1df6 / LESSONS 2026-12-13 (a column width only one engine enforces): the flag's reason
    was "input subject reads as '…', not claimed '…'" in a VARCHAR(32) that SQLite ignores and
    Postgres refuses, so `verify_input_subjects.py --apply` died on its first mismatch."""
    from app import input_verify
    from app.models import OutputFlag
    from tests._service_db import cat, gen, out, task

    db = mem_db
    monkeypatch.setattr(
        input_verify,
        "verify_input_subject",
        lambda bundle, png, **kw: {"ok": False, "top": "Zea mays", "prob": 0.9},
    )
    t = task(db, cat(db, "plants"))
    o = out(db, t, gen(db, "g"), meta_json='{"input_image": "reference/a.jpg"}')
    triage = input_verify.scan_and_flag(
        db, bundle=None, resolve_png=lambda r: b"png", taxon_of=lambda o: "Rosa", apply=True
    )
    # positive control: what the photo reads as is in the triage list, not the flag
    assert [(r["output_id"], r["reads_as"]) for r in triage] == [(o.id, "Zea mays")]
    width = OutputFlag.__table__.c.reason.type.length
    reasons = [f.reason for f in db.query(OutputFlag).filter_by(output_id=o.id)]
    assert (width, reasons) == (32, ["input_subject_mismatch"])
    assert all(len(r) <= width for r in reasons)


def test_reference_images_survive_a_non_object_meta(mem_db, monkeypatch):
    """ef4b5d2: app/service.py's reference_images_for_task read
    `(json.loads(...) or {}).get("input_image")` inside `except (ValueError, TypeError)`, so an
    output whose meta_json was "[1]" raised AttributeError on every ballot of an
    input-reference-exempt task, though the comment above it says a malformed meta row "must
    not crash it". A non-object row is now skipped like an unparseable one."""
    from app import config, reference_provenance, service
    from tests._service_db import cat, gen, out, task

    db = mem_db
    t = task(db, cat(db, "plants"), title="Hordeum vulgare — mri")
    slug = service._gallery_slug(t.title)
    monkeypatch.setattr(config, "INPUT_REFERENCE_EXEMPT_SLUGS", frozenset({slug}))
    monkeypatch.setattr(service, "get_storage", lambda: NS(url_for=lambda p: "/u/" + p))
    monkeypatch.setattr(reference_provenance, "cleared_reference_images", lambda: {"a.jpg"})
    monkeypatch.setattr(service, "_gallery_manifest", lambda s: ())
    g = gen(db, "g")
    out(db, t, g, meta_json='{"input_image": "reference/a.jpg"}')
    out(db, t, g, meta_json="{bad")
    want = [{"url": "/u/reference/a.jpg", "credit": "reconstruction input photo"}]
    assert service.reference_images_for_task(db, t) == want  # positive control
    out(db, t, g, meta_json="[1]")
    out(db, t, g, meta_json="null")
    out(db, t, g, meta_json="5")
    assert service.reference_images_for_task(db, t) == want


# --------------------------------------------------------------------------- still open (xfail)
#
# Each test below reproduces a bug that is in the code today: the same class as a fix recorded
# above, in a function the fix did not reach. Each one also runs the valid path, which passes.


@pytest.mark.xfail(
    strict=True,
    reason="scope.parse_scope reads is_plant with bool(), so the string 'false' is a yes "
    "(sibling of d0412ab)",
)
def test_scope_is_plant_must_be_a_json_boolean():
    """Sibling of d0412ab (LESSONS 2026-12-10, truthiness read as an answer), still open:
    app/scope.py:150 returns `bool(data.get("is_plant", True))`, so a record_scope call that
    sends `"is_plant": "false"` (the VLM saying the model is a junk blob) comes back
    is_plant=True, and `is_assessable` then judges the blob's traits as a plant's.
    scripts/scope_judge.py:80 stores the same `bool()`."""
    from app.scope import is_assessable, parse_scope

    # positive control: a real JSON false is a non-plant, and nothing is assessable on it
    ok = _tool("record_scope", {"is_plant": False, "visible_parts": ["fruit"], "rationale": "r"})
    assert parse_scope(ok) == {"is_plant": False, "visible_parts": ["fruit"], "rationale": "r"}
    assert is_assessable(parse_scope(ok), {"trait_class": "presence"}) is False
    # the bug: the string "false" must be refused by name, not read as a yes
    bad = _tool("record_scope", {"is_plant": "false", "visible_parts": [], "rationale": "r"})
    with pytest.raises(ValueError) as e:
        parse_scope(bad)
    assert "is_plant" in str(e.value)


@pytest.mark.xfail(
    strict=True,
    reason="judge.parse_verdict passes a non-string rationale through to JudgeVote's insert "
    "(sibling of 0699673)",
)
def test_a_judge_rationale_that_is_not_a_string_is_refused():
    """Sibling of 0699673 (LESSONS 2026-12-11, a field passed through unchecked), still open:
    app/judge.py:97 returns `data.get("rationale", "")` as sent, so a dict or list rationale
    reaches the JudgeVote insert and fails with a driver binding error that names no tool or
    field, after the paid call. traits.parse_traits refuses it by name."""
    from app.judge import parse_verdict

    good = _tool("record_verdict", {"winner": "a", "rationale": "A has leaves"})
    assert parse_verdict(good) == ("a", "A has leaves")  # positive control
    with pytest.raises(ValueError) as e:
        parse_verdict(_tool("record_verdict", {"winner": "a", "rationale": {"why": "x"}}))
    assert "rationale" in str(e.value)


@pytest.mark.xfail(
    strict=True,
    reason="scope.parse_scope passes a non-string rationale through to ModelScope's insert "
    "(sibling of 0699673)",
)
def test_a_scope_rationale_that_is_not_a_string_is_refused():
    """Sibling of 0699673, still open: app/scope.py:152 returns `data.get("rationale", "")` as
    sent, so a list rationale fails the ModelScope insert with a binding error naming nothing."""
    from app.scope import parse_scope

    good = _tool("record_scope", {"is_plant": True, "visible_parts": [], "rationale": "fine"})
    assert parse_scope(good)["rationale"] == "fine"  # positive control
    with pytest.raises(ValueError) as e:
        parse_scope(_tool("record_scope", {"is_plant": True, "rationale": ["a", "b"]}))
    assert "rationale" in str(e.value)


@pytest.mark.xfail(
    strict=True,
    reason="routes/vote._arena_lod_url calls .get on a non-object meta_json and crashes the "
    "ballot its docstring says falls back to the full mesh (sibling of 294b0fc)",
)
@pytest.mark.parametrize("raw", ["[1]", "true", '"lod"'])
def test_the_ballot_lod_url_survives_a_non_object_meta(raw):
    """Sibling of 294b0fc / 6fe53be (`x or {}` on a truthy non-dict), still open:
    app/routes/vote.py:78 is `json.loads(...) or {}` and catches only ValueError/TypeError, so a
    meta_json of "[1]", "true" or '"lod"' raises AttributeError on `meta.get("lod")` and 500s
    the ballot. Its docstring promises None (fetch the full mesh) for an unreadable flag."""
    from app.routes.vote import _arena_lod_url

    assert _arena_lod_url(NS(id=7, asset_format="glb", meta_json='{"lod": true}')) == (
        "/media/o/7.lod.glb"
    )
    assert _arena_lod_url(NS(id=7, asset_format="glb", meta_json="{bad")) is None
    assert _arena_lod_url(NS(id=7, asset_format="glb", meta_json=raw)) is None


@pytest.mark.xfail(
    strict=True,
    reason="spotlight.build_spotlight json.loads every output's meta_json unguarded, so one "
    "corrupt row 500s the whole /spotlight page (sibling of febf51d)",
)
def test_one_corrupt_row_does_not_take_down_the_spotlight(mem_db, monkeypatch):
    """Sibling of febf51d / LESSONS 2026-12-14 (a fail-loud raise placed inside a pass over every
    row), still open: app/spotlight.py:201 parses each output's meta_json with no guard while
    building one page of many models, so a single unparseable row raises a bare JSONDecodeError
    that names no output and the page is a 500."""
    from app import spotlight
    from tests._service_db import cat, gen, out, task

    db = mem_db
    monkeypatch.setattr(spotlight, "get_storage", lambda: NS(url_for=lambda p: "/u/" + p))
    spot = spotlight.SPOTLIGHTS[0]
    t = task(db, cat(db, "plants"), title=spot["task_title"])
    g = gen(db, "g")
    good = out(db, t, g, meta_json='{"render": "mesh"}')
    assert [m["id"] for m in spotlight.build_spotlight(db, spot["slug"])["models"]] == [good.id]
    out(db, t, g, meta_json="{bad")
    assert good.id in [m["id"] for m in spotlight.build_spotlight(db, spot["slug"])["models"]]


@pytest.mark.xfail(
    strict=True,
    reason="input_verify.scan_and_flag aborts the whole scan (and its --apply flags) on one "
    "unparseable meta_json (sibling of febf51d)",
)
def test_one_corrupt_row_does_not_abort_the_input_subject_scan(mem_db, monkeypatch):
    """Sibling of febf51d / 0dda2ab (a batch pass records the bad row and goes on), still open:
    app/input_verify.py:59 parses every visible output's meta_json unguarded, so one corrupt
    row raises out of the scan; with --apply, the flags already found are never committed."""
    from app import input_verify
    from tests._service_db import cat, gen, out, task

    db = mem_db
    monkeypatch.setattr(
        input_verify,
        "verify_input_subject",
        lambda bundle, png, **kw: {"ok": False, "top": "Zea mays", "prob": 0.9},
    )
    t = task(db, cat(db, "plants"))
    g = gen(db, "g")
    mismatch = out(db, t, g, meta_json='{"input_image": "reference/a.jpg"}')
    kw = dict(bundle=None, resolve_png=lambda r: b"png", taxon_of=lambda o: "Rosa", apply=False)
    want = [
        {
            "output_id": mismatch.id,
            "input_image": "reference/a.jpg",
            "claimed": "Rosa",
            "reads_as": "Zea mays",
            "prob": 0.9,
        }
    ]
    assert input_verify.scan_and_flag(db, **kw) == want  # positive control
    out(db, t, g, meta_json="{bad")
    assert input_verify.scan_and_flag(db, **kw) == want


def _vote_on_a_deleted_generator(db):
    from tests._service_db import cat, crit, gen, out, task, vote

    t = task(db, cat(db, "plants"))
    c = crit(db)
    g1, g2, g3 = gen(db, "g1"), gen(db, "g2"), gen(db, "g3")
    o1, o2, o3 = out(db, t, g1), out(db, t, g2), out(db, t, g3)
    vote(db, o1, o2, c, "a")
    vote(db, o1, o3, c, "a", session="s2")
    db.commit()
    gone = g3.id
    return t, (o1, o2), gone


@pytest.mark.xfail(
    strict=True,
    reason="dataset.build_preference_records reads .slug off db.get(Generator) with no None "
    "check, so /api/export.json 500s on one vote whose generator is gone (sibling of 6d145e5)",
)
def test_the_public_preference_export_skips_a_vote_on_a_deleted_generator(mem_db):
    """Sibling of 6d145e5 (LESSONS 2026-12-12, an attribute read off a lookup that can miss),
    still open: app/dataset.py:79-80 is `db.get(Generator, out_a.generator_id).slug`, and lines
    68-70 read `.hidden_at` off outputs that may be gone, so one dangling vote raises
    AttributeError out of the public /api/export.json route. Every board skips that vote."""
    from app import dataset

    db = mem_db
    _t, _outs, gone = _vote_on_a_deleted_generator(db)
    before = dataset.build_preference_records(db)
    assert before["n_votes"] == 2  # positive control, before the generator row goes
    _delete_generator(db, gone)
    after = dataset.build_preference_records(db)
    assert [(r["generator_a"], r["generator_b"]) for r in after["votes"]] == [("g1", "g2")]


@pytest.mark.xfail(
    strict=True,
    reason="scripts/export_hf_dataset._side reads .slug off db.get(Generator) with no None "
    "check, so the HF build dies on one vote whose generator is gone (sibling of 6d145e5)",
)
def test_the_hf_preference_table_skips_a_vote_on_a_deleted_generator(mem_db):
    """Sibling of 6d145e5, still open: scripts/export_hf_dataset.py:374 is
    `db.get(Generator, o.generator_id).slug`, so the dataset build raises AttributeError on a
    published vote whose far side's generator row is gone, where the boards skip it."""
    from app.public_export import IncludeSet
    from scripts import export_hf_dataset as hf

    db = mem_db
    t, (o1, o2), gone = _vote_on_a_deleted_generator(db)

    def include():
        inc = IncludeSet()
        inc.output_ids, inc.task_ids = {o1.id, o2.id}, {t.id}
        return inc

    assert len(hf.build_tables(db, include())["preferences"]) == 2  # positive control
    _delete_generator(db, gone)
    assert len(hf.build_tables(db, include())["preferences"]) == 1


@pytest.mark.xfail(
    strict=True,
    reason="scripts/flag_untextured overwrites an unparseable meta_json with "
    "{'untextured': true}, erasing the row's sha256 and input_image (sibling of 3a37ddb)",
)
def test_flag_untextured_never_overwrites_a_meta_it_cannot_read(mem_db, monkeypatch):
    """Sibling of 3a37ddb (LESSONS 2026-12-14, a failure read as an empty value), still open:
    scripts/flag_untextured.py:51-54 reads an unparseable meta_json as {} and then writes
    `{"untextured": true}` over it, so the provenance in the row (the sha256 ingest's dedup
    reads, the input_image) is destroyed by a flagging pass; a "null" row aborts the run."""
    from app.models import ModelOutput
    from scripts import flag_untextured as fu
    from tests._service_db import cat, gen, out, task

    db = mem_db
    t = task(db, cat(db, "plants"))
    g = gen(db, "g")
    clean = out(db, t, g, meta_json='{"sha256": "abc"}')
    corrupt = out(db, t, g, meta_json='{"sha256": "abc", "input_image": "reference/x.jpg"')
    db.commit()
    grey = _glb({"meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}]}, None)
    monkeypatch.setattr(fu, "SessionLocal", lambda: db)
    monkeypatch.setattr(fu, "get_storage", lambda: NS(read=lambda p: grey))
    monkeypatch.setattr(db, "close", lambda: None)
    monkeypatch.setattr("sys.argv", ["flag_untextured.py"])
    fu.main()
    # positive control: a readable row gains the flag and keeps its provenance
    assert json.loads(db.get(ModelOutput, clean.id).meta_json) == {
        "sha256": "abc",
        "untextured": True,
    }
    assert db.get(ModelOutput, corrupt.id).meta_json == (
        '{"sha256": "abc", "input_image": "reference/x.jpg"'
    )


@pytest.mark.xfail(
    strict=True,
    reason="recon_service.score_and_store reads within_variation by truthiness, so a scorer "
    "card's 'false' is stored as PASS (sibling of d0412ab)",
)
def test_a_within_variation_string_is_not_read_as_pass(mem_db, monkeypatch):
    """Sibling of d0412ab (truthiness read as an answer), still open: app/recon_service.py:106-109
    stores `"PASS" if wv else "FAIL"`, so a card whose `within_variation` is "false" or "FAIL"
    is stored as a PASS: the reconstruction reads as inside conspecific variation."""
    from app import recon_service
    from tests._service_db import cat, gen, out, task

    db = mem_db
    o = out(db, task(db, cat(db, "plants")), gen(db, "g"))
    monkeypatch.setattr(recon_service, "get_storage", lambda: NS(read=lambda rel: b"glb"))

    def score(wv):
        card = {"metrics": {"chamfer": 0.3, "params": {}}, "within_variation": wv}
        return recon_service.score_and_store(db, o, scorer=lambda g, s: card).species_verdict

    assert (score(True), score(False)) == ("PASS", "FAIL")  # positive control
    assert score("false") != "PASS"
    assert score("FAIL") != "PASS"


@pytest.mark.xfail(
    strict=True,
    reason="texture_audit._is_achromatic misses OverflowError, so a huge baseColorFactor "
    "integer raises out of is_geometry_only_glb (sibling of 1a8cc4e)",
)
def test_a_huge_base_colour_integer_reads_like_any_unreadable_channel():
    """Sibling of 1a8cc4e (LESSONS 2026-12-10, a number too large for the type it becomes),
    still open: app/texture_audit.py:58-61 catches TypeError and ValueError around `float(c)`,
    but a JSON integer like 10**400 makes float() raise OverflowError, which escapes
    is_geometry_only_glb, whose docstring says malformed input never raises."""
    from app.texture_audit import is_geometry_only_glb

    def doc(factor):
        return _glb({"materials": [{"pbrMetallicRoughness": {"baseColorFactor": factor}}]})

    unreadable = is_geometry_only_glb(doc(["x", 0, 0, 1]))
    assert unreadable is True  # positive control: an unreadable channel tints nothing
    assert is_geometry_only_glb(doc([1.0, 0.0, 0.0, 1])) is False  # and a red one tints
    assert is_geometry_only_glb(doc([10**400, 0, 0, 1])) is unreadable


# --------------------------------------------------------------------------- batches, CI, captures


def test_one_outputs_failed_write_does_not_lose_the_rest_of_the_chunk_884f7c2(mem_db):
    """884f7c2 / LESSONS 2026-12-11 (an except that outlived its session): one output deleted
    after the work list was built failed its foreign key, the session's transaction rolled back,
    every later output paid for its VLM call and failed too, and the caller's commit raised."""
    from sqlalchemy import text

    from app import semantic
    from app.models import Admissibility
    from tests._service_db import cat, fk_off, gen, out, task

    db = mem_db
    t = task(db, cat(db, "plants"))
    g = gen(db, "g")
    gone, kept = out(db, t, g), out(db, t, g)
    gone_id, kept_id = gone.id, kept.id
    fk_off(db)
    db.execute(text("DELETE FROM model_output WHERE id = :i"), {"i": gone_id})
    db.commit()
    db.execute(text("PRAGMA foreign_keys=ON"))
    calls = []

    def create(**kw):
        calls.append(kw["tool_choice"]["name"])
        return _tool("record_admissibility", {"verdict": "ok", "note": "fine"})

    summary = semantic.evaluate_outputs(
        db,
        [{"output_id": gone_id, "taxon": "Rosa"}, {"output_id": kept_id, "taxon": "Rosa"}],
        client=NS(messages=NS(create=create)),
        sheet_for=lambda oid: _png(),
        emit_flags=False,
    )
    db.commit()  # the caller's commit must not raise
    assert (summary["scored"], summary["errors"], summary["flagged"]) == (1, 1, 0)
    assert [f["output_id"] for f in summary["failures"]] == [gone_id]
    assert calls == ["record_admissibility", "record_admissibility"]
    # positive control: the live output's verdict was written and survived the commit
    rows = [(r.output_id, r.predicate, r.admit) for r in db.query(Admissibility)]
    assert rows == [(kept_id, "semantic", True)]


def _workflow_steps():
    import pathlib

    import yaml

    root = pathlib.Path(__file__).resolve().parent.parent / ".github" / "workflows"
    for wf in sorted(root.glob("*.yml")):
        doc = yaml.safe_load(wf.read_text())
        for job in (doc.get("jobs") or {}).values():
            for step in job.get("steps") or []:
                yield wf.name, step


def test_no_workflow_caches_pips_downloads_cc98927():
    """cc98927 / LESSONS 2026-11-17 (cache is not storage): ci.yml saved pip's 2.9 GB download
    cache on every requirements change, and the LRU eviction that followed threw out the
    nightly's 0.3 MB mutation results."""
    steps = list(_workflow_steps())
    setup_python = [
        s for _wf, s in steps if str(s.get("uses", "")).startswith("actions/setup-python@")
    ]
    assert setup_python, "positive control: the workflows do install Python"
    offenders = []
    for wf, s in steps:
        uses, w = str(s.get("uses", "")), s.get("with") or {}
        if uses.startswith("actions/setup-python@") and w.get("cache"):
            offenders.append((wf, s.get("name"), f"cache: {w['cache']}"))
        if uses.startswith("actions/cache@") and ".cache/pip" in str(w.get("path", "")):
            offenders.append((wf, s.get("name"), str(w["path"])))
    assert offenders == []


def test_the_test_client_transport_is_pinned_f204320():
    """f204320 / LESSONS 2026-11-14 (unpinned test client): httpx2, which starlette's TestClient
    runs on whenever it is installed, arrived unpinned through anthropic, changed the order
    duplicate cookies are sent in, and kept the nightly red for 24 nights."""
    import pathlib
    import re

    req = (pathlib.Path(__file__).resolve().parent.parent / "requirements-dev.txt").read_text()
    pins = dict(re.findall(r"^([A-Za-z0-9_.-]+)==(\S+)", req, flags=re.M))
    assert "pytest" in pins  # positive control: the parser reads this file's pins
    assert re.fullmatch(r"\d+\.\d+\.\d+", pins.get("httpx2", ""))


@pytest.mark.parametrize(
    "script",
    ["scripts/judge_capture.py", "scripts/render_thumbnails.py", "scripts/render_spotlight.py"],
)
def test_every_capture_waits_out_the_progress_bar(script):
    """LESSONS 2026-10-17 (no-fixed-wait-py): judge sheets, thumbnails and spotlights were taken
    on model-viewer's `loaded`, under a progress bar that stays painted 1.3 s, and shipped a 5-px
    band. The hook refuses a `wait_for_timeout`, but "a capture with no wait at all is still
    invisible to the hook": this checks that each function that screenshots waits on MV_SETTLED
    before its first screenshot."""
    import ast
    import pathlib

    src = (pathlib.Path(__file__).resolve().parent.parent / script).read_text()
    assert "wait_for_timeout(" not in src
    tree = ast.parse(src)
    capturing = []
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        calls = sorted(
            (n.lineno, n.col_offset, n.func.attr, n)
            for n in ast.walk(fn)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
        )
        shots = [c for c in calls if c[2] == "screenshot"]
        if not shots or any(  # a nested function that screenshots is checked on its own
            isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n is not fn
            for n in ast.walk(fn)
            if any(s[3] in list(ast.walk(n)) for s in shots)
        ):
            continue
        settled = [
            c[:2]
            for c in calls
            if c[2] == "wait_for_function"
            and c[3].args
            and isinstance(c[3].args[0], ast.Name)
            and c[3].args[0].id == "MV_SETTLED"
        ]
        capturing.append((fn.name, bool(settled) and min(settled) < shots[0][:2]))
    assert capturing, "positive control: the script has a function that takes a screenshot"
    assert all(ok for _name, ok in capturing), capturing
