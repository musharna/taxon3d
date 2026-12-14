"""Exact behaviour of `dgen_ab.render_sheet`, which renders one GLB to the contact sheet the
cross-judge compares (#195). The capture seam is a recorder that returns one flat-coloured tile
per azimuth, so the call it received and the tiling of the sheet can both be checked exactly;
no Blender or browser runs."""

from __future__ import annotations

import io
from pathlib import Path

from PIL import Image

from app.dgen_ab import render_sheet

COLOURS = [(10, 0, 0), (0, 20, 0), (0, 0, 30), (40, 40, 0), (50, 0, 50), (0, 60, 60)]


def _recorder():
    calls = []

    def capture(glb_abs, azimuths, elev):
        calls.append((glb_abs, list(azimuths), elev))
        out = []
        for i, _ in enumerate(azimuths):
            buf = io.BytesIO()
            Image.new("RGB", (3, 2), COLOURS[i % len(COLOURS)]).save(buf, format="PNG")
            out.append(buf.getvalue())
        return out

    return capture, calls


def test_default_multi4_renders_four_azimuths_and_tiles_two_by_two():
    capture, calls = _recorder()
    png = render_sheet(Path("/assets/x.glb"), capture)
    assert calls == [("/assets/x.glb", [0, 90, 180, 270], 70)]
    im = Image.open(io.BytesIO(png))
    assert im.format == "PNG" and im.size == (6, 4)
    assert [im.getpixel((x, y)) for y in (0, 2) for x in (0, 3)] == COLOURS[:4]


def test_named_condition_is_used():
    capture, calls = _recorder()
    png = render_sheet("/a.glb", capture, condition="single")
    assert calls == [("/a.glb", [30], 75)]
    im = Image.open(io.BytesIO(png))
    assert im.size == (3, 2) and im.getpixel((0, 0)) == COLOURS[0]
