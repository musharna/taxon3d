"""Exact text for `dgen.build_refine_prompt`, the prompt of every D-Gen round after the first
(#195). The old test asked whether a few substrings appeared; this compares the whole prompt."""

from __future__ import annotations

from app.commission import build_prompt
from app.dgen import build_refine_prompt


def test_whole_prompt_is_base_then_script_then_critique_then_instruction():
    got = build_refine_prompt(
        "Glycine max", "soybean", "import bpy  # prev", "FIX leaf_form\nFIX has_pod"
    )
    assert got == (
        build_prompt("Glycine max", "soybean")
        + "\n\n--- REVISION ROUND ---\n"
        + "Here is your previous script:\n```python\n"
        + "import bpy  # prev"
        + "\n```\n\nIt was rendered from several angles and evaluated. Fix EXACTLY these issues:\n"
        + "FIX leaf_form\nFIX has_pod"
        + "\n\nOutput ONLY the revised complete Python script — no explanation, no markdown prose."
    )


def test_species_and_common_reach_the_base_prompt_in_order():
    got = build_refine_prompt("Zea mays", "maize (corn)", "", "")
    assert got.startswith(build_prompt("Zea mays", "maize (corn)") + "\n\n--- REVISION ROUND ---")
    assert not got.startswith(build_prompt("maize (corn)", "Zea mays"))
