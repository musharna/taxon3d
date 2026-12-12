"""`commission.build_prompt`, the task every commissioned model is given.

The nightly (#195) listed 9 of its mutants alive, and run alone mutmut leaves 56 of its 60: its
tests looked for a handful of words in the prompt ("4.2", "bmesh.ops", "removed", "--background"),
so any other sentence of it, and its letter case, could change with no test failing. Here the body plan is a stand-in that names the
taxon it was asked about, and the test compares the whole prompt with a written-out literal. A
second test runs the real body plan for one registered taxon, so the two halves are seen joined.
"""

from __future__ import annotations

from app import commission

_HEAD = (
    "Runtime: the script runs on Blender 4.2.0 — use only bpy APIs valid in Blender 4.2 "
    "(note Blender 4.x renamed several Principled BSDF sockets, e.g. 'Subsurface' -> "
    "'Subsurface Weight'). Keep material setup minimal and defensive so one wrong socket "
    "name cannot abort the whole script (guard optional material tweaks in try/except).\n\n"
    "Avoid these bpy 4.2 API mistakes — each one aborts the whole script:\n"
    "- bmesh.ops has NO create_cylinder/create_cube/create_sphere. Make primitives with "
    "bpy.ops.mesh.primitive_*_add, or bmesh.ops.create_cone (a cone with equal radii and "
    "capped ends is a cylinder) / create_circle / create_icosphere.\n"
    "- After an operator that deletes or recreates an object, any Python variable still "
    "pointing at the old object is dead ('StructRNA of type Object has been removed'); re-fetch "
    "it from bpy.data.objects or bpy.context after such a call.\n"
    "- A node socket's default_value must match its type: a scalar socket wants a float, a "
    "color/vector socket wants a tuple — never assign a tuple to a float socket.\n"
    "- bpy.context.active_object and bpy.context.object can be None; check before touching "
    ".data. Deselect with bpy.ops.object.select_all(action='DESELECT'), not a .clear() call.\n\n"
    "Requirements:\n"
)

_TAIL = (
    "- Model exactly ONE whole specimen — not a cluster, not a scene, not a detached part.\n"
    "- Leave the finished specimen in the scene. Saving it is handled for you — do not write "
    "any file, and do not clear the scene at the end.\n"
    "- The script must run headless under `blender --background --python` with no user "
    "interaction and no external asset files.\n"
    "- Output ONLY the Python script — no explanation, no markdown prose."
)


def test_the_whole_prompt_with_the_body_plan_for_the_taxon_asked_about(monkeypatch):
    monkeypatch.setattr(commission, "_body_plan", lambda species: f"- [body plan of {species}]")

    assert commission.build_prompt("Testus exemplaris", "test beast") == (
        "Write a complete Blender Python (bpy) script that procedurally generates a "
        "biologically accurate 3D model of a whole test beast (Testus exemplaris).\n\n"
        + _HEAD
        + "- [body plan of Testus exemplaris]\n"
        + _TAIL
    )


def test_a_registered_fungus_gets_its_own_body_plan_in_the_same_frame():
    assert commission.build_prompt("Amanita muscaria", "fly agaric") == (
        "Write a complete Blender Python (bpy) script that procedurally generates a "
        "biologically accurate 3D model of a whole fly agaric (Amanita muscaria).\n\n"
        + _HEAD
        + "- Build real geometry for the whole organism. A specimen must show:\n"
        "    - a red/orange convex-to-flat cap on a white stalk\n"
        "  Where this specimen has them, also include: white wart flecks scattered across the "
        "red cap; a white stalk with a skirt-like ring and a bulbous base.\n" + _TAIL
    )
