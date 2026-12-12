"""`commission.repair_prompt`, the turn that hands a model its own failure back.

Its tests looked for the script, the error and the exception's position in the prompt, so 24 of
its 29 mutants survived mutmut (#195): every sentence of it, the headline's absence when no
exception line is found, and how much of a long traceback is kept could change unseen. Each test here compares the whole prompt with a literal.
"""

from __future__ import annotations

from app import commission

_SCRIPT = "import bpy\nbpy.ops.mesh.primitive_cube_add()"

_CLOSING = (
    "This is almost certainly a bpy API mistake (a nonexistent operator, a stale object "
    "reference after a mutating op, or a wrong socket value type) rather than a wrong overall "
    "approach — fix that specific call and keep the rest of your model. Output the COMPLETE "
    "corrected script. Output ONLY the Python script — no explanation, no markdown prose."
)


def test_the_exception_line_is_named_above_the_script_and_the_whole_traceback():
    error = (
        "\nTraceback (most recent call last):\n"
        '  File "gen.py", line 2, in <module>\n'
        "AttributeError: 'NoneType' object has no attribute 'data'\n"
        "@@BIO3D_MODEL_ERROR@@\n\n"
    )

    assert commission.repair_prompt("ORIGINAL ASK", _SCRIPT, error) == (
        "ORIGINAL ASK\n\n"
        "---\n\n"
        "Your previous script failed when it was run.\n\n"
        "The error was:\n\n"
        "    AttributeError: 'NoneType' object has no attribute 'data'\n\n"
        "Here is the script:\n\n"
        "```python\nimport bpy\nbpy.ops.mesh.primitive_cube_add()\n```\n\n"
        "Here is the full traceback Blender reported:\n\n"
        "```\n"
        "Traceback (most recent call last):\n"
        '  File "gen.py", line 2, in <module>\n'
        "AttributeError: 'NoneType' object has no attribute 'data'\n"
        "@@BIO3D_MODEL_ERROR@@\n"
        "```\n\n" + _CLOSING
    )


def test_with_no_error_text_there_is_no_headline():
    assert commission.repair_prompt("ASK", "x = 1", "") == (
        "ASK\n\n---\n\nYour previous script failed when it was run.\n\n"
        "Here is the script:\n\n```python\nx = 1\n```\n\n"
        "Here is the full traceback Blender reported:\n\n```\n\n```\n\n" + _CLOSING
    )


def test_only_the_last_3000_characters_of_a_long_traceback_are_kept():
    # 1000 numbered lines of five characters, so the kept tail says exactly where it starts.
    # 5000 + 15 characters once stripped, so the last 3000 start exactly at line 0403.
    error = "".join(f"{n:04d}\n" for n in range(1000)) + "ValueError: end\n"

    assert commission.repair_prompt("ASK", "x = 1", error) == (
        "ASK\n\n---\n\nYour previous script failed when it was run.\n\n"
        "The error was:\n\n    ValueError: end\n\n"
        "Here is the script:\n\n```python\nx = 1\n```\n\n"
        "Here is the full traceback Blender reported:\n\n"
        "```\n"
        + "".join(f"{n:04d}\n" for n in range(403, 1000))
        + "ValueError: end\n```\n\n"
        + _CLOSING
    )
