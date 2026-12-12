"""`commission._final_exception_line`, the line the repair prompt puts above the traceback.

Its one test fed it a traceback whose exception line was also its last line, so taking the last
line, rather than the last exception line, passed it too, and 23 of its 38 mutants survived mutmut
(#195). Each test here gives a traceback in
which the two differ and compares the exact line returned: an exception named with `Error`, one
named with `Exception`, a dotted name, a message that itself holds colons, Blender's own lines
after the exception, the runner's sentinel, and the fallbacks when no line names an exception. The three mutants left
are equivalent: `split(":")` and `split(":", 2)` give the same first field as `split(":", 1)`, and
replacing "." with letters rather than nothing cannot change `isalnum()` of a name that must hold
"Error" or "Exception".
"""

from __future__ import annotations

from app import commission

_SENTINEL = "@@BIO3D_MODEL_ERROR@@"


def _traceback(*last: str) -> str:
    return "\n".join(
        [
            "Traceback (most recent call last):",
            '  File "/tmp/run/runner.py", line 17, in <module>',
            '  File "gen.py", line 12, in <module>',
            *last,
        ]
    )


def test_the_exception_line_is_found_under_the_lines_blender_prints_after_it():
    error = _traceback(
        "TypeError: bpy_struct: item.attr = val: expected a float, not tuple",
        "",
        _SENTINEL,
        "Warning: 1 x unregistered handler",
        "Blender quit",
    )

    assert commission._final_exception_line(error) == (
        "TypeError: bpy_struct: item.attr = val: expected a float, not tuple"
    )


def test_an_exception_named_exception_and_a_dotted_name_are_found_too():
    plain = _traceback("Exception: boom", _SENTINEL, "Blender quit")
    dotted = _traceback("bmesh.ops.OpError: no such operator", _SENTINEL, "Blender quit")

    assert commission._final_exception_line(plain) == "Exception: boom"
    assert commission._final_exception_line(dotted) == "bmesh.ops.OpError: no such operator"


def test_the_last_of_several_exception_lines_wins_and_lines_come_back_stripped():
    error = _traceback(
        "  KeyError: 'Subsurface'",
        "During handling of the above exception, another exception occurred:",
        "  AttributeError: 'NoneType' object has no attribute 'data'  ",
        "Info: done",
    )

    assert commission._final_exception_line(error) == (
        "AttributeError: 'NoneType' object has no attribute 'data'"
    )


def test_with_no_exception_line_the_last_line_that_is_not_the_sentinel_is_returned():
    error = "first line\nsecond line\nBlender quit\n\n" + _SENTINEL + "\n"

    assert commission._final_exception_line(error) == "Blender quit"


def test_nothing_but_blank_lines_and_the_sentinel_gives_an_empty_line():
    assert commission._final_exception_line("") == ""
    assert commission._final_exception_line(None) == ""
    assert commission._final_exception_line("\n  \n" + _SENTINEL + "\n") == ""
    assert commission._final_exception_line("ValueError: x\n") == "ValueError: x"
