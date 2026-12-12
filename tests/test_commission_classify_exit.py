"""`commission.classify_exit`, which reads the runner's exit code as whose failure a run was.

The nightly (#195) and mutmut left 3 of its 14 mutants alive: the HarnessError raised when OUR
export fails was checked for its type and a word of its message, so the rest of the message, and
how much of Blender's stderr it carries, could change unseen. Each test here compares the exact status, or the exact message, beside a code that
classifies.
"""

from __future__ import annotations

import pytest

from app import commission


def test_each_exit_code_maps_to_its_status():
    assert commission.classify_exit(0, stderr="") is None  # clean: the mesh check decides
    assert commission.classify_exit(3, stderr="Traceback") == "script_error"
    assert commission.classify_exit(1, stderr="") == "error"
    assert commission.classify_exit(2, stderr="") == "error"
    assert commission.classify_exit(-11, stderr="Segmentation fault") == "error"


def test_our_export_failing_raises_with_the_last_1500_characters_of_stderr():
    # 1000 numbered five-character lines, so the kept tail starts exactly at line 0700.
    stderr = "".join(f"{n:04d}\n" for n in range(1000))

    with pytest.raises(commission.HarnessError) as caught:
        commission.classify_exit(4, stderr=stderr)

    kept = "".join(f"{n:04d}\n" for n in range(700, 1000))
    assert str(caught.value) == (
        "OUR GLB export failed on a script that ran to completion — the model built its "
        f"organism and we lost it. Nothing recorded. stderr: {kept!r}"
    )
    assert commission.classify_exit(0, stderr=stderr) is None
