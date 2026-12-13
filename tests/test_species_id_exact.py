"""Exact-value tests for app.species_id (mutation sweep, #195).

No GPU, no weights and no network: `open_clip` and `torch` are replaced in `sys.modules`
for the length of a test, so the module's lazy imports pick up the stand-ins whether or not
the real packages are installed.
"""

from __future__ import annotations

import sys
import types

from app import species_id


def test_available_follows_whether_open_clip_imports(monkeypatch):
    monkeypatch.setitem(sys.modules, "open_clip", types.ModuleType("open_clip"))
    assert species_id.available() is True
    monkeypatch.setitem(sys.modules, "open_clip", None)  # `import open_clip` raises ImportError
    assert species_id.available() is False
