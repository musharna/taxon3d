# tests/test_judge_capture_live.py
from __future__ import annotations

import shutil
import sys
import types
from pathlib import Path

import pytest

from app import judge_render
from app.database import init_db


def setup_module(_m):
    init_db()  # no-op on real DB; creates schema on empty worktree DB


def _has_browser() -> bool:
    """True only when the browser the capture launches is there: playwright importable, and
    the chromium it downloaded (`playwright install chromium`) on disk. That is the one
    `browser_capture_multi_factory` starts (`pw.chromium.launch()`, no executable_path), so a
    chromium on PATH is not evidence of anything: GitHub's ubuntu runner ships a
    `chromium-browser` stub that cannot launch, and accepting it ran this test into a
    ModuleNotFoundError for playwright (#193). The old `... or True` skipped nothing, ever."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        return False
    with sync_playwright() as pw:
        return Path(pw.chromium.executable_path).exists()


def test_has_browser_ignores_a_chromium_on_path_without_playwright(tmp_path, monkeypatch):
    """#193: a `chromium-browser` on PATH with playwright absent is not a browser the capture
    can use. The stub is a real executable, so the old PATH probe did see it."""
    stub = tmp_path / "chromium-browser"
    stub.write_text("#!/bin/sh\nexit 1\n")
    stub.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setitem(sys.modules, "playwright", None)  # import -> ImportError
    monkeypatch.setitem(sys.modules, "playwright.sync_api", None)
    assert shutil.which("chromium-browser") == str(stub)  # the stub is what PATH finds
    assert _has_browser() is False


def _fake_playwright(monkeypatch, executable: Path) -> None:
    """Install a `playwright.sync_api` whose chromium lives at `executable`."""

    class _PW:
        chromium = types.SimpleNamespace(executable_path=str(executable))

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    pkg = types.ModuleType("playwright")
    api = types.ModuleType("playwright.sync_api")
    api.sync_playwright = _PW
    pkg.sync_api = api
    monkeypatch.setitem(sys.modules, "playwright", pkg)
    monkeypatch.setitem(sys.modules, "playwright.sync_api", api)


def test_has_browser_follows_playwrights_own_chromium(tmp_path, monkeypatch):
    """Positive control: with playwright importable, the answer is whether ITS chromium exists,
    whatever PATH holds."""
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    exe = tmp_path / "chrome"
    _fake_playwright(monkeypatch, exe)
    assert _has_browser() is False  # downloaded browser missing
    exe.write_bytes(b"")
    assert _has_browser() is True


@pytest.mark.skipif(not _has_browser(), reason="playwright/chromium not available")
def test_real_multi4_render_of_a_seeded_glb(tmp_path, monkeypatch):
    """Real-execution check: render one real seeded GLB to a multi4 contact sheet."""
    import app.config as config
    from app.database import SessionLocal
    from app.models import Category, Generator, ModelOutput, Task
    from scripts.judge_capture import browser_capture_multi_factory

    # conftest isolates BIO3D_DATA_DIR into a temp dir holding only reference photos, so the
    # first ModelOutput in the test DB points at an asset that does not exist there. This test
    # used to grab that row, get an error, and skip("render errored ... not a logic failure") --
    # meaning the "real-execution check" never once exercised the renderer, and a genuine render
    # regression would have looked exactly like a green suite. Copy a REAL GLB in and render it;
    # skip only when the machine genuinely has no real asset to render.
    real_glb = next(
        (
            p
            for d in ("seed", "commissioned", "agentic")
            for p in sorted(
                (Path(__file__).resolve().parent.parent / "data/assets" / d).glob("*.glb")
            )
        ),
        None,
    )
    if real_glb is None:
        pytest.skip("no real GLB available on this machine (gitignored data/assets absent)")

    with SessionLocal() as db:
        dest_rel = f"seed/{real_glb.name}"
        dest = config.ASSET_DIR / dest_rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(real_glb, dest)
        cat = Category(slug="jcl-cat", name="C")
        gen = Generator(slug="jcl-gen", name="G")
        db.add_all([cat, gen])
        db.flush()
        task = Task(category_id=cat.id, title="jcl-task", prompt="p")
        db.add(task)
        db.flush()
        out = ModelOutput(
            task_id=task.id, generator_id=gen.id, asset_path=dest_rel, asset_format="glb"
        )
        db.add(out)
        db.flush()

        capture_multi = browser_capture_multi_factory()
        res = judge_render.render_contact_sheets(
            db, [out.id], "multi4", capture_multi=capture_multi
        )
        # Fail loud: the asset is present and playwright is importable, so an error here is a
        # renderer defect, not an environment quirk.
        assert res["errors"] == 0, f"render failed on a real GLB: {res}"
        assert res["rendered"] == 1, res
        sheet = config.ASSET_DIR / judge_render.contact_sheet_path(out.id, "multi4")
        assert sheet.exists() and sheet.stat().st_size > 1000
