"""`web_common._asset_url`, the templates' `asset()` global: a cache-busted static URL."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from app.web_common import _asset_url


def test_an_existing_asset_gets_its_mtime_as_the_version():
    """Positive control: a file under app/static is versioned by its mtime."""
    assert re.fullmatch(r"/static/arena\.js\?v=\d+", _asset_url("arena.js"))
    assert re.fullmatch(r"/static/arena\.js\?v=\d+", _asset_url("/arena.js"))


def test_a_missing_asset_raises_naming_it():
    """A missing file used to come back as a bare `/static/<name>` URL: a typo in a template's
    asset() call rendered fine and 404'd in every visitor's browser, with nothing in the logs."""
    with pytest.raises(FileNotFoundError, match=r"arnea\.js"):
        _asset_url("arnea.js")


@pytest.mark.parametrize("name", ["hero", "hero/", "/vendor", "fonts", "", "/"])
def test_a_directory_is_not_an_asset(name):
    """`stat()` succeeds on a directory, so `asset('hero')` (a typo for one of the files in it)
    rendered `/static/hero?v=…`, which StaticFiles answers with a 404: the exact broken-link-
    with-no-error the missing-file check exists to stop."""
    with pytest.raises(FileNotFoundError):
        _asset_url(name)


@pytest.mark.parametrize("name", ["../main.py", "hero/../../web_common.py", "../templates"])
def test_a_path_outside_the_static_dir_is_not_an_asset(name):
    """`asset('../main.py')` stat'ed a real file outside app/static and rendered
    `/static/../main.py?v=…`, a URL StaticFiles never serves."""
    with pytest.raises(FileNotFoundError):
        _asset_url(name)


def test_a_nested_asset_and_an_inner_dotdot_still_resolve():
    """Positive control: a file in a static subdirectory is an asset, and a `..` that stays
    inside app/static is the same file StaticFiles serves."""
    assert re.fullmatch(r"/static/hero/plants\.json\?v=\d+", _asset_url("hero/plants.json"))
    assert re.fullmatch(r"/static/hero/\.\./style\.css\?v=\d+", _asset_url("hero/../style.css"))


def test_every_asset_a_template_names_resolves():
    """Every literal `asset('…')` in app/templates names a file the helper accepts, so the
    stricter check above breaks no page."""
    templates_dir = Path(__file__).resolve().parent.parent / "app" / "templates"
    names = {
        m.group(1)
        for p in templates_dir.rglob("*.html")
        for m in re.finditer(r"""asset\(\s*['"]([^'"]+)['"]\s*\)""", p.read_text("utf-8"))
    }
    assert names, "no asset() calls found: the pattern above no longer matches the templates"
    for name in sorted(names):
        assert _asset_url(name).startswith(f"/static/{name.lstrip('/')}?v=")
