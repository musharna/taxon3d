"""`web_common._asset_url`, the templates' `asset()` global: a cache-busted static URL."""

from __future__ import annotations

import re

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
