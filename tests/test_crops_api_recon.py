# tests/test_crops_api_recon.py
import os

import pytest
from tests._coverage_helpers import assert_crop_entry
from scripts.generate_api_recon import CROPS


@pytest.mark.parametrize(
    "crop,title",
    [
        ("arabidopsis", "Arabidopsis thaliana — single-image → 3D reconstruction"),
        ("pinus", "Pinus sylvestris — single-image → 3D reconstruction"),
    ],
)
def test_new_recon_crops_wired(crop, title):
    assert crop in CROPS, crop
    assert CROPS[crop]["task_title"] == title
    assert_crop_entry(CROPS[crop], file_key="image")


def test_missing_input_fails_when_asset_tree_is_present(tmp_path, monkeypatch):
    """With data/assets present, a single missing input photo is a broken registry, not a
    "no runtime volume" situation — the helper must fail with the path, not skip."""
    from tests import _coverage_helpers as ch

    (tmp_path / "data" / "assets").mkdir(parents=True)
    monkeypatch.setattr(ch, "REPO_ROOT", str(tmp_path))
    entry = {"task_title": next(iter(ch.KNOWN_TITLES)), "input": "data/assets/nope.jpg"}
    with pytest.raises(pytest.fail.Exception, match="nope.jpg"):
        ch.assert_crop_entry(entry, file_key="input")


def test_missing_input_skips_only_when_whole_asset_tree_is_absent(tmp_path, monkeypatch):
    """Positive control for the skip: an absent data/assets tree (CI) still skips."""
    from tests import _coverage_helpers as ch

    monkeypatch.setattr(ch, "REPO_ROOT", str(tmp_path))
    entry = {"task_title": next(iter(ch.KNOWN_TITLES)), "input": "data/assets/nope.jpg"}
    with pytest.raises(pytest.skip.Exception):
        ch.assert_crop_entry(entry, file_key="input")


def test_a_demo_seeded_checkout_is_not_the_corpus(tmp_path, monkeypatch):
    """The README quick start runs `python -m app.seed`, which writes its demo GLBs under
    <checkout>/data/assets (importing app.database alone creates that dir). Neither puts the
    corpus's reference photos there, so a registry entry naming one must skip, not fail: before
    this, `pytest -q` after the quick start failed every *_crops_wired test that names a photo.
    tmp_path stands in for the checkout; the seed is the real entry point, not a mock of it."""
    import os
    import subprocess
    import sys

    from tests import _coverage_helpers as ch

    data = tmp_path / "data"
    env = {
        **os.environ,
        "BIO3D_DATA_DIR": str(data),
        "BIO3D_DATABASE_URL": f"sqlite:///{data / 'arena.db'}",
    }
    env.pop("BIO3D_DB_PATH", None)
    subprocess.run(
        [sys.executable, "-m", "app.seed"],
        cwd=ch.REPO_ROOT,
        env=env,
        check=True,
        capture_output=True,
        timeout=300,
    )
    assert (data / "assets").is_dir()  # the state the old check read as "corpus present"
    monkeypatch.setattr(ch, "REPO_ROOT", str(tmp_path))
    with pytest.raises(pytest.skip.Exception):
        ch.assert_crop_entry(CROPS["arabidopsis"], file_key="image")


def test_missing_photo_fails_when_its_corpus_dir_is_present(tmp_path, monkeypatch):
    """Positive control for the fail: once the directory the entry points into exists (the
    corpus is mounted), a missing photo is a broken registry entry and names its path."""
    from tests import _coverage_helpers as ch

    ref = tmp_path / os.path.dirname(CROPS["arabidopsis"]["image"])
    ref.mkdir(parents=True)
    monkeypatch.setattr(ch, "REPO_ROOT", str(tmp_path))
    with pytest.raises(pytest.fail.Exception, match="arabidopsis_ref.jpg"):
        ch.assert_crop_entry(CROPS["arabidopsis"], file_key="image")

    (ref / os.path.basename(CROPS["arabidopsis"]["image"])).write_bytes(b"\xff\xd8\xff")
    ch.assert_crop_entry(CROPS["arabidopsis"], file_key="image")  # present and non-empty: passes
