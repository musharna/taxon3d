# tests/_coverage_helpers.py
import os

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Verbatim registry of seeded task titles. Extend when a new crop/subject title is seeded.
KNOWN_TITLES = {
    "Solanum lycopersicum — single-image → 3D reconstruction",
    "Zea mays — single-image → 3D reconstruction",
    "Rosa — single-image → 3D reconstruction",
    "Glycine max — single-image → 3D reconstruction",
    "Arabidopsis thaliana — single-image → 3D reconstruction",
    "Pinus sylvestris — single-image → 3D reconstruction",
}


def assert_crop_entry(entry, *, file_key=None):
    """Common checks for a per-crop config entry: known task title, and (if file_key given)
    that the referenced input file exists relative to repo root (cwd in the test run)."""
    assert entry["task_title"] in KNOWN_TITLES, entry["task_title"]
    if file_key is not None:
        path = os.path.join(REPO_ROOT, entry[file_key])
        if not os.path.exists(path):
            # data/ is gitignored runtime state. Only a checkout WITHOUT the corpus (CI, or a
            # demo checkout) may skip; when the corpus is present a missing input is a broken
            # registry entry and must fail loud — a per-entry skip hid exactly that.
            # data/assets itself cannot tell the two apart: importing app.database creates it
            # and the README quick start's `python -m app.seed` fills it with demo GLBs. The
            # directory the entry points into (data/assets/reference/) comes only with the
            # corpus, so that is what is checked.
            corpus_dir = os.path.dirname(path)
            if not os.path.isdir(corpus_dir):
                rel = os.path.relpath(corpus_dir, REPO_ROOT)
                pytest.skip(f"{rel} absent (gitignored corpus not present)")
            pytest.fail(f"{corpus_dir} is present but {entry[file_key]} is missing: {path}")
        assert os.path.getsize(path) > 0, entry[file_key]
