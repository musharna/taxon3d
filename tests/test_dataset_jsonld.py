"""Exact values for `app.main._dataset_jsonld`, the schema.org/Dataset record on /dataset.

That record is the only markup Google Dataset Search reads, and until these tests no test read
most of it. The page tests checked that `@type` is "Dataset", that `name`, `description`,
`license`, `url` and `keywords` are not empty, that `url` starts with the base URL, and whether
the Hugging Face URL is among the `contentUrl`s. 75 of the function's 106 mutants survived the
nightly mutation run (#195): a changed name, description, keyword, creator, `@context` or
`isAccessibleForFree`, a mangled corpus or release entry, a lost `version`, or releases that
replaced the corpus entry instead of following it, all passed. Every assertion here compares the
whole record to a literal.

`config.PUBLIC_BASE_URL` is set to a host of the tests' own, so each URL below also shows that
it is read from config when the record is built, not written into the code.
"""

from __future__ import annotations

import json
import re

import pytest
from fastapi.testclient import TestClient

from app import config
from app.main import _dataset_jsonld, app

BASE = "https://taxon3d.example"
HF_REPO = "musharna/taxon3d-corpus-v1"

# The record with no release cut and no corpus published: every branch starts from this.
CORE = {
    "@context": "https://schema.org",
    "@type": "Dataset",
    "name": "Taxon3D benchmark",
    "description": (
        "A blind comparison benchmark for generative 3D models of real organisms. Contains "
        "benchmark tasks across plants, fungi and animals, generated 3D outputs from "
        "multiple generation methods, baked ground-truth reference renders, CC-licensed "
        "reference photographs, and objective completeness and fidelity metrics."
    ),
    "url": "https://taxon3d.example/dataset",
    "license": "https://taxon3d.example/licenses",
    "isAccessibleForFree": True,
    "creator": {"@type": "Person", "name": "Jaret Arnold"},
    "keywords": [
        "3D generation",
        "benchmark",
        "plant phenotyping",
        "computer vision",
        "Bradley-Terry",
    ],
}

CORPUS = {
    "@type": "DataDownload",
    "name": "Admissibility-gated organism corpus (Hugging Face)",
    "contentUrl": "https://huggingface.co/datasets/musharna/taxon3d-corpus-v1",
    "encodingFormat": "application/json",
}

# Releases as `dataset_page` passes them: newest first, each with its VERSION file's text.
NEWER = {"version": "2026.10-v1", "version_text": "2026.10-v1\nsha256:bbb\n"}
OLDER = {"version": "2026.07-v1", "version_text": "2026.07-v1\nsha256:aaa\n"}

NEWER_ENTRY = {
    "@type": "DataDownload",
    "name": "2026.10-v1",
    "contentUrl": "https://taxon3d.example/dataset",
}
OLDER_ENTRY = {
    "@type": "DataDownload",
    "name": "2026.07-v1",
    "contentUrl": "https://taxon3d.example/dataset",
}


@pytest.fixture(autouse=True)
def _site(monkeypatch):
    monkeypatch.setattr(config, "PUBLIC_BASE_URL", BASE)
    monkeypatch.setattr(config, "HF_DATASET_REPO", "")


def test_with_nothing_published_the_record_offers_no_download():
    """No release cut and no corpus published: no `distribution` and no `version` at all.

    The rule in `_dataset_jsonld`'s docstring: markup promising a download that isn't there is
    worse than none. Positive control: the same call with one release carries both, so their
    absence above comes from the empty inputs, not from a function that never emits them.
    """
    assert _dataset_jsonld([]) == CORE

    assert _dataset_jsonld([OLDER]) == {
        **CORE,
        "version": "2026.07-v1",
        "distribution": [OLDER_ENTRY],
    }


def test_a_published_corpus_is_the_only_distribution_when_no_release_is_cut(monkeypatch):
    """The corpus is a distribution, not a release: it adds no `version`."""
    monkeypatch.setattr(config, "HF_DATASET_REPO", HF_REPO)

    assert _dataset_jsonld([]) == {**CORE, "distribution": [CORPUS]}


def test_every_release_is_a_distribution_and_the_newest_names_the_version():
    """Two releases, so the version is seen to come from the first (newest) one, and each
    release is seen to get its own entry, in the order given."""
    assert _dataset_jsonld([NEWER, OLDER]) == {
        **CORE,
        "version": "2026.10-v1",
        "distribution": [NEWER_ENTRY, OLDER_ENTRY],
    }


def test_the_releases_follow_the_corpus_instead_of_replacing_it(monkeypatch):
    """Both published: the corpus entry first, then every release."""
    monkeypatch.setattr(config, "HF_DATASET_REPO", HF_REPO)

    assert _dataset_jsonld([NEWER, OLDER]) == {
        **CORE,
        "version": "2026.10-v1",
        "distribution": [CORPUS, NEWER_ENTRY, OLDER_ENTRY],
    }


def test_the_dataset_page_embeds_the_record_exactly(monkeypatch, tmp_path):
    """What a crawler reads: the page's only JSON-LD block, parsed back, is the whole record.

    Two release directories on disk, created oldest first, and a published corpus.
    """
    releases = tmp_path / "releases"
    for version, sha in (("2026.07-v1", "aaa"), ("2026.10-v1", "bbb")):
        (releases / version).mkdir(parents=True)
        (releases / version / "VERSION").write_text(f"{version}\nsha256:{sha}\n")
    monkeypatch.setattr(config, "RELEASES_DIR", releases)
    monkeypatch.setattr(config, "HF_DATASET_REPO", HF_REPO)

    r = TestClient(app).get("/dataset")

    assert r.status_code == 200
    blocks = re.findall(r'<script type="application/ld\+json">(.*?)</script>', r.text, re.S)
    assert [json.loads(b) for b in blocks] == [
        {
            **CORE,
            "version": "2026.10-v1",
            "distribution": [CORPUS, NEWER_ENTRY, OLDER_ENTRY],
        }
    ]
