"""Property tests for `scripts.source_objaverse.ingest_found`'s report and gates.

The session is a fake and `ingest.register_output` is replaced by a recorder, so these run in
milliseconds with no DB, storage or network; the real registration path is covered in
tests/test_source_objaverse_ingest.py. Derandomized, no example database: every run is the same run.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from app.sourcing import classify_license, label_depiction, public_safe
from scripts import source_objaverse
from scripts.source_objaverse import CROPS, ingest_found

SETTINGS = settings(
    max_examples=200,
    derandomize=True,
    database=None,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)

_GLB = Path(tempfile.mkdtemp(prefix="objaverse_props_")) / "obj.glb"
_GLB.write_bytes(b"glb bytes; register_output is faked")

UIDS = [f"u{i}" for i in range(8)]
NAMES = [
    "Tomato plant",
    "Ripe TOMATO",
    "Cherry tomato vine",
    "Corn on the cob",
    "Corn Dog",
    "Canned corn",
    "Maize leaf",
    "Apple",
    "",
    "tomato soup can",
]
LICENSES = ["by", "by-sa", "by-nc", "by-nd", "cc0", "CC-BY 4.0", "All Rights Reserved", "", "x"]

_text = st.text(max_size=12)
_user = st.one_of(
    st.none(),
    _text,
    st.fixed_dictionaries({}, optional={"displayName": st.one_of(st.none(), _text)}),
)
_good_ann = st.fixed_dictionaries(
    {},
    optional={
        "name": st.one_of(st.none(), st.sampled_from(NAMES), _text),
        "license": st.one_of(st.none(), st.sampled_from(LICENSES), _text),
        "user": _user,
        "author": st.one_of(st.none(), _text),
        "viewerUrl": st.one_of(st.none(), _text),
        "uri": st.one_of(st.none(), _text),
    },
)
# Malformed records: not an object, or a name/license that is not text.
_bad_ann = st.one_of(
    st.integers(),
    st.lists(st.integers(), max_size=2),
    _text,
    st.fixed_dictionaries({"name": st.integers(), "license": st.just("by")}),
    st.fixed_dictionaries({"name": st.just("Tomato plant"), "license": st.integers()}),
)
_ann = st.one_of(_good_ann, _good_ann, _good_ann, _bad_ann)
# Per uid: download ok, download missing, download raises.
_fetch = st.sampled_from(["ok", "missing", "raise"])
_config = st.sampled_from(sorted(CROPS)).map(
    lambda c: {k: v for k, v in CROPS[c].items() if k != "lvis_keyword"}
)


class _FakeDB:
    def __init__(self):
        self.commits = 0
        self.rollbacks = 0

    def execute(self, _stmt):
        return NS(scalars=lambda: NS(first=lambda: NS(id=1, title="t")))

    def commit(self):
        self.commits += 1

    def rollback(self):
        self.rollbacks += 1


def _run(uids, anns, fetch_mode, config, *, score_fn=None, as_iter=False):
    db = _FakeDB()
    registered: list[dict] = []
    annotation_calls: list[list] = []

    def register_output(_db, **kw):
        registered.append(kw)
        return NS(id=len(registered)), True

    def fetch_annotations(us):
        annotation_calls.append(list(us))
        return {u: anns[u] for u in us if u in anns}

    def fetch_objects(us):
        (u,) = us
        mode = fetch_mode.get(u, "ok")
        if mode == "raise":
            raise OSError(f"download of {u} failed")
        return {u: str(_GLB)} if mode == "ok" else {}

    with mock.patch.object(source_objaverse.ingest, "register_output", register_output):
        report = ingest_found(
            db,
            iter(uids) if as_iter else uids,
            fetch_annotations=fetch_annotations,
            fetch_objects=fetch_objects,
            score_fn=score_fn,
            **config,
        )
    return report, registered, annotation_calls, db


def _gate(ann, config):
    """The documented decision for one annotation: off_subject, excluded or eligible."""
    name = (ann.get("name") or "").lower()
    if not any(k in name for k in config["name_includes"]) or any(
        x in name for x in config["name_excludes"]
    ):
        return "off_subject"
    lic = ann.get("license")
    ok = public_safe(lic) if config["require_public_safe"] else classify_license(lic) == "host"
    return "eligible" if ok else "excluded"


_batch = st.lists(st.sampled_from(UIDS), max_size=12)


@SETTINGS
@given(
    uids=_batch,
    anns=st.dictionaries(st.sampled_from(UIDS), _ann),
    fetch_mode=st.dictionaries(st.sampled_from(UIDS), _fetch),
    config=_config,
)
def test_every_distinct_uid_lands_in_exactly_one_bucket(uids, anns, fetch_mode, config):
    report, registered, annotation_calls, _ = _run(uids, anns, fetch_mode, config)
    distinct = list(dict.fromkeys(uids))
    counted = report["hosted"] + report["excluded"] + report["off_subject"] + report["failed"]
    assert counted == len(distinct), report
    assert sum(report["by_depiction"].values()) == report["hosted"]
    assert sum(report["excluded_licenses"].values()) == report["excluded"]
    # Annotations are fetched once, for each distinct uid in first-seen order.
    assert annotation_calls == [distinct]
    # Nothing is registered twice, and every registration was hosted.
    reg_uids = [kw["meta"]["objaverse_uid"] for kw in registered]
    assert len(reg_uids) == len(set(reg_uids)) == report["hosted"]


@SETTINGS
@given(
    uids=_batch,
    anns=st.dictionaries(st.sampled_from(UIDS), _good_ann),
    fetch_mode=st.dictionaries(st.sampled_from(UIDS), _fetch),
    config=_config,
)
def test_only_on_subject_license_cleared_objects_are_registered(uids, anns, fetch_mode, config):
    """A well-formed annotation is decided by the name and license gates alone, and a hosted
    object carries the documented depiction and provenance."""
    report, registered, _, _ = _run(uids, anns, fetch_mode, config)
    distinct = list(dict.fromkeys(uids))
    verdict = {u: _gate(anns.get(u) or {}, config) for u in distinct}
    assert report["off_subject"] == sum(v == "off_subject" for v in verdict.values())
    assert report["excluded"] == sum(v == "excluded" for v in verdict.values())
    eligible = [u for u in distinct if verdict[u] == "eligible"]
    downloadable = [u for u in eligible if fetch_mode.get(u, "ok") == "ok"]
    assert [kw["meta"]["objaverse_uid"] for kw in registered] == downloadable
    assert report["failed"] == len(eligible) - len(downloadable)
    for kw in registered:
        uid = kw["meta"]["objaverse_uid"]
        name = anns.get(uid, {}).get("name") or uid
        want = config["depiction_override"] or label_depiction(name)
        assert kw["meta"] == {"depiction": want, "objaverse_uid": uid, "found": True}
        assert (kw["title"], kw["task_id"], kw["generator_slug"]) == (name, 1, "objaverse")


@SETTINGS
@given(
    uids=_batch,
    anns=st.dictionaries(st.sampled_from(UIDS), _ann),
    fetch_mode=st.dictionaries(st.sampled_from(UIDS), _fetch),
    config=_config,
)
def test_an_iterator_of_uids_gives_the_same_report_as_a_list(uids, anns, fetch_mode, config):
    as_list, *_ = _run(uids, anns, fetch_mode, config)
    as_iter, *_ = _run(uids, anns, fetch_mode, config, as_iter=True)
    assert as_iter == as_list


@SETTINGS
@given(
    uids=_batch,
    anns=st.dictionaries(st.sampled_from(UIDS), _good_ann),
    raises=st.booleans(),
)
def test_scoring_runs_once_per_hosted_whole_plant_and_never_changes_the_counts(uids, anns, raises):
    config = {k: v for k, v in CROPS["tomato"].items() if k != "lvis_keyword"}
    scored = []

    def score_fn(_db, out):
        scored.append(out.id)
        if raises:
            raise RuntimeError("scorer down")

    unscored, registered, _, _ = _run(uids, anns, {}, config)
    report, registered, _, db = _run(uids, anns, {}, config, score_fn=score_fn)
    assert report == unscored
    assert len(scored) == report["by_depiction"].get("whole_plant", 0)
    assert len(scored) == len(set(scored))
    # One commit per hosted object, one more per successful score; a failed score rolls back.
    assert db.commits == report["hosted"] + (0 if raises else len(scored))
    assert db.rollbacks == (len(scored) if raises else 0)


@SETTINGS
@given(
    name=st.text(alphabet=st.characters(max_codepoint=127), max_size=24),
    crop=st.sampled_from(sorted(CROPS)),
)
def test_the_relevance_filter_ignores_ascii_case(name, crop):
    config = {k: v for k, v in CROPS[crop].items() if k != "lvis_keyword"}
    ann = {"name": name or "x", "license": "by"}
    swapped = {"name": (name or "x").swapcase(), "license": "by"}
    a, *_ = _run(["u0"], {"u0": ann}, {}, config)
    b, *_ = _run(["u0"], {"u0": swapped}, {}, config)
    assert a["off_subject"] == b["off_subject"]


@pytest.mark.parametrize("crop", sorted(CROPS))
def test_crop_filters_are_lowercase_so_they_can_match(crop):
    """The name is lowercased before the filters are applied, so an entry with a capital letter
    could never match: an include would drop every object, an exclude would drop none."""
    c = CROPS[crop]
    assert c["name_includes"], crop
    for word in (*c["name_includes"], *c["name_excludes"]):
        assert word == word.lower() and word.strip() == word, (crop, word)
    assert c["lvis_keyword"] == c["lvis_keyword"].lower()
    assert c["depiction_override"] in (None, "whole_plant", "fruit", "leaf", "other")
