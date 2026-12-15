"""Property tests for scripts/generate_api_recon.py's invariants.

Derandomized, like tests/test_property_fuzz.py. The batch-accounting properties run the real
`generate_api_recon` loop against a stand-in session and a stand-in `ingest`, so thousands of
provider mixes run in seconds with no database, network or paid call; the database path itself
is covered in tests/test_generate_api_recon_edges.py.
"""

from __future__ import annotations

import functools
import threading
from types import SimpleNamespace as NS
from unittest import mock

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from app.models import Task
from scripts import generate_api_recon as gar
from scripts.generate_api_recon import (
    PROMPT_REQUIRING_SLUGS,
    _provenance,
    apply_subject_prompts,
    select_providers,
)

PROPS = settings(
    max_examples=200,
    derandomize=True,
    deadline=None,
    database=None,
    suppress_health_check=[HealthCheck.too_slow],
)

# Slugs as the registry spells them: lowercase words joined by ':', '-', '.' or '_'; no commas
# or surrounding space, since --only splits on commas and strips.
slug_st = st.from_regex(r"[a-z0-9][a-z0-9:.\-_]{0,15}", fullmatch=True)
slugs_st = st.lists(slug_st, min_size=1, max_size=8, unique=True)
pad_st = st.sampled_from(["", " ", "  ", "\t"])


def _registry(slugs):
    return {s: (object(), f"ENV_{i}", f"Name {s}") for i, s in enumerate(slugs)}


# --- select_providers ------------------------------------------------------------------------


@PROPS
@given(slugs=slugs_st, data=st.data())
def test_select_returns_exactly_the_named_subset_by_identity(slugs, data):
    providers = _registry(slugs)
    chosen = data.draw(st.lists(st.sampled_from(slugs), min_size=1, max_size=10))
    pads = data.draw(st.lists(pad_st, min_size=2 * len(chosen), max_size=2 * len(chosen)))
    empties = data.draw(st.integers(0, 3))
    parts = [f"{pads[2 * i]}{s}{pads[2 * i + 1]}" for i, s in enumerate(chosen)] + [""] * empties
    only = ",".join(data.draw(st.permutations(parts)))

    got = select_providers(providers, only)
    assert set(got) == set(chosen)
    assert all(got[s] is providers[s] for s in got)
    assert list(got) == [s for s in providers if s in got]  # registry order kept


@PROPS
@given(slugs=slugs_st, extra=slug_st, data=st.data())
def test_select_refuses_any_unknown_slug_and_names_it(slugs, extra, data):
    providers = _registry([s for s in slugs if s != extra] or ["only-one"])
    known = data.draw(st.lists(st.sampled_from(sorted(providers)), max_size=3))
    with pytest.raises(ValueError) as e:
        select_providers(providers, ",".join([*known, extra]))
    assert repr(extra) in str(e.value)


@PROPS
@given(slugs=slugs_st, only=st.from_regex(r"[ ,\t\n]+", fullmatch=True))
def test_select_refuses_a_selection_that_names_nothing(slugs, only):
    with pytest.raises(ValueError, match="names no provider"):
        select_providers(_registry(slugs), only)


@PROPS
@given(slugs=slugs_st, only=st.sampled_from([None, ""]))
def test_select_with_no_selection_is_the_identity(slugs, only):
    providers = _registry(slugs)
    assert select_providers(providers, only) is providers


# --- apply_subject_prompts -------------------------------------------------------------------


def _recording_fn():
    calls = []

    def fn(img, *, api_key, **kw):
        calls.append((img, api_key, kw))
        return kw

    return fn, calls


@PROPS
@given(
    plain=st.lists(slug_st.filter(lambda s: s not in PROMPT_REQUIRING_SLUGS), max_size=5),
    with_prompted=st.booleans(),
    subject=st.text(min_size=1, max_size=40),
    bound=st.dictionaries(
        st.text(min_size=1, max_size=8).filter(lambda k: k != "prompt"),
        st.integers() | st.booleans() | st.text(max_size=5),
        max_size=3,
    ),
)
def test_subject_prompt_touches_only_prompt_requiring_slugs(plain, with_prompted, subject, bound):
    providers = {s: (object(), f"E_{s}", f"N_{s}") for s in plain}
    fn, calls = _recording_fn()
    if with_prompted:
        bound_fn = functools.partial(fn, extra_input=dict(bound)) if bound else fn
        providers["fal:sam-3d"] = (bound_fn, "FAL_KEY", "SAM 3D (fal)")
    snapshot = dict(providers)

    out = apply_subject_prompts(providers, subject)

    assert providers == snapshot  # the input dict is never mutated
    assert out.keys() == providers.keys()
    for s in plain:
        assert out[s] is providers[s]
    if with_prompted:
        wrapped, env_var, name = out["fal:sam-3d"]
        assert (env_var, name) == ("FAL_KEY", "SAM 3D (fal)")
        assert wrapped(b"img", api_key="k") == {"extra_input": {**bound, "prompt": subject}}
        assert calls == [(b"img", "k", {"extra_input": {**bound, "prompt": subject}})]


@PROPS
@given(slugs=slugs_st, subject=st.sampled_from([None, ""]))
def test_falsy_subject_is_the_identity(slugs, subject):
    providers = _registry([*slugs, "fal:sam-3d"])
    assert apply_subject_prompts(providers, subject) is providers


# --- _provenance ------------------------------------------------------------------------------


@PROPS
@given(
    prefix=st.sampled_from(["fal:", "replicate:", "tripo", "recon:", "", "FAL:", "tripo:"]),
    rest=st.text(max_size=12),
    name=st.text(max_size=20),
)
def test_provenance_url_follows_the_slug_prefix_and_license_names_the_provider(prefix, rest, name):
    slug = prefix + rest
    license_, url = _provenance(slug, name)
    assert license_ == f"{name} generated-asset terms (see provider)"
    if slug.startswith("fal:"):
        assert url == "https://fal.ai"
    elif slug.startswith("replicate:"):
        assert url == "https://replicate.com"
    elif slug == "tripo":
        assert url == "https://platform.tripo3d.ai"
    else:
        assert url == ""


# --- generate_api_recon batch accounting -----------------------------------------------------

OUTCOMES = ("ok", "no_key", "exists", "provider_raises", "register_raises", "score_raises")


class _Scalars:
    def __init__(self, rows):
        self._rows = rows

    def first(self):
        return self._rows[0] if self._rows else None

    def __iter__(self):
        return iter(self._rows)


class _FakeDB:
    """Answers the two queries generate_api_recon makes and counts commits and rollbacks."""

    def __init__(self, existing_slugs):
        self.task = NS(id=7)
        self.existing = [NS(source=f"api:{s}") for s in existing_slugs]
        self.commits = 0
        self.rollbacks = 0

    def execute(self, stmt):
        entity = stmt.column_descriptions[0]["entity"]
        return NS(scalars=lambda: _Scalars([self.task] if entity is Task else self.existing))

    def commit(self):
        self.commits += 1

    def rollback(self):
        self.rollbacks += 1


class _FakeIngest:
    def __init__(self, failing):
        self.failing = failing
        self.calls = []
        self.lock = threading.Lock()

    def register_output(self, db, **kw):
        with self.lock:
            self.calls.append(kw)
        if kw["generator_slug"] in self.failing:
            raise ValueError("register refused")
        return NS(id=len(self.calls), source=None), True


@PROPS
@given(
    plan=st.dictionaries(slug_st, st.sampled_from(OUTCOMES), min_size=0, max_size=10),
    with_scorer=st.booleans(),
    max_workers=st.integers(1, 12),
)
def test_every_provider_is_accounted_for_exactly_once(plan, with_scorer, max_workers):
    called = []
    lock = threading.Lock()

    def make(slug, outcome):
        def fn(image_bytes, *, api_key):
            with lock:
                called.append((slug, image_bytes, api_key))
            if outcome == "provider_raises":
                raise RuntimeError(f"{slug} down")
            return f"glb-{slug}".encode()

        return fn

    providers = {s: (make(s, o), f"KEY_{i}", f"Name {s}") for i, (s, o) in enumerate(plan.items())}
    env = {f"KEY_{i}": f"k{i}" for i, (s, o) in enumerate(plan.items()) if o != "no_key"}
    existing = [s for s, o in plan.items() if o == "exists"]
    failing = {s for s, o in plan.items() if o == "register_raises"}
    score_fail = {s for s, o in plan.items() if o == "score_raises"}
    db = _FakeDB(existing)
    ingest = _FakeIngest(failing)
    scored = []

    def score(db_, out):
        slug = ingest.calls[out.id - 1]["generator_slug"]
        scored.append(slug)
        if slug in score_fail:
            raise RuntimeError("scorer down")

    with mock.patch.object(gar, "ingest", ingest), mock.patch("builtins.print"):
        report = gar.generate_api_recon(
            db,
            b"photo",
            providers=providers,
            env=env,
            score_fn=score if with_scorer else None,
            task_title="any",
            input_image_rel="reference/r.jpg",
            skip_existing=True,
            max_workers=max_workers,
        )

    by = {o: sorted(s for s, x in plan.items() if x == o) for o in OUTCOMES}
    generated = sorted(by["ok"] + by["score_raises"])
    assert report == {
        "generated": len(generated),
        "skipped_no_key": len(by["no_key"]),
        "skipped_exists": len(by["exists"]),
        "errors": len(by["provider_raises"]) + len(by["register_raises"]),
        "by_provider": {s: 1 for s in generated},
    }
    # a provider is paid for iff it has a key and no output yet, and gets the photo and its key
    runnable = {s for s, o in plan.items() if o not in ("no_key", "exists")}
    idx = {s: i for i, s in enumerate(plan)}
    assert sorted(called) == sorted((s, b"photo", f"k{idx[s]}") for s in runnable)
    # every output it registers carries its api: source and provenance meta
    registered = sorted(runnable - set(by["provider_raises"]))
    assert sorted(c["generator_slug"] for c in ingest.calls) == registered
    for c in ingest.calls:
        s = c["generator_slug"]
        assert c["source"] == f"api:{s}"
        assert c["task_id"] == 7
        assert c["data"] == f"glb-{s}".encode()
        assert c["meta"] == {
            "depiction": "whole_plant",
            "provider": s,
            "input_image": "reference/r.jpg",
        }
    assert sorted(scored) == (generated if with_scorer else [])
    assert db.rollbacks == len(by["register_raises"]) + (
        len(by["score_raises"]) if with_scorer else 0
    )


@PROPS
@given(plan=st.dictionaries(slug_st, st.sampled_from(["ok", "exists"]), max_size=8))
def test_without_skip_existing_held_outputs_are_regenerated(plan):
    called = []

    def make(slug):
        def fn(image_bytes, *, api_key):
            called.append(slug)
            return slug.encode()

        return fn

    providers = {s: (make(s), "K", s) for s in plan}
    db = _FakeDB([s for s, o in plan.items() if o == "exists"])
    with mock.patch.object(gar, "ingest", _FakeIngest(set())), mock.patch("builtins.print"):
        report = gar.generate_api_recon(
            db, b"p", providers=providers, env={"K": "k"}, task_title="t", skip_existing=False
        )
    assert (report["generated"], report["skipped_exists"]) == (len(plan), 0)
    assert sorted(called) == sorted(plan)
