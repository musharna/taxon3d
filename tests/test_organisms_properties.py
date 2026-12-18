"""Hypothesis properties of `app.organisms`, the per-organism pages.

tests/test_organisms_exact.py compares whole values for hand-built corpora; this file states
what must hold for any corpus and lets Hypothesis look for one that breaks it:

* the title helpers: the binomial is stripped, holds no em dash and is a fixpoint; the URL slug
  has no space, underscore or capital and is a fixpoint; it is the gallery key with its
  separator swapped (for names without a hyphen; see the hyphen note below);
* the index and the page builder agree: a slug has a page iff the index lists it, and the
  page's binomial, kingdom, task count and output count are the index row's;
* the index is ordered by kingdom, then by binomial folded to lower case, and lists each
  organism once;
* breadcrumbs and the meta description are well formed for any organism.

The 2026-12-15 pass that wrote this file found one input that broke the agreement property (a
title with nothing before its em dash: no index row, but a page under the slug ""); its minimal
regression test is in tests/test_organisms_exact.py.

Every database property gets a private in-memory SQLite database per example, and
`service.reference_images_for_task` is replaced for the run, so nothing reads storage, the
shared test database or the network. Every test is derandomized and writes no example database.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import json
from unittest import mock

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app import config, organisms, service
from app.models import Base, Category, Generator, ModelOutput, Task
from app.service import _gallery_slug

_SETTINGS = settings(
    max_examples=150,
    derandomize=True,
    database=None,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
_DB_SETTINGS = settings(
    max_examples=60,
    derandomize=True,
    database=None,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)

# Free text that reaches the title helpers: any character, with the separators that matter
# (em dash, en dash, hyphen, underscore, spaces) drawn often enough to collide.
_title_text = st.text(
    alphabet=st.one_of(
        st.sampled_from(list("—–-_  \tAaZzéÉ×")),
        st.characters(blacklist_categories=("Cs",)),
    ),
    max_size=40,
)


# --- the title helpers ------------------------------------------------------------------


@_SETTINGS
@given(_title_text)
def test_binomial_is_stripped_dashless_and_a_fixpoint(title):
    binomial = organisms.binomial_of_title(title)

    assert "—" not in binomial
    assert binomial == binomial.strip()
    assert organisms.binomial_of_title(binomial) == binomial
    # It is the text before the first em dash: the title starts with it once stripped.
    assert title.strip().startswith(binomial)


@_SETTINGS
@given(_title_text)
def test_url_slug_is_lowercase_hyphenated_and_a_fixpoint(title):
    binomial = organisms.binomial_of_title(title)
    slug = organisms.url_slug(binomial)

    assert " " not in slug
    assert "_" not in slug
    assert slug == slug.lower()
    assert organisms.url_slug(slug) == slug
    # Empty in, empty out, and only then: a named organism always has a non-empty slug.
    assert (slug == "") == (binomial == "")


@_SETTINGS
@given(_title_text)
def test_the_gallery_key_is_the_url_slug_with_its_separator_swapped_back(title):
    binomial = organisms.binomial_of_title(title)
    # A hyphen already in the name (Hibiscus rosa-sinensis) is indistinguishable from a
    # swapped separator once it is in the URL, so `gallery_slug` cannot invert it. Nothing
    # calls `gallery_slug` today; the PR that added this file lists it as an owner decision.
    if "-" in binomial:
        return

    assert organisms.gallery_slug(organisms.url_slug(binomial)) == _gallery_slug(title)
    assert organisms.url_slug(binomial) == _gallery_slug(title).replace("_", "-")


# --- breadcrumbs and the meta description -------------------------------------------------

_binomial = _title_text.map(organisms.binomial_of_title).filter(bool)
_paradigm = st.sampled_from(["", "image_recon", "text_native", "video", "custom_x"])


@_SETTINGS
@given(_binomial, st.sampled_from(["", "https://example.test", "http://x:8000"]))
def test_breadcrumbs_are_three_numbered_steps_under_the_base_url(binomial, base_url):
    slug = organisms.url_slug(binomial)
    crumbs = organisms.breadcrumbs({"binomial": binomial, "slug": slug}, base_url)

    items = crumbs["itemListElement"]
    assert [i["position"] for i in items] == [1, 2, 3]
    assert [i["name"] for i in items] == ["Home", "Organisms", binomial]
    assert [i["item"] for i in items] == [
        f"{base_url}/",
        f"{base_url}/organisms",
        f"{base_url}/organisms/{slug}",
    ]
    # The template serialises it with `tojson`, so it must be JSON all the way down.
    assert json.loads(json.dumps(crumbs)) == crumbs


@_SETTINGS
@given(_binomial, st.integers(min_value=0, max_value=10**6), st.lists(_paradigm, max_size=8))
def test_meta_description_counts_truthfully_and_claims_no_rank(binomial, n_outputs, paradigms_):
    org = {
        "binomial": binomial,
        "n_outputs": n_outputs,
        "models": [{"paradigm": p} for p in paradigms_],
    }

    text = organisms.meta_description(org)

    outputs = "AI-generated 3D model" if n_outputs == 1 else "AI-generated 3D models"
    generators = "generator" if len(paradigms_) == 1 else "generators"
    assert text.startswith(f"{binomial}: {n_outputs} {outputs} from {len(paradigms_)} {generators}")
    methods = len({p for p in paradigms_ if p})
    if methods:
        method = "generation method" if methods == 1 else "generation methods"
        assert f", across {methods} {method}," in text
    else:
        assert "across" not in text.removeprefix(binomial)
    assert text.endswith(
        "compared blind against reference photographs of the real organism on Taxon3D."
    )


# --- the index and the page builder -----------------------------------------------------

# Few names, several spellings of each, so tasks share an organism, differ only in case or
# separator, or name none at all.
_corpus_title = st.tuples(
    st.sampled_from(
        ["Zea mays", "zea mays", "Zea_mays", "Rosa", "ROSA", "Amanita muscaria", "", "  ", "x-y"]
    ),
    st.sampled_from([" — recon", "— plausibility", "", " – en dash", " — a — b"]),
).map("".join)
_category_slug = st.sampled_from(["plants", "synthetic-plants", "fungi", "animals", "misc", None])
_task_spec = st.tuples(
    _corpus_title,
    _category_slug,
    st.booleans(),  # active
    st.lists(st.sampled_from(["plain", "gold", "hidden", "hidden-gen"]), max_size=3),
)


_HIDDEN_AT = dt.datetime(2026, 1, 1)


@contextlib.contextmanager
def _corpus(specs):
    """A private in-memory database holding one task per spec, with no reference photos."""
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    db = Session(engine)
    patches = [
        mock.patch.object(config, "APP_HIDDEN_GENERATOR_SLUGS", frozenset({"hidden-gen"})),
        mock.patch.object(config, "APP_HIDDEN_SOURCES", frozenset()),
        mock.patch.object(config, "APP_HIDDEN_PARADIGMS", frozenset()),
        mock.patch.object(service, "reference_images_for_task", lambda _db, _t: []),
    ]
    try:
        for p in patches:
            p.start()
        cats = {}
        for slug in ("plants", "synthetic-plants", "fungi", "animals", "misc"):
            cats[slug] = Category(slug=slug, name=f"{slug} category")
            db.add(cats[slug])
        gens = {
            "plain": Generator(slug="g", name="G", kind="model", paradigm="image_recon"),
            "hidden-gen": Generator(slug="hidden-gen", name="H", kind="model"),
        }
        db.add_all(gens.values())
        db.flush()
        for i, (title, cat_slug, active, outs) in enumerate(specs):
            cat_id = cats[cat_slug].id if cat_slug else 9999  # a category row that is gone
            task = Task(category_id=cat_id, title=title, prompt="p", active=active)
            db.add(task)
            db.flush()
            for j, kind in enumerate(outs):
                gen = gens["hidden-gen" if kind == "hidden-gen" else "plain"]
                db.add(
                    ModelOutput(
                        task_id=task.id,
                        generator_id=gen.id,
                        asset_path=f"t{i}-{j}.glb",
                        is_gold=kind == "gold",
                        hidden_at=_HIDDEN_AT if kind == "hidden" else None,
                    )
                )
        db.commit()
        yield db
    finally:
        for p in reversed(patches):
            p.stop()
        db.close()
        engine.dispose()


_KINGDOM_ORDER = {"plants": 0, "fungi": 1, "animals": 2, "all": 3}


@_DB_SETTINGS
@given(st.lists(_task_spec, max_size=8))
def test_the_index_lists_each_named_organism_once_in_kingdom_then_name_order(specs):
    with _corpus(specs) as db:
        rows = organisms.organism_index(db)

    slugs = [r["slug"] for r in rows]
    assert len(slugs) == len(set(slugs))
    assert "" not in slugs
    keys = [(_KINGDOM_ORDER[r["kingdom"]], r["binomial"].lower()) for r in rows]
    assert keys == sorted(keys)
    named_active = [s for s in specs if s[2] and organisms.binomial_of_title(s[0])]
    assert sum(r["n_tasks"] for r in rows) == len(named_active)
    assert {r["slug"] for r in rows} == {
        organisms.url_slug(organisms.binomial_of_title(s[0])) for s in named_active
    }
    for r in rows:
        assert r["slug"] == organisms.url_slug(r["binomial"])
        assert r["n_outputs"] >= 0


@_DB_SETTINGS
@given(st.lists(_task_spec, max_size=8), st.sampled_from(["", "zea-mays", "rosa", "nope", "x-y"]))
def test_a_slug_has_a_page_iff_the_index_lists_it_and_they_agree(specs, probe):
    with _corpus(specs) as db:
        rows = {r["slug"]: r for r in organisms.organism_index(db)}
        pages = {slug: organisms.build_organism(db, slug) for slug in [*rows, probe]}

    for slug, page in pages.items():
        if slug not in rows:
            assert page is None, f"{slug!r} has a page the index does not list"
            continue
        row = rows[slug]
        assert page is not None, f"{slug!r} is listed but has no page"
        assert page["slug"] == slug
        assert (page["binomial"], page["kingdom"]) == (row["binomial"], row["kingdom"])
        assert len(page["tasks"]) == row["n_tasks"]
        assert page["n_outputs"] == row["n_outputs"] == sum(t["n_outputs"] for t in page["tasks"])
        assert page["votes"] == sum(t["votes"] for t in page["tasks"])
        # Every task on the page is a live task of this organism, each once.
        ids = [t["id"] for t in page["tasks"]]
        assert ids == sorted(set(ids))
        assert all(
            organisms.url_slug(organisms.binomial_of_title(t["title"])) == slug
            for t in page["tasks"]
        )
        # An app-hidden generator is never credited, and credited outputs are a subset.
        assert [m["slug"] for m in page["models"]] in ([], ["g"])
        assert sum(m["outputs"] for m in page["models"]) <= page["n_outputs"]
