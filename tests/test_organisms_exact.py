"""Exact values for every function in `app.organisms`, the per-organism pages (#195).

tests/test_organism_pages.py pins the decisions behind these pages (one page per organism, the
gallery key, no hidden generator, no rank in the description) against the suite's shared
database, so its assertions are about membership: a name is on the page, a count is above zero.
The nightly mutation run found what that leaves open: the counts, the ordering, the fallbacks and
the exact text could all change unseen. Every assertion here compares whole returned values to
literals.

The database tests get a private in-memory database. The shared one holds tasks, generators and
votes other modules commit, and `organism_index` and `generator_display_names` read the whole
table, so an exact list or name on it could not tell a right answer from a wrong one.
"""

from __future__ import annotations

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session

from app import config, organisms, service
from app.models import (
    Base,
    Category,
    Comparison,
    Criterion,
    Generator,
    ModelOutput,
    Task,
    TaskDifficulty,
    Vote,
)

# --- the pure helpers -----------------------------------------------------------------


def test_binomial_of_title_takes_the_stripped_text_before_the_first_em_dash():
    assert organisms.binomial_of_title("Zea mays — single-image → 3D reconstruction") == "Zea mays"
    assert organisms.binomial_of_title("  Zea mays  —  a — b") == "Zea mays"
    assert organisms.binomial_of_title("Rosa") == "Rosa"
    assert organisms.binomial_of_title("  Rosa canina ") == "Rosa canina"
    # A hyphen or an en dash is not the separator.
    assert organisms.binomial_of_title("Zea mays - x") == "Zea mays - x"
    assert organisms.binomial_of_title("Zea mays – x") == "Zea mays – x"
    assert organisms.binomial_of_title("— untitled") == ""


def test_url_slug_lowers_and_hyphenates_the_gallery_key():
    assert organisms.url_slug("Zea mays") == "zea-mays"
    assert organisms.url_slug("Canis lupus familiaris") == "canis-lupus-familiaris"
    assert organisms.url_slug("Rosa") == "rosa"
    assert organisms.url_slug("Zea_mays x") == "zea-mays-x"


def test_gallery_slug_swaps_every_hyphen_back_and_nothing_else():
    assert organisms.gallery_slug("canis-lupus-familiaris") == "canis_lupus_familiaris"
    assert organisms.gallery_slug("rosa") == "rosa"
    assert organisms.gallery_slug("zea_mays") == "zea_mays"


def test_breadcrumbs_is_the_three_step_trail_with_absolute_urls():
    org = {"binomial": "Zea mays", "slug": "zea-mays"}

    assert organisms.breadcrumbs(org, "https://example.test") == {
        "@context": "https://schema.org",
        "@type": "BreadcrumbList",
        "itemListElement": [
            {
                "@type": "ListItem",
                "position": 1,
                "name": "Home",
                "item": "https://example.test/",
            },
            {
                "@type": "ListItem",
                "position": 2,
                "name": "Organisms",
                "item": "https://example.test/organisms",
            },
            {
                "@type": "ListItem",
                "position": 3,
                "name": "Zea mays",
                "item": "https://example.test/organisms/zea-mays",
            },
        ],
    }


def _org(n_outputs, paradigms):
    return {
        "binomial": "Zea mays",
        "n_outputs": n_outputs,
        "models": [{"paradigm": p} for p in paradigms],
    }


def test_meta_description_counts_outputs_generators_and_methods_in_plural():
    text = organisms.meta_description(_org(5, ["image_recon", "image_recon", "text_native"]))

    assert text == (
        "Zea mays: 5 AI-generated 3D models from 3 generators, across 2 generation methods, "
        "compared blind against reference photographs of the real organism on Taxon3D."
    )


def test_meta_description_uses_the_singular_for_exactly_one():
    text = organisms.meta_description(_org(1, ["image_recon"]))

    assert text == (
        "Zea mays: 1 AI-generated 3D model from 1 generator, across 1 generation method, "
        "compared blind against reference photographs of the real organism on Taxon3D."
    )


def test_meta_description_leaves_out_the_methods_clause_when_no_model_has_a_paradigm():
    # Untagged generators ("" paradigm) are not a generation method.
    text = organisms.meta_description(_org(2, ["", ""]))
    assert text == (
        "Zea mays: 2 AI-generated 3D models from 2 generators, "
        "compared blind against reference photographs of the real organism on Taxon3D."
    )
    # Zero is plural too, and a page with no models has no methods clause either.
    assert organisms.meta_description(_org(0, [])) == (
        "Zea mays: 0 AI-generated 3D models from 0 generators, "
        "compared blind against reference photographs of the real organism on Taxon3D."
    )
    # One tagged model among untagged ones is one method.
    assert organisms.meta_description(_org(3, ["", "video", ""])) == (
        "Zea mays: 3 AI-generated 3D models from 3 generators, across 1 generation method, "
        "compared blind against reference photographs of the real organism on Taxon3D."
    )


# --- the database helpers ---------------------------------------------------------------


@pytest.fixture
def db(monkeypatch):
    # The production hide rules, narrowed to names this database controls.
    monkeypatch.setattr(config, "APP_HIDDEN_GENERATOR_SLUGS", frozenset({"hidden-gen"}))
    monkeypatch.setattr(config, "APP_HIDDEN_SOURCES", frozenset())
    monkeypatch.setattr(config, "APP_HIDDEN_PARADIGMS", frozenset())
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    session = Session(engine)
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


def _add(db, obj):
    db.add(obj)
    db.flush()
    return obj


def _category(db, slug, name=None):
    return _add(db, Category(slug=slug, name=name or f"{slug} category"))


def _task(db, cat, title, *, active=True, prompt="p"):
    return _add(db, Task(category_id=cat.id, title=title, prompt=prompt, active=active))


def _gen(db, slug, name, paradigm="image_recon"):
    return _add(db, Generator(slug=slug, name=name, kind="model", paradigm=paradigm))


def _out(db, task, gen, *, gold=False, hidden=False, n_comparisons=0):
    import datetime as dt

    return _add(
        db,
        ModelOutput(
            task_id=task.id,
            generator_id=gen.id if gen is not None else 9999,
            asset_path=f"t{task.id}-g{getattr(gen, 'id', 0)}-{gold}-{hidden}.glb",
            is_gold=gold,
            hidden_at=dt.datetime(2026, 1, 1) if hidden else None,
            n_comparisons=n_comparisons,
        ),
    )


def test_active_tasks_come_back_in_id_order_even_where_an_unordered_scan_would_not(db, monkeypatch):
    """Without an ORDER BY a database may return rows in any order (Postgres does), but SQLite
    happens to return them by id, which hid a dropped `order_by(Task.id)`. Its
    reverse_unordered_selects pragma returns every unordered query backwards."""
    from sqlalchemy import select

    db.execute(text("PRAGMA reverse_unordered_selects = ON"))
    plants = _category(db, "plants", "Plants")
    fungi = _category(db, "fungi", "Fungi")
    first = _task(db, plants, "Zea mays — recon")
    second = _task(db, fungi, "zea mays — plausibility")
    _task(db, plants, "Rosa — retired", active=False)
    third = _task(db, plants, "Rosa — recon")
    db.commit()
    # The pragma is on: an unordered query comes back newest first.
    assert list(db.execute(select(Task.id).where(Task.active.is_(True))).scalars()) == [
        third.id,
        second.id,
        first.id,
    ]

    tasks = organisms._active_tasks(db)

    assert [t.id for t in tasks] == [first.id, second.id, third.id]
    # So the first task is the one that names a page and its kingdom...
    zea = next(r for r in organisms.organism_index(db) if r["slug"] == "zea-mays")
    assert (zea["binomial"], zea["kingdom"]) == ("Zea mays", "plants")
    monkeypatch.setattr(service, "reference_images_for_task", lambda _db, t: [])
    org = organisms.build_organism(db, "zea-mays")
    assert (org["binomial"], org["kingdom"], org["category"]) == ("Zea mays", "plants", "Plants")
    assert [t["id"] for t in org["tasks"]] == [first.id, second.id]


def test_organism_index_counts_each_organism_once_in_kingdom_then_name_order(db):
    plants = _category(db, "plants")
    synth = _category(db, "synthetic-plants")
    fungi = _category(db, "fungi")
    animals = _category(db, "animals")
    other = _category(db, "molecules")
    gen = _gen(db, "g1", "Gen one")

    # First, so skipping it must not end the walk: it has no organism to page.
    _task(db, plants, "— no binomial")
    # Seeded out of order on purpose: the index orders by kingdom, then binomial.
    dog = _task(db, animals, "Canis lupus — recon")
    zea_a = _task(db, plants, "Zea mays — recon")
    zea_b = _task(db, synth, "Zea mays — plausibility")  # same organism, second task
    amanita = _task(db, fungi, "Amanita muscaria — recon")
    abies = _task(db, plants, "abies alba — recon")  # lower-case sorts with A, not after Z
    mol = _task(db, other, "Insulin — fold")
    _task(db, plants, "Retired plant — recon", active=False)  # not in the live corpus

    for task, n in ((dog, 1), (zea_a, 2), (zea_b, 1), (amanita, 0), (abies, 1), (mol, 1)):
        for _ in range(n):
            _out(db, task, gen)
    # Neither a gold output nor a hidden one is a model output a reader can see.
    _out(db, zea_a, gen, gold=True)
    _out(db, zea_b, gen, hidden=True)
    db.commit()

    assert organisms.organism_index(db) == [
        {
            "slug": "abies-alba",
            "binomial": "abies alba",
            "kingdom": "plants",
            "n_tasks": 1,
            "n_outputs": 1,
        },
        {
            "slug": "zea-mays",
            "binomial": "Zea mays",
            "kingdom": "plants",
            "n_tasks": 2,
            "n_outputs": 3,
        },
        {
            "slug": "amanita-muscaria",
            "binomial": "Amanita muscaria",
            "kingdom": "fungi",
            "n_tasks": 1,
            "n_outputs": 0,
        },
        {
            "slug": "canis-lupus",
            "binomial": "Canis lupus",
            "kingdom": "animals",
            "n_tasks": 1,
            "n_outputs": 1,
        },
        {"slug": "insulin", "binomial": "Insulin", "kingdom": "all", "n_tasks": 1, "n_outputs": 1},
    ]


def test_organism_index_orders_each_kingdom_ahead_of_the_next(db):
    # One organism per kingdom, each named to sort BEFORE the kingdom ahead of it, so any two
    # kingdoms sharing a rank would be reordered by name.
    names = {"plants": "Zz plant", "fungi": "Yy fungus", "animals": "Xx animal", "misc": "Ww misc"}
    for slug, binomial in names.items():
        _task(db, _category(db, slug), f"{binomial} — recon")
    db.commit()

    rows = organisms.organism_index(db)

    assert [(r["kingdom"], r["binomial"]) for r in rows] == [
        ("plants", "Zz plant"),
        ("fungi", "Yy fungus"),
        ("animals", "Xx animal"),
        ("all", "Ww misc"),
    ]


def test_organism_index_sorts_names_without_regard_to_case(db):
    plants = _category(db, "plants")
    # By code point, "B" < "a" and "_" sorts between the cases; folded to lower case,
    # "a_b" < "aab" < "b".
    for binomial in ("aab", "B", "a_b"):
        _task(db, plants, f"{binomial} — recon")
    db.commit()

    assert [r["binomial"] for r in organisms.organism_index(db)] == ["a_b", "aab", "B"]


def test_organism_index_of_an_empty_corpus_is_empty(db):
    assert organisms.organism_index(db) == []
    # Positive control: one live task is one row.
    _task(db, _category(db, "fungi"), "Morchella esculenta — recon")
    db.commit()
    assert [r["slug"] for r in organisms.organism_index(db)] == ["morchella-esculenta"]


def _vote(db, task, out_a, out_b, crit, *, gold=False, winner="a"):
    c = _add(
        db,
        Comparison(
            task_id=task.id,
            output_a_id=out_a.id,
            output_b_id=out_b.id,
            criterion_id=crit.id,
            session_id="s",
            is_gold=gold,
        ),
    )
    return _add(db, Vote(comparison_id=c.id, winner=winner, session_id="s"))


@pytest.fixture
def zea(db, monkeypatch):
    """One organism on two live tasks, plus everything build_organism must leave out.

    The two tasks spell the binomial differently ("Zea mays", "zea mays": one slug) and sit in
    different categories, so which task supplies the binomial and the kingdom is visible.
    `n_comparisons` is matchmaking's counter; its values here are ones no vote count may show.
    """
    plants = _category(db, "plants", "Plants Fixture")
    fungi = _category(db, "fungi", "Fungi Fixture")
    t1 = _task(db, plants, "Zea mays — recon", prompt="p1")
    t2 = _task(db, fungi, "zea mays — plausibility", prompt="p2")
    retired = _task(db, plants, "Zea mays — old", active=False)
    rosa = _task(db, plants, "Rosa — recon")

    alpha = _gen(db, "alpha", "alpha")  # image_recon
    beta = _gen(db, "beta", "Beta")  # image_recon, ties alpha on votes: name decides, folded
    gamma = _gen(db, "gamma", "Gamma", "text_native")  # more votes than ccc, sorts after by name
    ccc = _gen(db, "ccc", "Ccc", "text_native")
    delta = _gen(db, "delta", "Delta", "")  # untagged: after every known paradigm
    eps = _gen(db, "eps", "Epsilon", "custom_x")  # unknown paradigm: shown raw, ranked last
    hidden = _gen(db, "hidden-gen", "Hidden")

    a1 = _out(db, t1, alpha, n_comparisons=3)
    b1 = _out(db, t1, beta, n_comparisons=7)
    _out(db, t1, gamma, n_comparisons=1)
    _out(db, t1, delta, n_comparisons=2)
    _out(db, t1, eps)
    # An app-hidden generator's output is counted among the task's outputs but not credited
    # to a model, and so is one whose generator row is gone.
    _out(db, t1, hidden, n_comparisons=50)
    _out(db, t1, None, n_comparisons=50)
    _out(db, t1, alpha, gold=True, n_comparisons=100)
    _out(db, t1, beta, hidden=True, n_comparisons=100)
    # A gold output and an app-hidden generator's AHEAD of t2's visible ones: skipping either
    # must not end the task's walk.
    _out(db, t2, gamma, gold=True, n_comparisons=100)
    _out(db, t2, hidden, n_comparisons=50)
    a2 = _out(db, t2, alpha, n_comparisons=4)
    g2 = _out(db, t2, gamma, n_comparisons=2)
    c2 = _out(db, t2, ccc, n_comparisons=1)
    c2_hidden = _out(db, t2, ccc, hidden=True)
    _out(db, retired, alpha, n_comparisons=100)
    r1 = _out(db, rosa, alpha, n_comparisons=100)

    crit = _add(db, Criterion(slug="overall", name="Overall"))
    _vote(db, t1, a1, b1, crit)
    _vote(db, t1, b1, a1, crit)
    _vote(db, t1, a1, b1, crit, gold=True)  # a gold check is not a human vote
    _vote(db, t1, a1, b1, crit, winner="bad")  # "both bad" ranks nobody
    _vote(db, t1, a1, b1, _add(db, Criterion(slug="fidelity", name="Fidelity")))  # not ranked on
    _vote(db, t2, a2, c2, crit)  # never ranked across methods
    _vote(db, t2, g2, c2, crit)
    _vote(db, t2, c2_hidden, g2, crit, winner="tie")  # its vote stands; the output is not shown
    _vote(db, rosa, r1, r1, crit)  # another organism's
    _add(  # a comparison never voted on
        db,
        Comparison(
            task_id=t1.id,
            output_a_id=a1.id,
            output_b_id=b1.id,
            criterion_id=crit.id,
            session_id="s",
        ),
    )
    _add(db, TaskDifficulty(task_id=t2.id, tier="hard"))
    _add(db, TaskDifficulty(task_id=rosa.id, tier="easy"))
    db.commit()

    refs = {
        t1.id: [
            {"url": "u1", "credit": "c1"},
            {"url": "", "credit": "no url"},
            {"credit": "no url key"},
            {"url": "u2", "credit": "c2"},
        ],
        t2.id: [{"url": "u1", "credit": "the same photo again"}, {"url": "u3", "credit": "c3"}],
    }

    def references(session, task):
        assert session is db  # the page's own session, not None
        return refs.get(task.id, [])

    monkeypatch.setattr(service, "reference_images_for_task", references)
    return {"t1": t1.id, "t2": t2.id}


def test_build_organism_returns_the_whole_page(db, zea):
    org = organisms.build_organism(db, "zea-mays")

    assert org == {
        "slug": "zea-mays",
        "binomial": "Zea mays",
        "kingdom": "plants",
        "kingdom_label": "Plants",
        "kingdom_emoji": "🌿",
        "category": "Plants Fixture",
        "tier": "hard",
        "tasks": [
            {
                "id": zea["t1"],
                "title": "Zea mays — recon",
                "prompt": "p1",
                "tier": None,
                "votes": 2,
                "n_outputs": 7,
            },
            {
                "id": zea["t2"],
                "title": "zea mays — plausibility",
                "prompt": "p2",
                "tier": "hard",
                "votes": 2,
                "n_outputs": 4,
            },
        ],
        "models": [
            {
                "slug": "alpha",
                "name": "alpha",
                "paradigm": "image_recon",
                "paradigm_display": "Image→3D reconstruction",
                "outputs": 2,
                "votes": 2,
            },
            {
                "slug": "beta",
                "name": "Beta",
                "paradigm": "image_recon",
                "paradigm_display": "Image→3D reconstruction",
                "outputs": 1,
                "votes": 2,
            },
            {
                "slug": "gamma",
                "name": "Gamma",
                "paradigm": "text_native",
                "paradigm_display": "Text→3D (native)",
                "outputs": 2,
                "votes": 2,
            },
            {
                "slug": "ccc",
                "name": "Ccc",
                "paradigm": "text_native",
                "paradigm_display": "Text→3D (native)",
                "outputs": 1,
                "votes": 1,
            },
            {
                "slug": "delta",
                "name": "Delta",
                "paradigm": "",
                "paradigm_display": "",
                "outputs": 1,
                "votes": 0,
            },
            {
                "slug": "eps",
                "name": "Epsilon",
                "paradigm": "custom_x",
                "paradigm_display": "custom_x",
                "outputs": 1,
                "votes": 0,
            },
        ],
        "references": [
            {"url": "u1", "credit": "c1"},
            {"url": "u2", "credit": "c2"},
            {"url": "u3", "credit": "c3"},
        ],
        "n_outputs": 11,
        "votes": 4,
    }


def test_build_organism_names_each_model_by_its_display_name_or_else_its_own(db, zea, monkeypatch):
    real = service.generator_display_names

    def display_names(session):
        names = real(session)
        alpha_id = next(gid for gid, name in names.items() if name == "alpha")
        return {alpha_id: "Alpha via fal"}  # every other generator falls back to Generator.name

    monkeypatch.setattr(service, "generator_display_names", display_names)

    org = organisms.build_organism(db, "zea-mays")

    assert [m["name"] for m in org["models"]] == [
        "Alpha via fal",
        "Beta",
        "Gamma",
        "Ccc",
        "Delta",
        "Epsilon",
    ]


def test_build_organism_of_a_task_with_no_category_or_tier_is_kingdomless(db, monkeypatch):
    monkeypatch.setattr(service, "reference_images_for_task", lambda _db, t: [])
    gen = _gen(db, "g", "G")
    # A category row that is gone (SQLite does not enforce the key here) and no difficulty tier.
    t = _add(db, Task(category_id=9999, title="Orphanus — recon", prompt="p"))
    _out(db, t, gen)
    _task(db, _category(db, "fungi"), "Fungus — recon")
    db.commit()

    org = organisms.build_organism(db, "orphanus")

    assert org == {
        "slug": "orphanus",
        "binomial": "Orphanus",
        "kingdom": "all",
        "kingdom_label": "All kingdoms",
        "kingdom_emoji": "🧬",
        "category": "",
        "tier": None,
        "tasks": [
            {
                "id": t.id,
                "title": "Orphanus — recon",
                "prompt": "p",
                "tier": None,
                "votes": 0,
                "n_outputs": 1,
            }
        ],
        "models": [
            {
                "slug": "g",
                "name": "G",
                "paradigm": "image_recon",
                "paradigm_display": "Image→3D reconstruction",
                "outputs": 1,
                "votes": 0,
            }
        ],
        "references": [],
        "n_outputs": 1,
        "votes": 0,
    }
    # The index files it under "all" too, after every kingdom.
    assert organisms.organism_index(db) == [
        {"slug": "fungus", "binomial": "Fungus", "kingdom": "fungi", "n_tasks": 1, "n_outputs": 0},
        {
            "slug": "orphanus",
            "binomial": "Orphanus",
            "kingdom": "all",
            "n_tasks": 1,
            "n_outputs": 1,
        },
    ]
    # The other organism in the same database is its own page, and an unknown slug is none.
    assert organisms.build_organism(db, "fungus")["kingdom"] == "fungi"
    assert organisms.build_organism(db, "nope") is None


def test_build_organism_has_no_page_for_tasks_the_index_files_under_no_organism(db, monkeypatch):
    """A title with nothing before its em dash names no organism, so the index skips it. The
    page builder used to match it anyway: its slug is "", and `build_organism(db, "")` returned
    a page with an empty binomial that the hub, the sitemap and the task catalog all say does
    not exist."""
    monkeypatch.setattr(service, "reference_images_for_task", lambda _db, t: [])
    plants = _category(db, "plants")
    gen = _gen(db, "g", "G")
    nameless = _task(db, plants, "— untitled recon")
    _out(db, nameless, gen)
    _task(db, plants, "   —   also untitled")
    rosa = _task(db, plants, "Rosa — recon")
    _out(db, rosa, gen)
    db.commit()

    assert [r["slug"] for r in organisms.organism_index(db)] == ["rosa"]
    assert organisms.build_organism(db, "") is None
    # Positive control: the named organism beside them still has its page, and only its task.
    org = organisms.build_organism(db, "rosa")
    assert [t["id"] for t in org["tasks"]] == [rosa.id]
    assert org["n_outputs"] == 1


def test_build_organism_ignores_a_retired_task_even_when_it_is_the_only_one(db, monkeypatch):
    monkeypatch.setattr(service, "reference_images_for_task", lambda _db, t: [])
    plants = _category(db, "plants")
    _task(db, plants, "Hordeum vulgare — recon", active=False)
    _task(db, plants, "Rosa — recon")
    db.commit()

    assert organisms.build_organism(db, "hordeum-vulgare") is None
    assert organisms.build_organism(db, "rosa")["binomial"] == "Rosa"


def test_build_organism_in_a_category_no_kingdom_claims_is_under_all(db, monkeypatch):
    monkeypatch.setattr(service, "reference_images_for_task", lambda _db, t: [])
    _task(db, _category(db, "molecules", "Molecules"), "Insulin — fold")
    db.commit()

    org = organisms.build_organism(db, "insulin")

    assert (org["kingdom"], org["kingdom_label"], org["kingdom_emoji"], org["category"]) == (
        "all",
        "All kingdoms",
        "🧬",
        "Molecules",
    )
    # Positive control: a mapped category names its kingdom.
    _task(db, _category(db, "animals", "Animals"), "Canis lupus — recon")
    db.commit()
    dog = organisms.build_organism(db, "canis-lupus")
    assert (dog["kingdom"], dog["kingdom_label"], dog["kingdom_emoji"]) == (
        "animals",
        "Animals",
        "🐾",
    )


def test_build_organism_breaks_a_tie_on_the_name_folded_to_lower_case(db, monkeypatch):
    monkeypatch.setattr(service, "reference_images_for_task", lambda _db, t: [])
    t = _task(db, _category(db, "plants"), "Rosa — recon")
    # Same paradigm, same votes. Folded to lower case "a_x" < "aax" < "b"; by code point, or
    # folded to upper case, the order differs.
    for slug, name in (("g1", "aax"), ("g2", "B"), ("g3", "a_x")):
        _out(db, t, _gen(db, slug, name), n_comparisons=1)
    db.commit()

    assert [m["name"] for m in organisms.build_organism(db, "rosa")["models"]] == [
        "a_x",
        "aax",
        "B",
    ]


def test_active_tasks_loads_categories_outputs_and_generators_in_two_queries(db):
    from sqlalchemy import event

    plants = _category(db, "plants")
    fungi = _category(db, "fungi")
    gens = [_gen(db, f"g{i}", f"G{i}") for i in range(3)]
    for i, cat in enumerate((plants, fungi, plants, fungi)):
        task = _task(db, cat, f"Taxon{i} — recon")
        for gen in gens:
            _out(db, task, gen)
    db.commit()
    db.expunge_all()

    statements = []

    def count(*_args, **_kw):
        statements.append(1)

    engine = db.get_bind()
    event.listen(engine, "before_cursor_execute", count)
    try:
        tasks = organisms._active_tasks(db)
        walked = [(t.category.slug, sorted(o.generator.slug for o in t.outputs)) for t in tasks]
    finally:
        event.remove(engine, "before_cursor_execute", count)

    assert walked == [
        ("plants", ["g0", "g1", "g2"]),
        ("fungi", ["g0", "g1", "g2"]),
        ("plants", ["g0", "g1", "g2"]),
        ("fungi", ["g0", "g1", "g2"]),
    ]
    # Tasks with their categories joined, then every output with its generator in one more.
    assert len(statements) == 2
