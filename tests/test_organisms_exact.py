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
    Generator,
    ModelOutput,
    Task,
)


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
