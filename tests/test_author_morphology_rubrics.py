"""`scripts/author_morphology_rubrics.py`: the authored morphology rubrics' loader.

`--commit` assembles every taxon's rubric with the live Wikidata backbone, HEAD-checks every
citation, then writes one TraitRubric row per taxon, committing each as it goes. Every network
call is stubbed here (`_live_wikidata_sparql`, `_resolve_url`) and `--commit` writes to a private
in-memory database, so no test reaches Wikidata, Wikispecies or the suite's shared database.
"""

from __future__ import annotations

import json

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

import app.database
from app.models import Base, Category, Task, TraitRubric
from app.trait_morphology import MORPHOLOGY_TRAITS, WIKISPECIES_URL
from app.trait_sources import WIKIDATA_PROPERTY_MAP
from scripts import author_morphology_rubrics as amr
from scripts.author_morphology_rubrics import assemble_all, main, verify_resolves
from scripts.build_trait_rubrics import validate_trait

TAXA = list(MORPHOLOGY_TRAITS)


@pytest.fixture
def study_db(monkeypatch):
    """A private in-memory study DB that `main --commit` opens through app.database."""
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine)
    monkeypatch.setattr(app.database, "SessionLocal", factory)
    try:
        yield factory
    finally:
        engine.dispose()


def _rows(factory) -> dict[str, list[dict]]:
    with factory() as db:
        return {r.taxon: json.loads(r.traits_json) for r in db.query(TraitRubric)}


def _no_wikidata(taxon):
    return None


# --- assemble_all ----------------------------------------------------------------------------


def test_assemble_all_covers_six_taxa():
    res = assemble_all(sparql_fn=lambda taxon: None)
    assert len(res) == 6
    for taxon, traits in res.items():
        assert len(traits) >= 8
        assert all(t["source_tier"] in ("db", "ref") for t in traits)


def test_assemble_all_without_wikidata_is_exactly_the_authored_traits():
    res = assemble_all(sparql_fn=_no_wikidata)
    assert list(res) == TAXA
    for taxon, traits in res.items():
        assert traits == [
            {**t, "source_tier": "ref", "citation": WIKISPECIES_URL(taxon)}
            for t in MORPHOLOGY_TRAITS[taxon]
        ]


def test_assemble_all_drops_an_unusable_wikidata_value_and_names_it(caplog):
    """Regression: a Wikidata value that the write-time gate (validate_trait) refuses was
    passed on, so `--commit` raised inside upsert_rubric for that taxon. It is now dropped
    from that taxon's rubric, by name, and the taxon's other traits are kept."""

    def sparql(taxon):
        if taxon == "Pinus sylvestris":
            return {"qid": "Q1", "props": {"P2827": "variable", "P4000": "cone"}}
        return None

    res = assemble_all(sparql_fn=sparql)
    pine = res["Pinus sylvestris"]
    assert [t["key"] for t in pine if t["source_tier"] == "db"] == ["wd_fruit_type"]
    assert len(pine) == 1 + len(MORPHOLOGY_TRAITS["Pinus sylvestris"])
    for traits in res.values():
        for t in traits:
            validate_trait(t)
    # build_morphology_rubric drops the value first (PR #354) and names it through its logger,
    # which a script run prints on stderr; _validated's own stderr line is the second gate.
    assert [r.getMessage() for r in caplog.records if r.name == "app.trait_morphology"] == [
        "dropped Wikidata trait 'wd_flower_color'='variable' for 'Pinus sylvestris': "
        "not judgeable (no concrete value)"
    ]


def test_assemble_all_keeps_a_usable_wikidata_value(capsys):
    """Positive control for the drop above: the same property with a concrete value is kept."""

    def sparql(taxon):
        if taxon == "Pinus sylvestris":
            return {"qid": "Q1", "props": {"P2827": "yellow"}}
        return None

    pine = assemble_all(sparql_fn=sparql)["Pinus sylvestris"]
    assert pine[0] == {
        "key": "wd_flower_color",
        "trait_class": "color",
        "type": "categorical",
        "expected": "yellow",
        "visual": True,
        "citation": "https://www.wikidata.org/wiki/Q1",
        "source_detail": "Q1",
        "quote": "P2827=yellow",
        "source_tier": "db",
    }
    assert capsys.readouterr().err == ""


def test_assemble_all_raises_on_an_authored_trait_the_write_gate_refuses(monkeypatch):
    """An authored trait is code, not data: one the write-time gate refuses is an author bug
    and still fails the whole assembly, before anything is written. The authored check in
    build_morphology_rubric reads the taxon (so 'arabidopsis' passes for Arabidopsis) and
    validate_trait does not, so this trait passes the first and fails the second."""
    bad = {
        "key": "leaf_form",
        "trait_class": "organ_shape",
        "type": "qualitative",
        "expected": "arabidopsis-type rosette",
        "visual": "basal rosette",
    }
    monkeypatch.setitem(MORPHOLOGY_TRAITS, "Arabidopsis thaliana", [bad])
    with pytest.raises(ValueError, match=r"^trait not visually judgeable \(wrong-taxon"):
        assemble_all(sparql_fn=_no_wikidata)


# --- verify_resolves --------------------------------------------------------------------------


def test_verify_resolves_passes_when_all_ok():
    traits = [{"key": "a", "citation": "https://x"}, {"key": "b", "citation": "https://y"}]
    verify_resolves(traits, resolve_fn=lambda url: True)  # no raise


def test_verify_resolves_fails_loud_on_dead_link():
    traits = [{"key": "a", "citation": "https://x"}, {"key": "b", "citation": "https://dead"}]
    with pytest.raises(ValueError) as e:
        verify_resolves(traits, resolve_fn=lambda url: url != "https://dead")
    assert str(e.value) == "citation did not resolve for 'b': 'https://dead'"


@pytest.mark.parametrize(
    "trait",
    [
        {"key": "a"},
        {"key": "a", "citation": None},
        {"key": "a", "citation": ""},
        {"key": "a", "citation": "  \t\n"},
    ],
)
def test_verify_resolves_refuses_a_missing_citation_without_a_request(trait):
    seen = []
    with pytest.raises(ValueError, match="^citation did not resolve for 'a': ''$"):
        verify_resolves([trait], resolve_fn=lambda url: seen.append(url) or True)
    assert seen == []


def test_verify_resolves_checks_the_stripped_url():
    seen = []
    traits = [{"key": "a", "citation": "  https://x \n"}]
    verify_resolves(traits, resolve_fn=lambda url: seen.append(url) or True)
    assert seen == ["https://x"]


def test_verify_resolves_on_no_traits_makes_no_request():
    verify_resolves([], resolve_fn=lambda url: pytest.fail("no request expected"))


# --- main: dry run ----------------------------------------------------------------------------


def test_dry_run_prints_every_taxon_and_touches_no_network_or_db(capsys, monkeypatch):
    monkeypatch.setattr(amr, "_live_wikidata_sparql", lambda t: pytest.fail("network"))
    monkeypatch.setattr(amr, "_resolve_url", lambda u: pytest.fail("network"))
    monkeypatch.setattr(app.database, "SessionLocal", lambda: pytest.fail("db"))
    assert main([]) == 0
    out = capsys.readouterr().out
    total = sum(len(v) for v in MORPHOLOGY_TRAITS.values())
    assert out.endswith(
        f"\nDRY RUN — {total} traits across 6 taxa, nothing written. "
        "Re-run with --commit (after snapshotting the study DB) to verify + load.\n"
    )
    for taxon, traits in MORPHOLOGY_TRAITS.items():
        assert f"\n{taxon}  ({len(traits)} traits, tiers={{'ref': {len(traits)}}})\n" in out
        for t in traits:
            line = f"  [ref] {t['trait_class']:13} {t['key']:22} = {t['expected']}\n"
            assert line in out


# --- main: --commit ---------------------------------------------------------------------------


def test_commit_writes_every_taxon_with_its_task(study_db, monkeypatch, capsys):
    with study_db() as db:
        cat = Category(slug="plants", name="Plants")
        db.add(cat)
        db.flush()
        db.add(Task(category_id=cat.id, title="Zea mays plant", prompt="a maize plant"))
        db.commit()
        zea_task = db.query(Task).one().id
    monkeypatch.setattr(amr, "_live_wikidata_sparql", _no_wikidata)
    monkeypatch.setattr(amr, "_resolve_url", lambda url: True)
    assert main(["--commit"]) == 0
    assert _rows(study_db) == assemble_all(sparql_fn=_no_wikidata)
    with study_db() as db:
        tasks = {r.taxon: r.task_id for r in db.query(TraitRubric)}
    assert tasks == {t: (zea_task if t == "Zea mays" else None) for t in TAXA}
    assert f"wrote Zea mays (task={zea_task}): 8 traits" in capsys.readouterr().out


def test_commit_scopes_an_unusable_wikidata_value_to_its_trait(study_db, monkeypatch, caplog):
    """Regression: one taxon's Wikidata flower colour of "variable" raised in upsert_rubric
    after Solanum and Zea had been committed, so the study DB was left with two authored
    rubrics, four literature ones, and no way to tell which from the run's exit. The bad
    value is now dropped from its taxon and all six rubrics are written."""

    def sparql(taxon):
        if taxon == "Pinus sylvestris":
            return {"qid": "Q1", "props": {"P2827": "variable"}}
        if taxon == "Rosa":
            return {"qid": "Q2", "props": {"P2827": "pink"}}
        return None

    monkeypatch.setattr(amr, "_live_wikidata_sparql", sparql)
    monkeypatch.setattr(amr, "_resolve_url", lambda url: True)
    assert main(["--commit"]) == 0
    rows = _rows(study_db)
    assert list(rows) == TAXA
    assert rows["Pinus sylvestris"] == assemble_all(sparql_fn=_no_wikidata)["Pinus sylvestris"]
    assert rows["Rosa"][0]["expected"] == "pink"  # the usable value beside it is kept
    assert "dropped Wikidata trait 'wd_flower_color'='variable' for 'Pinus sylvestris'" in (
        caplog.text
    )


def test_commit_dead_link_writes_nothing(study_db, monkeypatch):
    monkeypatch.setattr(amr, "_live_wikidata_sparql", _no_wikidata)
    dead = WIKISPECIES_URL("Arabidopsis thaliana")
    monkeypatch.setattr(amr, "_resolve_url", lambda url: url != dead)
    with pytest.raises(ValueError, match="did not resolve"):
        main(["--commit"])
    assert _rows(study_db) == {}


def test_commit_author_bug_writes_nothing(study_db, monkeypatch):
    """Regression: an authored trait that passes build_morphology_rubric but not the write-time
    gate (see test_assemble_all_raises_on_an_authored_trait_the_write_gate_refuses) raised in
    upsert_rubric after the five taxa before it were committed."""
    bad = {
        "key": "leaf_form",
        "trait_class": "organ_shape",
        "type": "qualitative",
        "expected": "arabidopsis-type rosette",
        "visual": "basal rosette",
    }
    monkeypatch.setitem(MORPHOLOGY_TRAITS, "Arabidopsis thaliana", [bad])
    monkeypatch.setattr(amr, "_live_wikidata_sparql", _no_wikidata)
    monkeypatch.setattr(amr, "_resolve_url", lambda url: True)
    with pytest.raises(ValueError, match="not visually judgeable"):
        main(["--commit"])
    assert _rows(study_db) == {}


def test_commit_closes_the_session_when_a_write_fails(monkeypatch):
    closed = []

    class FakeSession:
        def close(self):
            closed.append(True)

    monkeypatch.setattr(app.database, "SessionLocal", FakeSession)
    monkeypatch.setattr(amr, "_live_wikidata_sparql", _no_wikidata)
    monkeypatch.setattr(amr, "_resolve_url", lambda url: True)
    monkeypatch.setattr(amr, "_resolve_task_ids", lambda db, taxa: dict(taxa))

    def boom(db, taxon, task_id, traits):
        raise RuntimeError("disk full")

    monkeypatch.setattr(amr, "upsert_rubric", boom)
    with pytest.raises(RuntimeError, match="^disk full$"):
        main(["--commit"])
    assert closed == [True]


# --- properties -------------------------------------------------------------------------------

_value = st.one_of(
    st.sampled_from(["variable", "unknown", "none", "", "  ", "red", "berry", "panicle"]),
    st.text(min_size=0, max_size=20),
)
_props = st.dictionaries(st.sampled_from(sorted(WIKIDATA_PROPERTY_MAP)), _value, max_size=4)
_wikidata = st.dictionaries(st.sampled_from(TAXA), _props, max_size=6)


@settings(
    derandomize=True,
    max_examples=200,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(per_taxon=_wikidata)
def test_property_assembled_rubrics_always_pass_the_write_gate(per_taxon):
    """Whatever Wikidata returns, every assembled trait passes validate_trait (so --commit
    cannot fail in upsert_rubric), every taxon is present, keys are unique within a taxon,
    and every authored trait whose (class, expected) no kept db trait shares is kept."""

    def sparql(taxon):
        props = per_taxon.get(taxon)
        return {"qid": "Q9", "props": props} if props is not None else None

    res = assemble_all(sparql_fn=sparql)
    assert list(res) == TAXA
    for taxon, traits in res.items():
        for t in traits:
            validate_trait(t)
        keys = [t["key"] for t in traits]
        assert len(keys) == len(set(keys))
        db_sigs = {
            (t["trait_class"], t["expected"].strip().lower())
            for t in traits
            if t["source_tier"] == "db"
        }
        ref = [t for t in traits if t["source_tier"] == "ref"]
        assert ref == [
            {**t, "source_tier": "ref", "citation": WIKISPECIES_URL(taxon)}
            for t in MORPHOLOGY_TRAITS[taxon]
            if (t["trait_class"], t["expected"].strip().lower()) not in db_sigs
        ]


_citation = st.one_of(
    st.none(), st.text(max_size=12), st.sampled_from(["https://a", " https://b "])
)


@settings(derandomize=True, max_examples=200, deadline=None)
@given(
    traits=st.lists(
        st.fixed_dictionaries({"key": st.text(max_size=5), "citation": _citation}), max_size=6
    ),
    dead=st.sets(st.text(max_size=12), max_size=3),
)
def test_property_verify_resolves_raises_iff_some_citation_is_unusable(traits, dead):
    """verify_resolves raises exactly when some stripped citation is empty or dead, and then
    names the first such trait in list order."""
    bad = [
        t
        for t in traits
        if not (t["citation"] or "").strip() or (t["citation"] or "").strip() in dead
    ]
    if not bad:
        verify_resolves(traits, resolve_fn=lambda url: url not in dead)
        return
    with pytest.raises(ValueError) as e:
        verify_resolves(traits, resolve_fn=lambda url: url not in dead)
    first = bad[0]
    assert str(e.value) == (
        f"citation did not resolve for {first['key']!r}: {(first['citation'] or '').strip()!r}"
    )


def test_running_the_script_defaults_to_the_dry_run(monkeypatch, capsys):
    import runpy

    monkeypatch.setattr("sys.argv", ["author_morphology_rubrics.py"])
    with pytest.raises(SystemExit) as e:
        runpy.run_path(amr.__file__, run_name="__main__")
    assert e.value.code == 0
    assert "DRY RUN" in capsys.readouterr().out
