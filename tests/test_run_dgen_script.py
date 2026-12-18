"""scripts/run_dgen.py driven end to end through main(), with every paid or heavy seam faked.

OpenRouter (openrouter_complete), Blender (run_bpy), the Anthropic judges (anthropic_client,
score_glb) and the Playwright capture (browser_capture_multi_factory) are replaced in the script's
module; the real app.dgen.refine_loop runs against a throwaway SQLite file per test, so what a
run commits is exactly what main() committed.
"""

from __future__ import annotations

import json
import sys
import tempfile
import uuid
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

import scripts.judge_capture as judge_capture
import scripts.run_dgen as rd
from app import config
from app.database import Base
from app.traits import build_trait_messages
from app.models import Category, DGenIteration, DGenRun, ModelOutput, Task, TraitRubric

TAXA = {"Zea mays": "maize (corn)", "Rosa": "rose", "Glycine max": "soybean"}
GOOD_TRAITS = [
    {"key": "leaf", "trait_class": "leaf", "expected": "alternate leaves"},
    {"key": "stem", "trait_class": "stem", "expected": "single stalk"},
]


def _settings(n: int):
    return settings(
        max_examples=n,
        derandomize=True,
        database=None,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
    )


def _score(fid: float, traits: list[dict]) -> dict:
    return {
        "fidelity": fid,
        "n_correct": 1,
        "n_assessable": 2,
        "trait_results": [
            {
                "trait_key": t["key"],
                "trait_class": t["trait_class"],
                "verdict": "absent",
                "rationale": "",
            }
            for t in traits
        ],
        "completeness_category": "complete",
        "completeness_score": 1.0,
        "completeness_missing_organs": [],
        "completeness_organs_present": [],
    }


class Harness:
    """One isolated DB + asset dir with every external seam of run_dgen replaced."""

    def __init__(self, root: Path, monkeypatch):
        self.root = root
        engine = create_engine(f"sqlite:///{root / 'dgen.db'}", future=True)

        @event.listens_for(engine, "connect")
        def _fk_on(dbapi_conn, _record):  # noqa: ANN001
            dbapi_conn.execute("PRAGMA foreign_keys=ON")

        Base.metadata.create_all(engine)
        self.engine = engine
        self.Session = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
        self.llm_calls: list[tuple[str, str]] = []
        self.blender_calls: list[str] = []
        self.scored: list[str] = []
        self.inits = 0

        def fake_complete(post, model_id, prompt, *, api_key):
            assert api_key == "or-test-key"
            self.llm_calls.append((model_id, prompt))
            return "```python\nimport bpy\n```"

        def fake_run_bpy(script, *, out_glb):
            self.blender_calls.append(str(out_glb))
            Path(out_glb).write_bytes(b"glTF")
            return {"status": "ok", "glb_path": str(out_glb), "stderr": ""}

        def fake_score_glb(glb_path, **kw):
            assert kw["capture_multi"] is self.capture
            assert kw["trait_client"] is self.client and kw["completeness_client"] is self.client
            self.scored.append(kw["taxon"])
            # The real judge's prompt builder reads key/trait_class/expected off every trait, and
            # the judge answers one verdict per trait; both are reproduced here, not assumed.
            build_trait_messages(kw["taxon"], kw["prompt"], "", kw["traits"])
            return _score(0.5, kw["traits"])

        def fake_init_db():
            self.inits += 1

        self.client = object()
        self.capture = object()
        assets = root / "assets"
        assets.mkdir()
        monkeypatch.setattr(config, "ASSET_DIR", assets)
        monkeypatch.setattr(config, "DATABASE_URL", f"sqlite:///{root / 'dgen.db'}")
        monkeypatch.setattr(rd, "SessionLocal", self.Session)
        monkeypatch.setattr(rd, "init_db", fake_init_db)
        monkeypatch.setattr(rd, "anthropic_client", lambda: self.client)
        monkeypatch.setattr(rd, "openrouter_complete", fake_complete)
        monkeypatch.setattr(rd, "run_bpy", fake_run_bpy)
        monkeypatch.setattr(rd, "score_glb", fake_score_glb)
        monkeypatch.setattr(rd, "SPECIES_COMMON", dict(TAXA))
        monkeypatch.setattr(judge_capture, "browser_capture_multi_factory", lambda: self.capture)
        monkeypatch.setenv("OPENROUTER_API_KEY", "or-test-key")
        self.monkeypatch = monkeypatch

    def seed(self, taxon: str, traits_json: str | None = None, *, task: bool = True) -> int:
        """A Task + TraitRubric for `taxon`; returns the rubric id. task=False leaves the
        rubric's task_id pointing at a row that does not exist."""
        with self.Session() as db:
            cat = Category(slug=f"c-{uuid.uuid4().hex[:8]}", name=taxon)
            db.add(cat)
            db.flush()
            if task:
                t = Task(category_id=cat.id, title=taxon, prompt=f"a whole {taxon}")
                db.add(t)
                db.flush()
                task_id = t.id
            else:
                task_id = 9999
            if traits_json is None:
                traits_json = json.dumps(GOOD_TRAITS)
            r = TraitRubric(taxon=taxon, task_id=None, traits_json=traits_json)
            db.add(r)
            db.flush()
            rid = r.id
            db.commit()
        if not task:
            # A dangling task_id: the FK is enforced on this engine, so plant it with it off.
            with self.engine.connect().execution_options(isolation_level="AUTOCOMMIT") as c:
                c.exec_driver_sql("PRAGMA foreign_keys=OFF")
                c.exec_driver_sql(f"UPDATE trait_rubric SET task_id={task_id} WHERE id={rid}")
                c.exec_driver_sql("PRAGMA foreign_keys=ON")
        else:
            with self.Session() as db:
                db.get(TraitRubric, rid).task_id = task_id
                db.commit()
        return rid

    def run(self, *argv: str) -> int:
        self.monkeypatch.setattr(sys, "argv", ["run_dgen", *argv])
        return rd.main()

    def iterations(self) -> dict[str, int]:
        with self.Session() as db:
            out: dict[str, int] = {}
            for it in db.query(DGenIteration).all():
                out[it.taxon] = out.get(it.taxon, 0) + 1
            return out

    def runs(self) -> list[tuple[int, str]]:
        with self.Session() as db:
            return [(r.id, r.model_id) for r in db.query(DGenRun).order_by(DGenRun.id)]

    def llm_taxa(self) -> set[str]:
        return {t for t in TAXA if any(f"({t})" in p for _m, p in self.llm_calls)}


@pytest.fixture
def h(tmp_path, monkeypatch):
    harness = Harness(tmp_path, monkeypatch)
    yield harness
    harness.engine.dispose()


# ------------------------------------------------------------------------- positive controls


def test_fresh_run_refines_every_seeded_taxon_and_promotes_one_output_each(h, capsys):
    for taxon in TAXA:
        h.seed(taxon)
    assert h.run("--model", "x/y", "--max-rounds", "2", "--apply") == 0
    assert h.runs() == [(1, "x/y")]
    # round 1 scores 0.5 == round 0, so the plateau stops each taxon after two rounds
    assert h.iterations() == {t: 2 for t in TAXA}
    assert h.llm_taxa() == set(TAXA)
    assert all(m == "x/y" for m, _p in h.llm_calls)
    assert h.inits == 1
    with h.Session() as db:
        assert db.query(ModelOutput).count() == len(TAXA)
    out = capsys.readouterr().out
    assert "dgen run_id=1 model=x/y max_rounds=2" in out
    for taxon in TAXA:
        assert f"done {taxon}:" in out


def test_taxon_without_rubric_is_skipped_and_the_rest_still_run(h, capsys):
    h.seed("Rosa")
    assert h.run("--model", "x/y", "--max-rounds", "1", "--apply") == 0
    assert h.iterations() == {"Rosa": 1}
    err = capsys.readouterr().err
    assert "skip Zea mays: no TraitRubric/task_id" in err
    assert "skip Glycine max: no TraitRubric/task_id" in err


def test_resume_skips_taxa_already_done_and_runs_the_rest(h, capsys):
    h.seed("Rosa")
    assert h.run("--model", "x/y", "--max-rounds", "1", "--apply") == 0
    for taxon in ("Zea mays", "Glycine max"):
        h.seed(taxon)
    h.llm_calls.clear()
    assert h.run("--model", "x/y", "--max-rounds", "1", "--run-id", "1", "--apply") == 0
    assert h.runs() == [(1, "x/y")], "a resume must not create a second run row"
    assert h.iterations() == {t: 1 for t in TAXA}
    assert h.llm_taxa() == {"Zea mays", "Glycine max"}
    assert "skip Rosa: already has iterations for run 1" in capsys.readouterr().out


def test_resume_of_unknown_run_id_exits_2_without_any_paid_call(h, capsys):
    h.seed("Rosa")
    assert h.run("--model", "x/y", "--run-id", "42", "--apply") == 2
    assert "run-id 42 not found" in capsys.readouterr().err
    assert h.llm_calls == [] and h.runs() == []


def test_dry_run_exits_2_before_any_session(h):
    h.monkeypatch.setattr(rd, "SessionLocal", None)
    with pytest.raises(SystemExit) as e:
        h.run("--model", "x/y")
    assert e.value.code == 2
    assert h.inits == 0 and h.llm_calls == []


# ------------------------------------------------- resume under a different model (regression)


def test_resume_under_a_different_model_is_refused_before_any_paid_call(h, capsys):
    h.seed("Rosa")
    with h.Session() as db:
        db.add(DGenRun(model_id="model/a"))
        db.commit()
    assert h.run("--model", "model/b", "--run-id", "1", "--apply") == 2
    err = capsys.readouterr().err
    assert "model/a" in err and "model/b" in err
    assert h.llm_calls == [] and h.iterations() == {}
    with h.Session() as db:
        assert db.query(ModelOutput).count() == 0


# ------------------------------------------- a rubric whose task row is missing (regression)


def test_dangling_rubric_task_is_named_and_the_other_taxa_still_run(h, capsys):
    h.seed("Rosa")
    bad = h.seed("Zea mays", task=False)
    h.seed("Glycine max")
    assert h.run("--model", "x/y", "--max-rounds", "1", "--apply") == 1
    assert h.iterations() == {"Rosa": 1, "Glycine max": 1}
    assert "Zea mays" not in h.llm_taxa(), "a paid call was made for a task that does not exist"
    err = capsys.readouterr().err
    assert f"trait rubric {bad} ('Zea mays')" in err and "task 9999" in err
    with h.Session() as db:
        assert db.query(ModelOutput).filter_by(task_id=9999).count() == 0
        assert db.query(ModelOutput).count() == 2  # the two good taxa were still promoted


# ------------------------------------------------------ malformed traits_json (regression)

BAD_TRAITS = [
    pytest.param("{not json", id="unparseable"),
    pytest.param("null", id="null"),
    pytest.param('{"key": "leaf"}', id="object-not-list"),
    pytest.param("[1, 2]", id="list-of-ints"),
    pytest.param('[{"trait_class": "leaf", "expected": "x"}]', id="trait-without-key"),
    pytest.param('[{"key": "leaf", "expected": "x"}]', id="trait-without-class"),
    pytest.param('[{"key": "leaf", "trait_class": "leaf"}]', id="trait-without-expected"),
    pytest.param('[{"key": 7, "trait_class": "leaf", "expected": "x"}]', id="non-string-key"),
    pytest.param(json.dumps(GOOD_TRAITS + GOOD_TRAITS[:1]), id="duplicate-key"),
]


@pytest.mark.parametrize("traits_json", BAD_TRAITS)
def test_malformed_rubric_is_named_and_the_other_taxa_still_run(h, capsys, traits_json):
    h.seed("Rosa")
    bad = h.seed("Zea mays", traits_json)
    h.seed("Glycine max")
    assert h.run("--model", "x/y", "--max-rounds", "1", "--apply") == 1
    assert h.iterations() == {"Rosa": 1, "Glycine max": 1}
    assert "Zea mays" not in h.llm_taxa(), "paid rounds were spent on an unusable rubric"
    err = capsys.readouterr().err
    assert f"trait rubric {bad} ('Zea mays')" in err
    assert "1 taxon not run: Zea mays" in err


def test_malformed_rubric_is_retried_on_resume_once_fixed(h):
    h.seed("Rosa")
    bad = h.seed("Zea mays", "{not json")
    assert h.run("--model", "x/y", "--max-rounds", "1", "--apply") == 1
    with h.Session() as db:
        db.get(TraitRubric, bad).traits_json = json.dumps(GOOD_TRAITS)
        db.commit()
    assert h.run("--model", "x/y", "--max-rounds", "1", "--run-id", "1", "--apply") == 0
    assert h.iterations() == {"Rosa": 1, "Zea mays": 1}


# ---------------------------------------------------------------- --max-rounds (regression)


@pytest.mark.parametrize("value", ["0", "-1", "-100"])
def test_non_positive_max_rounds_is_a_usage_error_before_any_write(h, capsys, value):
    h.seed("Rosa")
    with pytest.raises(SystemExit) as e:
        h.run("--model", "x/y", "--max-rounds", value, "--apply")
    assert e.value.code == 2
    assert "--max-rounds" in capsys.readouterr().err
    assert h.runs() == [] and h.inits == 0


def test_max_rounds_one_runs_exactly_one_round(h):
    h.seed("Rosa")
    assert h.run("--model", "x/y", "--max-rounds", "1", "--apply") == 0
    assert h.iterations() == {"Rosa": 1}


# ------------------------------------------------------------------------- seams


def test_complete_fn_forwards_model_prompt_and_key(monkeypatch):
    seen = []
    post = object()

    def fake(p, model_id, prompt, *, api_key):
        seen.append((p, model_id, prompt, api_key))
        return "out"

    monkeypatch.setattr(rd, "openrouter_complete", fake)
    assert rd._complete_fn(post, "k")("m/1", "build a rose") == "out"
    assert seen == [(post, "m/1", "build a rose", "k")]


def test_run_fn_forwards_script_and_out_glb(monkeypatch):
    seen = []
    monkeypatch.setattr(rd, "run_bpy", lambda s, *, out_glb: seen.append((s, out_glb)) or {"x": 1})
    assert rd._run_fn("import bpy", "/a/b.glb") == {"x": 1}
    assert seen == [("import bpy", "/a/b.glb")]


# ------------------------------------------------------------------- property-based


_text = st.text(min_size=1, max_size=20)
_trait = st.fixed_dictionaries(
    {"key": _text, "trait_class": _text, "expected": st.text(max_size=30)},
    optional={"visual": st.text(max_size=10), "citation": st.text(max_size=10)},
)
_json_leaf = st.none() | st.booleans() | st.integers() | st.text(max_size=8)
_any_json = st.recursive(
    _json_leaf,
    lambda c: st.lists(c, max_size=4) | st.dictionaries(st.text(max_size=8), c, max_size=4),
    max_leaves=12,
)


def _well_formed(value) -> bool:
    if not isinstance(value, list):
        return False
    keys = []
    for t in value:
        if not isinstance(t, dict):
            return False
        if not all(isinstance(t.get(f), str) for f in ("key", "trait_class", "expected")):
            return False
        keys.append(t["key"])
    return len(keys) == len(set(keys))


@_settings(300)
@given(traits=st.lists(_trait, max_size=8, unique_by=lambda t: t["key"]))
def test_property_well_formed_rubric_round_trips(traits):
    rubric = TraitRubric(id=3, taxon="Rosa", traits_json=json.dumps(traits))
    assert rd._load_traits(rubric) == traits


@_settings(300)
@given(value=_any_json)
def test_property_load_traits_accepts_exactly_the_well_formed_shape(value):
    rubric = TraitRubric(id=5, taxon="Zea mays", traits_json=json.dumps(value))
    if _well_formed(value):
        assert rd._load_traits(rubric) == value
    else:
        with pytest.raises(ValueError, match=r"trait rubric 5 \('Zea mays'\)"):
            rd._load_traits(rubric)


@_settings(200)
@given(raw=st.text(max_size=40))
def test_property_load_traits_never_raises_anything_but_value_error(raw):
    rubric = TraitRubric(id=9, taxon="Glycine max", traits_json=raw)
    try:
        out = rd._load_traits(rubric)
    except ValueError as e:
        assert "trait rubric 9 ('Glycine max')" in str(e)
    else:
        assert _well_formed(out)


@_settings(200)
@given(n=st.integers(min_value=-(10**6), max_value=10**6))
def test_property_positive_int_accepts_exactly_the_positive_integers(n):
    import argparse

    if n >= 1:
        assert rd._positive_int(str(n)) == n
    else:
        with pytest.raises(argparse.ArgumentTypeError):
            rd._positive_int(str(n))


@pytest.mark.parametrize("raw", ["", "1.5", "two", "1e3", " "])
def test_positive_int_rejects_non_integers(raw):
    import argparse

    with pytest.raises(argparse.ArgumentTypeError):
        rd._positive_int(raw)


_KINDS = st.sampled_from(["good", "none", "bad_json", "no_task"])


@_settings(25)
@given(kinds=st.fixed_dictionaries({t: _KINDS for t in TAXA}))
def test_property_one_bad_taxon_never_blocks_another(monkeypatch, kinds):
    """For any mix of good, absent, malformed and dangling rubrics: exactly the good taxa are
    refined and committed, and the exit status is 1 iff some taxon had a rubric it could not use."""
    with tempfile.TemporaryDirectory() as td, monkeypatch.context() as mp:
        hh = Harness(Path(td), mp)
        for taxon, kind in kinds.items():
            if kind == "good":
                hh.seed(taxon)
            elif kind == "bad_json":
                hh.seed(taxon, "[")
            elif kind == "no_task":
                hh.seed(taxon, task=False)
        rc = hh.run("--model", "x/y", "--max-rounds", "1", "--apply")
        good = {t for t, k in kinds.items() if k == "good"}
        broken = {t for t, k in kinds.items() if k in ("bad_json", "no_task")}
        assert rc == (1 if broken else 0)
        assert hh.iterations() == {t: 1 for t in good}
        assert hh.llm_taxa() == good
        hh.engine.dispose()
