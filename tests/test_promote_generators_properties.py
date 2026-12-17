# tests/test_promote_generators_properties.py
"""Property tests for scripts/promote_generators.py: the invariants its docstring states, checked
over generated source databases rather than one hand-built row each.

A generated source holds 1-3 generators (unicode slugs, blank or set paradigms), each with 0-3
outputs carrying arbitrary n_comparisons, 0-1 evidence rows per evidence table, vote-derived rows,
and commission attempts both failed (output_id NULL) and successful. Each property promotes a
random non-empty subset of the generators and checks:

  * a dry-run reports exactly what the apply then writes, and writes nothing (nor does the apply
    touch the source);
  * rule 1: no vote-derived row crosses;
  * rule 2: every promoted output lands with n_comparisons 0 and every other column as in the
    source; evidence rows travel with their outputs, and the attempt log (failures included)
    with its generator;
  * a re-run is a no-op;
  * an unknown slug in the list fails the whole run before anything is written.

Derandomized and bounded, and nothing here touches a subprocess, the network or a GPU. Each example
copies one schema-only template database, so a run is a few seconds.
"""

from __future__ import annotations

import runpy
import shutil
import sqlite3
import sys
import tempfile
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from sqlalchemy import create_engine

import scripts.promote_generators as pg
from app.models import Base
from scripts.promote_generators import (
    EVIDENCE_TABLES,
    GENERATOR_EVIDENCE_TABLES,
    VOTE_DERIVED_TABLES,
    PromoteError,
    promote,
)

SETTINGS = settings(
    max_examples=40,
    derandomize=True,
    deadline=None,
    database=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
)


@pytest.fixture(scope="module")
def template(tmp_path_factory) -> Path:
    """One empty database with the app's real schema, copied for every example."""
    path = tmp_path_factory.mktemp("promote-template") / "schema.db"
    engine = create_engine(f"sqlite:///{path}")
    Base.metadata.create_all(engine)
    engine.dispose()
    return path


# ---- generated source databases

_slug = st.text(
    alphabet=st.characters(blacklist_categories=("Cs",), blacklist_characters="\x00"),
    min_size=1,
    max_size=16,
)
_output = st.fixed_dictionaries(
    {
        "n_comparisons": st.integers(min_value=-(2**63), max_value=2**63 - 1),
        "is_gold": st.booleans(),
        "title": _slug,
        "evidence": st.sets(st.sampled_from(EVIDENCE_TABLES)),
        "voted": st.booleans(),
    }
)
_attempt_status = st.sampled_from(["ok", "script_error", "invalid_mesh", "timeout", "error"])
_generator = st.fixed_dictionaries(
    {
        "slug": _slug,
        "paradigm": st.sampled_from(["", "image_recon", "text_native"]),
        "outputs": st.lists(_output, max_size=3),
        "attempts": st.lists(_attempt_status, max_size=3),
    }
)


def _classifiable(g: dict) -> dict:
    """A blank paradigm heals from the outputs' `api:` source; with no outputs there is nothing
    to classify from and promote refuses it (its own property, below)."""
    if not g["paradigm"] and not g["outputs"]:
        return {**g, "paradigm": "image_recon"}
    return g


_world = st.lists(
    _generator.map(_classifiable), min_size=1, max_size=3, unique_by=lambda g: g["slug"]
)


def _seed_task(con):
    con.execute("INSERT INTO category (id, slug, name, description) VALUES (1,'c','C','')")
    con.execute(
        "INSERT INTO task (id, category_id, title, prompt, criteria_note, active, created) "
        "VALUES (1,1,'t','p','',1,'2026-01-01')"
    )


def _insert_evidence(con, table, output_id):
    """One row of `table` for `output_id`, every required column filled by its declared type, so
    the row is valid for whatever the schema holds today."""
    cols, vals = ["output_id"], [output_id]
    for _, name, decl, notnull, default, pk in con.execute(f"PRAGMA table_info({table})"):
        if name in ("id", "output_id") or not notnull or default is not None:
            continue
        decl = decl.upper()
        cols.append(name)
        if "INT" in decl or "BOOL" in decl:
            vals.append(1)
        elif any(k in decl for k in ("REAL", "FLOAT", "NUMERIC", "DOUBLE")):
            vals.append(0.5)
        else:
            vals.append(f"{table}:{name}")
    con.execute(
        f"INSERT INTO {table} ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})", vals
    )


def _build_source(path: Path, world: list[dict]) -> None:
    con = sqlite3.connect(path)
    try:
        _seed_task(con)
        con.execute("INSERT INTO criterion (id, slug, name, description) VALUES (1,'o','O','')")
        out_id, att_id = 500, 900
        for gid, g in enumerate(world, start=10):
            con.execute(
                "INSERT INTO generator (id, slug, name, description, kind, is_anonymous, "
                "paradigm) VALUES (?,?,'n','','model',0,?)",
                (gid, g["slug"], g["paradigm"]),
            )
            ids = []
            for o in g["outputs"]:
                out_id += 1
                ids.append(out_id)
                con.execute(
                    "INSERT INTO model_output (id, task_id, generator_id, title, asset_path, "
                    "asset_format, meta_json, n_comparisons, is_gold, created, source) "
                    "VALUES (?,1,?,?,?,'glb','{}',?,?,'2026-01-01','api:fal:x')",
                    (out_id, gid, o["title"], f"a/{out_id}.glb", o["n_comparisons"], o["is_gold"]),
                )
                for t in sorted(o["evidence"]):
                    _insert_evidence(con, t, out_id)
                if o["voted"]:
                    con.execute(
                        "INSERT INTO comparison (task_id, output_a_id, output_b_id, criterion_id,"
                        " session_id, is_gold, created) VALUES (1,?,?,1,'s',0,'2026-01-01')",
                        (out_id, out_id),
                    )
                    con.execute(
                        "INSERT INTO output_flag (output_id, session_id, reason, created) "
                        "VALUES (?,'s','bad','2026-01-01')",
                        (out_id,),
                    )
            for k, status in enumerate(g["attempts"]):
                att_id += 1
                ok = status == "ok" and k < len(ids)
                con.execute(
                    "INSERT INTO commission_attempt (id, task_id, model_id, generator_id, "
                    "output_id, status, error, script, mesh_stats_json, duration_ms, created) "
                    "VALUES (?,1,?,?,?,?,'','s','{}',1,'2026-01-01')",
                    (att_id, f"m{att_id}", gid, ids[k] if ok else None, status),
                )
        con.commit()
    finally:
        con.close()


def _dump(path: Path) -> dict[str, list[str]]:
    con = sqlite3.connect(path)
    try:
        names = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        return {t: sorted(map(repr, con.execute(f'SELECT * FROM "{t}"'))) for t in names}
    finally:
        con.close()


def _rows(path: Path, sql: str, params=()) -> list[tuple]:
    con = sqlite3.connect(path)
    try:
        return sorted(con.execute(sql, params).fetchall(), key=repr)
    finally:
        con.close()


def _setup(template: Path, world: list[dict]) -> tuple[tempfile.TemporaryDirectory, Path, Path]:
    tmp = tempfile.TemporaryDirectory()
    src, dst = Path(tmp.name) / "src.db", Path(tmp.name) / "dst.db"
    shutil.copyfile(template, src)
    shutil.copyfile(template, dst)
    _build_source(src, world)
    con = sqlite3.connect(dst)
    _seed_task(con)
    con.commit()
    con.close()
    return tmp, src, dst


def _pick(world, data) -> list[str]:
    """A non-empty selection of slugs to promote, duplicates allowed."""
    slugs = [g["slug"] for g in world]
    chosen = data.draw(st.lists(st.sampled_from(slugs), min_size=1, max_size=4))
    return chosen


# ---- properties


@SETTINGS
@given(world=_world, data=st.data())
def test_dry_run_predicts_apply_and_only_the_target_changes(template, world, data):
    slugs = _pick(world, data)
    tmp, src, dst = _setup(template, world)
    with tmp:
        src_before, dst_before = _dump(src), _dump(dst)

        dry = promote(str(src), str(dst), slugs, apply=False)
        assert _dump(dst) == dst_before, "a dry-run wrote to the target"

        applied = promote(str(src), str(dst), slugs, apply=True)
        assert applied == dry, "the dry-run did not predict the apply"
        assert _dump(src) == src_before, "a promote wrote to its source"

        chosen = [g for g in world if g["slug"] in slugs]
        assert applied["generators"] == len(chosen)
        assert applied["model_output"] == sum(len(g["outputs"]) for g in chosen)
        assert applied["commission_attempt"] == sum(len(g["attempts"]) for g in chosen)


@SETTINGS
@given(world=_world, data=st.data())
def test_promoted_rows_match_source_except_the_vote_counter(template, world, data):
    slugs = _pick(world, data)
    tmp, src, dst = _setup(template, world)
    with tmp:
        promote(str(src), str(dst), slugs, apply=True)

        q = ",".join("?" * len(slugs))
        # generators: every column as in the source; a blank paradigm healed, never left blank
        gens = _rows(src, f"SELECT * FROM generator WHERE slug IN ({q})", slugs)
        landed = _rows(dst, "SELECT * FROM generator")
        p = _cols(dst, "generator").index("paradigm")
        assert [g[:p] for g in landed] == [g[:p] for g in gens]
        assert all(g[p] for g in landed), "a generator landed with a blank paradigm"
        # a set paradigm is kept; a blank one heals from the outputs' `api:` source
        healed = {g[0]: g[p] or "image_recon" for g in gens}
        assert {g[0]: g[p] for g in landed} == healed

        # outputs: identical but for n_comparisons, which is 0 (rule 2)
        sel = f"SELECT o.* FROM model_output o JOIN generator g ON g.id=o.generator_id WHERE g.slug IN ({q})"
        src_outs = _rows(src, sel, slugs)
        dst_outs = _rows(dst, "SELECT * FROM model_output")
        nc = _cols(dst, "model_output").index("n_comparisons")
        assert all(o[nc] == 0 for o in dst_outs)
        strip = lambda r: r[:nc] + r[nc + 1 :]  # noqa: E731
        assert [strip(o) for o in dst_outs] == [strip(o) for o in src_outs]

        # evidence: the same rows per output (ids are re-assigned, so compare without them)
        out_ids = [o[0] for o in src_outs]
        oq = ",".join("?" * len(out_ids)) or "NULL"
        for t in EVIDENCE_TABLES:
            cols = [c for c in _cols(src, t) if c != "id"]
            sel_t = f"SELECT {','.join(cols)} FROM {t} WHERE output_id IN ({oq})"
            assert _rows(dst, sel_t, out_ids) == _rows(src, sel_t, out_ids), t
            assert _rows(dst, f"SELECT COUNT(*) FROM {t}") == [(len(_rows(src, sel_t, out_ids)),)]

        # the attempt log travels with its generator, failures included (pass@1 preserved)
        gq = f"SELECT a.* FROM commission_attempt a JOIN generator g ON g.id=a.generator_id WHERE g.slug IN ({q})"
        assert _rows(dst, "SELECT * FROM commission_attempt") == _rows(src, gq, slugs)

        # rule 1: nothing vote-derived crosses
        for t in VOTE_DERIVED_TABLES:
            assert _rows(dst, f"SELECT COUNT(*) FROM {t}") == [(0,)], t


@SETTINGS
@given(world=_world, data=st.data())
def test_rerun_is_a_no_op(template, world, data):
    slugs = _pick(world, data)
    tmp, src, dst = _setup(template, world)
    with tmp:
        promote(str(src), str(dst), slugs, apply=True)
        after_first = _dump(dst)

        again = promote(str(src), str(dst), slugs, apply=True)

        assert set(again.values()) <= {0}, again
        assert _dump(dst) == after_first


@SETTINGS
@given(world=_world, data=st.data(), unknown=_slug)
def test_an_unknown_slug_fails_the_run_before_anything_is_written(template, world, data, unknown):
    known = {g["slug"] for g in world}
    if unknown in known:
        return
    slugs = _pick(world, data)
    slugs.insert(data.draw(st.integers(0, len(slugs))), unknown)
    tmp, src, dst = _setup(template, world)
    with tmp:
        before = _dump(dst)
        with pytest.raises(PromoteError, match="not found") as e:
            promote(str(src), str(dst), slugs, apply=True)
        assert repr(unknown) in str(e.value)
        assert _dump(dst) == before


@SETTINGS
@given(world=_world, data=st.data())
def test_a_blank_paradigm_with_nothing_to_classify_from_fails_the_run(template, world, data):
    """The bare generator is promoted beside the generated ones: the whole run refuses, naming
    it, and writes nothing — a blank-paradigm generator would be invisible on its board."""
    bare = {"slug": "\u2205-bare", "paradigm": "", "outputs": [], "attempts": []}
    if any(g["slug"] == bare["slug"] for g in world):
        return
    world = [*world, bare]
    slugs = [*_pick(world[:-1], data), bare["slug"]]
    tmp, src, dst = _setup(template, world)
    with tmp:
        before = _dump(dst)
        for apply in (False, True):
            with pytest.raises(PromoteError, match="blank paradigm") as e:
                promote(str(src), str(dst), slugs, apply=apply)
            assert repr(bare["slug"]) in str(e.value)
        assert _dump(dst) == before


def _cols(path: Path, table: str) -> list[str]:
    """Column names in declaration order (NOT sorted, unlike _rows)."""
    con = sqlite3.connect(path)
    try:
        return [r[1] for r in con.execute(f"PRAGMA table_info({table})")]
    finally:
        con.close()


# ---- table-driven: catalog names are quoted, whatever they are


@pytest.mark.parametrize(
    "table, column",
    [
        ("plain", "output_id"),
        ("audit log", "the output"),
        ('quo"ted', 'co"l'),
        ("select", "from"),
        ("ünïcødé 表", "列"),
        ("semi;colon", "dash-col"),
    ],
)
def test_fk_scan_reads_any_catalog_name(table, column):
    con = sqlite3.connect(":memory:")
    try:
        con.execute("CREATE TABLE model_output (id INTEGER PRIMARY KEY)")
        con.execute(
            f"CREATE TABLE {pg._ident(table)} (id INTEGER PRIMARY KEY, "
            f"{pg._ident(column)} INTEGER REFERENCES model_output(id), other INTEGER)"
        )
        assert pg._tables_with_output_fk(con) == {table: [column]}
    finally:
        con.close()


def test_fk_scan_lists_every_fk_column_of_a_table():
    con = sqlite3.connect(":memory:")
    try:
        con.execute("CREATE TABLE model_output (id INTEGER PRIMARY KEY)")
        con.execute("CREATE TABLE gen (id INTEGER PRIMARY KEY)")
        con.execute(
            "CREATE TABLE pair (id INTEGER PRIMARY KEY, a INTEGER REFERENCES model_output(id), "
            "b INTEGER REFERENCES model_output(id), g INTEGER REFERENCES gen(id))"
        )
        con.execute("CREATE TABLE lone (id INTEGER PRIMARY KEY, g INTEGER REFERENCES gen(id))")
        found = pg._tables_with_output_fk(con)
        assert {t: sorted(c) for t, c in found.items()} == {"pair": ["a", "b"]}
    finally:
        con.close()


def test_rule_3_counts_a_row_in_any_fk_column(template, tmp_path):
    """An unclassified table with two output FKs is caught through its SECOND column too."""
    world = [{"slug": "g", "paradigm": "image_recon", "outputs": [], "attempts": []}]
    world[0]["outputs"] = [
        {"n_comparisons": 0, "is_gold": False, "title": "t", "evidence": set(), "voted": False}
    ]
    tmp, src, dst = _setup(template, world)
    with tmp:
        con = sqlite3.connect(src)
        con.execute(
            "CREATE TABLE pairing (id INTEGER PRIMARY KEY, a INTEGER REFERENCES model_output(id),"
            " b INTEGER REFERENCES model_output(id))"
        )
        con.execute("INSERT INTO pairing (a, b) VALUES (NULL, 501)")
        con.commit()
        con.close()
        with pytest.raises(PromoteError, match=r"'pairing' has 1 row"):
            promote(str(src), str(dst), ["g"], apply=False)


# ---- the CLI


def _world_one():
    return [
        {
            "slug": "fal:cli",
            "paradigm": "image_recon",
            "outputs": [
                {
                    "n_comparisons": 3,
                    "is_gold": False,
                    "title": "t",
                    "evidence": {"metric"},
                    "voted": True,
                }
            ],
            "attempts": ["invalid_mesh"],
        }
    ]


@pytest.mark.parametrize("apply", [False, True])
def test_main_reports_the_summary_and_writes_only_on_apply(template, monkeypatch, capsys, apply):
    tmp, src, dst = _setup(template, _world_one())
    with tmp:
        argv = ["promote_generators.py", "--source", str(src), "--target", str(dst)]
        argv += ["--generator", "fal:cli"] + (["--apply"] if apply else [])
        monkeypatch.setattr(sys, "argv", argv)

        assert pg.main() == 0

        out = capsys.readouterr().out
        assert out.splitlines()[0].startswith(
            "promoted: " if apply else "WOULD promote (dry-run): "
        )
        assert "'model_output': 1" in out and "'commission_attempt': 1" in out
        assert "vote-derived tables NOT copied: " + ", ".join(VOTE_DERIVED_TABLES) in out
        landed = _rows(dst, "SELECT COUNT(*) FROM model_output")
        assert landed == [(1 if apply else 0,)]


def test_main_runs_as_a_script_and_fails_loud_on_an_unknown_generator(template, monkeypatch):
    tmp, src, dst = _setup(template, _world_one())
    with tmp:
        script = Path(pg.__file__)
        base = ["promote_generators.py", "--source", str(src), "--target", str(dst)]

        monkeypatch.setattr(sys, "argv", base + ["--generator", "fal:cli"])
        with pytest.raises(SystemExit) as ok:
            runpy.run_path(str(script), run_name="__main__")
        assert ok.value.code == 0

        monkeypatch.setattr(sys, "argv", base + ["--generator", "nope", "--apply"])
        # run_path executes a fresh copy of the module, so its PromoteError is a different class
        # object from the one imported here: match it by name and message
        with pytest.raises(RuntimeError, match="not found") as e:
            runpy.run_path(str(script), run_name="__main__")
        assert type(e.value).__name__ == "PromoteError"


def test_every_generator_evidence_table_is_keyed_by_generator(template):
    """GENERATOR_EVIDENCE_TABLES are selected by generator_id and checked by task_id: a table
    added there without both columns would not be promotable."""
    con = sqlite3.connect(template)
    try:
        for t in GENERATOR_EVIDENCE_TABLES:
            cols = {r[1] for r in con.execute(f"PRAGMA table_info({t})")}
            assert {"id", "generator_id", "task_id"} <= cols, t
    finally:
        con.close()


@pytest.mark.parametrize(
    "dropped", [("critique",), ("commission_attempt",), ("critique", "metric")]
)
def test_a_source_older_than_an_evidence_table_still_promotes(template, dropped):
    """A source DB created before an evidence table existed has nothing to carry for it: the
    table is left out of the summary and everything else promotes."""
    tmp, src, dst = _setup(template, _world_one())
    with tmp:
        con = sqlite3.connect(src)
        for t in dropped:
            con.execute(f"DROP TABLE {t}")
        con.commit()
        con.close()

        summary = promote(str(src), str(dst), ["fal:cli"], apply=True)

        assert not set(dropped) & set(summary)
        assert summary["model_output"] == 1
        if "metric" not in dropped:
            assert summary["metric"] == 1
        if "commission_attempt" not in dropped:
            assert summary["commission_attempt"] == 1
