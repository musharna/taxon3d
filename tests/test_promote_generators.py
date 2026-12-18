# tests/test_promote_generators.py
"""promote_generators moves a named model's outputs + their evidence between DBs — and NOTHING
vote-derived.

The hazard this guards: the established promote pattern was a whole-DB file copy, which would
have dragged 124 local UI-test votes into the canonical study DB. This script copies only the
generator, its outputs, and output-describing evidence rows; every vote-derived table is
forbidden, and a table that is in neither list fails the run loudly rather than being silently
dropped or silently copied.
"""

import sqlite3

import pytest
from sqlalchemy import create_engine

from app.models import Base
from scripts.promote_generators import PromoteError, promote


def _fresh_db(path):
    engine = create_engine(f"sqlite:///{path}")
    Base.metadata.create_all(engine)
    engine.dispose()
    return str(path)


def _seed_common(con):
    """category + task exist in BOTH dbs (a promote never invents tasks)."""
    con.execute("INSERT INTO category (id, slug, name, description) VALUES (1,'c','C','')")
    con.execute(
        "INSERT INTO task (id, category_id, title, prompt, criteria_note, active, created) "
        "VALUES (1,1,'t','p','',1,'2026-01-01')"
    )


def _seed_source(con):
    _seed_common(con)
    con.execute(
        "INSERT INTO generator (id, slug, name, description, kind, is_anonymous, paradigm) "
        "VALUES (85,'fal:new','New','','model',0,'image_recon')"
    )
    # n_comparisons is deliberately NON-zero: it accrued from local test votes in the source DB.
    con.execute(
        "INSERT INTO model_output (id, task_id, generator_id, title, asset_path, asset_format, "
        "meta_json, n_comparisons, is_gold, created, source) "
        "VALUES (581,1,85,'o','a.glb','glb','{}',7,0,'2026-01-01','api:fal:new')"
    )
    con.execute(
        "INSERT INTO admissibility (output_id, predicate, admit, reason, detail_json, version, "
        "computed) VALUES (581,'semantic',1,'','{}','semantic-v2','2026-01-01')"
    )
    con.execute(
        "INSERT INTO metric (output_id, chamfer, scorer_version, gt_version_hash, status, detail, "
        "computed) VALUES (581, 0.5, 'v1', 'h', 'ok', '', '2026-01-01')"
    )
    # the agentic paradigm's render->critique->revise trail: how the output was MADE, not voted on
    con.execute(
        "INSERT INTO critique (output_id, render_path, critic_note, status, computed) "
        "VALUES (581,'renders/581.png','fins detached','ok','2026-01-01')"
    )
    # vote-derived rows that must NEVER cross
    con.execute("INSERT INTO criterion (id, slug, name, description) VALUES (1,'overall','O','')")
    con.execute(
        "INSERT INTO comparison (id, task_id, output_a_id, output_b_id, criterion_id, session_id, "
        "is_gold, created) VALUES (1,1,581,581,1,'s',0,'2026-01-01')"
    )
    con.commit()


def test_failed_attempts_promote_too_or_pass_at_1_is_inflated(tmp_path):
    """commission_attempt is what /procedural computes pass@1 from, and a FAILED attempt has
    output_id IS NULL. Copying it keyed by output would carry only the successes and silently
    report pass@1 as 100%. The attempt log travels with the GENERATOR, not with the output."""
    src, dst = _fresh_db(tmp_path / "src.db"), _fresh_db(tmp_path / "dst.db")
    with sqlite3.connect(src) as c:
        _seed_source(c)
        # a failed attempt: the model produced no output at all, so output_id IS NULL.
        # (commission_attempt is UNIQUE(model_id, task_id) — one attempt per model x task — so the
        # failure and the success below belong to different models of the same generator family.)
        c.execute(
            "INSERT INTO commission_attempt (id, task_id, model_id, generator_id, output_id, "
            "status, error, script, mesh_stats_json, duration_ms, created) "
            "VALUES (900,1,'m-failed',85,NULL,'invalid_mesh','','s','{}',10,'2026-01-01')"
        )
        # a successful one, linked to the promoted output
        c.execute(
            "INSERT INTO commission_attempt (id, task_id, model_id, generator_id, output_id, "
            "status, error, script, mesh_stats_json, duration_ms, created) "
            "VALUES (901,1,'m-ok',85,581,'ok','','s','{}',10,'2026-01-01')"
        )
        c.commit()
    with sqlite3.connect(dst) as c:
        _seed_common(c)
        c.commit()

    promote(src, dst, ["fal:new"], apply=True)

    with sqlite3.connect(dst) as c:
        statuses = {
            r[0] for r in c.execute("SELECT status FROM commission_attempt WHERE generator_id=85")
        }
    assert statuses == {"ok", "invalid_mesh"}, "the failed attempt was dropped — pass@1 inflated"


def test_promotes_generator_outputs_and_evidence(tmp_path):
    src, dst = _fresh_db(tmp_path / "src.db"), _fresh_db(tmp_path / "dst.db")
    with sqlite3.connect(src) as c:
        _seed_source(c)
    with sqlite3.connect(dst) as c:
        _seed_common(c)
        c.commit()

    summary = promote(src, dst, ["fal:new"], apply=True)

    with sqlite3.connect(dst) as c:
        assert c.execute("SELECT COUNT(*) FROM generator WHERE slug='fal:new'").fetchone()[0] == 1
        assert c.execute("SELECT COUNT(*) FROM model_output WHERE id=581").fetchone()[0] == 1
        assert (
            c.execute("SELECT COUNT(*) FROM admissibility WHERE output_id=581").fetchone()[0] == 1
        )
        assert c.execute("SELECT COUNT(*) FROM metric WHERE output_id=581").fetchone()[0] == 1
        # the agentic render->critique->revise trail travels with its output
        assert c.execute("SELECT COUNT(*) FROM critique WHERE output_id=581").fetchone()[0] == 1
    assert summary["generators"] == 1
    assert summary["model_output"] == 1


def test_vote_derived_rows_never_cross(tmp_path):
    src, dst = _fresh_db(tmp_path / "src.db"), _fresh_db(tmp_path / "dst.db")
    with sqlite3.connect(src) as c:
        _seed_source(c)
    with sqlite3.connect(dst) as c:
        _seed_common(c)
        c.commit()

    promote(src, dst, ["fal:new"], apply=True)

    with sqlite3.connect(dst) as c:
        assert c.execute("SELECT COUNT(*) FROM comparison").fetchone()[0] == 0
        assert c.execute("SELECT COUNT(*) FROM vote").fetchone()[0] == 0


def test_n_comparisons_is_reset_to_zero(tmp_path):
    """The source's vote counter is meaningless in the target — its comparisons don't come with
    it. Carrying 7 over would show votes the target has no record of."""
    src, dst = _fresh_db(tmp_path / "src.db"), _fresh_db(tmp_path / "dst.db")
    with sqlite3.connect(src) as c:
        _seed_source(c)
    with sqlite3.connect(dst) as c:
        _seed_common(c)
        c.commit()

    promote(src, dst, ["fal:new"], apply=True)

    with sqlite3.connect(dst) as c:
        assert c.execute("SELECT n_comparisons FROM model_output WHERE id=581").fetchone()[0] == 0


def test_dry_run_writes_nothing(tmp_path):
    src, dst = _fresh_db(tmp_path / "src.db"), _fresh_db(tmp_path / "dst.db")
    with sqlite3.connect(src) as c:
        _seed_source(c)
    with sqlite3.connect(dst) as c:
        _seed_common(c)
        c.commit()

    summary = promote(src, dst, ["fal:new"], apply=False)

    assert summary["model_output"] == 1  # reports what it WOULD do
    with sqlite3.connect(dst) as c:
        assert c.execute("SELECT COUNT(*) FROM model_output").fetchone()[0] == 0


def test_id_collision_fails_loud(tmp_path):
    src, dst = _fresh_db(tmp_path / "src.db"), _fresh_db(tmp_path / "dst.db")
    with sqlite3.connect(src) as c:
        _seed_source(c)
    with sqlite3.connect(dst) as c:
        _seed_common(c)
        # target already holds output id 581 belonging to something else
        c.execute(
            "INSERT INTO generator (id, slug, name, description, kind, is_anonymous, paradigm) "
            "VALUES (99,'other','Other','','model',0,'image_recon')"
        )
        c.execute(
            "INSERT INTO model_output (id, task_id, generator_id, title, asset_path, asset_format,"
            " meta_json, n_comparisons, is_gold, created, source) "
            "VALUES (581,1,99,'x','x.glb','glb','{}',0,0,'2026-01-01','other')"
        )
        c.commit()

    with pytest.raises(PromoteError, match="collision"):
        promote(src, dst, ["fal:new"], apply=True)


def test_missing_task_in_target_fails_loud(tmp_path):
    """An output whose task doesn't exist in the target would be an orphan FK."""
    src, dst = _fresh_db(tmp_path / "src.db"), _fresh_db(tmp_path / "dst.db")
    with sqlite3.connect(src) as c:
        _seed_source(c)
    with sqlite3.connect(dst) as c:
        pass  # target has NO category/task

    with pytest.raises(PromoteError, match="task"):
        promote(src, dst, ["fal:new"], apply=True)


def test_unknown_generator_fails_loud(tmp_path):
    src, dst = _fresh_db(tmp_path / "src.db"), _fresh_db(tmp_path / "dst.db")
    with sqlite3.connect(src) as c:
        _seed_source(c)
    with sqlite3.connect(dst) as c:
        _seed_common(c)
        c.commit()

    with pytest.raises(PromoteError, match="not found"):
        promote(src, dst, ["fal:typo"], apply=True)


def _seed_blank_paradigm_source(con, *, slug, source):
    """A generator born with a BLANK paradigm (the ingest default) + one output carrying `source`.
    This is the exact state a just-generated api:text/api: generator is in before backfill runs."""
    _seed_common(con)
    con.execute(
        "INSERT INTO generator (id, slug, name, description, kind, is_anonymous, paradigm) "
        f"VALUES (85,'{slug}','New','','model',0,'')"
    )
    con.execute(
        "INSERT INTO model_output (id, task_id, generator_id, title, asset_path, asset_format, "
        "meta_json, n_comparisons, is_gold, created, source) "
        f"VALUES (581,1,85,'o','a.glb','glb','{{}}',0,0,'2026-01-01','{source}')"
    )
    con.commit()


def test_blank_paradigm_generator_is_classified_on_promote(tmp_path):
    """A generator promoted with a blank paradigm (backfill not yet run) would land INVISIBLE on
    its board (boards filter paradigm==X). Promote auto-heals it from the output source via the
    canonical classifier — api:text: → text_native, even though the 'meshy' slug alone says
    image_recon. This removes the must-remember-to-backfill-before-promote dependency."""
    src, dst = _fresh_db(tmp_path / "src.db"), _fresh_db(tmp_path / "dst.db")
    with sqlite3.connect(src) as c:
        _seed_blank_paradigm_source(
            c, slug="fal:meshy-v6-text", source="api:text:fal:meshy-v6-text"
        )
    with sqlite3.connect(dst) as c:
        _seed_common(c)
        c.commit()

    promote(src, dst, ["fal:meshy-v6-text"], apply=True)

    with sqlite3.connect(dst) as c:
        p = c.execute("SELECT paradigm FROM generator WHERE slug='fal:meshy-v6-text'").fetchone()[0]
    assert p == "text_native"  # source prefix wins over the 'meshy' slug keyword


def test_unclassifiable_blank_paradigm_fails_loud(tmp_path):
    """A blank-paradigm generator the classifier can't map must NOT land on a board unclassified —
    promote fails loud so the omission is fixed deliberately, never silently."""
    src, dst = _fresh_db(tmp_path / "src.db"), _fresh_db(tmp_path / "dst.db")
    with sqlite3.connect(src) as c:
        _seed_blank_paradigm_source(c, slug="mystery-gen", source="weird:unmapped")
    with sqlite3.connect(dst) as c:
        _seed_common(c)
        c.commit()

    with pytest.raises(PromoteError, match="paradigm"):
        promote(src, dst, ["mystery-gen"], apply=True)


def test_rerun_is_idempotent(tmp_path):
    src, dst = _fresh_db(tmp_path / "src.db"), _fresh_db(tmp_path / "dst.db")
    with sqlite3.connect(src) as c:
        _seed_source(c)
    with sqlite3.connect(dst) as c:
        _seed_common(c)
        c.commit()

    promote(src, dst, ["fal:new"], apply=True)
    summary = promote(src, dst, ["fal:new"], apply=True)  # already there

    assert summary["model_output"] == 0
    with sqlite3.connect(dst) as c:
        assert c.execute("SELECT COUNT(*) FROM model_output").fetchone()[0] == 1


# --------------------------------------------------------------------------------------------
# 2026-12-15 correctness review. Each test below was seen to FAIL on the unfixed module; each
# has a positive control beside it showing the valid path still promotes.


def _pair(tmp_path, seed_src=_seed_source):
    src, dst = _fresh_db(tmp_path / "src.db"), _fresh_db(tmp_path / "dst.db")
    with sqlite3.connect(src) as c:
        seed_src(c)
    with sqlite3.connect(dst) as c:
        _seed_common(c)
        c.commit()
    return src, dst


def _dump(path):
    """Every row of every table, so a test can say 'the target did not change at all'."""
    con = sqlite3.connect(path)
    try:
        tables = [
            r[0]
            for r in con.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
        ]
        return {t: sorted(map(repr, con.execute(f'SELECT * FROM "{t}"'))) for t in tables}
    finally:
        con.close()


def test_slug_already_in_target_under_another_id_fails_loud(tmp_path):
    """The target already holds `fal:new`, but as generator 12, and its id 85 is a DIFFERENT
    generator. The old code saw the slug, skipped the generator, and inserted the outputs with
    generator_id=85 — silently crediting another model with them."""
    src, dst = _pair(tmp_path)
    with sqlite3.connect(dst) as c:
        c.execute(
            "INSERT INTO generator (id, slug, name, description, kind, is_anonymous, paradigm) "
            "VALUES (12,'fal:new','New','','model',0,'image_recon')"
        )
        c.execute(
            "INSERT INTO generator (id, slug, name, description, kind, is_anonymous, paradigm) "
            "VALUES (85,'someone-else','X','','model',0,'image_recon')"
        )
        c.commit()
    before = _dump(dst)

    for apply in (False, True):  # the dry-run must surface it too
        with pytest.raises(PromoteError, match=r"'fal:new'.*12.*85"):
            promote(src, dst, ["fal:new"], apply=apply)
    assert _dump(dst) == before


def test_generator_id_taken_by_another_slug_fails_loud_even_on_dry_run(tmp_path):
    """Target id 85 belongs to a different slug. The old dry-run reported a clean promote and
    --apply then died with a raw sqlite3.IntegrityError, not the PromoteError it promises."""
    src, dst = _pair(tmp_path)
    with sqlite3.connect(dst) as c:
        c.execute(
            "INSERT INTO generator (id, slug, name, description, kind, is_anonymous, paradigm) "
            "VALUES (85,'squatter','S','','model',0,'image_recon')"
        )
        c.commit()
    before = _dump(dst)

    for apply in (False, True):
        with pytest.raises(PromoteError, match=r"'fal:new'.*85.*'squatter'"):
            promote(src, dst, ["fal:new"], apply=apply)
    assert _dump(dst) == before


def test_generator_already_in_target_under_same_id_gets_its_new_outputs(tmp_path):
    """Positive control for the two above: the generator was promoted before (same id, same
    slug) and has a new output since — that output is promoted onto the existing generator."""
    src, dst = _pair(tmp_path)
    with sqlite3.connect(dst) as c:
        c.execute(
            "INSERT INTO generator (id, slug, name, description, kind, is_anonymous, paradigm) "
            "VALUES (85,'fal:new','New','','model',0,'image_recon')"
        )
        c.commit()

    summary = promote(src, dst, ["fal:new"], apply=True)

    assert summary["generators"] == 0 and summary["model_output"] == 1
    with sqlite3.connect(dst) as c:
        assert c.execute("SELECT generator_id FROM model_output WHERE id=581").fetchone() == (85,)
        assert c.execute("SELECT COUNT(*) FROM generator").fetchone()[0] == 1


def _add_attempt(con, *, id, task_id=1, model_id="m", generator_id=85, output_id=None):
    con.execute(
        "INSERT INTO commission_attempt (id, task_id, model_id, generator_id, output_id, "
        "status, error, script, mesh_stats_json, duration_ms, created) "
        "VALUES (?,?,?,?,?,'invalid_mesh','','s','{}',10,'2026-01-01')",
        (id, task_id, model_id, generator_id, output_id),
    )


def test_attempt_id_taken_by_another_generators_attempt_fails_loud(tmp_path):
    """The target's commission_attempt 900 is some other generator's attempt. The old code read
    'id already present' as 'already promoted' and skipped the source's failed attempt — the very
    row GENERATOR_EVIDENCE_TABLES exists to carry, so pass@1 was silently inflated."""
    src, dst = _pair(tmp_path)
    with sqlite3.connect(src) as c:
        _add_attempt(c, id=900, model_id="m-failed")
        c.commit()
    with sqlite3.connect(dst) as c:
        c.execute(
            "INSERT INTO generator (id, slug, name, description, kind, is_anonymous, paradigm) "
            "VALUES (99,'other','O','','model',0,'image_recon')"
        )
        _add_attempt(c, id=900, model_id="other-model", generator_id=99)
        c.commit()
    before = _dump(dst)

    for apply in (False, True):
        with pytest.raises(PromoteError, match=r"commission_attempt.*900"):
            promote(src, dst, ["fal:new"], apply=apply)
    assert _dump(dst) == before


def test_attempt_rerun_is_a_no_op(tmp_path):
    """Positive control: an attempt the target already holds FOR THIS generator is a re-run, not
    a collision — the second promote writes nothing and raises nothing."""
    src, dst = _pair(tmp_path)
    with sqlite3.connect(src) as c:
        _add_attempt(c, id=900, model_id="m-failed")
        c.commit()

    first = promote(src, dst, ["fal:new"], apply=True)
    second = promote(src, dst, ["fal:new"], apply=True)

    assert first["commission_attempt"] == 1
    assert second["commission_attempt"] == 0
    with sqlite3.connect(dst) as c:
        assert c.execute("SELECT COUNT(*) FROM commission_attempt").fetchone()[0] == 1


def test_failed_attempt_on_a_task_the_target_lacks_fails_loud(tmp_path):
    """A failed attempt has no output, so its task never reached the 'every output's task must
    exist' check, and the old code wrote an attempt pointing at a task the target does not have
    (SQLite does not enforce the FK) — counted by pass@1 against a task no board shows."""
    src, dst = _pair(tmp_path)
    with sqlite3.connect(src) as c:
        c.execute(
            "INSERT INTO task (id, category_id, title, prompt, criteria_note, active, created) "
            "VALUES (2,1,'t2','p','',1,'2026-01-01')"
        )
        _add_attempt(c, id=900, task_id=2, model_id="m-failed")
        c.commit()
    before = _dump(dst)

    for apply in (False, True):
        with pytest.raises(PromoteError, match=r"task.*\[2\]"):
            promote(src, dst, ["fal:new"], apply=apply)
    assert _dump(dst) == before


def test_unclassified_table_whose_fk_column_is_not_output_id_fails_as_promote_error(tmp_path):
    """Rule 3 counted rows with `WHERE output_id IN (...)` whatever the FK column was called, so a
    new output-referencing table with any other column name crashed with sqlite3.OperationalError
    ('no such column') instead of the PromoteError that names the table to classify."""
    src, dst = _pair(tmp_path)
    with sqlite3.connect(src) as c:
        c.execute(
            "CREATE TABLE remesh (id INTEGER PRIMARY KEY, "
            "parent_output INTEGER REFERENCES model_output(id))"
        )
        c.execute("INSERT INTO remesh (id, parent_output) VALUES (1, 581)")
        c.commit()

    with pytest.raises(PromoteError, match=r"'remesh'.*1 row"):
        promote(src, dst, ["fal:new"], apply=True)


def test_unclassified_table_with_no_rows_for_these_outputs_does_not_block(tmp_path):
    """The same table holding nothing for the promoted outputs must not stop the run: the old code
    crashed on the column name before it ever counted. Positive control: the promote lands."""
    src, dst = _pair(tmp_path)
    with sqlite3.connect(src) as c:
        c.execute(
            "CREATE TABLE remesh (id INTEGER PRIMARY KEY, "
            "parent_output INTEGER REFERENCES model_output(id))"
        )
        c.commit()

    summary = promote(src, dst, ["fal:new"], apply=True)

    assert summary["model_output"] == 1


@pytest.mark.parametrize("which", ["source", "target"])
@pytest.mark.parametrize("apply", [False, True])
def test_missing_db_path_fails_loud_and_creates_no_file(tmp_path, which, apply):
    """sqlite3.connect() CREATES a missing file, so a typo'd --source or --target left an empty
    database behind (even on a dry-run) and then died with 'no such table: generator'."""
    src, dst = _pair(tmp_path)
    typo = tmp_path / "typo.db"
    args = (str(typo), dst) if which == "source" else (src, str(typo))

    with pytest.raises(PromoteError, match=r"typo\.db"):
        promote(*args, ["fal:new"], apply=apply)
    assert not typo.exists()


def test_dry_run_and_source_are_never_written(tmp_path):
    """Positive control for opening read-only: a dry-run reads both DBs and changes neither; an
    apply changes only the target."""
    src, dst = _pair(tmp_path)
    src_before, dst_before = _dump(src), _dump(dst)

    promote(src, dst, ["fal:new"], apply=False)
    assert (_dump(src), _dump(dst)) == (src_before, dst_before)

    promote(src, dst, ["fal:new"], apply=True)
    assert _dump(src) == src_before
    assert _dump(dst) != dst_before


def test_apply_holds_the_target_write_lock_from_check_to_commit(tmp_path, monkeypatch):
    """The collision checks read the target, then the writes happen later on the same
    connection. Without a write lock in between, a concurrent writer (the live app, a second
    promote) could take generator id 85 after the check passed, and the apply died on a raw
    IntegrityError. The check-then-write must run under one write lock."""
    import scripts.promote_generators as pg

    src, dst = _fresh_db(tmp_path / "src.db"), _fresh_db(tmp_path / "dst.db")
    with sqlite3.connect(src) as c:
        _seed_blank_paradigm_source(c, slug="fal:x", source="api:fal:x")
    with sqlite3.connect(dst) as c:
        _seed_common(c)
        c.commit()

    raced = {}

    def classify_while_someone_writes(slug, kind, sources):
        # runs after the checks and before the writes: a second writer tries to take id 85
        other = sqlite3.connect(dst, timeout=0)
        try:
            other.execute(
                "INSERT INTO generator (id, slug, name, description, kind, is_anonymous, "
                "paradigm) VALUES (85,'squatter','S','','model',0,'image_recon')"
            )
            other.commit()
            raced["wrote"] = True
        except sqlite3.OperationalError as e:
            raced["wrote"] = False
            raced["err"] = str(e)
        finally:
            other.close()
        return "image_recon"

    monkeypatch.setattr(pg, "classify_paradigm", classify_while_someone_writes)

    summary = promote(src, dst, ["fal:x"], apply=True)

    assert raced == {"wrote": False, "err": "database is locked"}
    assert summary["generators"] == 1
    with sqlite3.connect(dst) as c:
        assert c.execute("SELECT slug FROM generator WHERE id=85").fetchone() == ("fal:x",)


def test_unrelated_source_table_with_an_unusual_name_does_not_break_the_run(tmp_path):
    """Rule 3 scans every table's foreign keys with `PRAGMA foreign_key_list(<name>)`. The old
    code spliced the catalog name in unquoted, so one unrelated table named with a space (legal
    in SQLite) crashed every promote with a syntax error. Positive control: the promote lands,
    and the same table holding a row for a promoted output is still caught by rule 3."""
    src, dst = _pair(tmp_path)
    with sqlite3.connect(src) as c:
        c.execute('CREATE TABLE "audit log" (id INTEGER PRIMARY KEY, note TEXT)')
        c.execute(
            'CREATE TABLE "out ref" (id INTEGER PRIMARY KEY, '
            '"the output" INTEGER REFERENCES model_output(id))'
        )
        c.commit()

    assert promote(src, dst, ["fal:new"], apply=False)["model_output"] == 1

    with sqlite3.connect(src) as c:
        c.execute('INSERT INTO "out ref" ("the output") VALUES (581)')
        c.commit()
    with pytest.raises(PromoteError, match="'out ref'"):
        promote(src, dst, ["fal:new"], apply=True)
