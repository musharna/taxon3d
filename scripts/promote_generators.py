# scripts/promote_generators.py
"""Promote named generators — their outputs and the evidence describing those outputs — from one
arena DB into another (e.g. the preview DB into the study DB).

Why this exists: the previous promote pattern was a whole-DB file copy ("checkpoint WAL, snapshot,
cp"). That is only safe when the source is a pristine descendant of the target. It stopped being
safe the moment the preview DB accumulated local UI-test votes: copying the file would have
injected 124 synthetic votes (dated after the study DB's last real vote) into the canonical
ranking. This script moves outputs WITHOUT moving anything vote-derived.

Three rules keep it honest:
  1. VOTE_DERIVED tables never cross. Ranking evidence is earned in the target, not imported.
  2. `n_comparisons` is RESET to 0. It is a cached vote counter; the votes behind it stay in the
     source, so carrying the number over would assert comparisons the target has no record of.
  3. A table with an output_id that is in neither allow-list fails the run loudly. A new table
     must be classified deliberately — never silently copied, never silently dropped.

Assets are NOT copied: config.ASSET_DIR derives from BIO3D_DATA_DIR and is independent of the DB,
so both DBs already address the same files on disk.
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.paradigms import classify_paradigm  # noqa: E402  (shared canonical source→paradigm rules)


class PromoteError(RuntimeError):
    """A promote that would corrupt the target. Always fatal — never downgraded to a warning."""


# Evidence ABOUT an output: computed from the asset itself, carries no vote signal. Safe to move.
EVIDENCE_TABLES = (
    "admissibility",
    "metric",
    "completeness",
    "trait_score",
    "organ_metric",
    "trait_verdict",
    "model_scope",
    # The agentic paradigm's render->critique->revise trail: render path, the model's own critique
    # note, perceptual distances. It records how the output was MADE, not how it was voted on —
    # no session, no ballot. (Rule 3 caught this table as unclassified on the first agentic
    # promote and aborted the run, which is exactly what it is there for.)
    "critique",
)

# Evidence keyed by GENERATOR rather than by output: the commissioned-generation attempt log.
# /procedural computes pass@1 from these rows, and a FAILED attempt has output_id IS NULL — so
# copying this table keyed by output would carry only the successes and silently report pass@1 as
# 100%. It travels with the generator, failures included.
GENERATOR_EVIDENCE_TABLES = ("commission_attempt",)

# Vote-, session-, or curation-derived. NEVER promoted: these are earned in the target DB.
VOTE_DERIVED_TABLES = (
    "vote",
    "comparison",
    "judge_vote",
    "kballot",
    "voter_session",
    "output_flag",
    "gold_pair",
    "calibration_pair",
    "submission",
)


def _cols(con: sqlite3.Connection, table: str) -> list[str]:
    return [r[1] for r in con.execute(f"PRAGMA table_info({table})")]


def _ident(name: str) -> str:
    """Quote a table/column name read from a DB's own catalog for use in SQL text."""
    return '"' + name.replace('"', '""') + '"'


def _tables_with_output_fk(con: sqlite3.Connection) -> dict[str, list[str]]:
    """Each table holding a foreign key to model_output, mapped to the column(s) that hold it.
    The column is read from the catalog, never assumed to be `output_id`: a table that names its
    FK anything else must still be counted (rule 3), not crash the run."""
    out: dict[str, list[str]] = {}
    for (name,) in con.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
    ):
        fk_cols = [
            fk[3]
            for fk in con.execute(f"PRAGMA foreign_key_list({_ident(name)})")
            if fk[2] == "model_output"
        ]
        if fk_cols:
            out[name] = fk_cols
    return out


def _connect(path: str, *, mode: str) -> sqlite3.Connection:
    """Open an EXISTING database file. A plain sqlite3.connect() creates a missing file, so a
    typo'd path would leave an empty database behind (even on a dry-run) and then fail on
    'no such table'. `mode=ro` also makes it impossible for a promote to write its source."""
    uri = f"{Path(path).absolute().as_uri()}?mode={mode}"
    try:
        return sqlite3.connect(uri, uri=True)
    except sqlite3.OperationalError as e:
        raise PromoteError(f"cannot open database {str(path)!r}: {e}") from e


def promote(source: str, target: str, slugs: list[str], *, apply: bool = False) -> dict:
    """Copy each named generator, its non-gold+gold outputs, and their evidence rows from `source`
    into `target`. Returns a per-table count of rows written (or, when apply=False, of rows that
    WOULD be written). Raises PromoteError rather than writing a corrupt target."""
    src = _connect(source, mode="ro")
    try:
        dst = _connect(target, mode="rw" if apply else "ro")
    except BaseException:
        src.close()
        raise
    src.row_factory = sqlite3.Row
    try:
        if apply:
            # Take the target's write lock BEFORE the collision checks read it, and hold it to the
            # commit: otherwise another writer could take an id or slug between check and insert.
            dst.execute("BEGIN IMMEDIATE")

        # --- resolve the generators in the source
        qs = ",".join("?" * len(slugs))
        gens = src.execute(f"SELECT * FROM generator WHERE slug IN ({qs})", slugs).fetchall()  # nosec B608 - table/column names are module constants or read from the DB's own sqlite catalog; values bound via ?
        found = {g["slug"] for g in gens}
        if missing := set(slugs) - found:
            raise PromoteError(f"generator(s) not found in source: {sorted(missing)}")

        gen_ids = [g["id"] for g in gens]
        gq = ",".join("?" * len(gen_ids))

        # --- a generator keeps its id across the promote, so the target must either hold it under
        # the SAME id (a re-run) or not at all. The same slug under another id would have its
        # outputs written with the source id — credited to whatever the target holds there; the
        # source id taken by another slug would die mid-write on a raw IntegrityError. Every bad
        # generator is named, so one run reports them all.
        by_slug = {
            r[1]: r[0]
            for r in dst.execute(
                f"SELECT id, slug FROM generator WHERE slug IN ({qs}) OR id IN ({gq})",  # nosec B608 - table/column names are module constants or read from the DB's own sqlite catalog; values bound via ?
                [*slugs, *gen_ids],
            )
        }
        by_id = {v: k for k, v in by_slug.items()}
        clashes = []
        for g in gens:
            tgt_id = by_slug.get(g["slug"])
            if tgt_id is not None and tgt_id != g["id"]:
                clashes.append(
                    f"{g['slug']!r} is generator {tgt_id} in the target but {g['id']} in the source"
                )
            elif tgt_id is None and g["id"] in by_id:
                clashes.append(
                    f"{g['slug']!r} has id {g['id']}, which the target already uses for "
                    f"{by_id[g['id']]!r}"
                )
        if clashes:
            raise PromoteError("generator id/slug mismatch: " + "; ".join(clashes))
        outs = src.execute(
            f"SELECT * FROM model_output WHERE generator_id IN ({gq})",  # nosec B608 - table/column names are module constants or read from the DB's own sqlite catalog; values bound via ?
            gen_ids,
        ).fetchall()
        out_ids = [o["id"] for o in outs]

        # --- already promoted? (idempotent re-run)
        have_gen = {
            r[0]
            for r in dst.execute(f"SELECT slug FROM generator WHERE slug IN ({qs})", slugs)  # nosec B608 - table/column names are module constants or read from the DB's own sqlite catalog; values bound via ?
        }
        have_out = set()
        if out_ids:
            oq = ",".join("?" * len(out_ids))
            have_out = {
                r[0]
                for r in dst.execute(f"SELECT id FROM model_output WHERE id IN ({oq})", out_ids)  # nosec B608 - table/column names are module constants or read from the DB's own sqlite catalog; values bound via ?
            }

        # --- an id already used by a DIFFERENT row in the target is a collision, not a re-run
        for o in outs:
            if o["id"] in have_out:
                tgt = dst.execute(
                    "SELECT generator_id, asset_path FROM model_output WHERE id=?", (o["id"],)
                ).fetchone()
                src_gen_slug = next(g["slug"] for g in gens if g["id"] == o["generator_id"])
                tgt_gen_slug = dst.execute(
                    "SELECT slug FROM generator WHERE id=?", (tgt[0],)
                ).fetchone()
                if tgt_gen_slug is None or tgt_gen_slug[0] != src_gen_slug:
                    raise PromoteError(
                        f"id collision: target model_output {o['id']} already belongs to a "
                        f"different generator ({tgt_gen_slug and tgt_gen_slug[0]!r}, "
                        f"asset {tgt[1]!r}), not {src_gen_slug!r}"
                    )

        # --- generator-keyed evidence (the attempt log) keeps its ids too. A target row with the
        # same id is a re-run only if it belongs to the SAME generator; any other row there is a
        # collision, and skipping the source row as "already promoted" would silently drop it —
        # a dropped failed attempt is an inflated pass@1.
        src_tables = {r[0] for r in src.execute("SELECT name FROM sqlite_master")}
        gen_evidence: dict[str, list[sqlite3.Row]] = {}
        gen_evidence_have: dict[str, set] = {}
        for t in GENERATOR_EVIDENCE_TABLES:
            if t not in src_tables:
                continue
            rows = src.execute(
                f"SELECT * FROM {t} WHERE generator_id IN ({gq})",  # nosec B608 - table/column names are module constants or read from the DB's own sqlite catalog; values bound via ?
                gen_ids,
            ).fetchall()
            tgt_gen = dict(dst.execute(f"SELECT id, generator_id FROM {t}").fetchall())  # nosec B608 - table/column names are module constants or read from the DB's own sqlite catalog; values bound via ?
            if bad := sorted(
                r["id"]
                for r in rows
                if r["id"] in tgt_gen and tgt_gen[r["id"]] != r["generator_id"]
            ):
                raise PromoteError(
                    f"id collision: target {t} row(s) {bad} already belong to a different generator"
                )
            gen_evidence[t] = rows
            gen_evidence_have[t] = set(tgt_gen)

        # --- every task these rows point at must already exist in the target (we never invent
        # tasks) — including the tasks of failed attempts, which have no output to carry them
        task_ids = {o["task_id"] for o in outs}
        for rows in gen_evidence.values():
            task_ids |= {r["task_id"] for r in rows if "task_id" in r.keys()}
        task_ids.discard(None)
        if task_ids:
            tq = ",".join("?" * len(task_ids))
            present = {
                r[0]
                for r in dst.execute(f"SELECT id FROM task WHERE id IN ({tq})", list(task_ids))  # nosec B608 - table/column names are module constants or read from the DB's own sqlite catalog; values bound via ?
            }
            if orphan := task_ids - present:
                raise PromoteError(
                    f"target is missing task(s) {sorted(orphan)} referenced by these outputs "
                    "or attempts — promote the tasks first"
                )

        # --- fail loud on any output-referencing table we have not classified
        if out_ids:
            unclassified = {
                t: fk_cols
                for t, fk_cols in _tables_with_output_fk(src).items()
                if t not in EVIDENCE_TABLES
                and t not in VOTE_DERIVED_TABLES
                and t not in GENERATOR_EVIDENCE_TABLES
                and t != "task"
            }
            for t, fk_cols in unclassified.items():
                oq = ",".join("?" * len(out_ids))
                where = " OR ".join(f"{_ident(c)} IN ({oq})" for c in fk_cols)
                n = src.execute(
                    f"SELECT COUNT(*) FROM {_ident(t)} WHERE {where}",  # nosec B608 - table/column names are module constants or read from the DB's own sqlite catalog; values bound via ?
                    out_ids * len(fk_cols),
                ).fetchone()[0]
                if n:
                    raise PromoteError(
                        f"table {t!r} has {n} row(s) for the promoted outputs but is in neither "
                        "EVIDENCE_TABLES nor VOTE_DERIVED_TABLES — classify it explicitly"
                    )

        summary: dict[str, int] = {"generators": 0, "model_output": 0}

        new_gens = [g for g in gens if g["slug"] not in have_gen]
        new_outs = [o for o in outs if o["id"] not in have_out]
        summary["generators"] = len(new_gens)
        summary["model_output"] = len(new_outs)

        # Auto-heal a blank paradigm at the study boundary. A just-generated api:/api:text: generator
        # is born blank (ingest doesn't tag it; a separate backfill pass does) and would land
        # INVISIBLE on its board, which filters paradigm == X. Classify it from its output sources
        # via the canonical classifier and carry the result to the target; fail loud if unmappable so
        # nothing lands unclassified. Computed before the apply gate so a dry-run surfaces it too.
        sources_by_gen: dict[int, set[str]] = {}
        for o in outs:
            sources_by_gen.setdefault(o["generator_id"], set()).add(o["source"])
        resolved_paradigm: dict[int, str] = {}
        for g in new_gens:
            p = g["paradigm"]
            if not p:
                p = classify_paradigm(g["slug"], g["kind"], sources_by_gen.get(g["id"], set()))
                if p is None:
                    raise PromoteError(
                        f"generator {g['slug']!r} has a blank paradigm and no classify rule matches "
                        f"its sources {sorted(sources_by_gen.get(g['id'], set()))} — tag it (or add a "
                        "rule) before promoting; a blank-paradigm generator is invisible on its board"
                    )
            resolved_paradigm[g["id"]] = p

        promoted_ids = [o["id"] for o in new_outs]
        for t in EVIDENCE_TABLES:
            if t not in src_tables:
                continue
            if not promoted_ids:
                summary[t] = 0
                continue
            oq = ",".join("?" * len(promoted_ids))
            summary[t] = src.execute(
                f"SELECT COUNT(*) FROM {t} WHERE output_id IN ({oq})",  # nosec B608 - table/column names are module constants or read from the DB's own sqlite catalog; values bound via ?
                promoted_ids,
            ).fetchone()[0]

        new_gen_evidence = {
            t: [r for r in rows if r["id"] not in gen_evidence_have[t]]
            for t, rows in gen_evidence.items()
        }
        for t, rows in new_gen_evidence.items():
            summary[t] = len(rows)

        if not apply:
            return summary

        # ---- write
        for g in new_gens:
            cols = [c for c in g.keys() if c in _cols(dst, "generator")]
            vals = [resolved_paradigm[g["id"]] if c == "paradigm" else g[c] for c in cols]
            dst.execute(
                f"INSERT INTO generator ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",  # nosec B608 - table/column names are module constants or read from the DB's own sqlite catalog; values bound via ?
                vals,
            )
        for o in new_outs:
            cols = [c for c in o.keys() if c in _cols(dst, "model_output")]
            vals = [0 if c == "n_comparisons" else o[c] for c in cols]  # rule 2: reset the counter
            dst.execute(
                f"INSERT INTO model_output ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",  # nosec B608 - table/column names are module constants or read from the DB's own sqlite catalog; values bound via ?
                vals,
            )
        for t in EVIDENCE_TABLES:
            if not summary.get(t):
                continue
            oq = ",".join("?" * len(promoted_ids))
            rows = src.execute(f"SELECT * FROM {t} WHERE output_id IN ({oq})", promoted_ids)  # nosec B608 - table/column names are module constants or read from the DB's own sqlite catalog; values bound via ?
            dst_cols = _cols(dst, t)
            for r in rows:
                cols = [c for c in r.keys() if c in dst_cols and c != "id"]
                dst.execute(
                    f"INSERT INTO {t} ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",  # nosec B608 - table/column names are module constants or read from the DB's own sqlite catalog; values bound via ?
                    [r[c] for c in cols],
                )

        # Generator-keyed evidence (the attempt log). Selected by generator_id — NOT by output —
        # so failed attempts (output_id IS NULL) come across too; dropping them would inflate
        # pass@1. Rows the target already holds for the same generator (checked above) are
        # skipped, keeping a re-run a no-op.
        for t, rows in new_gen_evidence.items():
            dst_cols = _cols(dst, t)
            for r in rows:
                cols = [c for c in r.keys() if c in dst_cols]
                dst.execute(
                    f"INSERT INTO {t} ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",  # nosec B608 - table/column names are module constants or read from the DB's own sqlite catalog; values bound via ?
                    [r[c] for c in cols],
                )
        dst.commit()
        return summary
    finally:
        src.close()
        dst.close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--source", required=True, help="source DB file (e.g. data/arena-preview.db)")
    ap.add_argument(
        "--target", required=True, help="target DB file (e.g. data/study/arena-study.db)"
    )
    ap.add_argument("--generator", action="append", required=True, metavar="SLUG")
    ap.add_argument("--apply", action="store_true", help="write (default: dry-run)")
    args = ap.parse_args()

    summary = promote(args.source, args.target, args.generator, apply=args.apply)
    verb = "promoted" if args.apply else "WOULD promote (dry-run)"
    print(f"{verb}: {summary}")
    print("vote-derived tables NOT copied:", ", ".join(VOTE_DERIVED_TABLES))
    print("n_comparisons reset to 0 on every promoted output.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
