# app/semantic.py
"""Semantic-admissibility predicate: one VLM tool-use call over an output's turntable contact
sheet judging whether it is a single, whole, valid ORGANISM specimen (admissibility only — NOT a
fidelity/species check). Rejects cardinality/kind failures (multiple organisms, a detached part,
junk that is not a plausible organism) that structural geometry cannot see.
Precision-first: uncertain (and any unmapped code) -> admit. Clones
app.completeness's VLM-judge shape; persistence reuses app.structural.upsert_verdict
(predicate='semantic', no schema change)."""

from __future__ import annotations

import base64

from sqlalchemy import or_, select
from sqlalchemy.exc import PendingRollbackError
from sqlalchemy.orm import Session

from . import flags
from .admissibility import Verdict
from .judge import JUDGE_MODEL
from .integrity import gold_good_output_ids
from .models import Admissibility, Generator, ModelOutput, TraitRubric
from .sourcing import is_reference_scan, untextured_flag
from .tool_payload import tool_input

VERSION = "semantic-v2"

# admit iff the VLM code is NOT one of these — so ok, uncertain, and any unrecognized
# code all admit (precision-first; a false-reject silently biases the ranking). wrong_species
# was dropped after the acceptance run (0 flags caught, 3 of 4 true FPs); a stale model that
# still emits it now falls through to admit.
REJECT_CODES = {"multiple", "sub_part", "not_the_organism"}

# Taxa whose natural unit is a cluster/colony (modular organisms: bracket/shelf fungi; future
# coral / colonial animals). For these a same-species cluster is ONE valid subject — the gate must
# not flag it `multiple`. Unitary organisms (a discrete individual) are not listed.
COLONIAL_TAXA = frozenset({"Trametes versicolor"})

# Advisory flags use one synthetic session id (record_flag is idempotent per (output, session_id)
# and requires a non-null id) and a sentinel threshold so an advisory flag NEVER auto-hides the
# output — advisory surfaces to the review queue; it does not remove from the pool (that is gating).
SEMANTIC_FLAG_SESSION = "semantic-v2"
ADVISORY_NO_HIDE_THRESHOLD = 10**9

SEMANTIC_TOOL = {
    "name": "record_admissibility",
    "description": "Judge whether the rendered model is a single, whole, valid specimen of the target organism.",
    "input_schema": {
        "type": "object",
        "properties": {
            "verdict": {
                "type": "string",
                "enum": ["ok", "multiple", "sub_part", "not_the_organism", "uncertain"],
            },
            "note": {"type": "string"},
        },
        "required": ["verdict", "note"],
    },
}


def verdict_from_code(code: str, note: str = "") -> Verdict:
    """Map a VLM verdict code to an admissibility Verdict. admit iff code not in REJECT_CODES —
    so ok, uncertain, AND any unrecognized code admit (precision-first: never reject on a code we
    cannot map)."""
    admit = code not in REJECT_CODES
    reason = "" if admit else code
    return Verdict(admit, reason, {"code": code, "note": note})


def _img_block(png: bytes) -> dict:
    b64 = base64.b64encode(png).decode("ascii")
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64}}


def _build_messages(png: bytes, taxon: str | None) -> list[dict]:
    of_taxon = f", intended to be {taxon}," if taxon else ""
    colonial_clause = (
        " NOTE: this organism naturally grows in clusters/colonies (overlapping shelf/bracket "
        "fungi) — a cluster of the same species is its natural form and is a SINGLE valid subject; "
        "do NOT call that `multiple`."
        if taxon in COLONIAL_TAXA
        else ""
    )
    text = (
        f"This is a contact sheet of a generated 3D model{of_taxon} rendered from several angles on "
        "a neutral gray background. This is an ADMISSIBILITY check ONLY — judge whether the model is "
        "a SINGLE, WHOLE organism suitable to vote on. It is NOT a quality or fidelity check: a "
        "low-fidelity, crude, or inaccurate rendering that is still recognizably a single whole "
        "living thing is ADMISSIBLE (`ok`) — voters judge fidelity, not you. "
        "Reject ONLY as: `multiple` (clearly more than one DISTINCT organism, or a cluttered scene "
        f"with unrelated distractor objects);{colonial_clause} "
        "`sub_part` (only a detached part — a single organ or appendage on its own — not a whole "
        "organism); "
        "`not_the_organism` (NOT a plausible whole organism at all — junk or broken geometry, a "
        "featureless blob, or an unrelated everyday object; do NOT use this merely because the shape "
        "is a poor or inaccurate depiction of the intended organism). "
        "Otherwise answer `ok`. If you genuinely cannot tell, answer `uncertain`. "
        "Reject ONLY when clearly inadmissible; when in doubt, prefer `ok` or `uncertain`. "
        "Then call record_admissibility."
    )
    return [{"role": "user", "content": [{"type": "text", "text": text}, _img_block(png)]}]


def _parse(response) -> dict:
    for block in getattr(response, "content", []):
        if (
            getattr(block, "type", "") == "tool_use"
            and getattr(block, "name", "") == "record_admissibility"
        ):
            inp = tool_input(block, "record_admissibility")
            verdict = inp.get("verdict")
            # `verdict` is the tool's required answer. Defaulting an absent or null one to
            # "uncertain" (which admits) stored an empty or truncated call as
            # evaluated-and-admitted, and the output was never scored again; with no verdict it
            # is this output's error, and the next run asks again.
            if verdict is None:
                raise ValueError("record_admissibility: 'verdict' is missing")
            # An array or object is no code at all, and verdict_from_code's set lookup crashed on
            # it with a bare "unhashable type". A scalar that is not a code still falls through
            # to admit there (precision-first).
            if isinstance(verdict, (list, dict)):
                raise ValueError(
                    f"record_admissibility: 'verdict' is {type(verdict).__name__}, not a string"
                )
            return {"verdict": verdict, "note": inp.get("note", "")}
    raise ValueError("no record_admissibility tool_use block in response")


def score_semantic(client, sheet_png: bytes, *, taxon: str | None) -> dict:
    """One VLM call over the contact sheet; returns {'verdict': str, 'note': str}."""
    resp = client.messages.create(
        model=JUDGE_MODEL,
        max_tokens=300,
        tools=[SEMANTIC_TOOL],
        tool_choice={"type": "tool", "name": "record_admissibility"},
        messages=_build_messages(sheet_png, taxon),
    )
    return _parse(resp)


def enumerate_semantic_work(db: Session, generators: list[str] | None = None) -> list[dict]:
    """One {'output_id', 'taxon'} per eligible output lacking a current-VERSION semantic verdict.
    Eligible = non-gold, non-reference-scan, non-untextured (structural's breadth — NOT gated on a
    taxon inventory, so this reaches the outputs completeness never scored). taxon = the output's
    task's TraitRubric.taxon if a rubric exists, else None (used only to frame the prompt — every
    reject code is taxon-agnostic, so a missing taxon changes nothing about admissibility).

    generators: optional Generator.slug allow-list, for gating one newly-added model without
    re-scoring the whole DB (each output costs a headless render + a VLM call). An unmatched slug
    narrows to nothing rather than falling back to everything — a typo must not silently become a
    full-DB run."""
    have = {
        oid
        for (oid,) in db.execute(
            select(Admissibility.output_id).where(
                Admissibility.predicate == "semantic", Admissibility.version == VERSION
            )
        ).all()
    }
    taxon_by_task = {
        tid: taxon
        for (tid, taxon) in db.execute(select(TraitRubric.task_id, TraitRubric.taxon)).all()
    }
    good_gold = gold_good_output_ids(db)
    q = select(ModelOutput).where(
        or_(ModelOutput.is_gold.is_(False), ModelOutput.id.in_(good_gold))
    )
    if generators is not None:
        gen_ids = (
            db.execute(select(Generator.id).where(Generator.slug.in_(generators))).scalars().all()
        )
        q = q.where(ModelOutput.generator_id.in_(gen_ids))
    work: list[dict] = []
    outs = db.execute(q).scalars().all()
    for out in outs:
        if out.id in have:
            continue
        if not _is_eligible(out, good_gold):
            continue
        work.append({"output_id": out.id, "taxon": taxon_by_task.get(out.task_id)})
    return work


def _is_eligible(out: ModelOutput, good_gold: set[int] | None = None) -> bool:
    """Structural's breadth minus the two kinds the semantic judge cannot fairly read: a raw
    reference scan (renders as a point cloud) and an untextured mesh (a grey blob).

    `is_gold` used to sit alongside those two, which was over-broad. A gold pair's GOOD member is
    an ordinary textured mesh the judge reads fine, and its being visibly good is the very claim a
    verdict checks — so it is eligible. Its DECOY is not: deliberately degenerate, nothing to
    measure. See integrity.gold_good_output_ids for the shared definition.
    """
    if out.is_gold and out.id not in (good_gold or set()):
        return False
    # untextured_flag is None for an unreadable meta_json: logged, and not eligible.
    return not (is_reference_scan(out.source) or untextured_flag(out) is not False)


def applicable_output_ids(db: Session) -> set[int]:
    """Outputs this predicate is expected to have a verdict for.

    Same eligibility rule enumerate_semantic_work applies, expressed over the whole DB rather than
    over "what still needs work" — one definition serving both the scorer's queue and the
    admissibility gate's notion of a missing verdict."""
    # No good_gold here on purpose: this is the ADMISSION set. A gold good member is scored (see
    # enumerate_semantic_work) but never admitted, so requiring a verdict for it would fail-close
    # an export over an asset the export does not ship.
    return {o.id for o in db.execute(select(ModelOutput)).scalars().all() if _is_eligible(o)}


def evaluate_outputs(db: Session, work, *, client, sheet_for, emit_flags: bool) -> dict:
    """Score each work row and upsert its semantic verdict (persistence is UNCONDITIONAL — the
    acceptance run reads these rows regardless of mode). Fail-loud per output: an unreadable sheet
    or a VLM error is recorded and the batch continues. If emit_flags AND the verdict rejects, also
    record a NON-HIDING advisory OutputFlag (sentinel threshold) so a human sees it in the ⚑ queue.
    An output's verdict and flag are written in one SAVEPOINT, so a write that fails undoes that
    output's rows only and is one error like the others. Caller commits. On SQLite, when nothing
    was written earlier in the caller's transaction, pysqlite opens the transaction at the first
    SAVEPOINT, so releasing it commits: those writes are then durable per output, and a caller's
    rollback does not undo them.

    A lost database is not one output's failure: once the session's connection is gone (or its
    transaction needs the caller's rollback) nothing more can be written, so the error is raised,
    with a note naming the output and how many were left, instead of rendering and judging the
    rest of the batch for nothing. The caller rolls back and runs again."""
    from .structural import upsert_verdict  # function-local: avoids importing numpy in Task-1 core

    work = list(work)
    scored = errors = flagged = 0
    failures: list[dict] = []
    seen: set[int] = set()
    for i, item in enumerate(work):
        oid = item["output_id"]
        if oid in seen:
            continue
        seen.add(oid)
        try:
            png = sheet_for(oid)
            result = score_semantic(client, png, taxon=item.get("taxon"))
            verdict = verdict_from_code(result["verdict"], result.get("note", ""))
            flag = emit_flags and not verdict.admit
            # One SAVEPOINT per output: a write that fails (an output deleted since the work
            # list was built fails its foreign key) rolls back this output's verdict and flag
            # only. Without it the failed flush left the session's transaction rolled back, so
            # every later output paid for its VLM call and then failed, and the caller's commit
            # raised, losing the verdicts written before it.
            with db.begin_nested():
                upsert_verdict(db, oid, "semantic", verdict, VERSION)
                if flag:
                    flags.record_flag(
                        db, oid, SEMANTIC_FLAG_SESSION, verdict.reason, ADVISORY_NO_HIDE_THRESHOLD
                    )
        except Exception as e:  # noqa: BLE001 — fail-loud per output; only a lost DB aborts
            if _session_unwritable(db):
                left = len({w["output_id"] for w in work[i + 1 :]} - seen)
                e.add_note(
                    f"semantic: the database session was lost at output {oid}; stopped with "
                    f"{left} output(s) left unscored. Roll back and run again."
                )
                raise
            errors += 1
            failures.append({"output_id": oid, "error": repr(e)})
            continue
        scored += 1
        if flag:
            flagged += 1
    return {"scored": scored, "errors": errors, "flagged": flagged, "failures": failures}


def _session_unwritable(db: Session) -> bool:
    """True when `db` can write nothing more until its caller rolls back: SQLAlchemy invalidated
    the connection under its transaction (the database went away), or the transaction itself
    awaits a rollback. Neither is evaluate_outputs' to repair: the caller owns the transaction
    and every write made earlier in it."""
    try:
        return db.connection().invalidated
    except PendingRollbackError:
        return True


class SemanticPredicate:
    name = "semantic"
    version = VERSION

    def unevaluated_output_ids(self, db: Session) -> set[int]:
        """Applicable outputs carrying no semantic verdict at all. Not VERSION-filtered — see
        StructuralPredicate.unevaluated_output_ids for why a version bump must not gate the
        corpus."""
        return applicable_output_ids(db) - {
            oid
            for (oid,) in db.execute(
                select(Admissibility.output_id).where(Admissibility.predicate == "semantic")
            ).all()
        }

    def rejected_output_ids(self, db: Session) -> set[int]:
        return {
            oid
            for (oid,) in db.execute(
                select(Admissibility.output_id).where(
                    Admissibility.predicate == "semantic", Admissibility.admit.is_(False)
                )
            ).all()
        }
