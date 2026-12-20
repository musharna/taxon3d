"""DB wiring for Mode-B recon scoring: call the scorer, map the contract bundle into a
Metric row (upsert by output_id), best-effort — the objective counterpart to the
vote-driven Rating.
"""

from __future__ import annotations

import bisect
import logging
import math

from sqlalchemy import select
from sqlalchemy.orm import Session

from . import config
from .models import Metric, ModelOutput, OrganMetric
from .recon_client import score_output
from .service import generator_display_names
from .storage import get_storage

logger = logging.getLogger(__name__)

MESH_FORMATS = {"glb", "gltf"}


class ScoringDisabled(RuntimeError):
    """Raised by the default scorer when SCORING_ENABLED is False (public instance)."""


def species_slug_for_task(db: Session, task_id: int) -> str | None:
    """The GT-bundle species slug bound to a Task (via ReconTask), or None if the Task
    is not a Mode-B recon benchmark. This is the key the scoring service resolves GT by."""
    from .models import ReconTask

    rt = db.execute(select(ReconTask).where(ReconTask.task_id == task_id)).scalars().first()
    return rt.species_slug if rt else None


def _default_scorer(glb_bytes: bytes, species_slug: str | None) -> dict:
    """Live scorer for the batch path. `species_slug` is the GT-bundle key resolved from
    the output's Task (ReconTask). rescore_all only reaches this for recon-benchmark
    outputs (slug present); a None slug here would 404 (fail-loud)."""
    if not config.SCORING_ENABLED:
        raise ScoringDisabled("scoring disabled on this instance (empty RECON_SCORER_URL)")
    return score_output(glb_bytes, str(species_slug), base_url=config.RECON_SCORER_URL)


def _get_or_create_metric(db: Session, output_id: int) -> Metric:
    m = db.execute(select(Metric).where(Metric.output_id == output_id)).scalars().first()
    if m is None:
        m = Metric(output_id=output_id)
        db.add(m)
        db.flush()
    return m


def _store_error(m: Metric, detail: str) -> None:
    """Mark the row as this run's error. Every result field is reset: the row may hold an
    earlier run's score, and the spotlight and the board read those fields beside the status."""
    for name in _RESULT_FIELDS:
        setattr(m, name, None)
    m.scorer_version = ""
    m.gt_version_hash = ""
    m.status = "error"
    m.detail = detail


def score_and_store(db: Session, output: ModelOutput, *, scorer=_default_scorer) -> Metric:
    """Score one output's GLB vs its task GT and upsert a Metric row (best-effort).

    `scorer(glb_bytes, species_slug) -> dict` is injectable so tests run without the live
    microservice. A scorer/read failure, or a card holding a value no Metric column can
    (non-finite, the wrong type, wider than its column), stores status='error', clearing any
    earlier run's scores, and never raises. The one exception is ScoringDisabled: scoring
    switched off is the instance's state, not this output's failure, so it is raised and no
    row is touched (rescore_all reports it instead of overwriting promoted scores).

    Ordering matters for concurrency: the (multi-second) scorer HTTP round-trip runs
    FIRST, with only read-only DB access (the species-slug lookup). The Metric row is
    created/written ONLY after the card is in hand — so the SQLite write lock is held for
    the local field-mapping + flush (milliseconds), never across the network call. Holding
    the write lock across the RPC was what starved concurrent /api/next requests.
    """
    slug = species_slug_for_task(db, output.task_id)  # read-only; no write lock held
    card: dict | None = None
    scorer_err: str | None = None
    try:
        glb = get_storage().read(output.asset_path)
        # The scorer resolves GT by SPECIES SLUG (not the bio3d Task PK); injected fakes
        # ignore the second arg, so unit tests pass with a None slug.
        card = scorer(glb, slug)
    except ScoringDisabled:
        raise  # the instance's state, not this output's failure: leave its row alone
    except Exception as e:  # noqa: BLE001 — best-effort; capture and continue the batch
        scorer_err = str(e)

    # --- write phase: short-lived lock only ---
    m = _get_or_create_metric(db, output.id)
    if scorer_err is not None or card is None:
        _store_error(m, scorer_err or "scorer returned no card")
        db.flush()
        return m
    try:
        fields = _card_fields(card)
    except Exception as e:  # noqa: BLE001 — best-effort; capture and continue the batch
        _store_error(m, str(e))
    else:
        for name, value in fields.items():
            setattr(m, name, value)
        m.status = "ok"
        m.detail = ""
    db.flush()
    return m


def _finite(where: str, v):
    """A float column's value from the card: a finite real number, or None when absent.

    A non-finite measure is no measurement (SQLite stores NaN as NULL, and /api/benchmark's
    JSON refuses inf), and an object or a string would raise from the flush, outside the
    best-effort capture, and take down the rescore_all batch with it."""
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ValueError(f"scorer card {where} is not a finite number: {v!r}")
    return v


# Metric's count columns are `Integer`: 4 bytes on Postgres, which refuses a wider value at the
# flush (SQLite stores any int, so a test database cannot show it).
_INT_MIN, _INT_MAX = -(2**31), 2**31 - 1


def _integer(where: str, v):
    """An integer column's value: an int, or a float holding one (JSON has one number type),
    within the column's 4-byte range."""
    if v is None:
        return None
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    if isinstance(v, bool) or not isinstance(v, int):
        raise ValueError(f"scorer card {where} is not an integer: {v!r}")
    if not _INT_MIN <= v <= _INT_MAX:
        raise ValueError(f"scorer card {where} is outside the integer column's range: {v}")
    return v


def _text(where: str, v, column: str):
    """A string column's value, refused when it is not a string or is wider than the column
    (SQLite ignores VARCHAR widths; Postgres refuses the flush)."""
    if v is None:
        return None
    if not isinstance(v, str):
        raise ValueError(f"scorer card {where} is not a string: {v!r}")
    width = Metric.__table__.c[column].type.length
    if width is not None and len(v) > width:
        raise ValueError(f"scorer card {where} is longer than its column ({len(v)} > {width})")
    return v


# The nullable Metric columns a card fills (scorer_version and gt_version_hash are NOT NULL, ""
# when unknown): an error row resets them all, so no earlier run's score outlives it.
_RESULT_FIELDS = (
    "chamfer",
    "nearest_shape_distance",
    "nearest_gt_idx",
    "fscore",
    "tau",
    "coverage",
    "gt_band_lo",
    "gt_band_hi",
    "species_verdict",
    "point_count",
    "icp_seed",
)


def _card_fields(card: dict) -> dict:
    """Map a scorer card onto Metric columns, or raise naming the first field no column can
    hold. Pure: the row is written only once the whole card has mapped, so a bad card never
    leaves a row half-overwritten."""
    # Live §11 envelope: {task_id, bundle_version, metrics:{..., params:{...}}}. `metrics` is
    # the block that holds the measurement: a card without one measured nothing, and storing
    # it as ok counted it as scored and offered its null pins as the task's confounds.
    if not isinstance(card.get("metrics"), dict):
        raise ValueError(f"scorer card has no metrics block (keys: {sorted(card)})")
    metrics = card["metrics"]
    params = metrics.get("params") or {}
    chamfer = _finite("metrics.chamfer", metrics.get("chamfer"))
    fields = {
        "chamfer": chamfer,
        # `chamfer` IS the ICP-matched min distance to the GT set (with matched_gt_index).
        "nearest_shape_distance": chamfer,
        "nearest_gt_idx": _integer("metrics.matched_gt_index", metrics.get("matched_gt_index")),
        "fscore": _finite("metrics.fscore_at_tau", metrics.get("fscore_at_tau")),
        "tau": _finite("metrics.params.tau", params.get("tau")),
        "coverage": _finite("metrics.coverage", metrics.get("coverage")),
    }
    # GT natural-variation band (gt-to-gt LOO) + within-variation verdict — the
    # methodology's holistic measure: "is the recon within real conspecific shape
    # variation?" (chamfer vs the P75 band), not just "is the number small?".
    band = card.get("band") or {}
    fields["gt_band_lo"] = _finite("band.band_median", band.get("band_median"))
    fields["gt_band_hi"] = _finite("band.band_p75", band.get("band_p75"))
    # `within_variation` is the scorer's yes or no, and only a JSON boolean says which: read by
    # its truthiness, the strings "false" and "FAIL" were stored as a PASS.
    wv = card.get("within_variation")
    if wv is not None and not isinstance(wv, bool):
        raise ValueError(f"scorer card within_variation is not a boolean: {wv!r}")
    fields["species_verdict"] = (
        ("PASS" if wv else "FAIL")
        if wv is not None
        else _text("metrics.species_verdict", metrics.get("species_verdict"), "species_verdict")
    )
    fields["point_count"] = _integer("metrics.params.n_points", params.get("n_points"))
    fields["icp_seed"] = _integer("metrics.params.seed", params.get("seed"))
    # A number names a metric as well as a string does (stored as its text); an object or a
    # list does not, and str() would have pinned its repr as the version.
    metric = params.get("metric") or ""
    if isinstance(metric, (int, float)) and not isinstance(metric, bool):
        metric = str(metric)
    fields["scorer_version"] = _text("metrics.params.metric", metric, "scorer_version")
    # D2 leakage pin (sha256).
    fields["gt_version_hash"] = _text(
        "bundle_version", card.get("bundle_version") or "", "gt_version_hash"
    )
    return fields


def rescore_all(db: Session, *, scorer=_default_scorer) -> dict:
    """Batch: score every non-gold mesh output that belongs to a recon-benchmark Task.

    Skips non-mesh (PDB/SDF) outputs AND mesh outputs whose Task has no species slug
    (the demo meshes) — only Mode-B recon-benchmark GLBs are scored against the service.

    When the scorer refuses because scoring is off (the public instance, whose scores are
    promoted, never recomputed) the run stops at the first output it would have scored, no
    score is overwritten, and the tally carries a "disabled" key with the reason. (Recording the
    refusal as each output's error would overwrite every promoted score with status="error".)
    """
    outs = db.execute(select(ModelOutput).where(ModelOutput.is_gold.is_(False))).scalars().all()
    scored = errors = skipped = 0
    for o in outs:
        if (o.asset_format or "").lower() not in MESH_FORMATS:
            skipped += 1
            continue
        if species_slug_for_task(db, o.task_id) is None:
            skipped += 1  # not a recon-benchmark task
            continue
        try:
            m = score_and_store(db, o, scorer=scorer)
        except ScoringDisabled as e:
            # Raised before this output's write phase, so there is nothing of it to undo.
            return {
                "outputs": len(outs),
                "scored": scored,
                "errors": errors,
                "skipped": skipped,
                "disabled": str(e),
            }
        if m.status == "ok":
            scored += 1
        else:
            errors += 1
        db.commit()  # per-output: release the SQLite write lock between outputs so a
        # concurrent arena request never waits on the whole batch (the lock is held for a
        # single output's write, not the minutes-long run).
    return {"outputs": len(outs), "scored": scored, "errors": errors, "skipped": skipped}


# --- Mode-B aggregations for the /benchmark page ----------------------------


def _gen_name(db: Session, gid: int, names: dict[int, str] | None = None) -> str:
    """Disambiguated display name for a generator (the 8 XfrogPlants variants etc.).

    Pass `names` (from service.generator_display_names) when calling in a loop — it is a
    full-table scan, so building it once per request and threading it through avoids an
    O(N²) scan-per-row. When omitted it is computed (fine for one-off calls).
    """
    from .models import Generator

    if names is None:
        names = generator_display_names(db)
    name = names.get(gid)
    if name is not None:
        return name
    g = db.get(Generator, gid)
    return g.name if g else str(gid)


def recon_outputs_for_task(db: Session, task_id: int) -> list[dict]:
    """Viewable recon GLBs for a task (one per output) — for the B4 side-by-side viewer."""
    outs = (
        db.execute(
            select(ModelOutput).where(
                ModelOutput.task_id == task_id,
                ModelOutput.is_gold.is_(False),
            )
        )
        .scalars()
        .all()
    )
    storage = get_storage()
    names = generator_display_names(db)
    rows = []
    for o in outs:
        if (o.asset_format or "").lower() not in MESH_FORMATS:
            continue
        m = db.execute(select(Metric).where(Metric.output_id == o.id)).scalars().first()
        rows.append(
            {
                "generator": _gen_name(db, o.generator_id, names),
                "url": storage.url_for(o.asset_path),
                "format": o.asset_format,
                "chamfer": m.chamfer if (m and m.status == "ok") else None,
            }
        )
    rows.sort(
        key=lambda r: (r["chamfer"] is None, r["chamfer"] if r["chamfer"] is not None else 0.0)
    )
    return rows


def reference_for_task(db: Session, task_id: int) -> dict | None:
    """The reference to show beside a reconstruction, in priority order:

    1. An explicit exemplar (Task.reference_asset_id), if set.
    2. The held-out GT scan for the task's species, baked to a GLB by scripts/render_gt.py
       (internal build — the real-plant scan the Mode-B scorer grades against).

    Returns a dict with `is_gt` True for case 2 so the panel can label it accordingly.
    """
    from .gt_render import find_gt_glb
    from .models import ReconTask, Task

    task = db.get(Task, task_id)
    if task and task.reference_asset_id:
        ref = db.get(ModelOutput, task.reference_asset_id)
        if ref:
            return {
                "url": get_storage().url_for(ref.asset_path),
                "format": ref.asset_format,
                "is_gt": False,
            }

    rt = db.execute(select(ReconTask).where(ReconTask.task_id == task_id)).scalars().first()
    if rt and rt.species_slug:
        rel = find_gt_glb(rt.species_slug)
        if rel:
            return {"url": get_storage().url_for(rel), "format": "glb", "is_gt": True}
    return None


def recon_leaderboard(db: Session, task_id: int) -> list[dict]:
    """Per-output objective scores for a task, best (lowest chamfer) first."""
    outs = (
        db.execute(
            select(ModelOutput).where(
                ModelOutput.task_id == task_id, ModelOutput.is_gold.is_(False)
            )
        )
        .scalars()
        .all()
    )
    names = generator_display_names(db)
    rows = []
    for o in outs:
        m = db.execute(select(Metric).where(Metric.output_id == o.id)).scalars().first()
        if m is None or m.status != "ok":
            continue
        rows.append(
            {
                "generator": _gen_name(db, o.generator_id, names),
                "chamfer": m.chamfer,
                "fscore": m.fscore,
                "coverage": m.coverage,
                "species_verdict": m.species_verdict,
                "gt_band": [m.gt_band_lo, m.gt_band_hi],
            }
        )
    rows.sort(
        key=lambda r: (r["chamfer"] is None, r["chamfer"] if r["chamfer"] is not None else 0.0)
    )
    return rows


def recon_method_leaderboard(db: Session, task_id: int) -> list[dict]:
    """Per-METHOD board: collapse a method's N recons (median-of-N expansion) into one row
    with n + mean ± std chamfer (error bars) + best. Degrades to n=1 (std None) today."""
    import statistics
    from collections import defaultdict

    outs = (
        db.execute(
            select(ModelOutput).where(
                ModelOutput.task_id == task_id, ModelOutput.is_gold.is_(False)
            )
        )
        .scalars()
        .all()
    )
    by_gen: dict[int, list[Metric]] = defaultdict(list)
    organ_by_gen: dict[int, list[OrganMetric]] = defaultdict(list)
    for o in outs:
        m = db.execute(select(Metric).where(Metric.output_id == o.id)).scalars().first()
        if m is not None and m.status == "ok" and m.chamfer is not None:
            by_gen[o.generator_id].append(m)
        # The organ-fidelity axis is independent of chamfer: a procedural method declares
        # organ structure even when (here, always) it is also recon-scored vs GT.
        om = db.execute(select(OrganMetric).where(OrganMetric.output_id == o.id)).scalars().first()
        if om is not None:
            organ_by_gen[o.generator_id].append(om)

    names = generator_display_names(db)
    ranked: list[tuple[float, dict]] = []  # (unrounded mean, row)
    for gid, ms in by_gen.items():
        chamfers = [m.chamfer for m in ms]
        fscores = [m.fscore for m in ms if m.fscore is not None]
        covs = [m.coverage for m in ms if m.coverage is not None]
        best_m = min(ms, key=lambda m: m.chamfer)
        chamfer_mean = statistics.fmean(chamfers)
        band_hi = best_m.gt_band_hi  # P75 band — shared across a species' recons
        # Verdict on the TYPICAL recon (mean vs band P75), NOT the cherry-picked best —
        # else a high-variance method with one lucky recon reads PASS while a consistently
        # near-miss method reads FAIL, contradicting the mean ranking shown alongside.
        verdict = None
        if band_hi is not None:
            verdict = "PASS" if chamfer_mean <= band_hi else "FAIL"
        row = {
            "generator": _gen_name(db, gid, names),
            "n": len(chamfers),
            "chamfer_mean": round(chamfer_mean, 4),
            "chamfer_std": round(statistics.pstdev(chamfers), 4) if len(chamfers) >= 2 else None,
            "chamfer_best": round(min(chamfers), 4),
            "fscore_mean": round(statistics.fmean(fscores), 3) if fscores else None,
            "coverage_mean": round(statistics.fmean(covs), 4) if covs else None,
            "species_verdict": verdict,
            "gt_band": [best_m.gt_band_lo, best_m.gt_band_hi],
        }
        row.update(_organ_summary(organ_by_gen.get(gid, [])))
        ranked.append((chamfer_mean, row))
    # Rank on the measured mean, not its 4-dp display: a worse method whose mean rounds to the
    # same value as a better one's was ordered by storage instead.
    ranked.sort(key=lambda p: p[0])
    return [row for _, row in ranked]


def _organ_summary(oms: list[OrganMetric]) -> dict:
    """Collapse a method's OrganMetric rows into the board's organ-fidelity cell.

    `organ_fidelity` = mean of scored fidelities (None when the method is N/A on this axis —
    no structure-known rows — so the board renders "—"). An honest 0.0 (structural gap) is a
    valid finding and IS averaged in. `organ_note` surfaces the un-referenced-species / not-
    modeled caveat for the explain-row; `organ_attributes` is one representative per-attribute
    detail (identical across a method's same-species recons)."""
    import json
    import statistics

    scored = [
        o.botanical_fidelity
        for o in oms
        if o.status == "scored" and o.botanical_fidelity is not None
    ]
    no_ref = [o for o in oms if o.status == "no_reference"]
    if scored:
        attrs_src = next((o for o in oms if o.status == "scored"), None)
        fidelity = round(statistics.fmean(scored), 3)
        note = ""
    elif no_ref:
        attrs_src = no_ref[0]
        fidelity = None
        note = no_ref[0].note or "no botanical reference"
    else:
        # No structure-known rows for this method → N/A on the organ axis.
        return {"organ_fidelity": None, "organ_note": "", "organ_attributes": {}}
    # attributes is NOT NULL and json.dumps'd by structure_service, so a parse failure is a corrupt
    # row; reading it as {} blanked the board's explain-detail without a word, and raising 500'd
    # the whole board. The cell's note names the output instead, and it is logged at ERROR.
    # Valid JSON that is not an object reached the board's detail as-is; same treatment.
    try:
        attributes = json.loads(attrs_src.attributes or "{}") if attrs_src else {}
        problem = (
            None
            if isinstance(attributes, dict)
            else f"is a {type(attributes).__name__}, not an object"
        )
    except ValueError as e:
        problem = f"is not valid JSON ({e})"
    if problem is not None:
        msg = f"output {attrs_src.output_id}: OrganMetric.attributes {problem}"
        logger.error("recon board organ cell: %s", msg)
        attributes = {}
        note = msg
    return {"organ_fidelity": fidelity, "organ_note": note, "organ_attributes": attributes}


def recon_confounds(db: Session, task_id: int) -> dict | None:
    """The pinned scoring confounds for a task's recons (criterion-2 reproducibility), or None.

    Shared across the task's metrics (the leaderboard pins them) — return the first ok one.
    """
    outs = (
        db.execute(
            select(ModelOutput).where(
                ModelOutput.task_id == task_id, ModelOutput.is_gold.is_(False)
            )
        )
        .scalars()
        .all()
    )
    for o in outs:
        m = db.execute(select(Metric).where(Metric.output_id == o.id)).scalars().first()
        if m is not None and m.status == "ok":
            return {
                "point_count": m.point_count,
                "tau": m.tau,
                "scorer_version": m.scorer_version,
                "gt_version_hash": m.gt_version_hash,
            }
    return None


def _spearman(a: list[float], b: list[float]) -> float | None:
    """Spearman rank correlation. Inputs are already ranks (1..n) → Pearson of them."""
    import numpy as np

    if len(a) < 2:
        return None
    x, y = np.array(a, dtype=float), np.array(b, dtype=float)
    if x.std() == 0 or y.std() == 0:
        return None
    return round(float(np.corrcoef(x, y)[0, 1]), 3)


def _rank_avg(values: list[float]) -> list[float]:
    """1-based ranks of `values` (ascending), tied values sharing their average rank."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def _rank_spans(values: list[float]) -> list[tuple[int, int]]:
    """The 1-based ranks (ascending) each of `values` can take, as (first, last): a tied value
    spans every place its tie group holds, an untied one a single place."""
    ordered = sorted(values)
    return [(bisect.bisect_left(ordered, v) + 1, bisect.bisect_right(ordered, v)) for v in values]


def agreement(db: Session, task_id: int) -> dict:
    """Vote↔metric agreement: metric rank (chamfer asc) vs Mode-A BT rank (bt desc).

    Local rank-correlation only — the microservice boundary (D1) forbids importing
    AgriGen's richer 2AFC eval/agreement.py; that becomes a service-returned field later.
    """
    from .models import Criterion, Rating, Task

    task = db.get(Task, task_id)
    cat_id = task.category_id if task else None
    # Mode-A votes feed the 'overall' criterion (the arena default). Scope the BT lookup
    # to it so vote_rank is well-defined even when other criteria also have ratings.
    overall = db.execute(select(Criterion).where(Criterion.slug == "overall")).scalars().first()
    overall_id = overall.id if overall else None
    outs = (
        db.execute(
            select(ModelOutput).where(
                ModelOutput.task_id == task_id, ModelOutput.is_gold.is_(False)
            )
        )
        .scalars()
        .all()
    )

    # Collapse to one entry per GENERATOR (keyed by stable generator_id, not display
    # name) — a generator may have multiple outputs on a task and would otherwise be
    # double-counted in the rank lists, distorting the Spearman. Keep the best (lowest)
    # chamfer per generator, consistent with "this method's best recon".
    best: dict[int, dict] = {}
    names = generator_display_names(db)
    for o in outs:
        m = db.execute(select(Metric).where(Metric.output_id == o.id)).scalars().first()
        if m is None or m.status != "ok" or m.chamfer is None:
            continue
        gid = o.generator_id
        if gid not in best or m.chamfer < best[gid]["chamfer"]:
            rating = (
                db.execute(
                    select(Rating)
                    .where(
                        Rating.generator_id == gid,
                        Rating.criterion_id == overall_id,
                        (Rating.category_id == cat_id) | (Rating.category_id.is_(None)),
                    )
                    .order_by(Rating.category_id.is_(None))  # prefer category-scoped over global
                )
                .scalars()
                .first()
            )
            # Only count a BT rank if the generator actually has votes — a Rating row
            # exists at default bt_score=1000 before any game, which would otherwise
            # fake an agreement signal. n_games>0 = real Mode-A data.
            voted = rating is not None and rating.n_games > 0
            best[gid] = {
                "generator_id": gid,
                "generator": _gen_name(db, gid, names),
                "chamfer": m.chamfer,
                "bt": rating.bt_score if voted else None,
            }
    entries = list(best.values())

    by_chamfer = sorted(entries, key=lambda e: e["chamfer"])  # lower = better
    metric_rank = {e["generator_id"]: i + 1 for i, e in enumerate(by_chamfer)}
    with_bt = sorted(
        [e for e in entries if e["bt"] is not None],
        key=lambda e: -e["bt"],  # higher = better
    )
    vote_rank = {e["generator_id"]: i + 1 for i, e in enumerate(with_bt)}

    common = [e for e in entries if e["generator_id"] in vote_rank]
    # Spearman ranks the methods it correlates among themselves, ties at their average rank.
    # metric_rank/vote_rank are display ranks: over different sets (a vote-less method between
    # voted ones leaves a gap) and with ties broken by row order, which flipped the sign of an
    # all-tied vote board with storage order.
    sp = _spearman(_rank_avg([e["chamfer"] for e in common]), _rank_avg([-e["bt"] for e in common]))

    # Status states for the real-data shape (the page renders the right message):
    #   empty        — nothing scored yet (run /admin/rescore)
    #   insufficient — <2 methods scored (can't correlate)
    #   no_votes     — methods scored but Mode-A votes not in yet (the common early state)
    #   ok           — both signals present; spearman meaningful
    if not entries:
        status = "empty"
    elif len(entries) < 2:
        status = "insufficient"
    elif len(common) < 2:
        status = "no_votes"
    else:
        status = "ok"

    # The badge, like the Spearman, ranks the voted methods among themselves, and a tie places
    # nothing: a method disagrees when no place it can take by the metric is one it can take by
    # the votes. Comparing the display ranks instead badged a voted method below a vote-less one
    # (counted in its metric rank, not in its vote rank), and badged ties by storage order.
    m_span = _rank_spans([e["chamfer"] for e in common])
    v_span = _rank_spans([-e["bt"] for e in common])
    disagree = {
        e["generator_id"]
        for e, (m_lo, m_hi), (v_lo, v_hi) in zip(common, m_span, v_span, strict=True)
        if m_hi < v_lo or v_hi < m_lo
    }

    rows = []
    for e in by_chamfer:
        mr = metric_rank[e["generator_id"]]
        vr = vote_rank.get(e["generator_id"])
        rows.append(
            {
                "generator": e["generator"],
                "metric_rank": mr,
                "vote_rank": vr,
                "disagree": e["generator_id"] in disagree,  # metric and votes rank it differently
            }
        )
    return {
        "status": status,
        "spearman": sp,
        "n": len(common),
        "n_methods": len(entries),
        "rows": rows,
    }


def cross_species_summary(db: Session) -> list[dict]:
    """One-row-per-ReconTask summary for the /benchmark cross-species agreement table.

    Each row: task_id, species (task title), spearman, n_common (methods both voted &
    scored), n_methods, status. Negative spearman = perception inverts geometric fidelity.
    Pure read; never modifies state.
    """
    from .models import ReconTask, Task

    recon_tasks = db.execute(select(ReconTask)).scalars().all()
    rows = []
    for rt in recon_tasks:
        task = db.get(Task, rt.task_id)
        if task is None:
            continue
        agr = agreement(db, rt.task_id)
        rows.append(
            {
                "task_id": rt.task_id,
                "species": task.title,
                "spearman": agr.get("spearman"),
                "n_common": agr.get("n"),
                "n_methods": agr.get("n_methods"),
                "status": agr.get("status"),
            }
        )
    return rows
