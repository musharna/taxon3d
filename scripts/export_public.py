"""Export a curated public bundle from the internal instance (SP1).

Emits out_dir/{rows.json, assets/<path>, gt/<species>.glb, manifest.json}. The single
leak chokepoint: license-gated, allowlist-only, baked-GT-only (no raw .npy), fail-loud.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path, PurePosixPath

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import select  # noqa: E402
from sqlalchemy.inspection import inspect as sqla_inspect  # noqa: E402

from app import config, mesh_compress, mesh_lod, public_export, texture_downscale  # noqa: E402
from app.database import SessionLocal  # noqa: E402
from app.storage import StorageBackend, get_storage  # noqa: E402
from app.models import (  # noqa: E402
    Admissibility,
    Category,
    Completeness,
    Criterion,
    Generator,
    KBallot,
    Task,
    ModelOutput,
    Comparison,
    Vote,
    Rating,
    KingdomRating,
    JudgeRating,
    KingdomJudgeRating,
    Metric,
    GoldPair,
    ReconTask,
    TaskDifficulty,
)

# Serialization order = FK-safe insert order for import.
EXPORT_MODELS = [
    Category,
    Criterion,
    Generator,
    Task,
    ModelOutput,
    # A comparison resolved from a 4-up ballot carries `ballot_id`, an FK to `kballot`. Without
    # the ballot rows every such comparison referenced nothing, and an FK-enforcing import (the
    # public Postgres instance) refused the whole bundle. Only ballots behind a shipped
    # comparison travel, and their `best_output_id` is always that comparison's `output_a_id`
    # (service.resolve_kballot), so it resolves too. Listed before Comparison: its parent.
    KBallot,
    Comparison,
    Vote,
    Rating,
    # The other three cached boards. `Rating` alone used to ship, which quietly meant the public
    # instance could show the global human board and nothing else: the kingdom boards had no cache
    # to read, and the AI-judge board rendered its empty state ("No automated LLM-judge rankings
    # for this selection yet") on a project that has judged four paradigms.
    #
    # The judge boards are the ones that MUST be promoted rather than recomputed. A cached rating
    # is normally reproducible from the votes beside it, but `judge_vote` is not exported — a judge
    # ballot references outputs the posture filter may drop, so shipping the ballots would dangle.
    # Without the fitted ratings there is therefore no path to a populated judge board at all, and
    # the page is blank forever. This is exactly the runbook's "promote, don't recompute".
    KingdomRating,
    JudgeRating,
    KingdomJudgeRating,
    Metric,
    GoldPair,
    ReconTask,
    TaskDifficulty,
    # The admissibility evidence itself. Until this shipped, the public instance held 533 outputs
    # and ZERO verdict rows: gating happened only at export, so the bundle was a pre-filtered
    # corpus with no record of WHY anything was excluded, and the running app's pool gate was a
    # no-op that returned the right answer purely because there was nothing left to reject.
    #
    # That is fine only while the gate fails open. It stops being fine the moment "no verdict"
    # means "not admitted" — then a prod DB with no rows gates its entire corpus. Shipping the
    # verdicts makes the public instance's gate real, auditable, and able to re-derive the same
    # decision the export made. Children of ModelOutput, so they land after it.
    Admissibility,
    Completeness,
]


def _row_to_dict(obj) -> dict:
    cols = sqla_inspect(obj).mapper.column_attrs
    out = {}
    for c in cols:
        v = getattr(obj, c.key)
        out[c.key] = v.isoformat() if hasattr(v, "isoformat") else v
    return out


def _filtered_rows(db, inc: public_export.IncludeSet) -> dict[str, list[dict]]:
    all_out = inc.output_ids | inc.gold_output_ids
    # Pre-pass: a comparison ships only if its task AND BOTH referenced outputs are in the
    # bundle -- otherwise output_a_id/output_b_id would dangle (partial-generator promotion).
    included_comparisons = [
        c
        for c in db.execute(select(Comparison)).scalars()
        if c.task_id in inc.task_ids and c.output_a_id in all_out and c.output_b_id in all_out
    ]
    included_comparison_ids = {c.id for c in included_comparisons}
    included_ballot_ids = {c.ballot_id for c in included_comparisons if c.ballot_id is not None}
    # Referential completeness: gold decoy outputs belong to the "calibration" generator,
    # which a curator's generator_slugs allowlist won't include (resolve_include_ids adds
    # gold outputs to gold_output_ids via the GoldPair loop, not generator_ids). Every
    # generator actually referenced by an included output must ship too, or the output's
    # generator_id dangles on import.
    gen_keep = set(inc.generator_ids) | {
        o.generator_id for o in db.execute(select(ModelOutput)).scalars() if o.id in all_out
    }
    tables: dict[str, list[dict]] = {}
    for model in EXPORT_MODELS:
        name = model.__tablename__
        keep = []
        for r in db.execute(select(model)).scalars():
            if name == "task" and r.id not in inc.task_ids:
                continue
            if name == "generator" and r.id not in gen_keep:
                continue
            if name == "model_output" and r.id not in all_out:
                continue
            if name == "kballot" and r.id not in included_ballot_ids:
                continue
            if name == "comparison" and r.id not in included_comparison_ids:
                continue
            if name == "vote" and r.comparison_id not in included_comparison_ids:
                continue
            if (
                name in ("recon_task", "task_difficulty")
                and getattr(r, "task_id", None) not in inc.task_ids
            ):
                continue
            if (
                name in ("metric", "admissibility", "completeness")
                and getattr(r, "output_id", None) not in all_out
            ):
                continue
            # Every cached board is keyed by generator, and a generator the posture dropped is not
            # in the bundle — so its rating row would dangle on import and, worse, would rank an
            # entrant the public site does not show.
            if (
                name in ("rating", "kingdom_rating", "judge_rating", "kingdom_judge_rating")
                and getattr(r, "generator_id", None) not in inc.generator_ids
            ):
                continue
            if name == "gold_pair" and (
                r.task_id not in inc.task_ids
                or r.good_output_id not in all_out
                or r.bad_output_id not in all_out
            ):
                continue
            d = _row_to_dict(r)
            if name == "task" and d.get("reference_asset_id") not in all_out:
                d["reference_asset_id"] = None
            keep.append(d)
        tables[name] = keep
    return tables


class ReferenceLicenseError(RuntimeError):
    """A gallery photo cannot be redistributed under its license."""


def _gallery_member(name) -> PurePosixPath | None:
    """A manifest's `file` as a path inside its own gallery dir, or None if it names none.

    The service serves `reference/gallery/<slug>/<file>`, so a `file` with a subfolder is a valid
    key. A `file` that is absolute, climbs out with `..`, or is not already in normal form
    (`./a.jpg`, `a//b.jpg`) is not one: joined onto the gallery dir unchecked it copied another
    taxon's photo, one that taxon's own manifest withholds, into the bundle, past that gate.
    """
    if not isinstance(name, str) or not name:
        return None
    p = PurePosixPath(name)
    if p.is_absolute() or ".." in p.parts or not p.parts or str(p) != name:
        return None
    return p


def copy_reference_gallery(out: Path, posture: str) -> int:
    """Ship the CC species galleries into the bundle. Returns the photo count.

    They go under `assets/reference/gallery/<slug>/`, which is not decorative placement: the
    uploader (`import_public._bundle_assets`) keys everything under `assets/` relative to it, so
    a photo lands in storage at exactly `reference/gallery/<slug>/<file>` — the key
    `service.reference_images_for_task` asks for. Any other layout uploads real files under a
    path nothing reads, which looks like a successful publish and still shows no images.

    Before this the galleries shipped nowhere at all: the export wrote only output blobs and
    gt/, and the image excludes `data/`, so the public instance had no galleries in either place
    and every task rendered `references: []`.

    QA-failed photos are withheld AND pruned from the shipped manifest, so a manifest entry can
    never point at a file that was not shipped (which would render a broken image).

    Licensing follows the posture split already used for recon input photos: shipping the photo
    FILES for redistribution requires a redistributable license, and that gate is fail-loud.
    `display` does not redistribute — the photos are shown with their required attribution, the
    same posture under which the meshes are displayed — so it does not gate.
    """
    from app.licensing import REDISTRIBUTABLE_LICENSES, normalize_license

    src = config.ASSET_DIR / "reference" / "gallery"
    if not src.is_dir():
        return 0
    n = 0
    for manifest_path in sorted(src.glob("*/manifest.json")):
        slug = manifest_path.parent.name
        try:
            items = json.loads(manifest_path.read_text())
        except ValueError as e:
            raise ReferenceLicenseError(f"unreadable gallery manifest for {slug}: {e}") from e
        # Not a list is unreadable too, as `service._gallery_manifest` already treats it. Iterated
        # anyway, `null` died with a bare TypeError naming no slug, and an object iterated its
        # KEYS, kept none, and shipped an empty manifest as though the taxon had no gallery.
        if not isinstance(items, list):
            raise ReferenceLicenseError(
                f"unreadable gallery manifest for {slug}: a {type(items).__name__}, not a list"
            )
        # Judged-and-passed, matching `service.reference_images_for_task` exactly. This used to
        # read `i.get("passed_qa", True)` — default-true, so an unjudged photo shipped as though
        # it had been approved.
        #
        # Fixing only the serving gate would have left the mechanism in place here, which is the
        # half that matters more: serving decides what a voter sees from what is already in R2,
        # but THIS decides what gets into R2 at all. The two must agree, or the export uploads
        # photos the app will then refuse to show — bytes paid for and never rendered.
        #
        # `is True`, not truthiness: a hand-edited manifest carrying `"pending"` is not approval.
        keep = [i for i in items if isinstance(i, dict) and i.get("passed_qa") is True]

        if posture == "redistribute":
            bad = [
                (slug, i.get("file"), i.get("license"))
                for i in keep
                if normalize_license(i.get("license")) not in REDISTRIBUTABLE_LICENSES
            ]
            if bad:
                raise ReferenceLicenseError(
                    f"{len(bad)} reference photo(s) are not redistributable under their license "
                    f"— refusing to ship them in a redistribute bundle: {bad[:5]}"
                )

        dst = out / "assets" / "reference" / "gallery" / slug
        dst.mkdir(parents=True, exist_ok=True)
        shipped = []
        for i in keep:
            rel = _gallery_member(i.get("file"))
            if rel is None:
                if i.get("file"):
                    print(
                        f"  gallery {slug}: not shipping {i.get('file')!r}, which names no "
                        "file inside this gallery",
                        file=sys.stderr,
                    )
                continue
            f = manifest_path.parent / rel
            if not f.is_file():
                continue
            target = dst / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(f.read_bytes())
            shipped.append(i)
            n += 1
        (dst / "manifest.json").write_text(json.dumps(shipped, indent=1))
    return n


def export_bundle(
    db,
    storage: StorageBackend,
    *,
    task_titles,
    generator_slugs,
    out_dir,
    posture: str = "redistribute",
    dry_run: bool = False,
    compress: bool = False,
    lod: bool = False,
) -> dict:
    """`compress` defaults OFF here and ON at the command line (see main).

    That asymmetry is deliberate. Compression needs a Node toolchain, and defaulting it on in the
    library made every programmatic caller — the export tests among them — fail with
    ToolchainUnavailable on a machine whose only Node was 18. A release goes out through
    `python -m scripts.export_public`, which opts in and fails loudly if the toolchain is missing;
    a caller that never asked to compress should not inherit a Node dependency. The manifest
    records `compression.enabled`, so an uncompressed bundle is never silent.
    """
    from app import admissibility
    from app.reference_provenance import (
        assert_recon_photos_cleared,
        assert_recon_photos_cleared_for_gold,
    )

    inc = public_export.resolve_include_ids(
        db, task_titles=task_titles, generator_slugs=generator_slugs
    )
    # Refuse BEFORE filtering. The gate now treats "never evaluated" as "not admitted", so an
    # unscored output would otherwise be dropped by the filter below without a word — a smaller
    # bundle that still reports success. Rejections stay silent (that IS the gate doing its job);
    # only the outputs nobody looked at raise.
    admissibility.assert_rubric_coverage(db, inc.output_ids | inc.gold_output_ids)
    gated = admissibility.non_admitted_output_ids(db)  # structural ∪ completeness ∪ semantic(gate)
    public_export.filter_include_for_posture(db, inc, posture, gated)
    public_export.filter_gold_for_posture(db, inc, posture, gated)
    if posture == "redistribute":
        public_export.check_licenses(db, inc.output_ids)  # fail-loud: nothing non-CC ships
        # Input-photo (derivative) clearance is a REDISTRIBUTION gate: a redistributed recon mesh
        # is a derivative of its input photo, so that photo must be CC-cleared. Displaying the
        # mesh (no download, AI-labeled) does not redistribute the photo, so display is exempt —
        # the un-cleared input photo is instead suppressed from the vote UI
        # (service.reference_images_for_task). "Show the mesh, never the photo."
        assert_recon_photos_cleared(db, inc.output_ids)
        assert_recon_photos_cleared_for_gold(db, inc.gold_output_ids)
    # else display: no input-photo gate.
    all_out = inc.output_ids | inc.gold_output_ids
    tables = _filtered_rows(db, inc)

    licenses: dict[str, int] = {}
    for d in tables["model_output"]:
        licenses[str(d.get("license"))] = licenses.get(str(d.get("license")), 0) + 1

    manifest = {
        "version": 1,
        "counts": {k: len(v) for k, v in tables.items()},
        "licenses": licenses,
        "n_outputs": len(all_out),
        "posture": posture,
    }
    if dry_run:
        manifest["dry_run"] = True
        return manifest

    out = Path(out_dir)
    (out / "assets").mkdir(parents=True, exist_ok=True)
    (out / "gt").mkdir(parents=True, exist_ok=True)
    # Asset blobs for every included output, Draco-compressed on the way into the bundle.
    #
    # This runs BEFORE rows.json is written, and the order is load-bearing: staging stamps
    # `meta_json.lod` on the rows it generated an LOD for, and that flag is how the running app
    # knows a low-detail variant exists without probing storage on every request. Writing rows
    # first (as this did until the LOD pass existed) would serialise the rows unstamped and the
    # flag would silently never reach the bundle.
    manifest["compression"] = _stage_assets(
        out, storage, tables["model_output"], compress=compress, lod=lod
    )

    rows_bytes = json.dumps(tables, indent=0, sort_keys=True).encode()
    (out / "rows.json").write_bytes(rows_bytes)
    manifest["sha256"] = hashlib.sha256(rows_bytes).hexdigest()

    manifest["reference_photos"] = copy_reference_gallery(out, posture)

    # Baked GT reference GLBs only (never raw .npy). Copy whatever exists under gt/.
    # INVARIANT: gt/ reference GLBs are bio3d's own held-out meshes / CC-licensed scans -- not
    # license-gated here; must hold before any redistribute publish (no license/posture check
    # runs on this loop).
    for d in tables["recon_task"]:
        slug = d.get("species_slug")
        rel = f"{config.GT_ASSET_SUBDIR}/{slug}.glb"
        if slug and storage.exists(rel):
            (out / "gt" / f"{slug}.glb").write_bytes(storage.read(rel))

    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def _stamp_lod(row: dict) -> None:
    """Record on the row itself that a low-detail companion shipped for it.

    `meta_json` rather than a new column: the flag has to survive export -> bundle -> import into
    a Postgres instance that is migrated by nothing but this pipeline, and `meta_json` already
    makes that trip. A column would need a migration on an instance whose schema is only ever
    created fresh, which is how the id-sequence desync (PR #107) got in.

    Only an absent meta reads as empty. Text that is not JSON, or JSON that is not an object
    (`[1]`, `5`, `"x"`, `null`), is refused naming the row: reading it as `{}` would write
    `{"lod": true}` over the provenance stored there, and indexing it raised a bare TypeError.
    """
    raw = row.get("meta_json")
    try:
        meta = json.loads(raw or "{}")
    except ValueError as e:
        raise ValueError(
            f"output {row.get('id')}: meta_json {raw!r} is not valid JSON ({e}); "
            "refusing to stamp the LOD flag over it"
        ) from e
    if not isinstance(meta, dict):
        raise ValueError(
            f"output {row.get('id')}: meta_json {raw!r} is not a JSON object; "
            "refusing to stamp the LOD flag over it"
        )
    meta["lod"] = True
    row["meta_json"] = json.dumps(meta)


def _stage_assets(
    out: Path, storage: StorageBackend, rows: list[dict], *, compress: bool, lod: bool = False
) -> dict:
    """Write every output blob into the bundle, Draco-compressing GLBs as they land.

    Compression belongs HERE rather than in the corpus or the web app:

    * the internal corpus stays byte-identical, so reproducibility, any dataset release, and the
      votes already cast against those exact meshes are untouched;
    * `asset_path` is unchanged, so nothing downstream — import, the DB, `media_asset` — needs to
      know this happened. The bundle simply carries a smaller file at the same key. That is the
      same "promote, don't recompute" shape the scores and leaderboards already use;
    * the public host never needs the Node toolchain, which matters because `requirements.txt` is
      deliberately Python-only (PR #87: 173 MB runtime vs 5.6 GB with the research stack).

    Measured motivation: 68% of the 5.35 GB votable roster is raw geometry, and a PAIRWISE ballot
    already takes 83 s to become comparable on Fast 4G.
    """
    stats = {
        "compressed": 0,
        "skipped_not_glb": 0,
        "kept_original": 0,
        "textures_resized": 0,
        "enabled": compress,
        # LOD is a SECOND artifact per mesh, not a replacement — the full mesh always ships.
        "lod_enabled": lod,
        "lod_generated": 0,
        # Split by tier, because the two answer different questions. `lod_geometry` falling is a
        # toolchain regression; `lod_texture` rising just means the corpus gained texture-heavy
        # models. Before the texture tier existed the second group produced no LOD at all, which
        # is what held coverage at 17.3%.
        "lod_geometry": 0,
        "lod_texture": 0,
        "lod_not_worth_it": 0,
        "lod_refused": 0,
        "lod_bytes": 0,
    }
    # Empty rather than None: every use is guarded by `compress`, but typing them as `str | None`
    # makes every call site look nullable to a reader who has not traced the guard.
    node = cli = ""
    if compress:
        node = mesh_compress.node_binary()
        mesh_compress.require_node(node)  # fail loud and early, not per-file
        cli = mesh_compress.cli_entry()
        if not cli or not Path(cli).exists():
            raise mesh_compress.ToolchainUnavailable(
                "BIO3D_GLTF_TRANSFORM_CLI is unset or does not exist. Install "
                "@gltf-transform/cli and point it there, or re-run with --no-compress to ship "
                "uncompressed meshes (a pairwise ballot then costs ~83 s on 4G)."
            )

    before_total = after_total = 0
    for d in rows:
        rel = d["asset_path"]
        dst = out / "assets" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        raw = storage.read(rel)
        dst.write_bytes(raw)
        before_total += len(raw)
        if not compress or not mesh_compress.is_candidate(rel):
            stats["skipped_not_glb"] += (
                0 if not compress else int(not mesh_compress.is_candidate(rel))
            )
            after_total += len(raw)
            continue
        # Stage 2 BEFORE stage 1: shrink textures while the container is still plain glTF.
        # Draco rewrites the buffer wholesale, so running it first would mean decoding and
        # re-encoding the geometry just to reach the images.
        #
        # A file that carries a .glb extension but is not a GLB is a corpus problem, not something
        # to route around: it would reach voters as a mesh that never loads. Fail, but name the
        # asset — an anonymous ValueError partway through a 939-file export tells the operator
        # nothing about which file to go and look at.
        try:
            shrunk, tex_stats = texture_downscale.downscale_glb(dst.read_bytes())
        except ValueError as e:
            raise ValueError(f"{rel}: not a readable GLB ({e})") from e
        except texture_downscale.TextureEncodeFailed as e:
            # The file is fine; this machine cannot write WebP. Named all the same, as every
            # per-file stop here is, but not called unreadable.
            raise texture_downscale.TextureEncodeFailed(f"{rel}: {e}") from e
        if tex_stats["resized"]:
            dst.write_bytes(shrunk)
            stats["textures_resized"] += tex_stats["resized"]

        # The temp name MUST still end in .glb: gltf-transform picks its output container from
        # the extension, so a `foo.glb.draco` target makes it write JSON glTF instead of binary.
        # That produced a valid-but-wrong file the structural check then rejected — and had the
        # check not existed, a JSON document would have shipped under a .glb name and reached
        # voters as a mesh that never loads.
        tmp = dst.with_name(dst.stem + ".tmpdraco.glb")
        # gltf-transform can write part of its output and then fail. The failure still ends the
        # export, but the half-written temp file must not stay under `assets/`: the importer
        # uploads every file it finds there.
        try:
            res = mesh_compress.compress_glb(dst, tmp, node=node, cli_entry=cli)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        if res.kept:
            tmp.replace(dst)
            stats["compressed"] += 1
        else:
            # Draco enlarged it; the original is already in place and is what we ship.
            stats["kept_original"] += 1
        after_total += dst.stat().st_size

        # Low-detail companion, generated from the FINAL served mesh (post-texture-shrink,
        # post-Draco) so its size ratio is measured against what a voter would otherwise fetch.
        # Candidacy is judged on that final size too — a mesh Draco already took under the floor
        # does not need a second file.
        if lod and mesh_lod.is_lod_candidate(rel, dst.stat().st_size):
            lod_dst = dst.with_name(Path(mesh_lod.lod_path(dst.name)).name)
            try:
                # Geometry first, texture as the fallback. Decimation is useless on the
                # texture-dominated meshes — measured 2026-08-07, they held a median 31,250
                # triangles at a 90.8% texture share — and refusing them was why coverage sat
                # at 17.3%.
                tier = mesh_lod.write_best_lod(dst, lod_dst, node=node, cli_entry=cli)
            except (mesh_lod.LodCollapsed, mesh_lod.LodChangedTheModel) as e:
                # Reached only when the texture tier ALSO had nothing to give. The gate refusing
                # is the system working and the full mesh still ships, so this is not fatal. It
                # is still counted and named: a refusal RATE climbing across a release is how a
                # toolchain regression would announce itself.
                stats["lod_refused"] += 1
                print(f"  LOD refused for {rel}: {e}", file=sys.stderr)
            except texture_downscale.TextureEncodeFailed as e:
                # The texture tier's encode: a 1024px texture fits the export's own cap, so the
                # encoder can first run here. Named like the downscale above.
                lod_dst.unlink(missing_ok=True)
                raise texture_downscale.TextureEncodeFailed(f"{rel}: {e}") from e
            except BaseException:
                # Any other failure ends the export; a partial companion must not ship with it.
                lod_dst.unlink(missing_ok=True)
                raise
            else:
                if tier is None:
                    stats["lod_not_worth_it"] += 1
                else:
                    stats[f"lod_{tier}"] += 1
                    stats["lod_generated"] += 1
                    stats["lod_bytes"] += lod_dst.stat().st_size
                    _stamp_lod(d)

    stats["bytes_before"] = before_total
    stats["bytes_after"] = after_total
    stats["ratio"] = round(before_total / after_total, 3) if after_total else 0.0
    return stats


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True, help="comma-separated task titles")
    ap.add_argument("--generators", required=True, help="comma-separated generator slugs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--posture", default="redistribute", choices=["display", "redistribute"])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument(
        "--no-compress",
        action="store_true",
        help="ship meshes uncompressed (a pairwise ballot then costs ~83s on Fast 4G)",
    )
    ap.add_argument(
        "--no-lod",
        action="store_true",
        help=(
            "skip the low-detail companion meshes. LODs roughly halve the bytes a ballot must "
            "fetch before it is comparable; without them every voter waits for the full mesh."
        ),
    )
    a = ap.parse_args()
    db = SessionLocal()
    try:
        m = export_bundle(
            db,
            get_storage(),
            task_titles=a.tasks.split(","),
            generator_slugs=a.generators.split(","),
            out_dir=a.out,
            posture=a.posture,
            dry_run=a.dry_run,
            compress=not a.no_compress,
            # LOD generation runs the same Node toolchain as compression, so asking for LODs
            # without compression cannot work — and would fail deep inside the asset loop rather
            # than here, after the export had already done most of its work.
            lod=not a.no_lod and not a.no_compress,
        )
        # Advisory (non-blocking, NOT a gate): flag exported taxa whose recon completeness sits
        # far below text→3D — a suspect reference/capture the operator should inspect before
        # publishing (this is the signal that caught the Cucurbita reference bug).
        from app.completeness import recon_reliability_flags

        exported_titles = a.tasks.split(",")
        flagged = [
            f["taxon"]
            for f in recon_reliability_flags(db)
            if f["flag"] and any(f["taxon"] in title for title in exported_titles)
        ]
        if flagged:
            print(
                f"⚠ recon-reliability advisory: {len(flagged)} exported taxon(s) have recon "
                f"completeness far below text→3D (suspect reference/capture) — inspect before "
                f"publishing: {', '.join(flagged)}",
                file=sys.stderr,
            )
    finally:
        db.close()
    print(json.dumps(m, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
