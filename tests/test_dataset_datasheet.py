"""app.dataset.render_datasheet: the DATASHEET.md that ships in every dataset release.

Its one test looked for four substrings, so 87 of the function's 94 mutants survived the nightly
(#195): any sentence, heading or count could change, or be read from the wrong manifest key, and
the test still passed. These compare the whole document.
"""

import hashlib
import json

import pytest

from app import dataset
from app.models import Metric
from app.storage import LocalStorageBackend
from scripts.build_dataset_release import build_release
from tests.test_public_export import _mk

VERSION = "2026.12-v3"
SHA256 = "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08"
# Row counts per exported table, keyed as scripts/export_public.export_bundle keys them. The four
# the datasheet lists each have a count no other key has, so reading one key for another shows.
COUNTS = {
    "category": 2,
    "generator": 4,
    "task": 3,
    "model_output": 11,
    "comparison": 5,
    "vote": 9,
    "metric": 7,
    "recon_task": 6,
}
# The manifest export_bundle returns for a written bundle (it adds `sha256` once rows.json exists).
MANIFEST = {
    "version": 1,
    "counts": COUNTS,
    "licenses": {"CC-BY-4.0": 8, "None": 3},
    "n_outputs": 11,
    "posture": "redistribute",
    "sha256": SHA256,
}
ROLLUP = [
    {"license": "", "attribution": "", "source": "bio3d-arena"},
    {"license": "CC-BY-4.0", "attribution": "Smithsonian 3D", "source": "found:smithsonian"},
]

EXPECTED = """\
# Taxon3D Benchmark — Datasheet (2026.12-v3)

Content hash (bundle rows.json sha256): `9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08`

This content hash covers the benchmark bundle (`rows.json`) only.
`preference_records.json` is a separate secondary file and is not covered by it.

## Contents
- Tasks: 3
- Generators: 4
- 3D outputs: 11
- Objective metrics (chamfer/F-score): 7
- `preference_records.json`: human pairwise votes (secondary; volume is still small).

## How it was built
Biological 3D generations across taxa, evaluated by held-out-scan objective metrics
and human + calibrated-VLM pairwise votes. Chamfer/F-score are REFERENCE signals, not
the sole ranking (morphological completeness matters — geometry alone can mislead).

## Held-out ground truth
The raw held-out GT point clouds are WITHHELD to preserve benchmark integrity. The
release ships baked GT *reference render* GLBs only — no raw scan data.

## Known limitations
- Human vote volume is low; many generators are provisional (see the live /coverage).
- Coverage is uneven across taxa. Metrics are front-view-biased for some tasks.

## License
See LICENSE. 2 distinct license/attribution tuples across the assets.
"""
HASH_LINE = f"Content hash (bundle rows.json sha256): `{SHA256}`"


def _without(mapping: dict, key: str) -> dict:
    assert key in mapping, key  # dropping a key that is not there would test nothing
    return {k: v for k, v in mapping.items() if k != key}


def _changed_lines(doc: str) -> list[tuple[str, str]]:
    """Every line where `doc` differs from EXPECTED, as (expected, rendered)."""
    want, got = EXPECTED.split("\n"), doc.split("\n")
    assert len(got) == len(want), doc
    return [(w, g) for w, g in zip(want, got) if w != g]


def test_the_datasheet_of_a_written_bundle_is_exactly_this_document():
    assert dataset.render_datasheet(VERSION, MANIFEST, ROLLUP) == EXPECTED


@pytest.mark.parametrize(
    ("manifest", "changed"),
    [
        pytest.param(
            {**MANIFEST, "counts": _without(COUNTS, "task")},
            [("- Tasks: 3", "- Tasks: 0")],
            id="no-task-count",
        ),
        pytest.param(
            {**MANIFEST, "counts": _without(COUNTS, "generator")},
            [("- Generators: 4", "- Generators: 0")],
            id="no-generator-count",
        ),
        pytest.param(
            {**MANIFEST, "counts": _without(COUNTS, "model_output")},
            [("- 3D outputs: 11", "- 3D outputs: 0")],
            id="no-output-count",
        ),
        pytest.param(
            {**MANIFEST, "counts": _without(COUNTS, "metric")},
            [
                (
                    "- Objective metrics (chamfer/F-score): 7",
                    "- Objective metrics (chamfer/F-score): 0",
                )
            ],
            id="no-metric-count",
        ),
        pytest.param(
            _without(MANIFEST, "counts"),
            [
                ("- Tasks: 3", "- Tasks: 0"),
                ("- Generators: 4", "- Generators: 0"),
                ("- 3D outputs: 11", "- 3D outputs: 0"),
                (
                    "- Objective metrics (chamfer/F-score): 7",
                    "- Objective metrics (chamfer/F-score): 0",
                ),
            ],
            id="no-counts",
        ),
        pytest.param(
            _without(MANIFEST, "sha256"),
            [(HASH_LINE, "Content hash (bundle rows.json sha256): ``")],
            id="no-hash",
        ),
    ],
)
def test_what_the_manifest_does_not_record_is_listed_as_zero_rows_or_an_empty_hash(
    manifest, changed
):
    """A table missing from `counts` is one the bundle did not export, so it holds 0 rows of it;
    a manifest without `sha256` is a dry run's, which writes no rows.json. build_release never
    passes either, so this pins what the function does with them. Every other line must still
    be EXPECTED's, so the values the manifest does record are rendered as before."""
    assert _changed_lines(dataset.render_datasheet(VERSION, manifest, ROLLUP)) == changed


def test_a_built_release_states_the_hash_and_row_counts_of_its_own_rows_json(db_session, tmp_path):
    """The tests above hand the function a manifest written by hand. This one checks DATASHEET.md,
    as build_release writes it, against the rows.json shipped beside it: if the export renamed a
    manifest key, the datasheet would fall back to 0 or an empty hash and this test would fail."""
    e = _mk(db_session)
    # The export refuses an external output with no license (o_bad), as in
    # test_build_dataset_release.py; and _mk makes no metric row, so add one.
    e["o_bad"].license = "CC-BY-4.0"
    db_session.add(Metric(output_id=e["o_ok"].id, chamfer=0.01, fscore=0.9))
    db_session.flush()
    store = LocalStorageBackend(tmp_path / "src")
    for name in ("a.glb", "b.glb", "c.glb"):  # _mk's three asset paths
        store.save(name, name.encode())
    out = tmp_path / "releases" / VERSION
    build_release(
        db_session,
        store,
        version=VERSION,
        task_titles=["maize-a"],
        generator_slugs=["lpy"],
        out_dir=out,
    )

    rows_bytes = (out / "bundle" / "rows.json").read_bytes()
    rows = json.loads(rows_bytes)
    n_task, n_generator, n_output, n_metric = (
        len(rows[table]) for table in ("task", "generator", "model_output", "metric")
    )
    # No count here is 0, so no line below can come out right from the 0 fallback alone.
    assert min(n_task, n_generator, n_output, n_metric) >= 1
    digest = hashlib.sha256(rows_bytes).hexdigest()
    lines = (out / "DATASHEET.md").read_text().split("\n")
    assert lines[0] == f"# Taxon3D Benchmark — Datasheet ({VERSION})"
    assert lines[2] == f"Content hash (bundle rows.json sha256): `{digest}`"
    assert lines[8:12] == [
        f"- Tasks: {n_task}",
        f"- Generators: {n_generator}",
        f"- 3D outputs: {n_output}",
        f"- Objective metrics (chamfer/F-score): {n_metric}",
    ]
