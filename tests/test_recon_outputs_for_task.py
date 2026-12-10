"""Exact values for `app.recon_service.recon_outputs_for_task`, the rows behind the /benchmark
page's "Inspect — reconstruction vs reference" picker.

Before these tests nothing called the function directly. Three page tests reached it (the
internal-pages gate, the kingdom-scoped task picker and the page smoke test), and each checks a
status code or the page's markup, so a mutant failed them only by raising: 39 of the function's 59
mutants survived the nightly mutation run (#195). Which outputs are listed, every field of a row,
whose score a row shows and the order of the list could all change with no test failing. Every
assertion here compares returned rows to literals.

Each test gets a private in-memory database (as tests/test_dataset_composition.py does) and a
storage backend whose URL prefix nothing else produces. A URL in a row therefore has to come from
`url_for` on that output's own path: a raw path, or `url_for(None)` (which this backend turns into
".../None"), cannot pass for one.

Rows with no score to show tie in the sort and keep the order the database returned them in,
which no ORDER BY fixes. A test with more than one such row checks that they follow every scored
row, then compares them in URL order.
"""

from __future__ import annotations

import contextlib

import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session

from app import recon_service
from app.models import Base, Category, Generator, Metric, ModelOutput, Task
from app.recon_service import recon_outputs_for_task
from app.storage import LocalStorageBackend

CDN = "https://cdn.test/assets"


@pytest.fixture(autouse=True)
def storage(monkeypatch, tmp_path):
    monkeypatch.setattr(recon_service, "get_storage", lambda: LocalStorageBackend(tmp_path, CDN))


@pytest.fixture
def db():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    session = Session(engine)
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


def _category(db):
    cat = Category(slug="plants", name="Plants")
    db.add(cat)
    db.flush()
    return cat


def _task(db, cat, title):
    task = Task(category_id=cat.id, title=title, prompt="p")
    db.add(task)
    db.flush()
    return task


def _generator(db, slug, name):
    gen = Generator(slug=slug, name=name)
    db.add(gen)
    db.flush()
    return gen


def _output(db, task, generator_id, asset_path, **fields):
    out = ModelOutput(task_id=task.id, generator_id=generator_id, asset_path=asset_path, **fields)
    db.add(out)
    db.flush()
    return out


def _metric(db, out, chamfer, **fields):
    db.add(Metric(output_id=out.id, chamfer=chamfer, **fields))
    db.flush()


def _in_url_order(rows):
    return sorted(rows, key=lambda r: r["url"])


@contextlib.contextmanager
def _statements(db):
    """The SQL statements the database is sent inside the block."""
    sent = []

    def record(conn, cursor, statement, parameters, context, executemany):
        sent.append(statement)

    engine = db.get_bind()
    event.listen(engine, "before_cursor_execute", record)
    try:
        yield sent
    finally:
        event.remove(engine, "before_cursor_execute", record)


def _generator_table_reads(sent):
    return [s for s in sent if "FROM generator" in s]


def test_the_whole_list_for_a_task_best_chamfer_first(db):
    """One task with four listed outputs, and four rows the picker must leave out.

    | output     | task  | format | gold | score    | in the list                |
    |------------|-------|--------|------|----------|----------------------------|
    | elsewhere  | other | glb    |      | ok 0.001 | no: another task's output  |
    | protein    | this  | pdb    |      | ok 0.002 | no: not a mesh             |
    | decoy      | this  | glb    | yes  | ok 0.003 | no: a gold attention check |
    | unscored   | this  | glb    |      | no row   | 4th: no score, so last     |
    | coarse     | this  | glb    |      | ok 0.31  | 3rd                        |
    | fine       | this  | gltf   |      | ok 0.12  | 1st                        |
    | middling   | this  | GLB    |      | ok 0.27  | 2nd                        |
    | formatless | this  | ""     |      | ok 0.004 | no: no format              |

    The rows are inserted in this order, and it is what makes each wrong list visible:

    - The four left out hold the four best scores, so a list that lost a filter starts with one
      of them, and a row that read some other output's score reads elsewhere's 0.001, the first
      metric row there is.
    - The two that are not meshes are the first and the last of this task's rows, so a loop that
      stops at one, instead of skipping it, loses listed rows whichever way the rows come back.
    - The unscored output comes before the scored ones, and those are in neither ascending nor
      descending order of score, so an unsorted list, or one with the unscored first, differs.
    """
    cat = _category(db)
    other = _task(db, cat, "Another subject")
    task = _task(db, cat, "Testus plantus — single-image → 3D reconstruction")
    a = _generator(db, "recon-a", "Recon A")
    b = _generator(db, "recon-b", "Recon B")
    c = _generator(db, "recon-c", "Recon C")

    elsewhere = _output(db, other, c.id, "outputs/elsewhere.glb")
    protein = _output(db, task, b.id, "outputs/protein.pdb", asset_format="pdb")
    decoy = _output(db, task, c.id, "outputs/decoy.glb", is_gold=True)
    unscored = _output(db, task, c.id, "outputs/unscored.glb")
    # One method's two reconstructions are two rows: the picker lists outputs, not methods.
    coarse = _output(db, task, a.id, "outputs/coarse.glb")
    fine = _output(db, task, a.id, "outputs/fine.gltf", asset_format="gltf")
    # A format stored in upper case is still a mesh, and the row carries it as stored.
    middling = _output(db, task, b.id, "outputs/middling.GLB", asset_format="GLB")
    formatless = _output(db, task, b.id, "outputs/formatless.bin", asset_format="")
    for out, chamfer in (
        (elsewhere, 0.001),
        (protein, 0.002),
        (decoy, 0.003),
        (coarse, 0.31),
        (fine, 0.12),
        (middling, 0.27),
        (formatless, 0.004),
    ):
        _metric(db, out, chamfer)
    assert db.get(Metric, 1).output_id == elsewhere.id
    assert unscored.id < coarse.id < fine.id < middling.id

    listed = [
        {
            "generator": "Recon A",
            "url": f"{CDN}/outputs/fine.gltf",
            "format": "gltf",
            "chamfer": 0.12,
        },
        {
            "generator": "Recon B",
            "url": f"{CDN}/outputs/middling.GLB",
            "format": "GLB",
            "chamfer": 0.27,
        },
        {
            "generator": "Recon A",
            "url": f"{CDN}/outputs/coarse.glb",
            "format": "glb",
            "chamfer": 0.31,
        },
        {
            "generator": "Recon C",
            "url": f"{CDN}/outputs/unscored.glb",
            "format": "glb",
            "chamfer": None,
        },
    ]
    assert recon_outputs_for_task(db, task.id) == listed

    # Each of the four is left out for the reason in the table, not by an accident of the
    # fixture: with only that reason removed, each is listed, where its score puts it.
    elsewhere.task_id = task.id
    protein.asset_format = "glb"
    decoy.is_gold = False
    formatless.asset_format = "gltf"
    db.flush()
    assert recon_outputs_for_task(db, task.id) == [
        {
            "generator": "Recon C",
            "url": f"{CDN}/outputs/elsewhere.glb",
            "format": "glb",
            "chamfer": 0.001,
        },
        {
            "generator": "Recon B",
            "url": f"{CDN}/outputs/protein.pdb",
            "format": "glb",
            "chamfer": 0.002,
        },
        {
            "generator": "Recon C",
            "url": f"{CDN}/outputs/decoy.glb",
            "format": "glb",
            "chamfer": 0.003,
        },
        {
            "generator": "Recon B",
            "url": f"{CDN}/outputs/formatless.bin",
            "format": "gltf",
            "chamfer": 0.004,
        },
        *listed,
    ]


def test_a_row_shows_a_score_only_from_an_ok_metric(db):
    """What a row shows for each state `score_and_store` can leave an output's metric row in.

    | output | its metric row                               | chamfer in the row |
    |--------|----------------------------------------------|--------------------|
    | failed | error, with the 0.05 of an earlier, good run | None               |
    | scored | ok, 0.2                                      | 0.2                |
    | empty  | ok, but the scorer's card held no chamfer    | None               |

    A rescore that fails sets the row's status and detail and leaves its numbers alone, so the
    failed row still holds a chamfer, and a better one than the scored row's: shown, it would
    head the list. Every output here has a metric row, so a row that read the number without
    checking the status gives a wrong list, not an AttributeError.
    """
    task = _task(db, _category(db), "Testus plantus — single-image → 3D reconstruction")
    gen = _generator(db, "recon-a", "Recon A")
    failed = _output(db, task, gen.id, "outputs/failed.glb")
    scored = _output(db, task, gen.id, "outputs/scored.glb")
    empty = _output(db, task, gen.id, "outputs/empty.glb")
    _metric(db, failed, 0.05, status="error", detail="scorer down")
    _metric(db, scored, 0.2)
    _metric(db, empty, None)

    rows = recon_outputs_for_task(db, task.id)

    assert rows[:1] == [
        {
            "generator": "Recon A",
            "url": f"{CDN}/outputs/scored.glb",
            "format": "glb",
            "chamfer": 0.2,
        }
    ]
    assert _in_url_order(rows[1:]) == [
        {
            "generator": "Recon A",
            "url": f"{CDN}/outputs/empty.glb",
            "format": "glb",
            "chamfer": None,
        },
        {
            "generator": "Recon A",
            "url": f"{CDN}/outputs/failed.glb",
            "format": "glb",
            "chamfer": None,
        },
    ]


def test_each_row_carries_its_generators_display_name_from_one_scan(db):
    """The label is the generator's display name, which is not always `Generator.name`: two
    generators that share a name are told apart by their slugs (`service.generator_display_names`).

    That map is a scan of the whole generator table. The function builds it once and hands it to
    every row; `_gen_name`, given no map, builds its own, so a row that was not handed one would
    still get the right label, from one more scan each. The statements sent to the database are
    therefore read beside the labels: three rows must cost one read of the generator table, as
    building the map once does.
    """
    task = _task(db, _category(db), "Testus plantus — single-image → 3D reconstruction")
    seed1 = _generator(db, "twin-seed1", "Twin Recon")
    seed2 = _generator(db, "twin-seed2", "Twin Recon")
    solo = _generator(db, "solo-recon", "Solo Recon")
    _metric(db, _output(db, task, seed1.id, "outputs/seed1.glb"), 0.3)
    _metric(db, _output(db, task, seed2.id, "outputs/seed2.glb"), 0.1)
    _metric(db, _output(db, task, solo.id, "outputs/solo.glb"), 0.2)

    # What the probe sees when the map is built once, so that "one" below is a measured unit.
    with _statements(db) as one_build:
        recon_service.generator_display_names(db)
    assert len(_generator_table_reads(one_build)) == 1

    with _statements(db) as sent:
        rows = recon_outputs_for_task(db, task.id)

    assert rows == [
        {
            "generator": "Twin Recon · seed2",
            "url": f"{CDN}/outputs/seed2.glb",
            "format": "glb",
            "chamfer": 0.1,
        },
        {
            "generator": "Solo Recon",
            "url": f"{CDN}/outputs/solo.glb",
            "format": "glb",
            "chamfer": 0.2,
        },
        {
            "generator": "Twin Recon · seed1",
            "url": f"{CDN}/outputs/seed1.glb",
            "format": "glb",
            "chamfer": 0.3,
        },
    ]
    assert len(_generator_table_reads(sent)) == 1


def test_an_output_whose_generator_row_is_gone_is_listed_under_its_generator_id(db):
    """An output whose generator row does not exist has no display name, and is labelled with the
    generator's id. The app's engine enforces foreign keys (app/database.py), so such a row can
    only come from before that, or from an engine without enforcement, as this private one is.
    The picker must still list it, beside a row whose generator is present."""
    task = _task(db, _category(db), "Testus plantus — single-image → 3D reconstruction")
    kept = _generator(db, "kept-recon", "Kept Recon")
    _metric(db, _output(db, task, kept.id, "outputs/kept.glb"), 0.2)
    _metric(db, _output(db, task, 42, "outputs/orphan.glb"), 0.1)
    assert db.get(Generator, 42) is None

    assert recon_outputs_for_task(db, task.id) == [
        {
            "generator": "42",
            "url": f"{CDN}/outputs/orphan.glb",
            "format": "glb",
            "chamfer": 0.1,
        },
        {
            "generator": "Kept Recon",
            "url": f"{CDN}/outputs/kept.glb",
            "format": "glb",
            "chamfer": 0.2,
        },
    ]


def test_a_task_with_no_mesh_to_show_has_an_empty_list_and_one_with_a_mesh_has_its_row(db):
    cat = _category(db)
    bare = _task(db, cat, "No outputs yet")
    unlisted = _task(db, cat, "Only a structure and a decoy")
    shown = _task(db, cat, "One reconstruction")
    gen = _generator(db, "solo-recon", "Solo Recon")
    _output(db, unlisted, gen.id, "outputs/structure.pdb", asset_format="pdb")
    _output(db, unlisted, gen.id, "outputs/decoy.glb", is_gold=True)
    _output(db, shown, gen.id, "outputs/solo.glb")
    assert db.get(Task, 9999) is None

    assert recon_outputs_for_task(db, bare.id) == []
    assert recon_outputs_for_task(db, unlisted.id) == []
    assert recon_outputs_for_task(db, 9999) == []
    assert recon_outputs_for_task(db, shown.id) == [
        {
            "generator": "Solo Recon",
            "url": f"{CDN}/outputs/solo.glb",
            "format": "glb",
            "chamfer": None,
        }
    ]
