"""Property tests for scripts/render_spotlight.py (Hypothesis, derandomized).

`render_outputs` over any batch of ids, existing or not, repeated or not, rendering or failing:
it never raises, counts every id once, writes no row for an output that is not there, and
never touches a critique note. The browser capture, for any file name or dot-segment path:
it screenshots exactly the file the path names, or refuses a path outside the asset dir with
ValueError; it never renders a different file.
"""

from __future__ import annotations

import contextlib
import io
import itertools
import os
import socketserver
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from sqlalchemy import create_engine, event, select
from sqlalchemy.orm import Session

import app.config as config
from app.models import Base, Category, Critique, Generator, ModelOutput, Task
from scripts import render_spotlight
from tests import _render_spotlight_fakes as fakes

SETTINGS = settings(
    max_examples=60,
    derandomize=True,
    database=None,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)

_notes = st.text(max_size=30).filter(lambda n: not n.startswith("render failed: "))
_output = st.fixed_dictionaries(
    {
        "renders": st.booleans(),
        "note": st.none() | _notes,  # None: no Critique row yet
    }
)


@contextlib.contextmanager
def _world(outputs):
    engine = create_engine("sqlite://")

    @event.listens_for(engine, "connect")
    def _fk(dbapi_conn, _rec):
        dbapi_conn.execute("PRAGMA foreign_keys=ON")

    Base.metadata.create_all(engine)
    with TemporaryDirectory() as d, mock.patch.object(config, "ASSET_DIR", Path(d)):
        db = Session(engine, expire_on_commit=False)
        try:
            cat = Category(slug="c", name="C")
            gen = Generator(slug="g", name="G")
            db.add_all([cat, gen])
            db.flush()
            task = Task(category_id=cat.id, title="t", prompt="p")
            db.add(task)
            db.flush()
            rows = []
            for i, spec in enumerate(outputs):
                out = ModelOutput(task_id=task.id, generator_id=gen.id, asset_path=f"m/{i}.glb")
                db.add(out)
                db.flush()
                if spec["note"] is not None:
                    db.add(Critique(output_id=out.id, critic_note=spec["note"]))
                rows.append(out)
            db.commit()
            yield db, Path(d), rows
        finally:
            db.close()
            engine.dispose()


@SETTINGS
@given(
    outputs=st.lists(_output, max_size=5),
    picks=st.lists(st.integers(min_value=0, max_value=7), max_size=12),
)
def test_render_outputs_accounts_for_every_id_and_never_touches_a_note(outputs, picks):
    with _world(outputs) as (db, root, rows):
        by_id = {o.id: (o, spec) for o, spec in zip(rows, outputs)}
        # indexes past the outputs name ids that do not exist
        ids = [rows[p].id if p < len(rows) else 10_000 + p for p in picks]

        def capture(path):
            oid = next(o.id for o in rows if path.endswith(o.asset_path))
            if not by_id[oid][1]["renders"]:
                raise RuntimeError(f"no model for {oid}")
            return f"PNG {oid}".encode()

        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            res = render_spotlight.render_outputs(db, ids, capture=capture)

        ok = [i for i in ids if i in by_id and by_id[i][1]["renders"]]
        assert res == {"rendered": len(ok), "errors": len(ids) - len(ok)}
        assert err.getvalue().count("\n") == res["errors"]  # one line per failed id

        db.expire_all()
        crits = {c.output_id: c for c in db.execute(select(Critique)).scalars()}
        assert set(crits) <= set(by_id)  # no row for an id that is not an output
        for oid, (_out, spec) in by_id.items():
            crit = crits.get(oid)
            if oid not in ids:
                assert (crit is None) == (spec["note"] is None)
                continue
            assert crit.critic_note == (spec["note"] or "")
            if spec["renders"]:
                assert crit.status == "ok"
                assert crit.render_path == f"renders/{oid}.png"
                assert (root / crit.render_path).read_bytes() == f"PNG {oid}".encode()
            else:
                assert (crit.status, crit.render_path) == ("error", None)


# --- the capture, on one fake browser and one real local server for the whole module ---------


@pytest.fixture(scope="module")
def capture(tmp_path_factory):
    root = tmp_path_factory.mktemp("assets")
    made = []

    class Recording(socketserver.TCPServer):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            made.append(self)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(config, "ASSET_DIR", root)
        mp.setattr(socketserver, "TCPServer", Recording)
        fakes.install(mp)
        cap = render_spotlight._browser_capture_factory()
    try:
        yield cap, root
    finally:
        cap.close()


# Any POSIX file name a GLB could carry: no '/', no NUL, not '.' or '..', no lone surrogate.
_name = st.text(
    st.characters(blacklist_categories=("Cs",), blacklist_characters="/\x00"),
    min_size=1,
    max_size=40,
).filter(lambda n: n not in (".", ".."))


_example = itertools.count()


@SETTINGS
@given(dirs=st.lists(_name, max_size=2), name=_name)
def test_capture_renders_the_file_whatever_its_name(capture, dirs, name):
    cap, root = capture
    path = root.joinpath("named", str(next(_example)), *dirs, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    body = os.urandom(8)
    path.write_bytes(body)

    assert cap(str(path)) == b"PNG:" + body


_segment = st.sampled_from(["..", ".", "a", "b"])


@SETTINGS
@given(segments=st.lists(_segment, max_size=5))
def test_capture_renders_the_path_it_names_or_refuses_it(capture, segments):
    cap, root = capture
    raw = os.path.join(str(root), "tree", *segments, "leaf.glb")
    target = Path(os.path.normpath(raw))
    if not target.is_relative_to(root):
        with pytest.raises(ValueError):
            cap(raw)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    body = os.urandom(8)
    target.write_bytes(body)

    assert cap(raw) == b"PNG:" + body
