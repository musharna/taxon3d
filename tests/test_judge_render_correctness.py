"""Correctness review of app/judge_render.py: regression tests, positive controls and
property tests for the contact-sheet cache and the tiler.

No browser, no database: `capture_multi` is a stub and `db` is a tiny fake whose `.get`
answers from a dict, which is all `render_contact_sheets` asks of a session.
"""

from __future__ import annotations

import builtins
import errno
import io
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from PIL import Image

from app import judge_render

# --------------------------------------------------------------------------- helpers


def _png(color=(255, 0, 0), size=(16, 16), mode="RGB") -> bytes:
    buf = io.BytesIO()
    Image.new(mode, size, color).save(buf, format="PNG")
    return buf.getvalue()


class FakeDB:
    """Stands in for a SQLAlchemy session: `get(ModelOutput, oid)` -> row or None."""

    def __init__(self, rows: dict[int, str]):
        self.rows = {oid: SimpleNamespace(id=oid, asset_path=p) for oid, p in rows.items()}

    def get(self, _model, oid):
        return self.rows.get(oid)


@pytest.fixture
def asset_dir(tmp_path, monkeypatch):
    import app.config as config

    monkeypatch.setattr(config, "ASSET_DIR", tmp_path)
    (tmp_path / "seed").mkdir()
    return tmp_path


def _mesh(asset_dir: Path, name: str, mtime_s: float | None = None) -> Path:
    glb = asset_dir / "seed" / name
    glb.write_bytes(b"glTF-stub-" + name.encode())
    if mtime_s is not None:
        os.utime(glb, (mtime_s, mtime_s))
    return glb


class Capture:
    """Stub `capture_multi`: one PNG per azimuth, counting calls."""

    def __init__(self, color=(200, 10, 10), size=(16, 16)):
        self.calls: list[tuple[str, list[int], int]] = []
        self.color, self.size = color, size

    def __call__(self, glb_abs, azimuths, elev):
        self.calls.append((glb_abs, list(azimuths), elev))
        return [_png(self.color, self.size) for _ in azimuths]


def _sheet(asset_dir: Path, oid: int, condition: str = "multi4") -> Path:
    return asset_dir / judge_render.contact_sheet_path(oid, condition)


# ------------------------------------------- 1. a torn write must not be cached as current


def _fail_midway_on(target_dir: Path, monkeypatch):
    """Make every binary write into `target_dir` land half its bytes, then hit ENOSPC.

    Patches both `builtins.open` and `io.open` (pathlib's `Path.open` goes through the
    latter) so the fault is injected however the module chooses to write the file.
    """
    real_open = io.open

    class HalfWriter:
        def __init__(self, f):
            self._f = f

        def write(self, data):
            view = memoryview(data)
            self._f.write(view[: max(1, len(view) // 2)])
            self._f.flush()
            raise OSError(errno.ENOSPC, "No space left on device")

        def __getattr__(self, name):
            return getattr(self._f, name)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self._f.close()
            return False

    def fake_open(file, mode="r", *a, **k):
        f = real_open(file, mode, *a, **k)
        if "b" in mode and any(c in mode for c in "wxa"):
            try:
                inside = Path(os.fspath(file)).resolve().parent == target_dir.resolve()
            except TypeError:  # an int fd
                inside = False
            if inside:
                return HalfWriter(f)
        return f

    monkeypatch.setattr(builtins, "open", fake_open)
    monkeypatch.setattr(io, "open", fake_open)


def test_a_write_that_fails_midway_leaves_no_sheet_behind(asset_dir, monkeypatch):
    """Disk full during the write: the half-written PNG must not survive as a cached sheet.

    It used to: `write_bytes` truncated the target in place, the partial file was non-empty
    and newer than the mesh, so `sheet_is_current` blessed it on the next run and every
    caller (which only checks exists-and-non-empty) read a truncated image.
    """
    _mesh(asset_dir, "a.glb", mtime_s=1_000_000)
    db = FakeDB({1: "seed/a.glb"})
    renders = asset_dir / "renders"
    renders.mkdir()
    _fail_midway_on(renders, monkeypatch)

    res = judge_render.render_contact_sheets(db, [1], "multi4", capture_multi=Capture())
    monkeypatch.undo()

    assert res["rendered"] == 0 and res["errors"] == 1
    assert "No space left" in res["failures"][0]["error"]
    sheet = _sheet(asset_dir, 1)
    assert not sheet.exists(), "a torn sheet was left at the cached path"
    assert list(renders.iterdir()) == [], "a temporary file leaked into renders/"


def test_a_torn_write_does_not_replace_a_good_sheet_with_a_partial_one(asset_dir, monkeypatch):
    """A re-render that dies mid-write must not destroy-then-half-replace the old file.

    With an in-place write the reader sees a truncated PNG; with write-then-rename it sees
    either the old (stale, hence removed — see the stale-sheet tests) or the new one.
    """
    glb = _mesh(asset_dir, "b.glb", mtime_s=1_000_000)
    db = FakeDB({2: "seed/b.glb"})
    judge_render.render_contact_sheets(db, [2], "multi4", capture_multi=Capture())
    sheet = _sheet(asset_dir, 2)
    assert sheet.exists()

    os.utime(glb, (sheet.stat().st_mtime + 100,) * 2)  # mesh rewritten -> sheet stale
    _fail_midway_on(asset_dir / "renders", monkeypatch)
    res = judge_render.render_contact_sheets(db, [2], "multi4", capture_multi=Capture())
    monkeypatch.undo()

    assert res["errors"] == 1
    if sheet.exists():  # whatever is there must be a whole PNG, never a torn one
        Image.open(sheet).load()
    assert [p.name for p in (asset_dir / "renders").iterdir() if p.name != sheet.name] == []


# ------------------------------- 2. a mesh rewritten while it is being captured is stale


def test_a_mesh_rewritten_during_capture_is_re_rendered_next_time(asset_dir):
    """The sheet depicts the mesh as it was when capture *started*.

    Freshness used to be judged against the sheet's write time, which comes after the
    capture. A rewrite (strip_ground_plane, strip_default_cube) landing during the seconds
    a browser capture takes left a sheet newer than the rewritten mesh — permanently
    'current', yet a picture of the mesh as it was before the rewrite.
    """
    glb = _mesh(asset_dir, "c.glb", mtime_s=1_000_000)
    db = FakeDB({3: "seed/c.glb"})

    class RewritingCapture(Capture):
        def __call__(self, glb_abs, azimuths, elev):
            pngs = super().__call__(glb_abs, azimuths, elev)  # captured the OLD mesh
            if len(self.calls) == 1:
                Path(glb_abs).write_bytes(b"glTF-stub-REWRITTEN")
                os.utime(glb_abs, (1_000_500, 1_000_500))  # rewritten mid-capture
            return pngs

    cap = RewritingCapture()
    first = judge_render.render_contact_sheets(db, [3], "multi4", capture_multi=cap)
    assert first == {"rendered": 1, "errors": 0, "failures": []}
    assert not judge_render.sheet_is_current(_sheet(asset_dir, 3), glb)

    second = judge_render.render_contact_sheets(db, [3], "multi4", capture_multi=cap)
    assert second["rendered"] == 1, "a sheet of the pre-rewrite mesh was reused"
    assert len(cap.calls) == 2
    # ... and the re-render settles: nothing changed since, so the third run is a skip.
    third = judge_render.render_contact_sheets(db, [3], "multi4", capture_multi=cap)
    assert third["rendered"] == 0 and len(cap.calls) == 2


def test_a_mesh_with_a_future_mtime_settles_after_one_render(asset_dir):
    """Positive control for the stamp: clock skew must not cause a re-render every run."""
    import time

    _mesh(asset_dir, "d.glb", mtime_s=time.time() + 86_400 * 365)
    db = FakeDB({4: "seed/d.glb"})
    cap = Capture()
    assert judge_render.render_contact_sheets(db, [4], "multi4", capture_multi=cap)["rendered"] == 1
    assert judge_render.render_contact_sheets(db, [4], "multi4", capture_multi=cap)["rendered"] == 0
    assert len(cap.calls) == 1


# ------------------------------- 3. a stale sheet must not outlive a failed re-render


def _raising_capture(exc):
    def capture(glb_abs, azimuths, elev):
        raise exc

    return capture


def test_a_stale_sheet_is_removed_when_its_re_render_fails(asset_dir):
    """Every caller decides 'render OK' by `path.exists() and size > 0` after the call.

    A sheet that `sheet_is_current` has just rejected used to stay on disk when the
    re-render failed, so trait_judge / judge_vlm / scope_judge / score_completeness read
    the stale picture of a mesh that no longer exists and scored it — the very confound
    the currency check was added to stop. The failure was recorded and then masked.
    """
    glb = _mesh(asset_dir, "e.glb", mtime_s=1_000_000)
    db = FakeDB({5: "seed/e.glb"})
    judge_render.render_contact_sheets(db, [5], "multi4", capture_multi=Capture())
    sheet = _sheet(asset_dir, 5)
    os.utime(glb, (sheet.stat().st_mtime + 100,) * 2)  # mesh rewritten in place

    res = judge_render.render_contact_sheets(
        db, [5], "multi4", capture_multi=_raising_capture(RuntimeError("browser timed out"))
    )
    assert res["errors"] == 1 and "browser timed out" in res["failures"][0]["error"]
    assert not sheet.exists(), "the stale sheet was left for callers to read as a success"


def test_a_stale_sheet_of_a_deleted_mesh_is_removed_when_capture_fails(asset_dir):
    """The missing-source branch of the same bug: nothing can vouch for the cached image."""
    glb = _mesh(asset_dir, "f.glb", mtime_s=1_000_000)
    db = FakeDB({6: "seed/f.glb"})
    judge_render.render_contact_sheets(db, [6], "multi4", capture_multi=Capture())
    glb.unlink()

    res = judge_render.render_contact_sheets(
        db, [6], "multi4", capture_multi=_raising_capture(FileNotFoundError("f.glb"))
    )
    assert res["errors"] == 1
    assert not _sheet(asset_dir, 6).exists()


def test_a_stale_sheet_that_cannot_be_removed_is_logged_at_error(asset_dir, monkeypatch, caplog):
    """If the unlink itself fails, say so loudly; the render failure is still recorded."""
    glb = _mesh(asset_dir, "e2.glb", mtime_s=1_000_000)
    db = FakeDB({55: "seed/e2.glb"})
    judge_render.render_contact_sheets(db, [55], "multi4", capture_multi=Capture())
    sheet = _sheet(asset_dir, 55)
    os.utime(glb, (sheet.stat().st_mtime + 100,) * 2)

    real_unlink = Path.unlink

    def stuck_unlink(self, missing_ok=False):
        if self == sheet:
            raise PermissionError(errno.EACCES, "read-only", str(self))
        return real_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", stuck_unlink)
    with caplog.at_level("ERROR", logger="app.judge_render"):
        res = judge_render.render_contact_sheets(
            db, [55], "multi4", capture_multi=_raising_capture(RuntimeError("down"))
        )
    assert res["errors"] == 1 and "down" in res["failures"][0]["error"]
    assert any(
        r.levelname == "ERROR" and "could not remove stale contact sheet" in r.getMessage()
        for r in caplog.records
    )


def test_a_current_sheet_is_kept_and_a_bad_output_does_not_touch_the_others(asset_dir):
    """Positive control + blast radius: one failing output in a batch leaves the rest alone.

    A current sheet is never re-captured or removed, a failed output gets its own failure
    row, and the good outputs after it still render.
    """
    _mesh(asset_dir, "g.glb", mtime_s=1_000_000)
    _mesh(asset_dir, "h.glb", mtime_s=1_000_000)
    _mesh(asset_dir, "boom.glb", mtime_s=1_000_000)
    db = FakeDB({7: "seed/g.glb", 8: "seed/boom.glb", 9: "seed/h.glb"})
    cap = Capture()
    judge_render.render_contact_sheets(db, [7], "multi4", capture_multi=cap)
    kept = _sheet(asset_dir, 7).read_bytes()

    def picky(glb_abs, azimuths, elev):
        if glb_abs.endswith("boom.glb"):
            raise RuntimeError("wedged")
        return cap(glb_abs, azimuths, elev)

    res = judge_render.render_contact_sheets(db, [7, 8, 404, 9], "multi4", capture_multi=picky)
    assert res["rendered"] == 1
    assert res["errors"] == 2
    assert [f["oid"] for f in res["failures"]] == [8, 404]
    assert "LookupError" in res["failures"][1]["error"]
    assert _sheet(asset_dir, 7).read_bytes() == kept
    assert _sheet(asset_dir, 9).exists()
    assert not _sheet(asset_dir, 8).exists()


# --------------------------------------- 4. the tiler must not silently lose or crop views


def test_tile_contact_sheet_rejects_an_empty_tile_list_with_value_error():
    """Was an `IndexError` from `tiles[0]` — an implementation detail, not a message."""
    with pytest.raises(ValueError, match="no tiles"):
        judge_render.tile_contact_sheet([], 2, 2)


@pytest.mark.parametrize(
    ("n", "cols", "rows"),
    [(5, 2, 2), (9, 4, 2), (2, 1, 1), (3, 2, 2), (1, 2, 2), (7, 4, 2)],
)
def test_tile_contact_sheet_rejects_a_tile_count_that_does_not_fill_the_grid(n, cols, rows):
    """Extra tiles were pasted off the canvas and silently dropped; missing ones left a
    grey cell. Either way the judge scored a sheet that was not the views it was asked
    about, with no error anywhere. `capture_multi` promises one PNG per azimuth, and every
    condition's grid holds exactly its azimuths."""
    with pytest.raises(ValueError, match="tiles"):
        judge_render.tile_contact_sheet([_png() for _ in range(n)], cols, rows)


@pytest.mark.parametrize(("cols", "rows"), [(0, 1), (1, 0), (-1, -1), (-2, -2)])
def test_tile_contact_sheet_rejects_a_non_positive_grid(cols, rows):
    """(-1, -1) multiplies to 1 and used to reach PIL as a negative canvas size."""
    with pytest.raises(ValueError):
        judge_render.tile_contact_sheet([_png() for _ in range(max(1, cols * rows))], cols, rows)


def test_tile_contact_sheet_rejects_tiles_of_different_sizes():
    """'All tiles assumed same size' was assumed, not checked: a larger later tile was
    cropped by its neighbours and a smaller one left grey margins."""
    with pytest.raises(ValueError, match="size"):
        judge_render.tile_contact_sheet([_png(size=(16, 16)), _png(size=(32, 16))], 2, 1)


def test_capture_returning_too_few_views_is_a_failure_not_a_sheet(asset_dir):
    """Through the batch path, the tiler's refusal is that output's failure row."""
    _mesh(asset_dir, "i.glb", mtime_s=1_000_000)
    db = FakeDB({10: "seed/i.glb"})

    def short(glb_abs, azimuths, elev):
        return [_png() for _ in azimuths[:-1]]

    res = judge_render.render_contact_sheets(db, [10], "turntable", capture_multi=short)
    assert res["rendered"] == 0 and res["errors"] == 1
    assert res["failures"][0]["error"].startswith("ValueError")
    assert not _sheet(asset_dir, 10, "turntable").exists()


# -------------------------------------------------------------- positive controls / misc


@pytest.mark.parametrize("condition", sorted(judge_render.CONDITIONS))
def test_every_condition_renders_its_full_grid(asset_dir, condition):
    spec = judge_render.CONDITIONS[condition]
    assert len(spec["azimuths"]) == spec["cols"] * spec["rows"]
    _mesh(asset_dir, "j.glb", mtime_s=1_000_000)
    cap = Capture(size=(20, 10))
    res = judge_render.render_contact_sheets(
        FakeDB({11: "seed/j.glb"}), [11], condition, capture_multi=cap
    )
    assert res == {"rendered": 1, "errors": 0, "failures": []}
    assert cap.calls == [(str(asset_dir / "seed" / "j.glb"), spec["azimuths"], spec["elev"])]
    img = Image.open(_sheet(asset_dir, 11, condition))
    assert img.size == (20 * spec["cols"], 10 * spec["rows"])
    assert img.mode == "RGB"


def test_unknown_condition_raises_before_any_work(asset_dir):
    with pytest.raises(KeyError):
        judge_render.render_contact_sheets(FakeDB({}), [1], "multi8", capture_multi=Capture())


def test_empty_batch_is_a_no_op(asset_dir):
    res = judge_render.render_contact_sheets(FakeDB({}), [], "single", capture_multi=Capture())
    assert res == {"rendered": 0, "errors": 0, "failures": []}


def test_duplicate_ids_render_once(asset_dir):
    _mesh(asset_dir, "k.glb", mtime_s=1_000_000)
    cap = Capture()
    res = judge_render.render_contact_sheets(
        FakeDB({12: "seed/k.glb"}), [12, 12, 12], "single", capture_multi=cap
    )
    assert res["rendered"] == 1 and len(cap.calls) == 1


def test_sheet_is_current_edges(tmp_path):
    sheet, glb = tmp_path / "s.png", tmp_path / "m.glb"
    assert not judge_render.sheet_is_current(sheet, glb)  # no sheet
    sheet.write_bytes(b"")
    glb.write_bytes(b"x")
    os.utime(sheet, (2_000_000, 2_000_000))
    os.utime(glb, (1_000_000, 1_000_000))
    assert not judge_render.sheet_is_current(sheet, glb)  # empty sheet
    sheet.write_bytes(b"png")
    os.utime(sheet, (2_000_000, 2_000_000))
    assert judge_render.sheet_is_current(sheet, glb)  # newer
    os.utime(sheet, (1_000_000, 1_000_000))
    assert judge_render.sheet_is_current(sheet, glb)  # same instant counts as current
    os.utime(sheet, (999_999, 999_999))
    assert not judge_render.sheet_is_current(sheet, glb)  # older
    glb.unlink()
    assert not judge_render.sheet_is_current(sheet, glb)  # source gone


# -------------------------------------------------------------------- property tests

_color = st.tuples(*[st.integers(0, 255)] * 3)


@settings(max_examples=60, deadline=None, derandomize=True)
@given(
    cols=st.integers(1, 4),
    rows=st.integers(1, 3),
    w=st.integers(1, 12),
    h=st.integers(1, 12),
    data=st.data(),
)
def test_tiling_places_every_tile_row_major_at_its_cell(cols, rows, w, h, data):
    """Invariant: tile i is pixel-identical to sheet cell divmod(i, cols), and the sheet is
    exactly cols*w by rows*h — nothing dropped, nothing cropped, nothing overlapped."""
    colors = data.draw(st.lists(_color, min_size=cols * rows, max_size=cols * rows))
    mode = data.draw(st.sampled_from(["RGB", "RGBA", "L"]))
    tiles = []
    for c in colors:
        fill = {"RGB": c, "RGBA": (*c, 255), "L": c[0]}[mode]
        tiles.append(_png(fill, (w, h), mode))
    sheet = Image.open(io.BytesIO(judge_render.tile_contact_sheet(tiles, cols, rows)))
    assert sheet.size == (cols * w, rows * h)
    assert sheet.mode == "RGB"
    for i, png in enumerate(tiles):
        r, c = divmod(i, cols)
        cell = sheet.crop((c * w, r * h, (c + 1) * w, (r + 1) * h))
        want = Image.open(io.BytesIO(png)).convert("RGB")
        assert cell.tobytes() == want.tobytes(), f"tile {i} not at row {r} col {c}"


@settings(max_examples=40, deadline=None, derandomize=True)
@given(n=st.integers(0, 10), cols=st.integers(-2, 4), rows=st.integers(-2, 4))
def test_tiling_succeeds_exactly_when_the_tiles_fill_a_positive_grid(n, cols, rows):
    tiles = [_png(size=(4, 4)) for _ in range(n)]
    ok = cols >= 1 and rows >= 1 and n == cols * rows
    if ok:
        assert judge_render.tile_contact_sheet(tiles, cols, rows)
    else:
        with pytest.raises(ValueError):
            judge_render.tile_contact_sheet(tiles, cols, rows)


@settings(
    max_examples=40,
    deadline=None,
    derandomize=True,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(
    ops=st.lists(
        st.sampled_from(["render", "render_fail", "touch_mesh", "rm_mesh", "restore_mesh"]),
        max_size=12,
    )
)
def test_cache_state_machine(tmp_path_factory, monkeypatch, ops):
    """Invariant over any sequence of renders, failures and mesh rewrites/removals:

    after every render call, a sheet exists at the cached path iff that call rendered it
    or found it current — a file the call rejected is never left behind for a caller to
    read — and a sheet that exists is always a complete PNG.
    """
    import app.config as config

    root = tmp_path_factory.mktemp("sm")
    monkeypatch.setattr(config, "ASSET_DIR", root)
    (root / "seed").mkdir()
    glb = root / "seed" / "m.glb"
    glb.write_bytes(b"v0")
    t = 1_000_000
    os.utime(glb, (t, t))
    db = FakeDB({1: "seed/m.glb"})
    sheet = root / judge_render.contact_sheet_path(1, "multi4")
    good = Capture()
    for op in ops:
        if op == "touch_mesh" and glb.exists():
            t += 10
            glb.write_bytes(b"v" + str(t).encode())
            os.utime(glb, (t, t))
        elif op == "rm_mesh":
            glb.unlink(missing_ok=True)
        elif op == "restore_mesh" and not glb.exists():
            t += 10
            glb.write_bytes(b"restored")
            os.utime(glb, (t, t))
        elif op in ("render", "render_fail"):
            was_current = judge_render.sheet_is_current(sheet, glb)
            cap = good if op == "render" else _raising_capture(RuntimeError("x"))
            res = judge_render.render_contact_sheets(db, [1], "multi4", capture_multi=cap)
            if was_current:
                assert res == {"rendered": 0, "errors": 0, "failures": []}
                assert sheet.exists()
            elif op == "render":
                assert res["rendered"] == 1 and sheet.exists()
                assert judge_render.sheet_is_current(sheet, glb) == glb.exists()
            else:
                assert res["errors"] == 1
                assert not sheet.exists(), "a rejected sheet outlived its failed re-render"
            if sheet.exists():
                Image.open(sheet).load()
            assert sorted(p.name for p in sheet.parent.iterdir()) in ([], [sheet.name])
