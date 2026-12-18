"""`scripts/run_dgen_ab.py` driven end to end through `main()`, with every external piece faked.

Nothing here launches a browser, calls OpenRouter or touches the suite's shared database: the
Playwright capture factory, `render_sheet` and `vision_complete` are replaced, `SessionLocal` is a
private in-memory engine per test, and `ASSET_DIR` and the results doc live under `tmp_path`.

Each regression test below was seen failing on the unfixed script and sits beside a positive
control showing the valid path still produces the report it should.
"""

from __future__ import annotations

import builtins
import errno
import io
import os
import tempfile

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from PIL import Image
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

import app.agentic
import app.dgen_ab
import scripts.judge_capture
import scripts.run_dgen_ab as mod
from app import config
from app.models import (
    Base,
    Category,
    DGenIteration,
    DGenRun,
    Generator,
    ModelOutput,
    Task,
)


def _png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (4, 4), (10, 20, 30)).save(buf, format="PNG")
    return buf.getvalue()


PNG = _png()


class Harness:
    """Fakes + seeding helpers for one test. `replies` is consumed one judge call at a time; an
    Exception instance in it is raised by the fake judge instead of returned."""

    def __init__(self, tmp_path, monkeypatch):
        self.tmp_path = tmp_path
        self.asset_dir = tmp_path / "assets"
        (self.asset_dir / "dgen_baseline").mkdir(parents=True)
        self.results = tmp_path / "docs" / "results" / "firming.md"
        self.engine = create_engine("sqlite://")
        Base.metadata.create_all(self.engine)
        self.Session = sessionmaker(self.engine)
        self.replies: list = []
        self.judge_calls: list[tuple[str, str]] = []
        self.factory_calls = 0
        self.renders: list[str] = []

        monkeypatch.setattr(mod, "SessionLocal", self.Session)
        monkeypatch.setattr(mod, "init_db", lambda: None)
        monkeypatch.setattr(mod, "RESULTS", str(self.results))
        monkeypatch.setattr(config, "ASSET_DIR", self.asset_dir)
        monkeypatch.setattr(config, "DATABASE_URL", "sqlite:////tmp/nowhere-run-dgen-ab.db")
        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")

        def factory():
            self.factory_calls += 1
            return lambda *_a, **_k: [PNG]

        def render_sheet(glb, _capture):
            self.renders.append(str(glb))
            return PNG

        def vision_complete(_post, model_id, prompt, image_png, *, api_key):
            self.judge_calls.append((model_id, api_key))
            assert image_png[:8] == b"\x89PNG\r\n\x1a\n"
            r = self.replies.pop(0)
            if isinstance(r, BaseException):
                raise r
            return r

        monkeypatch.setattr(scripts.judge_capture, "browser_capture_multi_factory", factory)
        monkeypatch.setattr(app.dgen_ab, "render_sheet", render_sheet)
        monkeypatch.setattr(app.agentic, "vision_complete", vision_complete)
        self._monkeypatch = monkeypatch

    def run(self, model_id: str = "m/x", run_id: int | None = None) -> int:
        with self.Session() as db:
            run = (
                DGenRun(model_id=model_id)
                if run_id is None
                else DGenRun(id=run_id, model_id=model_id)
            )
            db.add(run)
            db.commit()
            return run.id

    def taxon(self, run_id: int, taxon: str, *, best_round: int, baseline: bool) -> None:
        """Seed rounds 0..best_round with the last promoted to a ModelOutput, and optionally the
        persisted round-0 baseline GLB that ab_work looks for."""
        with self.Session() as db:
            cat = Category(slug=f"c-{run_id}-{taxon}", name=taxon)
            gen = Generator(slug=f"g-{run_id}-{taxon}", name="g", paradigm="procedural_llm")
            db.add_all([cat, gen])
            db.flush()
            task = Task(category_id=cat.id, title="t", prompt="p")
            db.add(task)
            db.flush()
            out = ModelOutput(
                task_id=task.id,
                generator_id=gen.id,
                asset_path=f"out/{run_id}_{taxon}.glb",
                asset_format="glb",
                source="commissioned",
            )
            db.add(out)
            db.flush()
            for rnd in range(best_round + 1):
                best = rnd == best_round
                db.add(
                    DGenIteration(
                        run_id=run_id,
                        taxon=taxon,
                        round=rnd,
                        status="ok",
                        fidelity=0.5 + rnd / 8,
                        is_best=best,
                        output_id=out.id if best else None,
                    )
                )
            db.commit()
        if baseline:
            slug = taxon.lower().replace(" ", "_")
            (self.asset_dir / "dgen_baseline" / f"{run_id}_{slug}.glb").write_bytes(b"glb")

    def main(self, *argv: str) -> int:
        self._monkeypatch.setattr("sys.argv", ["run_dgen_ab", "--apply", *argv])
        return mod.main()

    def report(self) -> str:
        return self.results.read_text(encoding="utf-8")


@pytest.fixture
def h(tmp_path, monkeypatch):
    harness = Harness(tmp_path, monkeypatch)
    yield harness
    harness.engine.dispose()


def _line(report: str, prefix: str) -> str:
    hits = [ln for ln in report.splitlines() if ln.startswith(prefix)]
    assert len(hits) == 1, (prefix, report)
    return hits[0]


# --- positive control: the whole valid path -----------------------------------------------------


def test_valid_run_writes_every_bucket_and_both_orders(h):
    rid = h.run("google/gemini")
    h.taxon(rid, "Bellis perennis", best_round=2, baseline=True)  # ab
    h.taxon(rid, "Rosa canina", best_round=1, baseline=False)  # repair
    h.taxon(rid, "Malus domestica", best_round=0, baseline=True)  # no-refinement
    h.replies = ["B", "A"]  # baseline=A -> B, baseline=B -> A: refined both orders

    assert h.main("--judge-model", "openai/gpt-5.1") == 0

    rep = h.report()
    assert h.factory_calls == 1
    assert h.judge_calls == [("openai/gpt-5.1", "sk-test")] * 2
    assert _line(rep, "- A/B pairs") == "- A/B pairs (best_round>0, valid baseline): **1**"
    assert _line(rep, "- **refined preferred") == "- **refined preferred: 1/1** (rate 1.0)"
    assert _line(rep, "- inconsistent") == "- inconsistent (position-flip/tie): 0/1"
    assert _line(rep, "- repairs") == "- repairs (invalid baseline -> valid best, not A/B'd): 1"
    assert _line(rep, "- no-refinement") == "- no-refinement (best == round 0): 1"
    assert _line(rep, "- errors") == "- errors (render/judge failed, excluded): 0"
    assert "- google/gemini / Bellis perennis: ab refined ['B', 'A']" in rep.splitlines()
    assert "- google/gemini / Rosa canina: repair  " in rep.splitlines()
    # the multi-model section reads the same database
    assert "- google/gemini / Bellis perennis: r0=0.5 best=0.75 lift=0.25" in rep.splitlines()


def test_a_render_failure_is_scoped_to_its_pair(h, monkeypatch):
    rid = h.run()
    h.taxon(rid, "Bellis perennis", best_round=1, baseline=True)
    h.taxon(rid, "Rosa canina", best_round=1, baseline=True)

    def render_sheet(glb, _capture):
        if "bellis" in str(glb):
            raise OSError("corrupt GLB")
        return PNG

    monkeypatch.setattr(app.dgen_ab, "render_sheet", render_sheet)
    h.replies = ["A", "B"]
    assert h.main() == 0
    rep = h.report()
    assert _line(rep, "- errors") == "- errors (render/judge failed, excluded): 1"
    assert _line(rep, "- baseline preferred") == "- baseline preferred: 1/1"
    assert "- m/x / Bellis perennis: error  " in rep.splitlines()


# --- --run-id selection -------------------------------------------------------------------------


def test_run_id_selects_only_that_run(h):
    keep, other = h.run("keep/model"), h.run("other/model")
    h.taxon(keep, "Bellis perennis", best_round=1, baseline=True)
    h.taxon(other, "Rosa canina", best_round=1, baseline=True)
    h.replies = ["B", "A"]
    assert h.main("--run-id", str(keep)) == 0
    rep = h.report()
    assert "- keep/model / Bellis perennis: ab refined ['B', 'A']" in rep.splitlines()
    assert "other/model / Rosa canina: ab" not in rep
    assert len(h.judge_calls) == 2


@pytest.mark.parametrize("bad", ["0", "-1", "999"])
def test_unknown_run_id_is_refused_and_leaves_the_report_alone(h, bad):
    """`--run-id 0` was falsy, so it judged EVERY run (and paid for it); any other id with no row
    wrote an empty report over the committed results doc. Both now exit 2 having judged nothing,
    launched no browser and written nothing."""
    for name in ("a", "b"):
        rid = h.run(f"{name}/model")
        h.taxon(rid, "Bellis perennis", best_round=1, baseline=True)
    h.results.parent.mkdir(parents=True)
    h.results.write_text("committed results\n", encoding="utf-8")
    h.replies = ["B", "A"] * 2

    with pytest.raises(SystemExit) as e:
        h.main("--run-id", bad)
    assert e.value.code == 2
    assert h.judge_calls == []
    assert h.factory_calls == 0
    assert h.report() == "committed results\n"


def test_run_id_zero_is_honoured_when_that_row_exists(h):
    """A database that does hold a run 0 gets run 0 only, not every run."""
    zero = h.run("zero/model", run_id=0)
    other = h.run("other/model")
    h.taxon(zero, "Bellis perennis", best_round=1, baseline=True)
    h.taxon(other, "Rosa canina", best_round=1, baseline=True)
    h.replies = ["A", "B"]
    assert h.main("--run-id", "0") == 0
    rep = h.report()
    assert "- zero/model / Bellis perennis: ab baseline ['A', 'B']" in rep.splitlines()
    assert "other/model" not in rep.split("## Multi-model")[0]
    assert len(h.judge_calls) == 2


# --- empty judge replies ------------------------------------------------------------------------


@pytest.mark.parametrize("empty", [None, "", "   \n"])
def test_an_empty_judge_reply_is_an_error_not_an_inconsistent_verdict(h, empty):
    """A judge that returned no content did not judge. It was parsed as "no pick" and counted as
    `inconsistent` INSIDE the A/B denominator, deflating the refined rate; it is now an error
    row, excluded from n_ab like any other failed judge call."""
    rid = h.run()
    h.taxon(rid, "Bellis perennis", best_round=1, baseline=True)
    h.taxon(rid, "Rosa canina", best_round=1, baseline=True)
    h.replies = ["B", empty, "B", "A"]  # Bellis: second order empty; Rosa: refined
    assert h.main() == 0
    rep = h.report()
    assert _line(rep, "- A/B pairs") == "- A/B pairs (best_round>0, valid baseline): **1**"
    assert _line(rep, "- **refined preferred") == "- **refined preferred: 1/1** (rate 1.0)"
    assert _line(rep, "- inconsistent") == "- inconsistent (position-flip/tie): 0/1"
    assert _line(rep, "- errors") == "- errors (render/judge failed, excluded): 1"
    assert "- m/x / Bellis perennis: error  " in rep.splitlines()


def test_a_non_empty_non_letter_reply_still_counts_as_a_tie(h):
    """Positive control: a judge that answered but would not pick ("Neither") is the documented
    `inconsistent (position-flip/tie)` case, not an error."""
    rid = h.run()
    h.taxon(rid, "Bellis perennis", best_round=1, baseline=True)
    h.replies = ["Neither", "B"]
    assert h.main() == 0
    rep = h.report()
    assert _line(rep, "- inconsistent") == "- inconsistent (position-flip/tie): 1/1"
    assert _line(rep, "- errors") == "- errors (render/judge failed, excluded): 0"
    assert "- m/x / Bellis perennis: ab inconsistent [None, 'B']" in rep.splitlines()


# --- report encoding ----------------------------------------------------------------------------


def test_report_is_utf8_whatever_the_locale(h, monkeypatch):
    """The report header holds an em dash. Opened with the platform default encoding, an ASCII
    locale (LC_ALL=C with UTF-8 mode off) raised UnicodeEncodeError at the very end, after every
    paid judge call, and the results were lost. The fake `open` stands in for that locale."""

    def ascii_default_open(file, mode="r", *a, encoding=None, **k):
        if "b" not in mode and encoding is None:
            encoding = "ascii"
        return builtins.open(file, mode, *a, encoding=encoding, **k)

    monkeypatch.setattr(mod, "open", ascii_default_open, raising=False)
    rid = h.run("m/x")
    h.taxon(rid, "Mentha × piperita", best_round=1, baseline=True)
    h.replies = ["B", "A"]
    assert h.main() == 0
    rep = h.results.read_bytes().decode("utf-8")
    assert rep.startswith("# D-Gen firming — independent cross-judge A/B")
    assert "- m/x / Mentha × piperita: ab refined ['B', 'A']" in rep.splitlines()


# --- the OpenRouter key ---------------------------------------------------------------------------


@pytest.mark.parametrize("value", [None, "", "  "])
def test_missing_or_blank_key_exits_2_before_any_work(h, monkeypatch, value, capsys):
    """Unset raised a bare KeyError traceback; blank went on to launch the browser and send every
    pair to OpenRouter with an empty bearer token (three retries each) before the report recorded
    them all as errors over the committed doc. Both are now a usage error naming the variable."""
    if value is None:
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    else:
        monkeypatch.setenv("OPENROUTER_API_KEY", value)
    rid = h.run()
    h.taxon(rid, "Bellis perennis", best_round=1, baseline=True)
    with pytest.raises(SystemExit) as e:
        h.main()
    assert e.value.code == 2
    assert "OPENROUTER_API_KEY" in capsys.readouterr().err
    assert h.factory_calls == 0
    assert h.judge_calls == []
    assert not h.results.exists()


def test_without_apply_nothing_runs(h, monkeypatch):
    """The write guard still fires first (positive control for the key check's placement)."""
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr("sys.argv", ["run_dgen_ab"])
    with pytest.raises(SystemExit) as e:
        mod.main()
    assert e.value.code == 2
    assert h.factory_calls == 0


# --- --backfill-from-tmp ------------------------------------------------------------------------


def _tmp_glbs(asset_dir, names: dict[str, bytes]) -> None:
    tmp = asset_dir / "dgen_tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    for name, data in names.items():
        (tmp / name).write_bytes(data)


def test_backfill_copies_round0_only_and_never_overwrites(tmp_path):
    _tmp_glbs(
        tmp_path,
        {
            "7_bellis_perennis_r0.glb": b"r0-b",
            "7_bellis_perennis_r1.glb": b"r1",
            "7_rosa_r0.glb": b"r0-r",
            "_r0.glb": b"names no run or taxon",
        },
    )
    (tmp_path / "dgen_baseline").mkdir()
    (tmp_path / "dgen_baseline" / "7_rosa.glb").write_bytes(b"already persisted")

    assert mod._backfill_from_tmp(str(tmp_path)) == 1
    base = tmp_path / "dgen_baseline"
    assert sorted(p.name for p in base.iterdir()) == ["7_bellis_perennis.glb", "7_rosa.glb"]
    assert (base / "7_bellis_perennis.glb").read_bytes() == b"r0-b"
    assert (base / "7_rosa.glb").read_bytes() == b"already persisted"
    assert mod._backfill_from_tmp(str(tmp_path)) == 0


def test_backfill_with_no_tmp_dir_copies_nothing(tmp_path):
    assert mod._backfill_from_tmp(str(tmp_path)) == 0
    assert list((tmp_path / "dgen_baseline").iterdir()) == []


@pytest.mark.parametrize("dirname", ["assets[1]", "a*b", "what?"])
def test_backfill_under_a_glob_metachar_path(tmp_path, dirname):
    """The asset dir went into glob() unescaped, so `[1]` became a character class and the
    backfill reported 0 copies while the round-0 GLBs sat there."""
    asset_dir = tmp_path / dirname
    _tmp_glbs(asset_dir, {"3_bellis_r0.glb": b"r0"})
    assert mod._backfill_from_tmp(str(asset_dir)) == 1
    assert (asset_dir / "dgen_baseline" / "3_bellis.glb").read_bytes() == b"r0"


def test_backfill_leaves_no_truncated_baseline_when_a_copy_fails(tmp_path, monkeypatch):
    """A copy that died part-way (disk full) left a truncated `dgen_baseline/<run>_<taxon>.glb`.
    Every later backfill skipped it as already present and ab_work A/B'd the broken file as the
    real baseline. The failure still propagates; nothing is left at the baseline path, and a
    re-run copies the whole file."""
    import shutil

    _tmp_glbs(tmp_path, {"5_bellis_r0.glb": b"0123456789"})
    real = shutil.copyfile

    def disk_full(src, dst, *a, **k):
        with open(src, "rb") as s, open(dst, "wb") as d:
            d.write(s.read()[:3])
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(shutil, "copyfile", disk_full)
    with pytest.raises(OSError):
        mod._backfill_from_tmp(str(tmp_path))
    assert list((tmp_path / "dgen_baseline").iterdir()) == []

    monkeypatch.setattr(shutil, "copyfile", real)
    assert mod._backfill_from_tmp(str(tmp_path)) == 1
    assert (tmp_path / "dgen_baseline" / "5_bellis.glb").read_bytes() == b"0123456789"


def test_backfill_flag_runs_before_judging(h):
    _tmp_glbs(h.asset_dir, {})
    rid = h.run()
    h.taxon(rid, "Bellis perennis", best_round=1, baseline=False)
    (h.asset_dir / "dgen_tmp" / f"{rid}_bellis_perennis_r0.glb").write_bytes(b"r0")
    h.replies = ["B", "A"]
    assert h.main("--backfill-from-tmp") == 0
    # the backfilled baseline turned a would-be repair into an A/B pair
    assert _line(h.report(), "- A/B pairs") == "- A/B pairs (best_round>0, valid baseline): **1**"


# --- properties ---------------------------------------------------------------------------------

PROP = settings(
    max_examples=60,
    derandomize=True,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture, HealthCheck.too_slow],
)

# File-name-safe text: anything but "/" and NUL, short enough that 4-byte UTF-8 stays < 255 bytes.
_slug = st.text(
    alphabet=st.characters(blacklist_characters="/\x00", blacklist_categories=("Cs",)),
    min_size=1,
    max_size=20,
)


@PROP
@given(
    entries=st.dictionaries(
        keys=st.tuples(st.integers(0, 10**6), _slug),
        values=st.tuples(
            st.sampled_from(["_r0.glb", "_r1.glb", "_r10.glb", ".glb", "_r0.glb.bak"]),
            st.binary(max_size=16),
            st.booleans(),  # a baseline already persisted for this (run, taxon)
        ),
        max_size=8,
    ),
    parent=st.sampled_from(["assets", "assets[1]", "a*?b", "données"]),
)
def test_backfill_invariants(entries, parent):
    """For any dgen_tmp listing: exactly the round-0 GLBs without a persisted baseline are copied,
    byte for byte; persisted baselines are never touched; nothing else lands in dgen_baseline; and
    a second pass copies nothing."""
    with tempfile.TemporaryDirectory() as d:
        asset_dir = os.path.join(d, parent)
        tmp = os.path.join(asset_dir, "dgen_tmp")
        base = os.path.join(asset_dir, "dgen_baseline")
        os.makedirs(tmp)
        os.makedirs(base)
        expected: dict[str, bytes] = {}
        for (run_id, slug), (suffix, data, persisted) in entries.items():
            stem = f"{run_id}_{slug}"
            with open(os.path.join(tmp, stem + suffix), "wb") as f:
                f.write(data)
            if persisted:
                with open(os.path.join(base, stem + ".glb"), "wb") as f:
                    f.write(b"persisted")
                expected[stem + ".glb"] = b"persisted"
        want_new = {
            f"{run_id}_{slug}.glb": data
            for (run_id, slug), (suffix, data, persisted) in entries.items()
            if suffix == "_r0.glb" and not persisted
        }
        expected.update(want_new)

        assert mod._backfill_from_tmp(asset_dir) == len(want_new)
        got = {}
        for name in os.listdir(base):
            with open(os.path.join(base, name), "rb") as f:
                got[name] = f.read()
        assert got == expected
        assert mod._backfill_from_tmp(asset_dir) == 0


_reply = st.one_of(
    st.sampled_from(["A", "B", "a.", "B, clearly", "Neither", "tie", None, "", " "]),
    st.text(max_size=12),
    st.just(RuntimeError("HTTP 502")),
)


def _expected_pick(r) -> str | None:
    return app.dgen_ab._parse_ab(r)


def _is_failure(r) -> bool:
    return isinstance(r, BaseException) or r is None or (isinstance(r, str) and not r.strip())


@PROP
@given(pairs=st.lists(st.tuples(_reply, _reply), max_size=6))
def test_judged_pairs_partition_into_verdicts_and_errors(pairs):
    """Every A/B pair ends either as an error row (render/judge failed, outside n_ab) or as exactly
    one of refined / baseline / inconsistent, and which one follows from the two picks."""
    rows = []
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(app.dgen_ab, "render_sheet", lambda _g, _c: PNG)
        for i, (r1, r2) in enumerate(pairs):
            queue = [r1, r2]

            def vision_fn(_prompt, _png, queue=queue):
                r = queue.pop(0)
                if isinstance(r, BaseException):
                    raise r
                return r

            w = {
                "taxon": f"T{i}",
                "common": "c",
                "bucket": "ab",
                "baseline_glb": "b",
                "best_glb": "x",
            }
            row = {"run_id": 1, "model_id": "m", **w}
            row.update(mod._judge_ab(w, None, mod._judge_reply(vision_fn)))
            rows.append(row)
            if _is_failure(r1) or _is_failure(r2):
                assert row["bucket"] == "error"
                assert row["error"]
                assert "verdict" not in row and "picks" not in row
            else:
                p1, p2 = _expected_pick(r1), _expected_pick(r2)
                assert row["bucket"] == "ab"
                assert row["picks"] == [p1, p2]
                assert row["verdict"] == app.dgen_ab.verdict_both_orders(p1, p2)

    agg = app.dgen_ab.aggregate(rows)
    errors = sum(1 for r in rows if r["bucket"] == "error")
    assert agg["n_ab"] + errors == len(pairs)
    assert agg["refined"] + agg["baseline"] + agg["inconsistent"] == agg["n_ab"]

    lines = mod._report_lines("j/m", rows, [])
    assert sum(1 for ln in lines if ln.startswith("- m / T")) == len(rows)
    assert f"- errors (render/judge failed, excluded): {errors}" in lines
    assert f"- A/B pairs (best_round>0, valid baseline): **{agg['n_ab']}**" in lines


def test_backfill_copy_refused_outright_propagates_and_leaves_nothing(tmp_path, monkeypatch):
    """A copy refused before writing a byte (unreadable source) still propagates, with no `.part`
    to clean up and nothing at the baseline path."""
    import shutil

    _tmp_glbs(tmp_path, {"5_bellis_r0.glb": b"x"})

    def refused(_src, _dst, *a, **k):
        raise PermissionError(errno.EACCES, "Permission denied")

    monkeypatch.setattr(shutil, "copyfile", refused)
    with pytest.raises(PermissionError):
        mod._backfill_from_tmp(str(tmp_path))
    assert list((tmp_path / "dgen_baseline").iterdir()) == []
