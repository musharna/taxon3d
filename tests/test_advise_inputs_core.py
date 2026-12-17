"""`scripts/advise_inputs.py`: `advise`, `build_report` and the `main` CLI, on a private
in-memory database and a temp asset dir. No network: the VLM client is a recording fake and
`app.llm.anthropic_client` is stubbed wherever a key is set.

Regressions held here (each seen failing on the unfixed module):
- one unreadable reference photo (not an image, truncated, a directory, a decompression bomb)
  raised out of `advise` and aborted every other subject's grade and the whole report;
- a whitespace-only ANTHROPIC_API_KEY passed `main`'s truthiness check, so `anthropic_client`,
  which strips it, raised instead of the run degrading to heuristics-only;
- the report was written in the locale's encoding, so under a non-UTF-8 locale the em dash in
  its own title raised UnicodeEncodeError and left an empty `.md` behind.
"""

from __future__ import annotations

import io
import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
from PIL import Image

from app import config, morphology
from app import database as app_database
from scripts import advise_inputs
from scripts.advise_inputs import advise, build_report
from tests._service_db import close_db, new_db

ROOT = Path(__file__).resolve().parent.parent
STAMP_GLOB = "*-input-advisor"

GOOD_GRADE = {
    "width": 1200,
    "height": 1200,
    "dims_ok": True,
    "bg_uniformity": 0.0,
    "bg_ok": True,
    "vlm": None,
    "growth_form_match": None,
    "verdict": "good",
    "reasons": [],
}


def _jpeg(w: int = 1200, h: int = 1200) -> bytes:
    b = io.BytesIO()
    Image.new("RGB", (w, h), (255, 255, 255)).save(b, "JPEG")
    return b.getvalue()


def _ref(asset_dir: Path, slug: str) -> Path:
    p = asset_dir / "reference" / f"{slug}_ref.jpg"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


@pytest.fixture
def db():
    s = new_db()
    yield s
    close_db(s)


# --------------------------------------------------------------- advise: unreadable references


def _not_an_image(p: Path) -> None:
    p.write_bytes(b"not a jpeg at all")


def _truncated(p: Path) -> None:
    p.write_bytes(_jpeg()[:300])


def _directory(p: Path) -> None:
    p.mkdir()


def _bomb(p: Path) -> None:
    p.write_bytes(_jpeg(3000, 3000))  # 9 Mpx: over 2x the cap the test sets below


BAD_REFS = {
    "not_an_image": (_not_an_image, "UnidentifiedImageError"),
    "truncated": (_truncated, "OSError"),
    "directory": (_directory, "IsADirectoryError"),
    "decompression_bomb": (_bomb, "DecompressionBombError"),
}


@pytest.mark.parametrize("kind", sorted(BAD_REFS))
def test_an_unreadable_ref_is_an_error_row_and_the_other_subjects_are_graded(
    kind, db, tmp_path, monkeypatch, caplog
):
    make, exc_name = BAD_REFS[kind]
    # 2 Mpx cap: the 1.44 Mpx good refs read, the 9 Mpx bomb is over twice it and refused.
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 2_000_000)
    _ref(tmp_path, "rose").write_bytes(_jpeg())
    bad = _ref(tmp_path, "arabidopsis")
    make(bad)
    _ref(tmp_path, "tomato").write_bytes(_jpeg())

    with caplog.at_level(logging.ERROR, logger=advise_inputs.__name__):
        results = advise(
            db,
            subjects=["rose", "arabidopsis", "tomato"],
            asset_dir=tmp_path,
            heuristics_only=True,
        )

    assert [r["subject"] for r in results] == ["rose", "arabidopsis", "tomato"]
    rose, arab, tomato = results
    assert vars(rose["grade"]) == GOOD_GRADE
    assert rose["entry"] is morphology.STRATEGY[morphology.SHRUB]
    assert vars(tomato["grade"]) == GOOD_GRADE
    assert set(arab) == {"subject", "growth_form", "error"}
    assert arab["subject"] == "arabidopsis"
    assert arab["growth_form"] == morphology.ROSETTE
    assert arab["error"].startswith(f"unreadable ref {bad}: {exc_name}: ")
    assert [r.levelno for r in caplog.records] == [logging.ERROR]
    assert "arabidopsis" in caplog.records[0].getMessage()


def test_every_ref_readable_logs_nothing_and_grades_every_subject(db, tmp_path, caplog):
    for slug in ("rose", "maize"):
        _ref(tmp_path, slug).write_bytes(_jpeg())
    with caplog.at_level(logging.DEBUG, logger=advise_inputs.__name__):
        results = advise(db, subjects=["rose", "maize"], asset_dir=tmp_path, heuristics_only=True)
    assert [(r["subject"], r["growth_form"], vars(r["grade"])) for r in results] == [
        ("rose", morphology.SHRUB, GOOD_GRADE),
        ("maize", morphology.GRAMINOID, GOOD_GRADE),
    ]
    assert caplog.records == []


def test_advise_skip_rows_for_unknown_subject_no_strategy_and_missing_ref(db, tmp_path):
    from app.models import PlantMorphology

    db.add(PlantMorphology(subject_slug="oak", growth_form=morphology.TREE_BROADLEAF))
    db.commit()
    results = advise(
        db, subjects=["../etc/passwd", "oak", "pinus"], asset_dir=tmp_path, heuristics_only=True
    )
    assert results == [
        {"subject": "../etc/passwd", "skipped": "unknown subject (no morphology row)"},
        {"subject": "oak", "growth_form": "tree_broadleaf", "skipped": "no strategy for form"},
        {
            "subject": "pinus",
            "growth_form": "tree_conifer",
            "skipped": f"missing ref {tmp_path / 'reference' / 'pinus_ref.jpg'}",
        },
    ]


def test_advise_with_no_subjects_still_seeds_and_returns_nothing(db, tmp_path):
    from app.models import PlantMorphology

    assert advise(db, subjects=[], asset_dir=tmp_path) == []
    assert {r.subject_slug: r.growth_form for r in db.query(PlantMorphology)} == morphology.SEED


def test_advise_passes_the_client_through_to_the_vlm_grader(db, tmp_path):
    _ref(tmp_path, "rose").write_bytes(_jpeg())
    client = _FakeClient(growth_form=morphology.SHRUB)
    [row] = advise(db, subjects=["rose"], asset_dir=tmp_path, client=client)
    assert len(client.calls) == 1
    assert client.calls[0]["tool_choice"] == {"type": "tool", "name": "record_input_grade"}
    assert row["grade"].vlm == {**_VLM, "growth_form": morphology.SHRUB}
    assert row["grade"].growth_form_match is True
    # heuristics_only wins over a client: no call is made.
    advise(db, subjects=["rose"], asset_dir=tmp_path, client=client, heuristics_only=True)
    assert len(client.calls) == 1


# ------------------------------------------------------------------------------- build_report


def test_build_report_renders_every_row_kind_in_order(db, tmp_path):
    _ref(tmp_path, "rose").write_bytes(_jpeg())
    _ref(tmp_path, "tomato").write_bytes(b"junk")
    results = advise(
        db, subjects=["rose", "tomato", "pinus"], asset_dir=tmp_path, heuristics_only=True
    )
    md = build_report(results)
    e = morphology.STRATEGY[morphology.SHRUB]
    assert md.split("\n")[:12] == [
        "# Plant Input Advisor — report",
        "",
        "## rose",
        "- growth form: **shrub**",
        "- recon mode: **single**",
        f"- capture recipe: {e.capture_view}; {e.background}; {e.framing}; >=1024px",
        f"- expected failure: {e.expected_failure}",
        f"- nvs hint: {e.nvs_pose_hint}",
        "- photo grade: **good** (1200x1200, dims_ok=True, bg_ok=True, bg_uniformity=0.000)",
        "",
        "## tomato",
        f"- ERROR: {results[1]['error']}",
    ]
    assert md.split("\n")[12:] == [
        "",
        "## pinus",
        f"- SKIPPED: missing ref {tmp_path / 'reference' / 'pinus_ref.jpg'}",
        "",
    ]


def test_build_report_lists_vlm_and_reasons_when_present():
    from app.input_grade import GradeResult

    g = GradeResult(
        width=800,
        height=600,
        dims_ok=False,
        bg_uniformity=0.25,
        bg_ok=False,
        vlm={"verdict": "reject"},
        growth_form_match=False,
        verdict="reject",
        reasons=["a", "b"],
    )
    e = morphology.STRATEGY[morphology.ROSETTE]
    md = build_report([{"subject": "x", "growth_form": "rosette", "entry": e, "grade": g}])
    assert md.split("\n")[-4:] == [
        "- photo grade: **reject** (800x600, dims_ok=False, bg_ok=False, bg_uniformity=0.250)",
        "- VLM: {'verdict': 'reject'} | growth_form_match=False",
        "- reasons: a; b",
        "",
    ]


def test_build_report_of_nothing_is_the_header():
    assert build_report([]) == "# Plant Input Advisor — report\n"


# ------------------------------------------------------------------------------------- main


_VLM = {
    "growth_form": None,
    "background_ok": True,
    "view_matches_recipe": True,
    "fill_ok": True,
    "verdict": "good",
    "reasons": "fine",
}


class _FakeClient:
    """Records each messages.create call and answers with a well-formed forced tool call."""

    def __init__(self, growth_form: str):
        self.calls: list[dict] = []
        self._gf = growth_form
        self.messages = self

    def create(self, **kw):
        self.calls.append(kw)
        block = NS(
            type="tool_use", name="record_input_grade", input={**_VLM, "growth_form": self._gf}
        )
        return NS(content=[block])


@pytest.fixture
def cli(tmp_path, monkeypatch):
    """Run `main` with argv, a temp cwd, a temp ASSET_DIR and a private in-memory DB."""
    assets = tmp_path / "assets"
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.setattr(config, "ASSET_DIR", assets)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    session = new_db()
    monkeypatch.setattr(app_database, "init_db", lambda: None)
    monkeypatch.setattr(app_database, "SessionLocal", lambda: session)

    def run(*argv: str) -> int:
        monkeypatch.setattr(sys, "argv", ["advise_inputs.py", *argv])
        return advise_inputs.main()

    run.assets = assets
    run.out = work / "docs" / "results"
    yield run
    close_db(session)


def _only(out: Path, suffix: str) -> Path:
    [p] = sorted(out.glob(f"{STAMP_GLOB}{suffix}"))
    return p


def test_main_whitespace_only_key_runs_heuristics_only_with_the_note(cli, monkeypatch, capsys):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "   ")
    _ref(cli.assets, "rose").write_bytes(_jpeg())
    assert cli("--subject", "rose") == 0
    md = _only(cli.out, ".md").read_text(encoding="utf-8")
    assert md.startswith("> ANTHROPIC_API_KEY not set — heuristics-only run.\n\n# Plant Input")
    assert "- photo grade: **good**" in md
    assert "VLM:" not in md
    assert capsys.readouterr().out == md + "\n"


def test_main_with_a_key_builds_the_client_and_grades_with_it(cli, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-not-real")
    client = _FakeClient(growth_form=morphology.SHRUB)
    import app.llm

    monkeypatch.setattr(app.llm, "anthropic_client", lambda: client)
    _ref(cli.assets, "rose").write_bytes(_jpeg())
    assert cli("--subject", "rose") == 0
    md = _only(cli.out, ".md").read_text(encoding="utf-8")
    assert md.startswith("# Plant Input Advisor — report\n")  # no heuristics-only note
    assert len(client.calls) == 1
    assert "- VLM: " in md and "growth_form_match=True" in md


def test_main_heuristics_only_flag_never_builds_a_client(cli, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-not-real")
    import app.llm

    def boom():
        raise AssertionError("client built under --heuristics-only")

    monkeypatch.setattr(app.llm, "anthropic_client", boom)
    assert cli("--heuristics-only", "--subject", "pinus") == 0
    md = _only(cli.out, ".md").read_text(encoding="utf-8")
    assert md.startswith("# Plant Input Advisor — report\n")


def test_main_writes_the_report_and_exits_nonzero_when_a_ref_is_unreadable(cli):
    _ref(cli.assets, "rose").write_bytes(_jpeg())
    _ref(cli.assets, "tomato").write_bytes(b"junk")
    assert cli("--heuristics-only", "--json") == 1
    md = _only(cli.out, ".md").read_text(encoding="utf-8")
    assert [ln for ln in md.split("\n") if ln.startswith("## ")] == [
        f"## {s}" for s in morphology.SEED
    ]
    assert "## tomato\n- ERROR: unreadable ref " in md
    rows = json.loads(_only(cli.out, ".json").read_text(encoding="utf-8"))
    assert [r["subject"] for r in rows] == list(morphology.SEED)
    by = {r["subject"]: r for r in rows}
    assert by["rose"] == {"subject": "rose", "growth_form": "shrub", "grade": GOOD_GRADE}
    assert set(by["tomato"]) == {"subject", "growth_form", "error"}
    assert by["maize"] == {
        "subject": "maize",
        "growth_form": "graminoid",
        "skipped": f"missing ref {cli.assets / 'reference' / 'maize_ref.jpg'}",
    }


def test_main_exits_zero_when_every_row_is_graded_or_skipped(cli):
    _ref(cli.assets, "rose").write_bytes(_jpeg())
    assert cli("--heuristics-only", "--json") == 0
    rows = json.loads(_only(cli.out, ".json").read_text(encoding="utf-8"))
    assert [("error" in r) for r in rows] == [False] * len(morphology.SEED)


def test_main_without_json_writes_only_the_markdown(cli):
    assert cli("--heuristics-only", "--subject", "maize") == 0
    assert [p.suffix for p in sorted(cli.out.iterdir())] == [".md"]


def test_main_rejects_a_subject_outside_the_seed(cli):
    with pytest.raises(SystemExit) as ei:
        cli("--subject", "../../etc")
    assert ei.value.code == 2
    assert not cli.out.exists()


# ----------------------------------------------------------------- main under a non-UTF-8 locale


def test_main_writes_a_utf8_report_under_an_ascii_locale(tmp_path):
    """The CLI in a real interpreter whose locale encoding is ASCII (C locale, UTF-8 mode off).
    The report must still be written, as UTF-8, and the run must succeed; the console echo may
    replace what the console cannot show. No network: --heuristics-only, no refs on disk."""
    data = tmp_path / "bio3d_test_data"
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("LC_", "PYTHON")) and k not in ("LANG", "ANTHROPIC_API_KEY")
    }
    env.update(
        BIO3D_DATA_DIR=str(data),
        LC_ALL="C",
        PYTHONUTF8="0",
        PYTHONCOERCECLOCALE="0",
        PYTHONPATH=str(ROOT),
    )
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "advise_inputs.py"),
            "--heuristics-only",
            "--subject",
            "rose",
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr.decode(errors="replace")[-2000:]
    md = _only(tmp_path / "docs" / "results", ".md").read_bytes().decode("utf-8")
    assert md.startswith("# Plant Input Advisor — report\n\n## rose\n- SKIPPED: missing ref ")
    assert proc.stdout.decode("ascii").startswith("# Plant Input Advisor ? report\n")
