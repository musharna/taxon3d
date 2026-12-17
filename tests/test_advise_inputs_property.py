"""Property tests for `scripts/advise_inputs.py`'s main invariants (derandomized, as in
`tests/test_property_fuzz.py`):

- `advise` returns exactly one row per requested subject, in request order, duplicates and
  unknown or hostile slugs included, and each row's kind (graded / skipped / error) follows the
  state of that subject alone: one unreadable photo never changes another subject's row;
- `build_report` never raises, writes one `## ` heading per row in order, and carries every
  skip and error message;
- `main` writes the report whatever the photos hold, lists every seed subject in the markdown
  and the JSON sidecar, and exits non-zero exactly when some subject's photo was unreadable.

All on private in-memory databases and temp dirs; no network (heuristics-only throughout).
"""

from __future__ import annotations

import io
import json
import sys
import tempfile
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from PIL import Image

from app import config, morphology
from app import database as app_database
from app.input_grade import GradeResult
from scripts import advise_inputs
from scripts.advise_inputs import advise, build_report
from tests._service_db import close_db, new_db

SETTINGS = settings(
    max_examples=40,
    derandomize=True,
    database=None,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)


def _jpeg() -> bytes:
    b = io.BytesIO()
    Image.new("RGB", (1024, 1024), (240, 240, 240)).save(b, "JPEG")
    return b.getvalue()


GOOD = _jpeg()
STATES = ("missing", "good", "junk", "truncated", "empty")
_BYTES = {"good": GOOD, "junk": b"\x00junk\xff", "truncated": GOOD[:200], "empty": b""}
SEED = list(morphology.SEED)


def _write_refs(asset_dir: Path, states: dict[str, str]) -> None:
    ref = asset_dir / "reference"
    ref.mkdir(parents=True, exist_ok=True)
    for slug, state in states.items():
        if state != "missing":
            (ref / f"{slug}_ref.jpg").write_bytes(_BYTES[state])


def _kind(row: dict) -> str:
    kinds = [k for k in ("grade", "skipped", "error") if k in row]
    assert len(kinds) == 1, row
    return kinds[0]


def _expected_kind(state: str | None) -> str:
    if state is None:  # not a seed subject: no morphology row
        return "skipped"
    return {"missing": "skipped", "good": "grade"}.get(state, "error")


_slug = st.one_of(
    st.sampled_from(SEED),
    st.text(max_size=12),
    st.sampled_from(["../rose", "rose/../../x", "ROSE", "rosé", "", " rose", "rose\x00"]),
)


@SETTINGS
@given(
    states=st.fixed_dictionaries({s: st.sampled_from(STATES) for s in SEED}),
    subjects=st.lists(_slug, max_size=8),
)
def test_advise_one_row_per_subject_in_order_each_by_its_own_state(states, subjects):
    with tempfile.TemporaryDirectory() as d:
        asset_dir = Path(d)
        _write_refs(asset_dir, states)
        db = new_db()
        try:
            rows = advise(db, subjects=subjects, asset_dir=asset_dir, heuristics_only=True)
        finally:
            close_db(db)
    assert [r["subject"] for r in rows] == subjects
    for slug, row in zip(subjects, rows):
        assert _kind(row) == _expected_kind(states.get(slug)), (slug, row)
        if slug in states:
            assert row["growth_form"] == morphology.SEED[slug]
        if _kind(row) == "grade":
            assert row["entry"] is morphology.STRATEGY[morphology.SEED[slug]]
            assert isinstance(row["grade"], GradeResult)
            assert row["grade"].verdict == "good"


# Single-line text: a report line is one line, and the slugs, forms and messages that reach it
# come from SEED, STRATEGY and advise's own messages, none of which hold a newline.
_line = st.text(alphabet=st.characters(blacklist_characters="\n\r"), max_size=20)

_grade = st.builds(
    GradeResult,
    width=st.integers(0, 10_000),
    height=st.integers(0, 10_000),
    dims_ok=st.booleans(),
    bg_uniformity=st.floats(allow_nan=True, allow_infinity=True),
    bg_ok=st.booleans(),
    vlm=st.one_of(st.none(), st.dictionaries(_line, _line, max_size=3)),
    growth_form_match=st.one_of(st.none(), st.booleans()),
    verdict=st.sampled_from(["good", "marginal", "reject"]),
    reasons=st.lists(_line, max_size=3),
)

_row = st.one_of(
    st.fixed_dictionaries({"subject": _line, "skipped": _line}),
    st.fixed_dictionaries({"subject": _line, "growth_form": _line, "error": _line}),
    st.fixed_dictionaries(
        {
            "subject": _line,
            "growth_form": _line,
            "entry": st.sampled_from(list(morphology.STRATEGY.values())),
            "grade": _grade,
        }
    ),
)


@settings(SETTINGS, max_examples=200)
@given(rows=st.lists(_row, max_size=8))
def test_build_report_one_heading_per_row_and_every_message_kept(rows):
    md = build_report(rows)
    lines = md.split("\n")
    assert lines[:2] == ["# Plant Input Advisor — report", ""]
    assert [ln for ln in lines if ln.startswith("## ")] == [f"## {r['subject']}" for r in rows]
    for r in rows:
        if "skipped" in r:
            assert f"- SKIPPED: {r['skipped']}" in lines
        elif "error" in r:
            assert f"- ERROR: {r['error']}" in lines
        else:
            assert f"- photo grade: **{r['grade'].verdict}** (" in md


@SETTINGS
@given(states=st.fixed_dictionaries({s: st.sampled_from(STATES) for s in SEED}))
def test_main_reports_every_subject_and_fails_exactly_on_an_unreadable_ref(states):
    with tempfile.TemporaryDirectory() as d, pytest.MonkeyPatch.context() as mp:
        root = Path(d)
        assets = root / "assets"
        _write_refs(assets, states)
        mp.chdir(root)
        mp.setattr(config, "ASSET_DIR", assets)
        mp.delenv("ANTHROPIC_API_KEY", raising=False)
        session = new_db()
        mp.setattr(app_database, "init_db", lambda: None)
        mp.setattr(app_database, "SessionLocal", lambda: session)
        mp.setattr(sys, "argv", ["advise_inputs.py", "--heuristics-only", "--json"])
        mp.setattr(sys, "stdout", io.StringIO())
        try:
            code = advise_inputs.main()
        finally:
            close_db(session)
        out = root / "docs" / "results"
        [md_path] = out.glob("*-input-advisor.md")
        [json_path] = out.glob("*-input-advisor.json")
        md = md_path.read_text(encoding="utf-8")
        rows = json.loads(json_path.read_text(encoding="utf-8"))

    unreadable = {s for s, st_ in states.items() if _expected_kind(st_) == "error"}
    assert code == (1 if unreadable else 0)
    assert [ln[3:] for ln in md.split("\n") if ln.startswith("## ")] == SEED
    assert [r["subject"] for r in rows] == SEED
    for r in rows:
        assert _kind(r) == _expected_kind(states[r["subject"]])
        assert "entry" not in r
        if "grade" in r:
            assert set(r["grade"]) == {
                "width",
                "height",
                "dims_ok",
                "bg_uniformity",
                "bg_ok",
                "vlm",
                "growth_form_match",
                "verdict",
                "reasons",
            }
