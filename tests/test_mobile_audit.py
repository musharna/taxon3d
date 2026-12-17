"""scripts/mobile_audit.py without a browser: the driver loop, the report and the shape check.

Playwright is replaced by a fake `playwright.sync_api` module, so nothing here launches a
browser or touches the dev server at 127.0.0.1:8099. The in-page probe itself needs a real
browser and is tested in tests/test_mobile_audit_probe.py.
"""

from __future__ import annotations

import contextlib
import importlib
import io
import pathlib
import runpy
import sys
import types

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import scripts.mobile_audit as ma


def _probe(*, cells=(), stage=500, btn_heights=(48, 48)):
    """A PROBE result shaped like the real one (every key `show` reads)."""
    return {
        "viewport": {"vw": 390, "vh": 844},
        "scrollY": 0,
        "stageVisibleAboveVoteBar": stage,
        "scrollWidth": 390,
        "clientWidth": 390,
        "hOverflow": False,
        "bodyOverflowX": "visible",
        "docHeight": 2000,
        "wideElements": [],
        "abToggle": None,
        "abToggleDisplay": None,
        "taskStrip": None,
        "refPanel": None,
        "hero": None,
        "voteBar": None,
        "voteBarPosition": "sticky",
        "voteBtns": [
            {"txt": f"b{i}", "w": 80, "h": h, "bottom": 800, "onScreen": True}
            for i, h in enumerate(btn_heights)
        ],
        "slots": [],
        "cells": [{"w": 180, "h": 180, "top": 10 * i} for i in range(len(cells))],
        "pickBtns": [],
        "nextPairBtn": None,
        "nextPairPosition": None,
        "pairDisplay": None,
        "kwiseCols": None,
    }


class _Timeout(Exception):
    pass


class _World:
    """Records what the audit asks of the browser; `served` maps a URL to the probe it returns."""

    def __init__(
        self, served, *, settle=True, onboarding=True, vote_ok=True, probe_after_vote=None
    ):
        self.served = served
        self.settle = settle
        self.onboarding = onboarding
        self.vote_ok = vote_ok
        self.probe_after_vote = probe_after_vote or _probe()
        self.contexts = []
        self.closed = 0
        self.screenshots = []
        self.browser_closed = False


def _fake_playwright(world):
    class Page:
        def __init__(self):
            self.url = None
            self.voted = False

        def goto(self, url, wait_until=None):
            assert wait_until == "networkidle"
            self.url = url

        def wait_for_function(self, expr, timeout=None):
            assert expr == ma.SETTLED
            if not world.settle:
                raise _Timeout("still loading")

        def evaluate(self, expr):
            if expr == ma.PROBE:
                return world.probe_after_vote if self.voted else world.served[self.url]
            assert "onboard-banner" in expr
            return world.onboarding

        def screenshot(self, path, full_page):
            world.screenshots.append((path, full_page))

        def click(self, selector, timeout=None):
            assert selector == '.vote-btn[data-winner="a"]'
            if not world.vote_ok:
                raise _Timeout("vote button never enabled")
            self.voted = True

        def wait_for_selector(self, selector, state=None, timeout=None):
            assert (selector, state) == ("#next-pair-btn", "visible")

    class Context:
        def __init__(self, **kw):
            self.kw = kw

        def new_page(self):
            return Page()

        def close(self):
            world.closed += 1

    class Browser:
        def new_context(self, **kw):
            ctx = Context(**kw)
            world.contexts.append(kw)
            return ctx

        def close(self):
            world.browser_closed = True

    class PW:
        chromium = types.SimpleNamespace(launch=lambda: Browser())

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    mod = types.ModuleType("playwright.sync_api")
    mod.TimeoutError = _Timeout
    mod.sync_playwright = PW
    pkg = types.ModuleType("playwright")
    pkg.sync_api = mod
    return pkg, mod


PAIR_URL = f"{ma.BASE}/arena?set=pair"
KWISE_URL = f"{ma.BASE}/arena?set=kwise"


@pytest.fixture
def run(monkeypatch, tmp_path, capsys):
    """Run `main(argv)` against a fake browser; returns (world, stdout)."""
    monkeypatch.setattr(ma, "OUT_ROOT", tmp_path)

    def _run(world, argv=("after",)):
        pkg, mod = _fake_playwright(world)
        monkeypatch.setitem(sys.modules, "playwright", pkg)
        monkeypatch.setitem(sys.modules, "playwright.sync_api", mod)
        ma.main(list(argv))
        return capsys.readouterr().out

    return _run


# --- importing ---------------------------------------------------------------------------


def test_importing_the_module_runs_nothing_and_needs_no_playwright(monkeypatch, tmp_path):
    # Importing used to launch Chromium against the dev server and mkdir /tmp/mobile-audit, and
    # failed outright without Playwright, so nothing in it could be imported to be tested.
    monkeypatch.setitem(sys.modules, "playwright", None)  # any `import playwright` now fails
    monkeypatch.setitem(sys.modules, "playwright.sync_api", None)
    monkeypatch.setattr(sys, "argv", ["mobile_audit.py", str(tmp_path / "x")])
    mod = importlib.reload(ma)
    assert mod.PROBE.startswith("() =>") and callable(mod.main)
    assert not (tmp_path / "x").exists()


# --- the ballot shape a page served ------------------------------------------------------


def test_a_pair_served_for_set_kwise_is_named_not_reported_as_kwise(run):
    # `?set=kwise` can come back as a pair: an attention check is served before the mode is
    # routed on, and the k-wise builder falls back to a pair when no quad fills. The report
    # printed that pair's geometry under "kwise @ …" with no word that the grid went unaudited.
    world = _World({PAIR_URL: _probe(), KWISE_URL: _probe(cells=())})
    out = run(world)
    warning = "!! asked for a kwise ballot but the server served pairwise"
    assert out.count(warning) == len(ma.VIEWPORTS)
    assert "pairwise ballot but" not in out


def test_a_kwise_grid_served_for_set_kwise_draws_no_warning(run):
    # Positive control: the shapes match on both URLs, so no shape warning at all.
    world = _World({PAIR_URL: _probe(), KWISE_URL: _probe(cells=range(4))})
    out = run(world)
    assert "!!" not in out
    assert out.count("n/a — K-wise ballot") == len(ma.VIEWPORTS)


@pytest.mark.parametrize(
    ("mode", "ncells", "expected"),
    [
        ("pairwise", 0, None),
        ("kwise", 4, None),
        ("kwise", 1, None),
        ("kwise", 0, "!! asked for a kwise ballot but the server served pairwise"),
        ("pairwise", 4, "!! asked for a pairwise ballot but the server served kwise"),
    ],
)
def test_ballot_mismatch_table(mode, ncells, expected):
    got = ma.ballot_mismatch(mode, _probe(cells=range(ncells)))
    if expected is None:
        assert got is None
    else:
        assert got is not None and got.strip().startswith(expected)


@settings(derandomize=True, max_examples=200)
@given(mode=st.sampled_from(["pairwise", "kwise"]), ncells=st.integers(0, 12))
def test_ballot_mismatch_warns_exactly_when_the_shapes_differ(mode, ncells):
    served_kwise = ncells > 0
    got = ma.ballot_mismatch(mode, _probe(cells=range(ncells)))
    assert (got is None) == (served_kwise == (mode == "kwise"))


# --- the driver loop ---------------------------------------------------------------------


def test_every_page_gets_a_fresh_mobile_context_that_is_closed(run, tmp_path):
    world = _World({PAIR_URL: _probe(), KWISE_URL: _probe(cells=range(4))})
    out = run(world, argv=["after"])
    assert world.contexts == [
        {
            "viewport": {"width": w, "height": h},
            "device_scale_factor": 2,
            "is_mobile": True,
            "has_touch": True,
        }
        for _, w, h in ma.VIEWPORTS
        for _ in ("pairwise", "kwise")
    ]
    assert world.closed == len(world.contexts) == 2 * len(ma.VIEWPORTS)
    assert world.browser_closed
    want = []
    for name, _, _ in ma.VIEWPORTS:
        for mode in ("pairwise", "kwise"):
            want += [
                (str(tmp_path / "after" / f"{mode}-{name}.png"), False),
                (str(tmp_path / "after" / f"{mode}-{name}-full.png"), True),
            ]
            if mode == "pairwise":
                want.append((str(tmp_path / "after" / f"postvote-{name}.png"), False))
    assert world.screenshots == want
    assert (tmp_path / "after").is_dir()
    assert out.rstrip().endswith(f"screenshots -> {tmp_path / 'after'}")
    assert out.count("--- after vote ---") == len(ma.VIEWPORTS)


def test_the_command_line_still_runs_the_audit(monkeypatch, capsys):
    # `python scripts/mobile_audit.py <tag>` is the documented entry point; the tag is argv[1]
    # and the screenshots go under /tmp/mobile-audit/<tag>. mkdir is recorded, not run.
    world = _World({PAIR_URL: _probe(), KWISE_URL: _probe(cells=range(4))})
    pkg, mod = _fake_playwright(world)
    monkeypatch.setitem(sys.modules, "playwright", pkg)
    monkeypatch.setitem(sys.modules, "playwright.sync_api", mod)
    monkeypatch.setattr(sys, "argv", ["mobile_audit.py", "cli-tag"])
    made = []
    monkeypatch.setattr(pathlib.Path, "mkdir", lambda self, **kw: made.append((str(self), kw)))
    runpy.run_path(ma.__file__, run_name="__main__")
    out_dir = "/tmp/mobile-audit/cli-tag"  # nosec B108 - asserted, never created (mkdir is faked)
    assert made == [(out_dir, {"parents": True, "exist_ok": True})]
    assert world.closed == 2 * len(ma.VIEWPORTS)
    assert world.screenshots[0] == (f"{out_dir}/pairwise-390x844.png", False)
    assert capsys.readouterr().out.rstrip().endswith(f"screenshots -> {out_dir}")


def test_tag_defaults_to_before(run, tmp_path):
    world = _World({PAIR_URL: _probe(), KWISE_URL: _probe(cells=range(4))})
    run(world, argv=[])
    assert (tmp_path / "before").is_dir()
    assert all(p.startswith(str(tmp_path / "before")) for p, _ in world.screenshots)


def test_unsettled_viewers_and_closed_onboarding_are_reported_not_fatal(run):
    world = _World(
        {PAIR_URL: _probe(), KWISE_URL: _probe(cells=range(4))}, settle=False, onboarding=False
    )
    out = run(world)
    pages = 2 * len(ma.VIEWPORTS)
    assert out.count("!! viewers still loading after 30s") == pages
    assert out.count("!! onboarding not open") == pages
    assert out.count("=====") == 2 * pages  # every page was still measured


def test_a_failed_vote_is_reported_and_the_audit_goes_on(run):
    world = _World({PAIR_URL: _probe(), KWISE_URL: _probe(cells=range(4))}, vote_ok=False)
    out = run(world)
    assert out.count("(vote click failed: vote button never enabled)") == len(ma.VIEWPORTS)
    assert "--- after vote ---" not in out
    assert world.closed == 2 * len(ma.VIEWPORTS)


# --- the report --------------------------------------------------------------------------


_heights = st.lists(st.integers(0, 120), max_size=6)


@settings(derandomize=True, max_examples=200)
@given(ncells=st.integers(0, 6), stage=st.integers(0, 1000), heights=_heights)
def test_show_flags_exactly_the_short_buttons_and_a_low_stage(ncells, stage, heights):
    d = _probe(cells=range(ncells), stage=stage, btn_heights=heights)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ma.show("x", d)
    out = buf.getvalue()
    assert out.count("<-- UNDER 44px") == sum(h < 44 for h in heights)
    assert ("n/a — K-wise ballot" in out) == (ncells > 0)
    assert ("BELOW THE FOLD" in out) == (ncells == 0 and stage < 300)
    if ncells == 0:
        assert f"above vote bar): {stage}px" in out


def test_show_boundaries():
    def render(**kw):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            ma.show("x", _probe(**kw))
        return buf.getvalue()

    assert "BELOW THE FOLD" in render(stage=299)
    assert "BELOW THE FOLD" not in render(stage=300)
    assert "UNDER 44px" in render(btn_heights=(43,))
    assert "UNDER 44px" not in render(btn_heights=(44,))
    d = _probe()
    d["wideElements"] = [{"sel": "div.x" * 30, "right": 500, "w": 200}]
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ma.show("x", d)
    line = next(ln for ln in buf.getvalue().splitlines() if "right=500" in ln)
    assert ("div.x" * 30)[:70] in line and ("div.x" * 30)[:71] not in line


def test_show_prints_each_viewer_slot():
    d = _probe()
    d["slots"] = [{"w": 358, "h": 300, "touchAction": "pan-y", "slotTouchAction": "auto"}]
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ma.show("x", d)
    assert "    slot 358x300 mv.touch-action=pan-y slot.touch-action=auto" in buf.getvalue()
