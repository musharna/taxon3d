# scripts/archive/verify_viewer_controls.py
"""Verify the per-slot viewer toolbar on a GLB/GLB pair: each slot has one Reset and one
Fullscreen button (the internal instance adds a curator flag button, which is allowed); Reset
returns A's camera to model-viewer's default framing (theta approx 0, phi approx 75deg) without
moving B; Fullscreen enters then exits on A's .viewer-slot. Boot the app on :8099 first, run with
a playwright interpreter. Exit 0 on pass (or a graceful SKIP if the shown pair is not mesh), 1
with every failed check listed otherwise: a check that cannot run is reported, not raised."""

import sys

BASE = "http://127.0.0.1:8099"

# aria-labels viewer.js gives the toolbar buttons (addControls).
RESET_LABEL = "Reset view"
FULLSCREEN_LABEL = "Fullscreen"
FLAG_LABEL = "Hide this output from the arena"  # curator-only: internal instance (data-can-flag)

DEFAULT_PHI = 1.309  # model-viewer's default 75deg, in radians
RESET_TOLERANCE = 0.05
MOVED_TOLERANCE = 0.1
# How long a fullscreen change may take to settle. A bound on waiting for the
# fullscreenchange event, not a pause: the check returns as soon as the event fires.
FULLSCREEN_TIMEOUT_MS = 5000

READY_JS = """async () => {
  const a = document.querySelector('#slot-a model-viewer');
  const b = document.querySelector('#slot-b model-viewer');
  if (!a || !b) return 'not-mesh-pair';
  const wait = (mv) => mv.loaded ? Promise.resolve()
    : new Promise(r => mv.addEventListener('load', r, {once:true}));
  await Promise.race([Promise.all([wait(a), wait(b)]), new Promise(r => setTimeout(r, 8000))]);
  return (a.loaded && b.loaded) ? 'ready' : 'load-timeout';
}"""

# Each slot's .viewer-ctl aria-labels, in order; null for a slot that is not on the page.
TOOLBAR_JS = """() => {
  const labels = (sel) => {
    const slot = document.querySelector(sel);
    return slot ? [...slot.querySelectorAll('.viewer-ctl')].map(b => b.getAttribute('aria-label'))
                : null;
  };
  return {a: labels('#slot-a'), b: labels('#slot-b')};
}"""

# Reset: spin A off default, click its Reset button, read the framing.
# model-viewer applies jumpCameraToGoal() on the NEXT frame, so getCameraOrbit() read
# synchronously still shows the old (default) values — wait two animation frames each time
# the camera is mutated before snapshotting, or the 'moved' precondition reads vacuously.
# Returns {missing: 'model-viewer' | 'button'} instead of throwing when the page lacks a piece,
# so the other checks still run and the report names it.
RESET_JS = """async (label) => {
  const nextFrames = () => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
  const mv = document.querySelector('#slot-a model-viewer');
  const mvb = document.querySelector('#slot-b model-viewer');
  if (!mv || !mvb) return {missing: 'model-viewer'};
  const btn = [...document.querySelectorAll('#slot-a .viewer-ctl')]
    .find(b => b.getAttribute('aria-label') === label);
  if (!btn) return {missing: 'button'};
  mv.cameraOrbit = '1.4rad 0.9rad 3m'; mv.jumpCameraToGoal();
  await nextFrames();
  const moved = mv.getCameraOrbit();
  const bBefore = mvb.getCameraOrbit().toString();  // B's orbit BEFORE Reset on A
  btn.click();
  await nextFrames();
  const o = mv.getCameraOrbit();
  const bAfter = mvb.getCameraOrbit().toString();  // B's orbit AFTER Reset on A
  return { movedTheta: moved.theta, movedPhi: moved.phi, theta: o.theta, phi: o.phi,
           bBefore, bAfter };
}"""

# Click A's Fullscreen button and wait for the page to report the change (or refuse it, or the
# bound to pass). `want` is 'slot' (entered on #slot-a) or 'none' (exited). Returns 'ok', or why
# not: 'no-button', 'error' (fullscreenerror), 'timeout', or 'changed' (it changed, but not to the
# wanted state).
FULLSCREEN_JS = """async ([label, want, timeoutMs]) => {
  const slot = document.querySelector('#slot-a');
  const btn = slot && [...slot.querySelectorAll('.viewer-ctl')]
    .find(b => b.getAttribute('aria-label') === label);
  if (!btn) return 'no-button';
  const reached = () => want === 'slot' ? document.fullscreenElement === slot
                                        : document.fullscreenElement === null;
  const outcome = await new Promise(resolve => {
    let timer;
    const done = (why) => () => {
      document.removeEventListener('fullscreenchange', onChange);
      document.removeEventListener('fullscreenerror', onError);
      clearTimeout(timer);
      resolve(why);
    };
    const onChange = done('changed');
    const onError = done('error');
    document.addEventListener('fullscreenchange', onChange);
    document.addEventListener('fullscreenerror', onError);
    timer = setTimeout(done('timeout'), timeoutMs);
    btn.click();
  });
  return reached() ? 'ok' : outcome;
}"""


def toolbar_problem(slot: str, labels) -> str | None:
    """Why slot `slot`'s toolbar is wrong, or None. `labels`: its buttons' aria-labels, in order.

    One Reset and one Fullscreen are required; the internal instance's curator flag is allowed
    once; anything else is reported.
    """
    labels = list(labels or [])
    ok = (
        labels.count(RESET_LABEL) == 1
        and labels.count(FULLSCREEN_LABEL) == 1
        and labels.count(FLAG_LABEL) <= 1
        and all(lab in (RESET_LABEL, FULLSCREEN_LABEL, FLAG_LABEL) for lab in labels)
    )
    if ok:
        return None
    return (
        f"slot {slot} toolbar: expected one '{RESET_LABEL}' and one '{FULLSCREEN_LABEL}' "
        f".viewer-ctl (plus at most one curator flag), got {labels}"
    )


def reset_problems(r: dict) -> list[str]:
    """The failures in one RESET_JS reading (a dict with no 'missing' key)."""
    fails = []
    # PRECONDITION: the camera must genuinely leave default before Reset, or the post-reset
    # check below is vacuous (Reset re-defaulting an already-default camera). The move sets
    # orbit '1.4rad 0.9rad 3m', so moved.theta≈1.4 and moved.phi≈0.9 — both far from default.
    if abs(r["movedTheta"]) < MOVED_TOLERANCE or abs(r["movedPhi"] - DEFAULT_PHI) < MOVED_TOLERANCE:
        fails.append(
            "precondition failed: camera did not leave default before Reset "
            f"(theta={r['movedTheta']}, phi={r['movedPhi']})"
        )
    # default: theta 0 rad, phi 75deg = 1.309 rad. Tolerance for rounding.
    if abs(r["theta"]) > RESET_TOLERANCE or abs(r["phi"] - DEFAULT_PHI) > RESET_TOLERANCE:
        fails.append(f"Reset did not restore default framing: theta={r['theta']} phi={r['phi']}")
    # HEADLINE GUARANTEE: Reset on A must NOT cross-sync to B (synced-rotation pairing).
    if r["bBefore"] != r["bAfter"]:
        fails.append(
            f"Reset on A propagated to B (should not): before={r['bBefore']} after={r['bAfter']}"
        )
    return fails


def _evaluate(page, fails: list, step: str, js: str, *arg):
    """page.evaluate, with a raised error recorded as `step`'s failure (returns None)."""
    try:
        return page.evaluate(js, *arg)
    # Any error here (a JS exception, a closed page) is this step's failure, not the run's:
    # it is reported with the others and the exit status is 1.
    except Exception as e:  # noqa: BLE001
        fails.append(f"{step} raised {type(e).__name__}: {e}")
        return None


def run_checks(page, base: str = BASE) -> list[str] | None:
    """Run every check on `page`; the failures (empty on a pass), or None to SKIP."""
    fails: list[str] = []
    try:
        page.goto(base + "/", wait_until="networkidle", timeout=20000)
    except Exception as e:  # noqa: BLE001 - nothing else can be checked without the page
        return [f"could not load {base}/: {type(e).__name__}: {e}"]

    ready = _evaluate(page, fails, "load wait", READY_JS)
    if ready == "not-mesh-pair":
        return None
    if ready is not None and ready != "ready":
        fails.append(f"model-viewers not loaded: {ready}")

    toolbar = _evaluate(page, fails, "toolbar read", TOOLBAR_JS)
    if toolbar is not None:
        for slot, key in (("A", "a"), ("B", "b")):
            problem = toolbar_problem(slot, toolbar[key])
            if problem:
                fails.append(problem)

    reset = _evaluate(page, fails, "Reset", RESET_JS, RESET_LABEL)
    if reset is not None:
        if reset.get("missing") == "button":
            fails.append(f"Reset not checked: #slot-a has no '{RESET_LABEL}' button")
        elif "missing" in reset:
            fails.append("Reset not checked: #slot-a or #slot-b has no model-viewer")
        else:
            fails.extend(reset_problems(reset))

    # Fullscreen: A's Fullscreen button → A's .viewer-slot becomes fullscreenElement; again → null.
    enter = _evaluate(
        page,
        fails,
        "Fullscreen enter",
        FULLSCREEN_JS,
        [FULLSCREEN_LABEL, "slot", FULLSCREEN_TIMEOUT_MS],
    )
    if enter == "no-button":
        fails.append(f"Fullscreen not checked: #slot-a has no '{FULLSCREEN_LABEL}' button")
    elif enter is not None and enter != "ok":
        fails.append(f"Fullscreen did not enter on #slot-a ({enter})")
    elif enter == "ok":
        # Only after a real enter: a second click on a page that never entered would toggle
        # it INTO fullscreen and report the enter failure twice.
        exit_ = _evaluate(
            page,
            fails,
            "Fullscreen exit",
            FULLSCREEN_JS,
            [FULLSCREEN_LABEL, "none", FULLSCREEN_TIMEOUT_MS],
        )
        if exit_ is not None and exit_ != "ok":
            fails.append(f"Fullscreen did not exit ({exit_})")
    return fails


def main(base: str = BASE) -> int:
    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        browser = pw.chromium.launch(args=["--no-sandbox"])
        try:
            page = browser.new_page(viewport={"width": 1440, "height": 1000})
            fails = run_checks(page, base)
        finally:
            browser.close()
    if fails is None:
        print("SKIP: current pair is not GLB/GLB — reload to get a mesh pair")
        return 0
    print("FAILURES:", fails if fails else "NONE — viewer-controls checks pass")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
