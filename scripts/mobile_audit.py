"""Mobile arena audit harness (task #77).

Drives /arena at phone widths in a real browser and reports the things a
substring assertion cannot see: horizontal overflow, tap-target sizes, whether
the vote bar is actually on screen, and what the K-wise grid reflows to.

Usage: python scripts/mobile_audit.py <out_dir_tag>   (e.g. "before" / "after")
"""

import sys
import pathlib

BASE = "http://127.0.0.1:8099"
OUT_ROOT = pathlib.Path("/tmp/mobile-audit")  # nosec B108 - dev-only screenshot scratch dir

VIEWPORTS = [("390x844", 390, 844), ("430x932", 430, 932)]

# The page is measurable once arena.js has run (it marks <body> js-ab, and on a first visit opens
# the in-flow onboarding <details>) and every viewer slot it mounted has settled: viewer.js drops
# the "Loading model…" spinner when the mesh loads and clears the slot when it fails, so a slot
# with no spinner is final either way. Ballot layout depends on both.
SETTLED = """() => {
  if (!document.body.classList.contains('js-ab')) return false;
  const mounted = [...document.querySelectorAll('.viewer-slot')].filter((s) => s._viewerGen);
  return mounted.length > 0 && mounted.every((s) => !s.querySelector('.viewer-loading'));
}"""

# Measure in-page: overflow, control geometry, what's actually visible.
PROBE = """() => {
  const se = document.scrollingElement;
  const vh = window.innerHeight, vw = window.innerWidth;
  const r = (el) => { if (!el) return null; const b = el.getBoundingClientRect();
    return {w: Math.round(b.width), h: Math.round(b.height), top: Math.round(b.top),
            bottom: Math.round(b.bottom), left: Math.round(b.left), right: Math.round(b.right),
            visible: b.top < vh && b.bottom > 0 && b.width > 0}; };
  // An element past the right edge widens the page only if nothing on its containing-block
  // chain clips it. A box inside an overflow-x:auto/hidden ancestor (the reference gallery's
  // thumbnail row scrolls inside its own container on phones) or inside a position:fixed
  // subtree (the confetti layer, the lightbox) cannot add to the document's scroll width.
  // An absolutely positioned box escapes static ancestors, and a fixed one escapes every
  // ancestor, unless a transform/filter/perspective/contain makes it the containing block.
  // An escaped-over ancestor's overflow does not clip the box. body/html are not walked: their
  // overflow is the viewport's, which hOverflow reports.
  const holdsFixed = (cs) => cs.transform !== 'none' || cs.filter !== 'none' ||
    cs.perspective !== 'none' || /paint|layout|strict|content/.test(cs.contain);
  const canWidenPage = (el) => {
    let pos = getComputedStyle(el).position;
    for (let p = el.parentElement; p && p !== document.body; p = p.parentElement) {
      const cs = getComputedStyle(p);
      if (pos === 'fixed' && !holdsFixed(cs)) continue;
      if (pos === 'absolute' && cs.position === 'static' && !holdsFixed(cs)) continue;
      if (cs.overflowX !== 'visible') return false;
      pos = cs.position;
    }
    // Still fixed at the top: its containing block is the viewport, which it never widens.
    return pos !== 'fixed';
  };
  // Any such element whose right edge exceeds the viewport => horizontal overflow culprit.
  const wide = [];
  document.querySelectorAll('body *').forEach((el) => {
    const b = el.getBoundingClientRect();
    if (b.right > vw + 1 && b.width > 0 && canWidenPage(el)) {
      wide.push({sel: el.tagName.toLowerCase() + (el.id ? '#' + el.id : '') +
                      (el.className && typeof el.className === 'string'
                        ? '.' + el.className.trim().split(/\\s+/).join('.') : ''),
                 right: Math.round(b.right), w: Math.round(b.width)});
    }
  });
  const voteBtns = [...document.querySelectorAll('.vote-bar .vote-btn')].map((b) => {
    const q = b.getBoundingClientRect();
    return {txt: b.textContent.trim().slice(0, 14), w: Math.round(q.width), h: Math.round(q.height),
            bottom: Math.round(q.bottom), onScreen: q.top < vh && q.bottom > 0};
  });
  const cells = [...document.querySelectorAll('.kwise-cell')].map((c) => {
    const q = c.getBoundingClientRect();
    return {w: Math.round(q.width), h: Math.round(q.height), top: Math.round(q.top)};
  });
  const pickBtns = [...document.querySelectorAll('.kwise-pick-btn')].map((b) => {
    const q = b.getBoundingClientRect();
    return {w: Math.round(q.width), h: Math.round(q.height)};
  });
  const slots = [...document.querySelectorAll('.viewer-slot')].map((s) => {
    const q = s.getBoundingClientRect();
    const mv = s.querySelector('model-viewer');
    return {w: Math.round(q.width), h: Math.round(q.height),
            touchAction: mv ? getComputedStyle(mv).touchAction : null,
            slotTouchAction: getComputedStyle(s).touchAction};
  });
  const vb = document.querySelector('.vote-bar');
  // THE number this page lives or dies on: how much of the model a phone voter can see
  // without scrolling. The stage is clipped from below by the sticky vote bar, not by the
  // viewport, so the ceiling is min(stage.bottom, voteBar.top, vh).
  const stage = document.querySelector('.pair .model-col.is-active .viewer-slot')
             || document.querySelector('.pair .viewer-slot');
  const sr = stage ? stage.getBoundingClientRect() : null;
  const barTop = vb ? vb.getBoundingClientRect().top : vh;
  const stageVisible = sr
    ? Math.max(0, Math.round(Math.min(sr.bottom, barTop, vh) - Math.max(sr.top, 0))) : 0;
  return {
    viewport: {vw, vh},
    scrollY: window.scrollY,
    stageVisibleAboveVoteBar: stageVisible,
    scrollWidth: se.scrollWidth, clientWidth: se.clientWidth,
    hOverflow: se.scrollWidth > se.clientWidth,
    bodyOverflowX: getComputedStyle(document.body).overflowX,
    docHeight: se.scrollHeight,
    wideElements: wide.slice(0, 12),
    abToggle: r(document.querySelector('.ab-toggle')),
    abToggleDisplay: document.querySelector('.ab-toggle')
      ? getComputedStyle(document.querySelector('.ab-toggle')).display : null,
    taskStrip: r(document.querySelector('.task-strip')),
    refPanel: r(document.querySelector('#reference-panel')),
    hero: r(document.querySelector('.arena-hero')),
    voteBar: r(vb),
    voteBarPosition: vb ? getComputedStyle(vb).position : null,
    voteBtns, slots, cells, pickBtns,
    nextPairBtn: r(document.querySelector('#next-pair-btn')),
    nextPairPosition: document.querySelector('#next-pair-btn')
      ? getComputedStyle(document.querySelector('#next-pair-btn')).position : null,
    pairDisplay: document.querySelector('.pair')
      ? getComputedStyle(document.querySelector('.pair')).gridTemplateColumns : null,
    kwiseCols: document.querySelector('#kwise-grid')
      ? getComputedStyle(document.querySelector('#kwise-grid')).gridTemplateColumns : null,
  };
}"""


def show(label, d):
    print(f"\n===== {label} =====")
    print(f"  viewport {d['viewport']['vw']}x{d['viewport']['vh']}  docHeight={d['docHeight']}")
    # Only meaningful for the 2-up ballot: K-wise hides .pair and .vote-bar and votes with
    # per-cell pick buttons, so there is no single stage to measure.
    if d["cells"]:
        print("  MODEL VISIBLE (no scroll): n/a — K-wise ballot (see kwise cells below)")
    else:
        flag = "  <-- BELOW THE FOLD" if d["stageVisibleAboveVoteBar"] < 300 else ""
        print(
            f"  MODEL VISIBLE (no scroll, above vote bar): {d['stageVisibleAboveVoteBar']}px"
            f"  [scrollY={d['scrollY']}]{flag}"
        )
    print(
        f"  H-OVERFLOW: {d['hOverflow']}  (scrollWidth={d['scrollWidth']} clientWidth={d['clientWidth']})"
    )
    if d["wideElements"]:
        print("  elements past right edge:")
        for w in d["wideElements"]:
            print(f"    - {w['sel'][:70]}  right={w['right']} w={w['w']}")
    print(f"  pair grid-cols   : {d['pairDisplay']}")
    print(f"  kwise grid-cols  : {d['kwiseCols']}")
    print(f"  ab-toggle display: {d['abToggleDisplay']}  rect={d['abToggle']}")
    print(f"  hero             : {d['hero']}")
    print(f"  task strip       : {d['taskStrip']}")
    print(f"  reference panel  : {d['refPanel']}")
    print(f"  vote bar         : pos={d['voteBarPosition']} {d['voteBar']}")
    for b in d["voteBtns"]:
        flag = "  <-- UNDER 44px" if b["h"] < 44 else ""
        print(f"    btn {b['txt']!r:18} {b['w']}x{b['h']} onScreen={b['onScreen']}{flag}")
    for s in d["slots"]:
        print(
            f"    slot {s['w']}x{s['h']} mv.touch-action={s['touchAction']} slot.touch-action={s['slotTouchAction']}"
        )
    if d["cells"]:
        print(f"  kwise cells: {d['cells']}")
        print(f"  pick btns  : {d['pickBtns']}")
    print(f"  next-pair btn: pos={d['nextPairPosition']} {d['nextPairBtn']}")


def ballot_mismatch(mode, d):
    """A warning when the ballot on screen is not the shape `mode` pinned, else None.

    `?set=` picks the builder, not the shape that comes back: an attention check is always a
    pair, and `_build_ballot` serves one before it routes on the mode, while the k-wise builder
    falls back to a pair when no task can fill a quad. Without this the report labels a pair's
    geometry "kwise" and the 4-up grid goes unaudited. K-wise is told by its cells, as `show` does.
    """
    served = "kwise" if d["cells"] else "pairwise"
    if served == mode:
        return None
    return (
        f"    !! asked for a {mode} ballot but the server served {served}"
        " (an attention check, or no quad to fill) — the geometry below is not the layout asked for"
    )


def main(argv=None):
    """Run the audit; `argv` is the command line after the script name."""
    # Imported here, not at module level, so the probe and report helpers above can be imported
    # (and tested) on a machine without Playwright, and importing this module runs nothing.
    from playwright.sync_api import TimeoutError as PlaywrightTimeout, sync_playwright

    argv = sys.argv[1:] if argv is None else argv
    tag = argv[0] if argv else "before"
    out = OUT_ROOT / tag
    out.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as p:
        browser = p.chromium.launch()
        for name, w, h in VIEWPORTS:
            # Both shapes must be pinned explicitly: bare /arena serves the pairwise default, so it
            # would never audit the k-wise grid. Pinning asks for a shape; ballot_mismatch says
            # when the server answered with the other one.
            for mode, url in [
                ("pairwise", f"{BASE}/arena?set=pair"),
                ("kwise", f"{BASE}/arena?set=kwise"),
            ]:
                # Fresh context per page: no cookie/localStorage bleed between runs.
                ctx = browser.new_context(
                    viewport={"width": w, "height": h},
                    device_scale_factor=2,
                    is_mobile=True,
                    has_touch=True,
                )
                page = ctx.new_page()
                page.goto(url, wait_until="networkidle")
                try:
                    page.wait_for_function(SETTLED, timeout=30000)
                except PlaywrightTimeout:
                    print("    !! viewers still loading after 30s — geometry below is not settled")
                # Measurements below are a first-time voter's landing state, before any scrolling.
                # Onboarding is an in-flow <details> that arena.js opens on a first visit (fresh
                # context here), not an overlay, so it is part of that state and is not dismissed.
                if not page.evaluate("document.getElementById('onboard-banner')?.open === true"):
                    print("    !! onboarding not open — this is not a first visit's layout")
                d = page.evaluate(PROBE)
                mismatch = ballot_mismatch(mode, d)
                if mismatch:
                    print(mismatch)
                show(f"{mode} @ {name}", d)
                page.screenshot(path=str(out / f"{mode}-{name}.png"), full_page=False)
                page.screenshot(path=str(out / f"{mode}-{name}-full.png"), full_page=True)

                # Post-vote reveal: vote, then check the Next-pair button reachability.
                if mode == "pairwise":
                    try:
                        page.click('.vote-btn[data-winner="a"]', timeout=4000)
                        # The reveal un-hides Next-pair once the vote response lands.
                        page.wait_for_selector("#next-pair-btn", state="visible", timeout=10000)
                        d2 = page.evaluate(PROBE)
                        print("  --- after vote ---")
                        print(
                            f"    next-pair btn: pos={d2['nextPairPosition']} {d2['nextPairBtn']}"
                        )
                        print(f"    docHeight={d2['docHeight']} viewportH={d2['viewport']['vh']}")
                        page.screenshot(path=str(out / f"postvote-{name}.png"), full_page=False)
                    except Exception as e:
                        print(f"    (vote click failed: {e})")
                ctx.close()
        browser.close()
    print(f"\nscreenshots -> {out}")


if __name__ == "__main__":
    main()
