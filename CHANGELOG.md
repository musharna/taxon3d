# Changelog

Notable changes to Taxon3D, a multi-paradigm benchmark arena for biological 3D generation.

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Entries are
milestone-level, not commit-level. For commit detail, see `git log`; most milestones also carry a
design spec (internal).

## [Unreleased]

### Fixed

- **A composition check with no verdict passed the reference photo (#195).**
  `assess_composition` read every `record_composition` call that did not say
  `isolated_part` as "whole organism", so a call with no `shows` (an empty
  call, or one with no input at all) or with a value that is neither of the
  tool's two verdicts passed the gallery QA's composition check exactly as a
  photo judged whole does: the per-check form of the unjudged photos #147
  stopped showing. Only an explicit `whole_organism` now passes; anything else
  fails the check, as an unjudged subject check already did. Calls that carry
  either verdict are unchanged. Found while pinning the function's 67
  surviving mutants with exact-value tests.
- **The Verified leaderboard printed vote counts as decimals (#195).** In the
  "Verified ✓" scope the Votes column read "3.0", the Status column "27.0 more
  votes → firm" and the hub card "27.0 more votes", and
  `/api/leaderboard?verified=true` returned `"n_games": 3.0`, where the default
  board shows 3 and 27 for the same votes. The verified board passed on the
  Bradley-Terry fit's game tally, which is a float, without the whole-number
  conversion the cached boards apply; it now returns whole numbers. Found while
  pinning `_verified_leaderboard_rows_uncached`'s surviving mutants with
  exact-value tests.
- **The all-kingdoms Dataset page counted retired tasks' outputs (#195).** With
  no kingdom chosen, `dataset_composition` did not limit outputs to active
  tasks, so "Model outputs collected", "Provenance types" and the tier and
  provenance bars included outputs of retired tasks, while the kingdom bar
  under the same "N model outputs" header and every kingdom's own view left
  them out. Outputs are now limited to active tasks in every scope, so a
  retired task's outputs no longer appear in any of these numbers. Found while
  pinning the function's 163 surviving mutants with exact-value tests.
- **Volumetric scans were converted inside out (#195).** `volume_to_glb` wrote
  each triangle of a CT or MRI surface with its corners in the order
  scikit-image's marching cubes lists them, which is clockwise as seen from
  outside the specimen; glTF's front face is the counter-clockwise one. The GLB
  carries no material, so the viewer culls back faces: a converted scan showed
  the inside of its far wall and none of its near side (a ball drew as a bowl).
  The triangles are now reversed as the mesh is built, so the surface faces out
  of the voxels above the threshold. A surface within the face budget keeps its
  vertex positions exactly; one that is decimated can differ slightly, because
  the decimator is handed the triangles reversed. A GLB converted before this
  stays inside out until its volume is converted again. Found while pinning the
  function's 34 surviving mutants with exact-value tests.
- **A thin scan over the face budget was refused as having no surface (#195).**
  When a volume's surface has more faces than `max_faces`, `volume_to_glb` reads
  it again at a coarser stride. If that coarser grid stepped over the whole
  object (a sheet a voxel or two thick, a stack of fewer slices than the
  stride), the conversion stopped with "marching cubes produced no surface: No
  surface found at the given iso value." and `source_volumetric` skipped the
  scan, although the stride before had found its surface. With every default, a
  690 x 690 sheet one voxel thick was refused this way. The surface last found
  is now kept and decimated to the budget, as a surface still over budget at
  the largest stride already was. A stride the caller asks for that finds
  nothing is still refused. Found while pinning the function's surviving
  mutants with exact-value tests.
- **A face budget of 0 or 1 gave a model with nothing in it (#195).**
  Decimating a scan's surface to so few faces can leave none, and
  `volume_to_glb` returned the export of that: a 172-byte GLB with no mesh. Its
  check for an empty export looked at the bytes, which are never empty. The
  mesh is now checked instead, and such a budget is refused ("max_faces=1
  leaves no surface"). A budget the decimator meets with faces left is
  unaffected. Found on a check no test could reach, while pinning the
  function's surviving mutants.
- **A negative face budget raised the decimator's own error (#195).**
  `volume_to_glb(path, max_faces=-1)` handed the budget on to the quadric
  decimator, which raised `ValueError` ("``target_count`` must be greater than
  0"). That is not the `VolumeConvertError` that `source_volumetric` reports as
  a skipped scan, so it counted the scan as an error. A budget below one face,
  which no surface can meet, is now refused before the volume is read
  ("max_faces=-1 leaves no surface"). A budget of 1 or more is unaffected.
  Found while pinning the function's face budget with exact-value tests.
- **Malformed external input crashed with bare tracebacks (#194).** Twelve fuzz
  findings, all one class: functions fed vote logs, VLM tool-call payloads, GLB
  files, upload filenames or point arrays read them as if well formed. Each now
  raises a `ValueError` (or `PointsConvertError`) that names the bad field, or
  drops the entry where the function already filtered bad entries:
  - Bradley-Terry and the significance matrix name a match id missing from
    `players` instead of raising `KeyError`.
  - `expected_score` is a numerically stable logistic, so a huge rating gap
    gives 0 or 1 instead of `OverflowError` on every vote that touches it.
  - Every forced-tool-use parser (judge, scope, traits, trait extraction,
    completeness, semantic, input grade, reference QA) checks that the tool
    input is an object and its array fields are arrays (new
    `app/tool_payload.py`), and checks types before `in`, so a list `winner`
    is an invalid winner rather than a `TypeError`.
  - `completeness.derive` rejects an organ entry with no string `key`.
  - The hero GLB reader rejects a glTF JSON of the wrong shape, an index it
    cannot follow and a triangle index past its vertices (`MalformedGLB`).
  - `POST /admin/output` runs the same `validate_asset` gate as `/ingest` and
    `/submissions`: a filename with a NUL byte was a 500, and any extension or
    bytes were stored and recorded as an output. It is now a 400.
  - `stand_up_z` / `array_to_glb` reject a non-(N,3) or empty array and a
    `max_points` below 1.
- **The live multi4 render test ran on runners with no browser (#193).**
  `_has_browser()` returned True for any `chromium-browser` on PATH, and
  GitHub's ubuntu runner has a stub there, so the test went on to import
  playwright, which is not installed. The capture launches playwright's own
  chromium, so that is now the only thing the probe checks. The mutation run's
  `--ignore` of this file, added while waiting on the fix, is removed.
- **`tests/test_seed_entrypoint_is_not_destructive.py` seeded the checkout.** Its
  subprocess popped `BIO3D_DATA_DIR`, so `python -m app.seed --force` (cwd = repo)
  wrote 19 GLBs into the real `data/assets`. Every later test then saw a
  "present" runtime volume, and a second run in the same checkout failed the
  four `*_crops_wired` tests and the live multi4 render. Found by the new
  `Tests with no network` CI step, which is the second run. The subprocess now
  gets an isolated data dir (the explicit `BIO3D_DATABASE_URL` already wins
  over the derived `DB_PATH`), and a test asserts nothing under the checkout's
  `data/assets` is written during a seed run, with the isolated dir receiving
  the GLBs as its positive control.
- **`test_an_admin_can_still_fetch_a_hidden_output` never sent a wrong cookie on
  its own.** It called `cookies.set` on the logged-in client, which adds a
  second `bio3d_admin` cookie beside the login one, so the request carried both
  and the server read whichever came last. `httpx2` 2.16.0 (2026-10-21,
  unpinned, installed by `anthropic`) reversed that order and the test failed
  with no commit here: the nightly was red for 24 nights and three Dependabot
  PRs could not go green. The app was right throughout. The wrong cookie now
  goes on a client of its own and the test asserts the `Cookie` header it
  sent.
- **CI's pip cache evicted the nightly's mutation results.** `ci.yml` saved
  pip's download cache (2.9 GB of torch and CUDA wheels) again on every
  requirements change, for the pull request and for master. That passed the
  10 GB a repo's Actions caches share, and the entry GitHub dropped was the
  0.3 MB of mutation results, so the nightly of 2026-11-16 checked every mutant
  from scratch. No job caches pip downloads now (the install takes 20 s to
  5 min longer, by download speed), and a test fails if one turns it back on.

## [0.2.0] - 2026-09-06

Everything since the first tagged release: 90 commits. The public instance ran most of it for
weeks before the tag; the tag exists so the DOI describes code that has the session-cookie fix.
Short shas; PR numbers where one exists.

### Audit of 2026-09-06

- Admin pages take the login cookie only (`POST /admin/login`); the shared token no longer
  travels in a URL — `3278380`.
- Nightly off-platform database backup to R2 (`.github/workflows/backup.yml`, 30-day
  retention) and a Fly log shipper to Grafana Cloud (`deploy/log-shipper/`) — `df5370f`. Both
  wait on secrets the runbook lists.
- The public preferences table carried 262 pre-launch internal votes the board excludes; the
  cohort tags lived only in the study DB. Re-exported from a tagged copy and republished
  (1,434 → 1,172 rows) — `d27b9c7`; `scripts/reproduce_board.py` rebuilds the board from that
  table alone and found it — `8098e36`.
- README headline counts are measured into `docs/stats/readme.json` and held by a test
  (502/56 was 488/52) — `6bd3a80`; CI lint had been red since `b8fab8a` on formatting —
  `652a874`; vote status line announced to screen readers — `9252290`; June field audit
  closed — `e032723`; July results draft marked superseded by the preregistered plan —
  `d591665`.

### Paper track

- Evidence plan preregistered (`docs/paper/prereg-cprime.md`): Study C′, a held-out human
  audit of the admissibility gate, exported blind (266 + 20 items) — `811661e` … `e20f9da`;
  Study A′ powered in voters, not ballots (120 voters ≈ $256), with the voter heterogeneity
  measured rather than assumed — `d482c09`, `90e6b83`.
- Session-cookie leak in the research export fixed and deployed — `2604767` (#180).

### Infrastructure

- Database moved off managed Postgres (Neon) onto a SQLite file on a Fly volume, after a
  447-page crawl exhausted the egress quota and took the site down — `5925e58` (#159); the
  outage itself hardened first: DB init no longer fatal at import, public HTML cacheable —
  `7dc3f0a` (#158).
- Cloudflare now fronts the site: proxy + mesh Cache Rule `dd7df3b` (#170), `d2907e0`; public
  HTML edge-cached and the zone-wide `max-age` rewrite documented `0e4bf6c`.
- Vote harvest rewritten to read the pulled SQLite file, not a Postgres URL — `6823349` (#163);
  `voter_session` (cohort, trust, gold) harvested too — `90b393e`.
- Repo made safe to be public: 4 GB of meshes can no longer be committed `2590496` (#169);
  private planning docs and absolute paths scrubbed `2afb2e5`, `5a86dff`; formatter pinned to
  what CI checks `4dcfb45` (#168), `193bc2f`; every test file runnable alone `ee8e50b`.

### Corpus and gates

- Gate fails closed: an output nobody judged is not admitted — `8759c3e` (#167); the judge now
  scores post-fix meshes only — `0c49886` (#162).
- Hidden outputs are no longer served (`f42921f`, #165) nor exported (`c707d16`, `a733421`).
- Stale recon inputs: the three-photo mushroom task and 94 outputs hidden — `52c3546` (#161);
  pine sapling/mature mismatch `91b6ba3` (#164); re-running one model no longer re-pays for
  twelve `b65dff5` (#166).
- Reference photos: unjudged photos no longer pass — `5bcb21b` (#147); a model's own input can
  no longer appear as a reference — `f3acfde` (#151).
- LOD: tier is a ballot property, not a per-model one — `aeabcd8` (#148); meshes without an
  LOD were refused, not missed — `546e9c9` (#149); coverage framing corrected `6835af6` (#150),
  `16c2b8f`.

### Ballot and ranking

- Pairwise ballot restored as the default (4-up was 1.5x information per mesh, not 3x) —
  `9fcf1a5` (#156); viewport and layout fixes `a788434` (#152), `9b3aab3` (#153), `ee92b9d`
  (#154), `4ee95a8` (#157), `bd7d7ff` (#160).
- Bootstrap can resample at the voter level (a switch; default unchanged) — `2e48642`,
  `dd52ad4`; most-compared is not a quality signal — `9d8698d`.
- Gold attention checks: "both bad" no longer fails — `d1d9d9b`; every paid voter gets one —
  `71b5ccc`; a gold "good" mesh is now checked — `1e003cd`; 404 gold meshes re-cut — `f9270b6`;
  `reseed_gold` can update an existing pair — `a4e8731`.
- Recruited voting (Prolific waves 1–2): cohort tag `08293b6`, completion code `adcaffe`,
  frozen counter fixed `37b4c2f`, scheduler analysis `fee9dd2`.

### Dataset

- Hugging Face dataset export (`musharna/taxon3d-corpus-v1`, private): redistribute gate chain,
  five tables with gold columns absent, byte-for-byte originals, card — `eddde3c` … `bc3c5ce`;
  card numbers corrected `feeb7e6`; token precedence `84bb470`; viewer configs `5710181`;
  `/dataset` links the data, not the page about it `334c13c`.
- DOI badge and ballot description — `378d569` (#145), `6bb849d` (#146).
- Study-DB snapshot pruning reports size first and never deletes on age alone — `f2b0e41`,
  `018bfe0`.

## [0.1.0] - 2026-08-04

First tagged release, and the first archived on Zenodo. It is cut here because the project's
name is now settled — a DOI freezes the name into the citation record, so the rename had to land
first. The benchmark itself is early: at this tag 53 generators carried a rating but only 4 had
enough comparisons for a firm rank (an earlier draft of this note said the board "ranks nobody",
which was wrong — see `6bb849d`, #146).

### Changed

- **Renamed the project from "Bio 3D Arena" to "Taxon3D".** The old name collided twice and
  neither collision was survivable: `bio3d` resolves to the Bio3D R package for protein structure
  analysis (a 2006 _Bioinformatics_ paper with ~20 years of citations, in the same broad field),
  and "bio3d arena" resolves to Arena3D, a different bioinformatics visualisation tool. Searching
  the exact product name returned neither this project nor anything close to it, so word of mouth
  failed as well as search. Renamed now because the cost only rises: no DOI has been issued yet,
  and a DOI freezes the name into the citation record permanently.

  Deliberately **not** renamed: the `BIO3D_*` environment variables, the `bio3d_*` cookie and
  localStorage keys, the `b3d-` CSS prefix, and the `bio3d-arena` value stored in
  `model_output.source`. The last one is load-bearing data — `sourcing.py`, `spotlight.py`,
  `public_export.py` and `reference_provenance.py` all compare against it to decide whether an
  output is our own generation, so renaming it would silently mis-classify every existing row.
  The others are invisible to visitors and renaming them would either require an atomic secret
  migration or log every voter out, in both cases for no discovery benefit.

- Pinned the seven previously-unpinned dependencies (`pillow`, `scikit-image`, `scipy`, `nibabel`,
  `tifffile`, `anthropic`, `open_clip_torch`) to the versions the app is actually built and tested
  against. `open_clip_torch` had no constraint at all, so a fresh install could resolve any future
  major release.
- Corrected `requires-python` from `>=3.10` to `>=3.12`. The old floor was untested and
  unsatisfiable: pinned `scipy` and `tifffile` both require 3.12+, so no 3.10 or 3.11 environment
  could resolve the real dependency set. Ruff's `target-version` moved to `py312` to match.
- Pinned `ruff`, previously an undeclared dev dependency, and made the tree clean under it —
  `ruff check` goes from 11 errors to 0 and all 433 files are formatted. An unpinned formatter
  rewrites files differently per machine, and an unformatted tree means the next `ruff format`
  buries unrelated churn in someone's change. No `app/` code was touched.

- Unified the redistribution allowlist. "May we redistribute this?" is one question, asked of both
  a generated output and the reference photo a recon derives from, but it was written as two
  hand-maintained literals that drifted in **both** directions: the export copy admitted
  `CC-BY-2.0`, `PUBLIC-DOMAIN`, and `ODbL-1.0` that the reference copy rejected, while the
  reference copy admitted `CC-BY-SA-3.0` that the export copy rejected. It now lives once, in
  `app.licensing.REDISTRIBUTABLE_LICENSES`, imported by all four consumers. Net effect on real
  data: `gourd_ref.jpg` (Wikimedia, CC-BY-2.0) is now cleared, unblocking the 10 recon outputs
  derived from it; no output's redistributability changes, since nothing in the corpus is
  `CC-BY-SA-3.0`.

- Split dependencies into runtime / research / dev layers. `requirements.txt` had conflated what
  the web app needs to serve with offline corpus-building and scoring tooling, so deploying the
  public instance installed `open_clip_torch` → `torch` → the full NVIDIA CUDA stack onto a host
  that never imports it. Measured on a clean venv: **173 MB runtime-only vs 5.6 GB**. Verified by
  booting `uvicorn` against a runtime-only install with the research stack genuinely absent — every
  public route returns 200. `tests/test_runtime_deps.py` boots the real ASGI app in a subprocess
  and fails if serving ever imports the research stack.
- Fixed the deploy runbook, which had no dependency-install step at all, and which told the
  deployer to confirm `/benchmark` returns 200 — it is an internal page and correctly hard-404s
  under the public posture, so the documented smoke test failed against a correct instance.

### Removed

- Removed the `Cucurbita pepo` (pumpkin) task from the corpus. It is a plant fruit that had been
  filed under the Fungi kingdom and scored "complete" as a lone fruit — but a plant's organism is
  the whole plant, not one organ. It was the only such misfit; the six remaining Fungi taxa are all
  genuine fungal fruiting bodies (for which the fruiting body _is_ the whole macro-organism).

### Fixed

- Stray ground/floor planes in LLM-authored meshes. Some code-gen models (grok-4.20 in the
  commissioned paradigm, gpt-5-6-sol in the agentic paradigm) added a large horizontal plane the
  organism sits on, despite the prompt asking for a single whole specimen; it rendered as a slab
  through the subject in the turntable that both human voters and the VLM judge score. Added a
  world-space subject-isolation guard (`app.mesh_subject`) wired into `commission.run_bpy` — which
  both paradigms author their mesh through — and stripped the 25 affected meshes retroactively. A
  corpus-wide sweep of all 847 votable GLBs confirms none remain (and 0 leftover default cubes).
- A plant fruit could be scored a "complete organism". `Cucurbita pepo`'s completeness inventory
  used the fungal single-body model (`_body_inv`), so a lone fruit satisfied the sole required organ
  and scored complete. `_body_inv` is now fungi-only; plants use `_inv`, which requires a vegetative
  axis + foliage, so a lone fruit correctly reads as an isolated organ. An invariant test forbids
  any plants-kingdom taxon from single-body completeness scoring.

### Added

- This changelog, backfilled from git history.

---

## Milestones

### Licensing and ranking correctness (2026-07-19 → 2026-07-21)

- Reference-photo licence clearance is keyed by the **photograph**, not the taxon. Copyright attaches
  to an individual image, so a cleared photo no longer launders a different, unrecorded photo that
  merely shares a taxon prefix (#83).
- A cached judge rating can no longer outlive the fit that produced it (#82).
- Output ownership became a predicate instead of a repeated source literal (#81).
- The agentic generation runner starts from an empty scene — previously Blender's startup cube was
  exported as if it were a generated mesh (#80).
- Message Batches API path for the VLM judge, halving judge cost (#75).

### Roster expansion and harness honesty (2026-07-13 → 2026-07-18)

- Grew the agentic roster from 3 to 8 entrants across 9 labs, with vision as a hard constraint.
- Code-generation prompts and roster now derive from `ORGAN_INVENTORY`, so every kingdom is reachable.
- Commissioned-generation scoring measures the organism rather than our own plumbing: a crash is no
  longer recorded as an empty mesh, a billing failure is no longer a model failure, and a
  re-measurement is no longer counted as a second entrant.
- An attempt is modelled as a measurement under a harness, not as a fact about a model.
- Same-model re-hosts fold under a single leaderboard entrant.

### Leaderboard IA, sharing, and mobile (2026-07-10 → 2026-07-12)

- Modality-primary information architecture: hub, per-modality boards, head-to-head view, and a clear
  human/judge delineation (#61).
- A model can never be compared against itself — fixed across the arena, the judge fit, and the judge
  sampler, where self-matches were pumping strength (#62).
- Honest Open Graph share cards; a zero-vote model shows no rank (#63).
- Mobile voting pass — phone voters had been dead-ended after their first vote (#64).
- Per-IP rate limiting, opaque output-scoped asset URLs, and a provisional-rank badge.

### Design system v2 and kingdom filtering (2026-07-06 → 2026-07-09)

- OKLCH light/dark token system, sidebar app shell, and a 3-state Auto/Light/Dark theme.
- Kingdom became a global request-scoped filter (middleware + cookie) threading through the arena
  pool, matchmaking, leaderboard, significance, coverage, dataset, difficulty, and spotlight.
- Every public page rebuilt against the v2 prototype and certified at parity.
- Real per-kingdom point-cloud hero on the landing page.
- Internal research and analytics pages unpublished on the public instance, including the JSON
  endpoints backing them.

### Third kingdom: animals (2026-07-06)

- Generalized plant-specific machinery to organisms: the semantic gate is taxon-parameterized and
  admissibility-only, and the human flag reason became `not_the_organism`.
- Animal body-plan completeness via `Organ.complement`, with a complement-aware `derive()` and a new
  `malformed` category.
- Dog, mallard, monarch, and goldfish inventories, recon/text generation, and difficulty tiering.

### Reference-image integrity (2026-07-06)

- CLIP/BioCLIP capability module with a photo-domain feasibility probe. The probe killed the naive
  binary species-representativeness framing and established multi-class species ID (13/13).
- Gallery QA scoring with a `passed_qa` filter; recon input photos excluded from the vote UI.
- Semantic scoring renders each output in a timeout-guarded subprocess, so one wedged mesh cannot
  stall a batch.

### Publish safety and licensing posture (2026-07-04 → 2026-07-06)

- Two-posture export: `display` versus `redistribute`, with admissibility exclusion.
- Licence-string normalizer, licence backfill, and a fail-loud reference-photo provenance gate that
  fails closed on unidentifiable recon input.
- AI-generated labelling and attribution on display outputs, with no download affordance.
- Gold-pair outputs gated by their true underlying provenance rather than the decoy row's.

### Difficulty roster and fungi expansion (2026-07-04 → 2026-07-05)

- Multi-axis geometric-difficulty rubric across 7 taxa with cited axes, and a `TaxonDifficulty` side
  table as the per-taxon source of truth.
- Paradigm × tier objective scorecard.
- Second kingdom: 7 fungi taxa (puffball, gourd, lion's mane, bolete, fly agaric, morel, turkey tail).
- Reference-free completeness extended to fungal body plans.

### K-wise voting (2026-07-04)

- Simultaneous 4-up pick-best ballots: `KBallot`, `pick_quad` over the least-compared same-paradigm
  outputs, and a 4-up arena UI.
- Ballot-level bootstrap so derived pairs do not artificially tighten confidence intervals.

### Admissibility gating (2026-07-03)

- Pluggable pre-vote gate: a `Predicate` protocol with a composer, admitting only when all predicates
  pass.
- Structural predicate using conservative degeneracy checks, reading assets through the storage
  backend so it stays S3-safe.
- VLM cardinality/identity semantic predicate, shipped advisory and promoted to a hard gate once it
  earned it (0 real false positives; recall 11 → 13).
- Bad-output handling: auto-gate on completeness category, per-session human flag with auto-hide at
  K, and an admin moderation view.

### Self-improving generation and completeness metrics (2026-07-01 → 2026-07-02)

- **D-Complete**: organism-level completeness metric — per-taxon expected-organ inventory, VLM
  organ-presence scorer, category derivation, and a validation harness. Validated at binary
  kappa 0.64 (n=114).
- **D-Gen**: rubric-in-the-loop self-improving generation — render → critique → refine with plateau
  detection and best-round promotion. An independent blind cross-judge preferred the refined mesh
  5/8 with zero flips.
- Cross-paradigm biological-fidelity board.

### Multi-paradigm foundation (2026-07-01)

- `Generator.paradigm` with a fail-loud backfill classifier and a `same_paradigm` predicate.
- Matchmaking pairs only within a paradigm, and cross-paradigm comparisons were dropped from rating
  aggregation — they had been contaminating the Elo column.
- New paradigms: `text_native` (text → 3D across 6 taxa) and `agentic` (LLM render-critique-revise).
- Procedural code-generation scorecard (pass@1 plus morphology fidelity).

### Go-public instance, dataset release, and auth (2026-06-30 → 2026-07-01)

- Separate public instance: curated, licence-gated export with a fail-loud licence gate, a
  referentially-complete include-set, and a real-execution round-trip leak test.
- `SCORING_ENABLED` guard so the public instance never dials a scorer.
- Dataset release bundles with a datasheet and leak guard.
- Hugging Face OAuth login with a verified-only leaderboard scope.
- Terms, privacy, and licences pages generated from output provenance.

### Commissioned-generation arena (2026-06-30)

- N LLMs write Blender Python against a 6-taxa prompt set, executed in a sandboxed `bpy` runner with
  secrets scrubbed from the environment.
- Resumable batch orchestrator, GLB mesh-validity checking, and a CLI driver.

### Mode-C trait ground truth (2026-06-29 → 2026-06-30)

- VLM trait-checking core with authored, provenance-validated rubrics and per-class kappa calibration.
- Live rubric sourcing from Wikidata and Europe PMC, gated by `ghostcite` citation verification.
- Human-calibration CSV round-trip and browser labeller. Calibration came back negative (no class
  reached kappa 0.6), so Mode-C ships **experimental**.

### Evaluation loop and governance (2026-06-27 → 2026-06-29)

- VLM-as-judge evaluation loop with a bounded connected-pair sampler to densify per-tier ranking.
- Per-tier perceptual ranking to test whether the winner shifts across difficulty tiers.
- Plant input advisor: morphology → recipe plus a VLM photo grader.
- `/coverage` governance and per-model/per-task disclosure page.
- Six live audits covering data integrity, assets, client JS, admin auth, and write surfaces.
- The test suite hard-refuses to run against a non-throwaway database, after a run wiped the study DB.

### Foundation (2026-06-20 → 2026-06-26)

- Pairwise voting arena with an Elo/Bradley-Terry leaderboard.
- Research-grade evaluation: multi-criterion scoring, per-category slices, tie-aware BT, and export.
- Ingestion API and Python client for registering generator GLBs programmatically.
- Format-keyed viewer registry (model-viewer for meshes, 3Dmol.js for molecular formats).
- Paired-bootstrap pairwise significance testing and a bias audit.
- Vote integrity: gold attention checks, trust gating, rate limiting, and captcha.
- Scale-out seams: storage abstraction (local/S3), pooled engine, Redis rate limiting.
- Community submission with a moderation queue.
- Initial taxon coverage across maize, rose, soybean, arabidopsis, pine, and tomato, including
  image → 3D reconstruction, multi-view reconstruction, and procedural L-system sources.
