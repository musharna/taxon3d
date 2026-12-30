# Changelog

Notable changes to Taxon3D, a multi-paradigm benchmark arena for biological 3D generation.

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Entries are
milestone-level, not commit-level. For commit detail, see `git log`; most milestones also carry a
design spec (internal).

## [Unreleased]

### Fixed

- **/coverage left out the outputs that failed the entry check.** The page listed 51 published
  outputs held out of voting as if that were all of them. Another 175 of 663 failed the entry
  check and were dropped by the export, so the public database holds no trace of them: 64 of 161
  image-to-3D, 2 of 101 text-to-3D, 72 of 257 LLM procedural, 37 of 144 agentic. The page now
  shows that table. It also says that 29 of the 64 image-to-3D failures are three mushrooms
  whose input photo shows several specimens, and that no independent human audit of the check
  has been done. `scripts/entry_check_counts.py` writes the counts from the study database.
  Two other statements are corrected: votes on an output that failed the check do not count (the
  page said a vote is never taken back), and the page now counts the hidden outputs made from an
  input photo the subject no longer uses, 26 of 33 (it said the reason could not be known).

- **/coverage named two exclusions and the arena used three.** The page told visitors the
  arena "has no deprecation mechanism, so what competed stays on the record" and that "only
  reference ground-truth scans and untextured geometry-only outputs are held out", while 45
  outputs (12 of them calibration rows) sat out of the pool because an administrator had hidden
  them - 33 from nine image-to-3D models, a quarter of that paradigm's corpus, against none of text-to-3D's. The
  OUTPUTS column counted the hidden ones, so a row could read 15 where 8 could be drawn for a
  vote. Rankings were never affected: the published-vote filters carry no `hidden_at` clause,
  so a vote already cast on a hidden output still counts, and three counted votes involve one.
  The page now names the hide as a third exclusion, with its count taken from the data rather
  than written into the copy. The table's VOTABLE OUTPUTS column shows what a voter can be shown against
  what was produced. Both the column and the list come from `service.vote_pool_exclusion`, the
  pool's own branches, moved out of the vote router: it returns which rule withheld an output
  rather than a bare bool, `vote_pool_predicate` is that answer compared with None, and the
  page renders `VOTE_POOL_EXCLUSIONS` with live counts. A branch added without public wording
  raises rather than publishing a pool shorter than the one applied. The IN ARENA badge reads
  the row's own votable count too: it used to come from the Mode-A exclusion set alone, which
  a hidden-out or off-roster generator is not in, so InstantMesh showed a tick beside `0 of 1`
  and now says "none votable". That set is shared with the board builders and is left alone.

- **The share card says Taxon3D, and its dashes are dashes.** The deployed image carried no
  font file — matplotlib is research-only and the slim base ships none — so every Open Graph
  card fell back to PIL's bundled face, which has no en dash and no arrow: `Bradley–Terry` and
  `Image→3D` unfurled with a missing-glyph box. The image now installs `fonts-dejavu-core`, the
  faces `app/og.py` already looked for, and the build asks the app's own resolver afterwards,
  failing if EITHER the regular or the bold face still falls back — the arrow is drawn bold. The
  wordmark on every card now reads TAXON3D rather than the pre-launch BIO 3D ARENA.

- **Votes on one leaderboard no longer move another.** All boards were fitted together, tied
  only by a shared average, so each bootstrap resample moved every board by the noise of the
  sparsest. Once the LLM and agentic boards had votes (135 between them), a refit widened the
  text and image intervals until models that ranked apart shared a rank. Models no chain of
  votes connects are now fitted apart, each group centered on 1000, and a model with no votes
  stays at 1000 and no longer shifts the others. `scripts/reproduce_board.py` uses the same fit.
  The significance page is fitted the same way, and shows 0.5 for two models on different boards.
  The AI-judge boards, whose prior plays every model against one fixed center, are unchanged.
- **Every vote count on the site is the votes the rankings use.** Model, coverage and organism
  pages added up matchmaking's exposure counter, and the leaderboard header and task pages counted
  every stored vote, so attention checks, "both bad" answers and internal test votes were included
  on some pages and not on others. Ten models read as firm on their own page and provisional on
  their board. All pages now share one tally (`service.vote_counts`); a board's header counts that
  board's votes, not the site's.
- **Public descriptions match what the arena does.** The README, methodology, home and organism
  pages said every model got the same single input under identical conditions; inputs differ by
  method, and the pages now say how. They also say what a vote measures (one overall choice),
  that most votes are paid, and that only outputs that pass the admissibility gate are voted on.
  The leaderboard hub no longer names a top three on a board where no model has a firm rank, and
  the README's leaderboard screenshot, which did, is gone. The dataset card says which votes
  `votes.jsonl` holds and that `admissibility.jsonl` contains passes only.
- **A board for a category that does not exist is a 404.** `/api/leaderboard?category=typo`
  answered with the all-categories ranking labelled `typo`. The leaderboard, AI-judge and
  significance pages and their JSON now refuse an unknown category, as they already did an unknown
  modality. Voting links are unchanged: a stale category there still serves a ballot.
- **The Python client no longer renames what it updates.** `upsert_category(slug)` and
  `upsert_generator(slug)` without a `name` sent the slug as the name, so an update replaced the
  stored display name with the slug. The stored name is now kept. A category created without a
  name is titled from its slug ("My Cat", not "my-cat"); a generator's name is its slug.
- **The deploy runbook's import commands import.** `deploy/README.md` ran
  `python -m scripts.import_public` three times without `--apply`, and the
  importer is a dry run without it, so each one printed a plan and exited 2
  having loaded no rows and uploaded no blobs. The commands now pass `--apply`,
  and the runbook says what leaving it out does. The README's "Tests" section
  no longer states a test count: it said ~2,700 for a suite of over 10,000.
- **`POST /api/generators` stores `is_anonymous`, and the JSON upserts refuse an empty
  slug.** The field was accepted but dropped, so every generator was created with
  `is_anonymous=true` whatever the request said. It is now written when the generator is
  created; a later upsert leaves it alone, as it does `kind` and `description`.
  `POST /api/categories` and `POST /api/generators` created a row for `slug: ""`, which
  `?category=` can never select because it reads an empty value as "all". They now answer
  422, as the admin forms already did.
- **Concurrent votes no longer overwrite each other, and bad values are refused
  where they enter.** Two votes at once that shared an output or a generator
  each added to counts and Elo they had read before the other committed, so
  one vote's update was lost, and on Postgres a generator's first votes could
  create its rating twice; the database now does the counting and Elo moves
  under a row lock. A request body holding `NaN`, `Infinity` or a lone
  surrogate got a 500, because the 422 echoed the value back; 422 bodies no
  longer carry `input`, and still name the field and the reason.
  `BIO3D_VOTE_RATE_WINDOW` at or below 0, `BIO3D_GOLD_RATE` outside 0 to 1,
  and `nan` or `inf` for any numeric setting now stop startup with the
  variable's name: a negative window had turned vote limiting off and a `nan`
  one blocked a voter for good. `mesh_convert.to_glb` raises
  `MeshConvertError` when `max_faces` is too small to keep a face, instead of
  returning a GLB with no mesh. Cutting a very long name to fit a share card
  measures it about a dozen times rather than once per character dropped.
- **Approved community submissions reach the arena and are moderated cleanly.**
  Approval created a submission's generator without classifying its paradigm,
  so the approved output sat off the vote roster and was never served; the
  generator now gets the paradigm its slug classifies to, as admin ingest
  does, and an existing blank one is healed. A submitter `meta` carrying
  `{"lod": true}` made the ballot advertise a `/media/o/{id}.lod.glb` that
  404s; `lod` is now server-owned and dropped from submitted meta. Approving
  or rejecting an unknown submission answered 400 `Unknown submission.`; it
  is now a 404 naming the id, like the other admin routes. Two approvals
  racing to create the same new generator slug no longer end in a 500 for the
  second: it reuses the generator the first created.
- **Public export: texture downscaling no longer turns itself off, and an
  unreadable Draco output names its mesh.** On a Pillow built without WebP,
  `texture_downscale.downscale_glb` counted every oversized texture as
  `skipped` and returned the file unchanged, so an export shipped full-size
  textures with nothing to say why; the missing encoder now raises. A texture
  that cannot be decoded is still skipped. `mesh_compress.compress_glb` ended
  `export_public` with a bare "not a binary glTF container" when
  gltf-transform wrote something that is not a GLB; the error now names the
  source mesh (and the output is still removed).
- **A tie vote counts as one game on the Bradley-Terry boards.** The fit
  credits a tie as one win each way, and the game count counted both halves,
  so after a recompute one tie showed as 2 games per generator (on the global,
  category, kingdom and verified-only boards, and in
  `scripts/reproduce_board.py`). Since a model turns "firm" at 30 games,
  15 ties made one firm. Ties now count once, as the per-vote Elo count and the
  head-to-head record already did. Scores and intervals are unchanged. Also, a
  fit with no players now names unknown generator ids in the vote log, as it
  already did when the board had players, instead of returning an empty board.

- **Leaderboards follow sign-ins, untextured flags and same-generator votes; kingdom boards
  stop querying per row.** The verified board was memoised on the vote table alone, so a
  voter who signed in stayed off it, and one who signed out kept counting, until someone
  else voted; its watermark now also reads the signed-in sessions (their count and newest
  update), in the same single statement. The /difficulty perceptual board's memo likewise
  kept a generator newly flagged untextured in its tiers until a judge vote landed. A human
  vote between two outputs of one generator moved that generator's Elo by -K/2 and counted
  two games; it now leaves Elo and game count alone, as the Bradley-Terry fit already did.
  `/admin/recompute_judge` with an unknown `view_condition` (a typo such as `mutli4`)
  reported ok and cached a judge board of 0-game rows; `service.recompute_judge_all` now
  raises a `ValueError` naming the condition before writing anything (the route answers
  500). The kingdom boards (live and cached, human and judge), the verified board, the
  trend sparkline and the judge match scan read generators and outputs in one query each
  instead of one or more per row or judge vote.
- **Volume conversion no longer leans on a deprecated NumPy setter.** Every
  `volume_to_glb` call raised NumPy 2.5's "Setting the shape on a NumPy array"
  `DeprecationWarning` from inside scikit-image 0.26's `marching_cubes`, which
  still assigns `.shape`; the NumPy release that drops the setter would have
  made every scan conversion fail. NumPy is held at 2.4.6 until a scikit-image
  release stops assigning shapes.
- **Reference-gallery QA reads recon-input sidecars as UTF-8 under any locale.**
  `reference_qa.recon_input_photo_ids` (used by `scripts/qa_reference_gallery.py`)
  decoded each `*_ref*.json` sidecar with the locale's codec, so under a non-UTF-8
  locale (`LC_ALL=C`, many cron and container shells) a valid sidecar with a
  non-ASCII author name raised `UnicodeDecodeError` and stopped the QA run. The
  sidecars are now read as UTF-8, as `reference_provenance` already reads them.
- **The semantic gate no longer admits an empty answer, and the scope judge
  names a bad rationale.** A `record_admissibility` call with no verdict (an
  empty or truncated tool call, or a `null` verdict) was read as `uncertain`,
  which admits, so the output was stored as checked and admitted and never
  scored again; it is now that output's error, nothing is stored, and the next
  `score_semantic.py` run asks again. A `record_scope` rationale that is not a
  string (a list, an object, a number) reached the `ModelScope` insert and
  failed with a database binding error that named no field; `parse_scope` now
  refuses it by name; an absent or `null` rationale reads as an empty one.
- **An admin restore of a flagged output stays restored, and `/api/next` no longer
  queries once per task.** A session that had already flagged an output could flag
  it again (a stale tab) and re-hide it after an admin restored it: the repeat added
  no flag but still counted the old one toward the threshold. Only a new session's
  flag can hide an output now. Picking the ballot's task loaded each active task's
  outputs and generators with separate queries; they now load in a fixed number of
  queries, whatever the task count.
- **Uploads are refused when they hold no atoms or point outside themselves.** An mmCIF/CIF
  whose `_atom_site` loop had no `ATOM`/`HETATM` rows was stored with `atoms: 0`; it is now a
  400, as an atomless PDB already was. A GLB or glTF whose texture image named an external URI
  (`https://…`, `file://…` or a relative path) was accepted, because trimesh skips an image it
  cannot load, so a public `/api/submit` upload made every moderator's and voter's browser
  fetch that URL; images must now be embedded (a `bufferView` or a `data:` URI).
- **The recon scorer client no longer leaks a scorer password and always fails as
  `ScorerError`.** A `BIO3D_RECON_SCORER_URL` of the form `https://user:password@host`
  printed its password in every scorer error, and `score_and_store` stored that text in
  `Metric.detail`, a column the public export ships. The credential is now sent as Basic auth
  (the same header as before) and kept out of the request URL, so no error text carries it.
  A 2xx answer that is not JSON (a proxy's HTML page, an empty body) escaped as a bare
  `JSONDecodeError` that stopped a batch; it is now a `ScorerError` naming the scorer.
- **Mesh utilities keep the original backup, refuse an unknown up-axis and read
  meshes where the scene puts them.** A second `strip_named_geometry_from_glb` or
  `strip_scenery_from_glb` pass over the same file into the same `backup_dir`
  (the re-run their docstrings invite) replaced the only backup of the original
  with the already-stripped file; an existing backup is now kept. `array_to_glb`
  (and `points_to_glb` / `npy_to_glb` through it) read every `up_axis` but `"z"`,
  `"Z"` included, as "keep as-is", so a Z-up scan stayed on its side with no error;
  it now takes `None`, `"y"` or `"z"` and refuses anything else. The hero bake's
  `hero_points.mesh_arrays` ignored glTF node transforms, so parts a scene placed
  apart were stacked at the origin and an instanced mesh was read once; it now
  walks the scene's node tree (matrix or TRS, nested, instanced) and refuses a
  node graph that is not a tree as a malformed GLB.
- **The trait boards on `/coverage` and `/difficulty` and `/api/completeness.json`
  no longer issue a query per scored output.** `trait_leaderboard` and
  `tier_trait_accuracy` fetched each `TraitScore`'s output one at a time, and
  `completeness_rows` fetched each row's output and its task's rubric, so these
  pages cost one or two Postgres round trips per scored model. Each now loads
  its rows in a fixed number of statements; the numbers they show are unchanged.
- **A bare string where a list belongs is refused, and a completeness rescore
  in one transaction keeps one row.** `calibration.build_calibration_set`
  given `criteria_slugs="overall"` deleted the whole calibration set, then
  read the string one letter at a time and drew no pairs; it now raises
  `TypeError` before anything is deleted. `paradigms.classify_paradigm` given
  `sources="api:text:meshy"` matched no source rule and returned `None`; it
  now raises `TypeError` too. `completeness.upsert_completeness` called twice
  for one output before a commit added a second row, which the unique
  `output_id` refused at commit; it now flushes before its lookup and updates
  the pending row.
- **D-Gen keeps one arena entrant per model and task, and stops on an account failure.** A
  second `scripts/run_dgen.py` run of a model added a second votable output for the same
  task; it now records its rounds and best round but leaves the first entrant, and the mesh
  its votes were cast on, alone. A 401/402/403 from the provider was recorded as the model's
  error round, fed back to it as an error to fix, and the taxon skipped as done on resume; the
  run now stops with nothing recorded for that taxon, as the commission sweep does.
- **`python -m app.seed` seeds a database a subject seeder touched first.** Running
  `seed_recon_benchmark` (or any subject seeder) first created a category, and `seed_all`
  took any category as "already seeded", so no criteria, generators or ratings were made.

- **`scripts/flag_untextured.py` no longer erases a row it cannot read, and
  `--dry-run` says "would clear".** A `meta_json` that was not a JSON object
  (truncated text, `null`, a list) was read as empty and then overwritten with
  `{"untextured": true}`, erasing the row's `sha256` and `input_image`; `null`
  stopped the run. Such a row is now reported as an error and left unchanged.
  The dry-run summary said "cleared N" although nothing was written.
- **`scripts/commission_arena.py --sandbox-prefix` honours shell quoting.** The
  prefix was split on whitespace, so a quoted wrapper path with a space reached
  Blender as broken pieces; it is now split as shell words, and an unclosed
  quote is a usage error before any call is billed.
- **Research and ingestion routes answer bad ids and unknown tasks as client errors.**
  `POST /api/submit` with a `task_id`, and `/trait/{output_id}` with an id, past what the id
  column holds (64 bits on SQLite, 32 on Postgres) was a 500; they are now the route's own 400
  and 404 for an unknown id. `GET /api/benchmark?task_id=` for a task that does not exist
  answered 200 with an empty board, which looked like a real task with no scores; it is now a
  404. `POST /api/generators` and `Taxon3DClient.upsert_generator` now take `paradigm`: the
  field was silently dropped, so every generator created through the documented ingestion API
  was off the arena vote roster and never served for voting.
- **`harvest_live_votes.py` finds a live vote whose id the study already used.**
  The plan read only public votes with an id above the study's highest, so a
  live vote that reused an id the study held for a different vote (or took an
  id below the max that the study never had) was neither harvested nor
  reported: it stayed behind silently, and `vote_collisions` could never be
  non-empty. The plan now reads every public vote, skips the ones the study
  already holds unchanged, and reports a reused id as a collision, which
  `--apply` refuses as before.
- **`aprime_power.py` reports the ballots the simulated design casts.**
  `ballots_at_that_n` was `n × 20.5`, the uncapped mean, while the simulation
  caps each voter at 5% of the total: at n=40 it printed 820 ballots for a
  design that casts about 639. It is now the expected capped total.
- **`analyse_wave.py` prints the median ballot count.** For an even number of
  voters it printed the upper-middle count (`[1, 2, 3, 100]` gave 3); it now
  gives the mean of the two middle counts (2.5). Odd-sized cohorts are
  unchanged.
- **Three offline scripts read the right input and report failure on stderr.**
  `scripts/label_server.py --seed` naming a file that does not exist now stops
  with a usage error (exit 2) instead of warning and starting the labeler
  without the prior verdicts. A seed CSV saved with a UTF-8 byte-order mark (a
  spreadsheet's desktop copy) is read instead of failing with
  `KeyError: 'output_id'`. `scripts/generate_api_recon.py` reads the reference
  photo from the configured asset store (`BIO3D_DATA_DIR/assets`), the place
  its per-output provenance already names, not the checkout's `data/assets`,
  so a deployment with `BIO3D_DATA_DIR` set no longer reports the photo
  missing. `scripts/qa_reference_gallery.py` prints its `REFUSING` error
  (exit 2) on stderr.
- **`rederive_completeness.py` and `tag_cohorts_from_study.py` refuse a database
  path that does not exist.** A typo'd `--db` or `--prod-copy` created an empty
  database file (even on the default dry run) and then stopped on a
  `no such table` traceback. Both now open an existing file only and exit 1
  with `cannot open database '<path>'`. A failed query also no longer leaves
  the connection open.
- **`validate_completeness.py` and `backfill_paradigms.py --commit` report instead of
  tracebacking.** With no output in both the human GT and the metric, the completeness report
  crashed formatting a `None` kappa; it now writes the report, says nothing was compared, and
  exits 2. A failing kappa is described as "below" the 0.6 gate, no longer "just below" (a
  kappa of 0.000 was called that). `backfill_paradigms.py --commit` with an unmapped generator
  raised `ValueError`; it now prints the UNMAPPED list, writes nothing, and exits 1.

- **Recon rescoring keeps promoted scores, and the `/benchmark` recon tables rank and badge
  correctly.** On the public instance, where scoring is off, `/admin/rescore` stored "scoring
  disabled" as every recon output's error, so it overwrote every promoted Mode-B score with an
  error. It now leaves them alone and says in the recon tally (`disabled`) that scoring is off,
  as the organ tally already did. An error row no longer keeps an earlier run's chamfer,
  F-score, coverage and verdict, which the spotlight showed beside its "no objective score"
  flag. A scorer card whose `within_variation` was the string `"false"` or `"FAIL"` was stored
  as a PASS; a value that is not a boolean is now that output's error. The per-method board
  ordered two methods whose mean chamfers round to the same four decimals by storage order; it
  now ranks on the measured mean. The vote-vs-metric table's ≠ badge marked a voted method
  below a vote-less one even when the metric and the votes put it in the same place, and marked
  methods with tied votes by storage order; it now ranks the voted methods among themselves, and
  a tie places neither method above the other.
- **The documented public env boots.** `deploy/.env.public.example` and deploy/README.md §4
  turned the captcha on with only `BIO3D_CAPTCHA_SECRET`, so a public instance configured as
  documented refused to start for want of `BIO3D_CAPTCHA_SITE_KEY`. Both now list the site key
  next to the secret.
- **The commissioned-generation harness stops billing, hiding and leaking on
  failure.** `openrouter_complete` no longer retries a 400, 401, 402 or other
  non-retryable 4xx (three billed calls and three seconds per cell); 408, 429,
  5xx and transport errors are still retried. An error object returned with a
  200 is a `RuntimeError` naming the model and the provider's message, not a
  bare `KeyError: 'choices'`. `run_batch` prints the cause of every
  `dispatch_failed` cell, the only record of it since no row is written. A
  `run_bpy` timeout (or any other end of the run) now kills every process the
  model's script or a forking sandbox wrapper started, not only the direct
  child. `preflight_sandbox` and `agentic.render_glb_png` decode Blender's
  stderr as UTF-8 whatever the locale, so a mesh named `Pétale` is reported in
  the harness's own error instead of a `UnicodeDecodeError` or mojibake.
- **The public preference export (`/api/export.json`) survives a dangling
  vote and names its timezone.** One vote whose output or generator row was
  gone raised `AttributeError` and took the route down; it is now skipped, as
  every leaderboard already skips it. `voted_at` carried no offset although
  the stored value is UTC, so a consumer outside UTC read it hours off; it now
  ends in `+00:00`.
- **Benchmark manifest provenance reaches the output row.** A manifest
  entry's `source`, `license` and `attribution` were kept only in
  `meta_json`, so the row read `source=bio3d-arena` with no licence and the
  release LICENSE declared the third-party asset our own CC-BY-4.0 work. They
  are now written to the row's columns; a value the column cannot hold, or
  one that is not a string, fails that entry instead of being truncated.
- **A mesh whose blob is missing from S3/R2 is a 404, not a 500.**
  `/media/o/{id}.{ext}` on remote storage read the object and let the
  backend's "no such key" error escape. A failed read now asks the backend
  whether the object exists and answers the local branch's 404 "Asset
  missing" when it does not; any other read failure still raises.
- **A captcha solved on a refused vote no longer has to be solved again.**
  `/api/vote` and `/api/kvote` saved a session's captcha verification in the
  same transaction as the vote, so a request refused after the gate passed
  (an unknown, foreign or already-voted ballot) rolled it back. The token is
  single-use and already spent, so after a restart or on another machine the
  voter was locked out. The verification is now committed as soon as the gate
  passes.
- **The calibration ballot reads a fixed number of rows however large the
  set.** It looked up each pair's criterion, task and two outputs, and re-ran
  the session's voted-pairs query, once per pair. They are now read in bulk
  up front.
- **A withheld output is no longer public at `/assets/`.** With the local
  storage backend, hiding an output stopped `/media/o/{id}` serving it, but the
  `/assets` static mount still served the same bytes (and its LOD companion) at
  the path its `asset_path` names. The mount now answers 404 for a hidden
  output's file unless the request carries the admin cookie, the same rule
  `/media/o` applies.
- **The leaderboard share card stays in step with the board.** Its cache was
  keyed on the vote count alone, so a recompute that rated another model kept
  serving the old card; it now also keys on the rating rows the card is drawn
  from. The card's "models ranked" now counts rated models only, not entrants
  with no game.
- **An exact 3-point trend move reads "flat" wherever it starts.** The board's
  momentum arrow compared a raw float difference with 0.03, so the same move
  read "up" from 0.503 but "flat" from 0.0.
- **The VLM-judge board loads its generators in one query** instead of one
  query per rating row.
- **A failed HF login and a failed kingdom stats strip are now logged.** Both
  were caught and dropped with no log line, so every login (or every page's
  stats strip) could fail without the operator seeing why. The login log line
  carries the failing step and, for a malformed provider response, only its
  shape (type and key names): never the body, which can hold another token or
  the user's email, nor the code, token or client secret.
- **Captcha, `.env` and DB-URL helpers say what went wrong.** A siteverify call
  that fails (network, bad JSON) still refuses the voter but is now logged as a
  warning naming the provider and the error, never the secret or the token. An
  unrecognised `BIO3D_CAPTCHA_PROVIDER` (e.g. `recaptcha`) is a `ValueError`
  naming it, instead of posting the secret to Turnstile and refusing everyone.
  In the repo `.env`, a ` # comment` after a value is no longer part of it
  (`KEY=sk-abc  # rotated` is `sk-abc`; a `#` with no space before it, or
  inside quotes, is kept), and a file that is not UTF-8 (PowerShell's `>`
  writes UTF-16) is a `ValueError` naming the file and the fix. The
  write-target banner now also masks a `?password=` query parameter, which
  SQLAlchemy passes to the driver as the connection password.
- **Dataset exports: dangling votes, timestamps, LOD stamping and the
  release tarball.** The Hugging Face preference table skips a vote whose
  output or generator row is gone, as the boards do, instead of the whole
  build dying with `AttributeError`. Every HF dataset timestamp now names its
  UTC offset (`+00:00`); a naive string read as the consumer's local time. The
  public bundle's LOD stamp refuses a `meta_json` that is not JSON or not a
  JSON object with a `ValueError` naming the output, where it used to write
  `{"lod": true}` over the stored provenance (or raise a bare `TypeError`).
  `build_dataset_release` writes a byte-identical `.tar.gz` for identical
  inputs: the gzip header carries no timestamp or temp-file name, and members
  carry no build-time mtime.
- **Maintenance scripts honour `--help` and report failure in their exit code.**
  `readme_stats.py`, `fetch_benchmarks.py`, `gen_og_image.py` and `render_gt.py`
  never read their arguments, so `--help` (or any flag) ran the job: it
  overwrote `docs/stats/readme.json` or the tracked `og-default.png`, downloaded
  from RCSB, or re-baked every ground-truth GLB. They now print usage for
  `--help` and refuse an unknown flag before touching anything.
  `fetch_benchmarks.py` exited 0 when a download failed, and
  `generate_blender.py` exited 0 when every ingest raised; both now exit 1 when
  any item failed, so a cron job or an `&&` chain sees the failure.
- **Image-to-3D jobs (`app/image3d.py`) no longer submit a paid job twice,
  overrun Tripo's timeout, or fail with a bare Python error on a malformed
  reply.** A fal, Replicate or NVS submit whose reply timed out after the
  request went out was sent again, so the provider could run and bill the job
  twice; a submit is now resent only when the connection was never made.
  Tripo's `timeout_s` counted only its own sleeps, so slow polls overran it
  many times over and `poll_interval_s=0` never timed out; it is now a
  wall-clock budget like the other providers'. A null job status (fal,
  Replicate, NVS) reads as "not finished" instead of raising
  `AttributeError`, a Tripo success envelope without `data` is an
  `Image3DError` instead of a `KeyError`, and an NVS contact sheet that is
  not an image, or too small to cut into its grid, is an `Image3DError`
  naming the model instead of a PIL error.
- **`BIO3D_*` settings are read the same way for every variable of a kind, and a value config
  cannot use stops boot naming its variable.** `BIO3D_COOKIE_SECURE=on` turned Secure cookies
  OFF, even on a public deploy where they default on; an unrecognised spelling of any switch now
  leaves its default in place. `BIO3D_REQUIRE_CAPTCHA`, `BIO3D_TRUST_FORWARDED_FOR`,
  `BIO3D_BEHIND_CLOUDFLARE` and `BIO3D_TRUST_FLY_CLIENT_IP` ignore surrounding whitespace, as
  the other switches already did, so `"true\n"` no longer leaves the captcha off. An unknown
  `BIO3D_CAPTCHA_PROVIDER` (which used to become Turnstile and reject every vote) or
  `BIO3D_STORAGE_BACKEND` (`r2` used to mean local disk) is refused at boot, and a malformed
  number now says which of the 18 numeric variables held it. A blank `BIO3D_DATA_DIR` or
  `BIO3D_DB_PATH` means unset instead of the working directory.
- **The release bundle import (`scripts/import_public.py`) no longer keeps a
  changed blob, breaks on an older SQLite target, or trips on task reference
  assets.** A stored object the same size as the bundle's copy counted as
  identical, so a re-published gallery manifest naming `2.jpg` instead of
  `1.jpg` was skipped and the old one kept serving; a size match is now
  confirmed by reading the stored copy back. The target schema was built with
  `create_all`, which adds tables but not columns, so a SQLite preview DB from
  before `generator.paradigm` failed with "no such column"; it now goes
  through `ensure_schema` like every other entry point. A task whose
  `reference_asset_id` names one of its own outputs (a cycle:
  task → model_output → task) was inserted before that output, so an
  FK-enforcing target refused the bundle; the column is now written once the
  rows it names exist.
- **`scripts/judge_vlm.py --batch` no longer sends a batch twice, and names
  the requests that failed.** `submit_batch` retried `batches.create()` on a
  timeout or dropped connection like the read-only poll, so a create the
  server had already accepted was sent again and billed twice. The create is
  now re-sent only after an error that proves no batch was made (a 5xx); a
  timeout or connection error is raised for the operator to check the
  console. An errored, canceled, expired or missing batch result was counted
  without a word; each is now reported on stderr with its `custom_id` and, for
  an errored one, the API's error type and message.
- **Programmatic ingest (`POST /api/outputs`, `ingest.register_output`) keeps
  its dedup and its edge cases.** A `meta` object carrying a `sha256` key
  replaced the computed digest, so re-posting identical bytes stored them
  again; the server's `sha256`, `ingested` flag and geometry stats now win
  over `meta`, as they already did for `/api/submit`. A `task_id` the id
  column cannot hold (past 64 bits on SQLite, past 32 bits on Postgres, where
  the column is a plain `INTEGER`) was a 500; it is now the 400 for an unknown
  task, answered without a query. A MOL/SDF
  whose title line held a vertical tab, form feed, `U+0085`, `U+2028` or
  `U+2029` was rejected as having no counts line, and in a PDB the same
  characters could start a phantom `ATOM` record; only `\n`, `\r\n` and `\r`
  now split lines, as in 3Dmol.js. From Python, a rejected asset no longer
  leaves a new or renamed generator in the session, and a `meta` that JSON
  cannot encode fails before the upload is written to storage.
- **Organ-fidelity rescoring keeps promoted scores and no longer stops on one bad card.**
  On the public instance, where scoring is off, `/admin/rescore` stored "scoring disabled"
  as every structure-known output's error, so it overwrote every promoted organ-fidelity
  score with an error and an empty fidelity. It now leaves them alone and says in the
  `organ` tally (`disabled`) that scoring is off. On a scoring instance, a
  `/score_structure` answer whose `botanical_fidelity` was a word or a list, or whose
  `n_attributes` did not fit the column (past 2^31 on Postgres), or whose species, or a
  structure sidecar's, was longer than the 64-character slug column, made the database write
  fail and stopped the rescore (a 500) for every output after it. List-shaped `attributes`
  were stored and then broke the `/benchmark` page. These answers, and fidelities outside
  [0, 1] (which used to be shown), are now recorded as that one output's error. An error
  row no longer keeps the fidelity of an earlier run, which the difficulty scorecard went on
  counting.
- **An image-to-3D API key with a trailing newline was printed in full.** A
  key that no HTTP header can carry (a trailing newline, space or CR, a
  control character, non-ASCII) made h11 raise "Illegal header value" with
  the whole `Authorization` value, key included. The fal and Replicate paths
  retried that for 30 s first, and the generation scripts print every
  provider failure. `app/image3d.py` now refuses such a key before any
  request, and its message names no key. A key that went out before, such as
  one with a leading space, still goes out unchanged.
- **Reference photos went to image-to-3D providers on their side.** The
  downscale re-encodes to a JPEG without EXIF and did not apply the EXIF
  orientation first, so a portrait phone photo reached the provider rotated
  and was fitted to `max_dim` on the wrong sides. The orientation is now
  applied to the pixels before the resize.
- **Each image-to-3D job left an HTTP client open.** `generate_tripo`,
  `generate_fal`, `generate_replicate` and `generate_nvs` built a transport
  per job when none was passed and never closed it, so its pooled sockets
  stayed open until garbage collection, one pool per provider per task in a
  batch. The transport they build is now closed when the job ends, whether
  it succeeds or fails. A client the caller passes in is still the caller's to close.
- **A finished fal job without a `response_url` ended in `KeyError`.** It
  now raises `Image3DError`, as a missing `status_url` already did.
- **The /benchmark Spearman is Spearman.** The vote↔metric agreement ranked
  methods by chamfer across every scored method but correlated only those with
  votes, so a vote-less method between voted ones left a gap in the ranks and
  bent the coefficient (0.982 for two orders that agree exactly); tied BT
  scores were broken by row order, so an all-tied vote board read +1.0 or
  -1.0 depending on storage order. It now ranks the correlated methods among
  themselves with ties at their average rank (no signal when every vote ties),
  which matches `scipy.stats.spearmanr`.
- **A scorer card value no column can hold is that output's error.** An
  infinite chamfer was stored as scored and then made `/api/benchmark` a 500;
  a NaN one was stored as scored with no chamfer; an object, a list, a
  non-integral count, a count past Postgres' 4-byte `INTEGER` or a string
  wider than its column raised from the write and stopped `/admin/rescore` at
  that output, and an object given as the metric name was pinned as the
  scorer version by its repr. Each now stores the output as
  `error` naming the field, leaves the row's last good values in place, and the
  batch goes on.
- **Whole-value regexes end in `\Z`, not `$`.** Without MULTILINE, `$` also
  matches before a trailing newline. The study cohort label pattern
  (`app/study.py`) and the Batch API `custom_id` grammar in
  `tests/test_judge_vlm_properties.py` now end in `\Z`. No input changes
  outcome: `campaign_label` strips the label before matching, so a trailing
  newline never reached the pattern.

- **`author_morphology_rubrics.py --commit` could leave the study DB half
  loaded.** The trait gate the database write applies (`validate_trait`) ran
  only as each taxon was written, after the taxa before it had been
  committed, so one Wikidata value it refuses (a flower colour of "variable",
  say) stopped the load with some taxa on the authored rubric and the rest
  still on the literature one. Every trait is now checked before the first
  write: a refused Wikidata value is dropped from its taxon and named on
  stderr, and an authored trait the gate refuses still stops the run, now
  with nothing written.

- **IndexNow refuses what the API would refuse, one URL at a time.**
  `scripts/submit_indexnow.py` posted a batch whose URL had no scheme or host
  as `host: ""` with `keyLocation: ":///indexnow-key.txt"`, and one sitemap
  entry `urlsplit` cannot parse (an unclosed IPv6 bracket) stopped the run
  with an error naming no URL. Such a URL is now logged by name and left out,
  and the rest of its batch is still submitted. A key outside the documented
  8-128 characters of `[a-zA-Z0-9-]` is refused before the request instead
  of earning a 403 from the API.
- **`scripts/archive/strip_ground_plane.py` runs again, and a re-run no longer
  destroys a backup.** Since the script was archived one directory deeper it
  put `scripts/` on `sys.path` instead of the repo root, so launching it as a
  file failed with `ModuleNotFoundError: app`. A second `--apply` could strip
  a part the first pass kept (once the floor is gone the scene is smaller) and
  copy the already-stripped file over the backup, losing the only original; a
  file whose backup holds different bytes is now reported as
  `skip_backup_exists` and left alone. One unreadable GLB, or one file name the
  console could not print, stopped the whole directory (the latter after that
  file was rewritten); each is now reported for its file, the rest are still
  processed, and the run exits 1 if any file failed.
- **Hugging Face sign-in checks the provider's response before storing it.**
  A username claim that was not a string (a number, list or object) made
  `/auth/callback` a 500; it is now skipped for the next claim. A `null` or
  empty `access_token` was accepted and sent on as `Bearer None`; it is now
  a login error. A subject that was not a string or integer was stringified
  into the account id, so every `"sub": true` was the same account; it is
  now refused. A subject longer than the 64-character `user.hf_id` column
  is refused rather than cut, and a username longer than 128 characters is
  cut to its column, which Postgres enforces and SQLite does not.

- **A GLB colour channel that is not a finite number no longer crashes or
  flips the untextured flag.** `texture_audit.is_geometry_only_glb`, which
  `scripts/flag_untextured.py` uses to keep flat grey blobs out of the Mode-A
  vote pool, raised `OverflowError` on a `baseColorFactor` channel written as
  an integer too large for a float, and answered a `NaN` channel by its
  position (`[NaN, .5, .5]` coloured, `[.5, NaN, .5]` not) and an `Infinity`
  channel as coloured. Such a channel is now read like any other unreadable
  channel: it tints nothing.
- **The dataset's surface-topology columns misread several kinds of mesh.**
  `outputs.jsonl` (`watertight`, `open_edge_fraction`, `boundary_loop_count`,
  `topology_note`) is now measured on each GLB as its nodes place it. Before,
  each mesh was read in its own local frame, so two leaves modelled at the
  origin and placed apart were glued into one closed solid, and a mesh used by
  several nodes counted once. A face whose corners merge to one point (a
  zero-area sliver) no longer reads as a hole, or hides a real one. A tiny hole
  in a mesh of millions of edges no longer rounds to `open_edge_fraction`
  0.0. A hole that touches two other holes at single vertices is one hole,
  not two. A face index past its vertex buffer is recorded as
  `unreadable: face index N out of range for M vertices` instead of aborting
  the whole export. A GLB of only polylines is noted `lines`, not
  `point_cloud`.

- **A few `.env` lines stopped every script from starting, or loaded under the
  wrong name.** `app.config` loads the repo's `.env` at import. A line with no
  name (`=value`) or a NUL byte raised from `os.environ` after the lines above
  it were already set; such a line is now skipped and the rest of the file
  loads. A UTF-8 byte-order mark (Windows editors write one) became part of
  the first variable's name, and `export<TAB>KEY=…` loaded as a variable named
  `export\tKEY`; both now load as `KEY`, and the database guard now sees a
  database variable written either way. A value holding a form feed, NEL,
  U+2028 or another non-newline separator was cut short there; only a newline
  ends a line now. A worktree whose `.git` file holds a relative `gitdir:`
  (`git worktree add --relative-paths`) found the main checkout's `.env`
  relative to the current directory instead of the worktree, and a checkout
  directory whose name is not valid UTF-8 raised `UnicodeDecodeError`.
- **One bad benchmark manifest entry no longer sinks the rest, or leaves rows behind.**
  `load_benchmarks` stopped at the first entry whose file was missing or whose asset did not
  validate. That entry's Task and Generator were already in the session, and
  `python -m app.seed` commits after it prints "benchmark load skipped", so they were kept
  while the seed reported zero benchmarks. Each entry now loads inside its own savepoint. A
  bad entry is rolled back, logged at ERROR and listed in the summary's new `failed` list
  (index, file, error), and the other entries still load. A manifest that is not a JSON list
  still raises. The manifest is now read as bytes, so a UTF-8 BOM or a non-UTF-8 locale no
  longer makes a valid manifest unreadable. An entry that is not an object, or whose
  required fields are not strings, is an `IngestError` naming the entry (a string entry used
  to pass the field check by substring match). An entry `file` that leaves the assets
  directory (`..` or an absolute path elsewhere) is refused instead of being read and
  registered.
- **The dataset release builder refuses bad versions, catches more leaks and
  never leaves half a tarball.** `scripts/build_dataset_release.py` used
  `--version` as a path component without checking it, so `../x` wrote the
  tarball outside the releases directory, `a/b` failed only after the whole
  export had run, and a newline forged the `sha256:` line in `VERSION`; such a
  version is now refused before anything is written. The tarball is written
  under a temporary name and moved into place, so a build that fails while
  archiving leaves no truncated `<version>.tar.gz` (and keeps the previous
  one), and its members no longer carry the builder's login name. The leak
  gate now finds a non-ASCII home directory in JSON that escaped it, scans the
  reference-gallery `manifest.json` files under `assets/`, treats `.NPY` and
  `.JSON` like their lower-case forms, and no longer refuses every release when
  `HOME=/`. `LICENSE`, `DATASHEET.md`, `VERSION` and `preference_records.json`
  are written as UTF-8 under any locale (an ASCII locale crashed on the em
  dash). `--tasks "a, b"` now means tasks `a` and `b` (the space used to drop
  `b` from the release without a word), and an empty `--tasks` or
  `--generators` is a usage error instead of an empty release.
- **The archived calibration-study runner runs, counts failed renders and refuses stale
  sheets.** `scripts/archive/run_calibration_study.py` put `scripts/` rather than the repo
  root on `sys.path`, so running it as documented died with `No module named 'app'`. Its
  render phase counted a failed capture as rendered (`errors=0`), because
  `render_contact_sheets` records a failure instead of raising. Both phases treated any
  existing sheet as cached, so an empty sheet or one older than its rewritten mesh was never
  re-rendered and was sent to the judge; they now use `judge_render.sheet_is_current`, and
  the judge phase fails only that pair.
- **`scripts/ingest_bakeoff.py`: one bad GLB no longer loses the batch.**
  A GLB that was not a mesh (or a `*.glb` entry that could not be read) raised
  out of the loop, so every recon ingested before it in the run was rolled back
  while its blob stayed in storage, a generator row could be created for the
  bad file, and the session was left open. Each file is now its own
  transaction: a bad one is printed as `FAIL <name>: <error>`, only its writes
  are rolled back, the rest are ingested and scored, and the run exits 1. A
  `--bakeoff-dir` holding glob characters (`bake[1]`) is now read literally
  instead of as a pattern that matched a different directory; a missing
  `--bakeoff-dir` is a usage error (exit 2) instead of "ingested 0" plus a
  full rescore; and `--bakeoff-dir .` records the directory's name, not `.`,
  as the outputs' `bakeoff` provenance.
- **The judge capture loaded the wrong mesh, or none, for some GLB paths.**
  `scripts/judge_capture.py` put the GLB's path into the page's URL and HTML
  as it was, so a file name holding `#`, `?`, `%`, a quote or a backslash made
  the page fetch another file under that name's prefix (a different mesh,
  silently) or nothing, and wait out the 120 s load timeout; a path whose `..`
  climbed out of the asset root rendered a file of the same name inside it.
  The path is now percent-encoded per segment, a path outside the root the
  server serves is a `ValueError`, and a missing GLB is a `FileNotFoundError`
  at once, not a timeout. The server answers connections in parallel, so one
  idle connection cannot hold the page. A factory that fails to start the
  browser stops the server and Playwright it had started, and the returned
  `capture_multi` has a `close()` that stops all three.
- **`scripts/archive/verify_viewer_controls.py` passes a working toolbar and
  reports every failure.** A default local boot is the internal instance,
  which gives each slot a third button (the curator's ⚑ flag), and the script
  failed every such run with `expected 2 .viewer-ctl per slot, got A=3 B=3`.
  It now finds the Reset and Fullscreen buttons by their labels and allows
  the flag. A slot without its toolbar used to end the run in a `TypeError`
  traceback before the failure list was printed; each check now reports what
  it could not do and the others still run. The fullscreen checks read the
  page 300 ms after each click, and Chromium's exit can take longer on a slow
  machine, so a working button was reported as broken; they now wait for the
  `fullscreenchange` event (up to 5 s), and the exit is checked only after an
  enter. Importing the module no longer launches a browser.

- **The nightly R2 backup prunes against the whole bucket, and `--dry-run`
  plans the prune the real run makes.** `scripts/backup_to_r2.py` read one
  ListObjectsV2 page (at most 1000 keys, oldest stamps first), so past that
  size the seven-copy floor was counted against the oldest copies and `kept N
  copies` reported part of the bucket; it now reads every page, and a listing
  that claims more pages without a usable token fails instead of looping.
  `--dry-run` planned without the copy it skipped uploading, so at the floor
  it listed one deletion fewer than the real run made. A negative
  `--keep-days` put the cutoff in the future and deleted every copy past the
  floor; it is now a usage error before anything is uploaded or deleted.
- **`publish_hf_dataset.py` no longer calls a public repo private, and a short
  R2 upload names what differed.** The `repo :` line always said `(PRIVATE)`,
  the visibility requested at creation, but an existing repo keeps its own, so
  an upload to the public dataset printed `(PRIVATE)` above `It is PUBLIC`;
  the line now reads the repo's real visibility. `backup_to_r2.py`'s
  size-check failure now names the object key and both byte counts.
- **`scripts/score_semantic.py`: a stopped run left its renderer running, and
  failures were counted but never named.** Each render runs in its own session
  so a wedge can be killed as a group, which also meant the terminal's Ctrl-C
  never reached it: stopping the script left the render and its Chromium
  running with no parent. The group is now killed whenever the wait ends
  without an exit code, not only on the timeout. A chunk's failed outputs are
  now printed to stderr with their errors (`failed: output 12: RuntimeError(...)`);
  before, a run exiting 1 said only `+1 err`. `--limit -N` scored every output
  but the last N; a negative limit is now refused (exit 2). A
  `BIO3D_RENDER_TIMEOUT_S` of 0 or below killed every uncached render as
  wedged at once; it is now refused at start with an error naming the variable.
- **`score_completeness.py` could score a stale contact sheet.** When the
  turntable re-render of an output failed (a capture timeout, say),
  `render_contact_sheets` logged the failure and the script read whatever sheet
  was still on disk: the one cached from the mesh before it was rewritten, which
  is why it was being re-rendered. That output got a completeness verdict for
  the wrong mesh. A failed render is now that output's recorded error, naming
  the render's own exception instead of a `FileNotFoundError`, and the rest of
  the batch is scored as before. A `--tasks` value with a non-integer entry
  (`1,x`) is now a usage error (exit 2) before the database is opened, rather
  than a traceback after it. A value naming no ids (`,` or blanks), which
  scored nothing, is also refused.
- **`scripts/score_structure_batch.py` commits per output and refuses when scoring is off.**
  The batch committed once at the end, so an interrupted run stored nothing (and
  `--only-missing` had nothing to resume from) and the SQLite write lock was held from
  the first output's write through every later scorer call. Each output's row is now
  committed as it is written. With an empty `BIO3D_RECON_SCORER_URL` the run used to
  store an `error` row over every procedural output's existing score; it now exits 2
  before opening the database. `--max` counted outputs whose organ record could not be
  read toward the scorer-call cap, though the scorer was never called for them; it now
  counts scorer calls only, and a negative `--max` is rejected rather than scoring
  nothing. One output whose row cannot be stored is counted under `errors` and the run
  continues.
- **`scripts/ingest_synthetic_plants.py`: one bad GLB no longer loses the run.**
  The first GLB that could not be parsed (or had no geometry, or was blocked
  by a corrupt row) stopped the script with a traceback. The GLBs it had
  already printed as "ingested" were never committed, their blobs stayed in
  storage with no row, and the rest of the directory was never read. Each GLB
  is now committed on its own; one that fails is printed as `FAIL` with its
  reason, the rest are still registered, and the run exits 1 with a
  `FAILED n GLB(s): …` line. A `--dir` holding `[`, `]`, `*` or `?` is now
  read as a path rather than a glob pattern (`run[1]` used to ingest nothing,
  or the files of `run1`). When a generator already carries a different
  paradigm, which it keeps, the run now names it instead of implying that
  `--paradigm` was applied.
- **One bad recon output stopped the input-photo species backfill.**
  `input_verify.scan_and_flag` (run by `scripts/verify_input_subjects.py`)
  raised on the first output whose `meta_json` did not parse or was not a JSON
  object, or whose input photo Pillow could not decode (an HTML error page, a
  truncated or empty file, a decompression bomb). The dry run printed nothing,
  and `--apply` rolled back every flag already recorded in that sweep. Such an
  output is now logged at ERROR, naming it, and left out of the scan. Every
  other output is still classified and flagged. A classifier failure that is
  not about the photo, such as CUDA running out of memory, still stops the
  scan.
- **A taxon listed twice in a species panel was its own runner-up.**
  `input_verify.verify_input_subject` passed a caller's panel to the
  classifier with its duplicates. A claimed taxon listed twice therefore got a
  margin of 0, and any `min_margin` refused a correct, confident match. A
  duplicate also took a second share of the probability mass. Each taxon is
  now classified once.
- **The hero bake can no longer publish a cloud the home page cannot load.**
  `scripts/bake_hero_points.py` wrote each cloud with `json.dumps`'s default
  `allow_nan=True`, so a NaN coordinate became the bare token `NaN` (and
  `normalize` spreads one NaN to every point), which `Response.json()` in
  `hero_points.js` refuses. It also overwrote each committed hero file in
  place, so a write that failed partway left it truncated. A non-finite cloud
  is now refused for that kingdom only (the run exits 1, the other kingdoms
  still bake), each file is replaced atomically from a temp file, and a
  reconstruction skipped as unreadable is named on stderr instead of silently
  passed over for a lower-ranked one.
- **Seeding completeness-scope rubrics no longer writes a task's rubric twice or
  hides a mis-scoped one.** `scripts/seed_completeness_rubrics.py` checked for an
  existing rubric in a session that does not autoflush, so a task id given twice,
  or a second `seed_scope_rubrics` call before the commit, added a second rubric
  row. A rubric of another taxon (one completeness cannot reach, or one naming
  another organism's inventory) was reported as `existing`; it is now listed
  under `existing_other_taxon` as (task, title taxon, rubric taxon) and still left
  untouched. A task id too large for an integer key crashed the whole run; it is
  reported under `missing_task`. A malformed `--tasks` value is a usage error
  (exit 2) raised before the database is opened, where it used to fail with a
  traceback after `init_db()` had run.
- **`scripts/submit_indexnow.py` submits the URLs the sitemap names, and one bad entry no
  longer stops the run.** The sitemap was read with a text match, so a URL containing `&`
  (written as `&amp;` in the XML) was submitted in its escaped form, and a `<loc>` spread over
  several lines or held in a CDATA section was skipped without a message. The sitemap is now
  parsed as XML, and a URL listed twice is submitted once. A `<loc>` that is not an absolute
  http(s) URL, a host whose key file is missing, and a network error on one batch each used to
  end the whole run, usually with nothing submitted. Now that entry, host or batch is reported
  and skipped, the rest is submitted, and the exit status is 1. The key file is checked on the
  host the API will check (each URL's own host, which can differ from `--base-url`). A key file
  that is empty, an HTML page, or not 8–128 characters of `[a-zA-Z0-9-]` is refused with a
  message naming the file; before, the run either crashed with a `ValueError` blaming the
  local env var or got a 403 from the API. `--dry-run` no longer shows `...` after a list of
  five URLs or fewer. A `--base-url` without `http(s)://` is a usage error, not a traceback.

- **Asset storage: keys outside the asset root, unescaped URLs and half-written
  files.** The local backend joined a key onto `ASSET_DIR` without checking it,
  so an absolute key or one with `..` read or wrote outside the asset
  directory; such a key is now refused on save and read, and reads as absent
  to `exists()` and `size()`. `url_for` put the key into the URL unescaped,
  so a file name with `#`, `?` or `%` gave a URL that loaded a different
  file or a 404, on local storage and on a public S3/CDN base URL. A local
  save that failed part way (disk full) left a truncated file at the key that
  then counted as present, and destroyed the version it was replacing; saves
  now write a temp file and rename it into place. A key with no extension
  and no dot anywhere (`json`) was given the content type of its own name.

- **A VLM-judge verdict with a non-string rationale is refused, not stored.**
  `judge.parse_verdict` returned whatever JSON value the `record_verdict` call
  carried as the rationale, so a `true` was stored in `judge_vote.rationale`
  as the text `1`, and a `null` came back as `None` against its
  `tuple[str, str]` contract. A null rationale is now `""` (none given) and any
  other non-string is a `ValueError`, as the trait parser already does;
  `scripts/judge_vlm.py` counts that one vote as an error and keeps the rest of
  the run.
- **The input advisor no longer stops at one unreadable reference photo.**
  `scripts/advise_inputs.py` raised out of the whole run when a subject's
  `reference/<slug>_ref.jpg` was not an image, was truncated, was a directory
  or was a decompression bomb, so no other subject was graded and no report
  was written. That subject now gets an `ERROR` line naming the file and the
  error, every other subject is graded, the report and JSON sidecar are
  written, and the run exits 1. A whitespace-only `ANTHROPIC_API_KEY` now
  gives a heuristics-only run with the usual note instead of a crash, and the
  report is written as UTF-8 whatever the locale (under a non-UTF-8 locale
  the em dash in its title raised and left an empty file).
- **`scripts/generate_lpy.py` cleans up after itself and reports an L-Py
  python it cannot start.** Every run left its `lpy_*` work directory (the
  OBJ and MTL) in the system temp dir, whether it succeeded or failed; it is
  now removed on every path. A `--lpy-python` (or `LPY_ENV_PYTHON`) that
  exists but cannot be run, such as a directory or a file without the exec
  bit, ended in a `PermissionError` traceback; it is now reported as
  `lpy run failed: …` with exit code 1, as a missing one already was.
  `ingest_lpy(limit=…)` refuses a negative limit with a `ValueError`;
  before, `limit=-1` silently dropped the last OBJ.
- **The judge could score a contact sheet that was truncated, stale or missing
  views.** `judge_render.render_contact_sheets` wrote each sheet in place, so a
  write that failed part-way (disk full, a killed render) left a truncated PNG
  that the cache then treated as current. A mesh rewritten while it was being
  captured got a sheet that looked newer than it but showed the old mesh. When
  a re-render of a stale sheet failed, the stale sheet stayed on disk, and the
  judge scripts, which treat an existing sheet as a successful render, scored
  it. Sheets are now written to a temporary file and renamed into place,
  stamped with the mesh's mtime from before capture, and a stale sheet is
  removed when its re-render fails. `tile_contact_sheet` now raises
  `ValueError` when the tiles do not exactly fill the grid or differ in size;
  before, it dropped extra views, left grey cells, or cropped tiles without
  any error.
- **The Helios textured-leaf pass refuses a GLB it would have corrupted.**
  `scripts/helios_glb.force_mask_alpha` rewrote a truncated GLB under a
  header claiming it was whole, re-chunked a glTF 1.0 binary with the 2.0
  layout, and wrote a NaN or infinite `alpha_cutoff` as the non-JSON tokens
  `NaN`/`Infinity`; each is now a `ValueError`, as are short input and
  malformed material JSON (before: `struct.error`, `AttributeError`). An
  invalid cutoff is refused before Blender runs. A Blender binary that exists
  but cannot be executed raises `BlenderUnavailable`, and non-UTF-8 Blender
  stderr no longer hides Blender's error behind a `UnicodeDecodeError`.
- **`verify_input_subjects.py`: its `--i-mean-it` override works, and its sweep can no
  longer pass for clean.** The refusal on a non-test database told the operator to re-run
  with `--i-mean-it`, but argparse did not declare the flag and rejected it, so the intended
  study-DB backfill could not run at all; the same refusal printed the database URL with its
  password. It is now a declared flag and the URL is redacted. `--margin` refuses values no
  classification can meet (`nan`, `inf`, anything above 1), each of which made every visible
  output a "mismatch" and, with `--apply`, a flag. An input photo the storage backend could
  not read was skipped without a word, so a denied bucket reported "0 mismatch(es)"; it
  still skips only its own output, and each one is now listed on stderr.
- **The export's texture downscale no longer whitens 16-bit greyscale
  textures or rewrites truncated GLBs.** `texture_downscale.downscale_glb`
  converted a 16-bit greyscale PNG by clipping each sample at 255, so a
  mid-grey map shipped as near-solid white; it is now scaled to 8 bits. A GLB
  whose buffer views ran past the end of its binary chunk was rewritten with
  the short lengths recorded as the views' own, turning a visibly truncated
  file into a tidy one with broken geometry; such a file is now handed back
  unchanged. A `max_dim` below 1 (which shrank every texture to 1x1) and a
  `quality` outside 0..100 (which reported every texture as skipped) now
  raise ValueError, and a JSON chunk nested too deeply to parse raises
  `MalformedGLB` instead of RecursionError.
- **The D-Gen cross-judge reads a quoted answer.** The A/B prompt asks the
  judge to reply `"A"` or `"B"`, but a reply in that exact form, or one
  wrapped in markdown or brackets (`**B**`, `(B)`), was read as no pick, so
  one such reply made the pair "inconsistent" whatever the judge chose.
  `scripts/run_dgen_ab.py` now reads the letter inside the wrapping.
- **`scripts/source_volumetric.py` hosted a CT dataset as MRI and left its
  generator unclassified.** `--dataset rose-x` without `--modality CT` (and
  `ingest_volumetric(dataset="rose-x")` without `modality=`) hosted the scans as
  `mri:rose-x`, a source no reference-scan or z-up rule names, so they entered
  the perceptual vote pool unrotated. The modality now defaults to the
  dataset's own (`CT` for rose-x, `MRI` for ipk-barley-mri, as before); a
  modality given explicitly is used as given. The source was also assigned to
  the output after `register_output` returned, so the generator was created
  with no paradigm (off-roster, and shown where `capture_scan` references are
  hidden) until a backfill ran; it is now passed in and the generator is
  `capture_scan` from the start. Three smaller faults in the same script: a
  directory whose volumes end in `.NII.GZ` or `.TIF` was reported as holding no
  volumes, though the converter reads them; a gzipped NIfTI was titled
  `... — root_07.nii`; and `--limit -1` hosted every volume but the last
  instead of being refused (it is now a usage error, and `ingest_volumetric`
  raises `ValueError` for a negative limit). One item of the batch that is not
  a path no longer aborts the batch; it is counted as an error.

- **The Blender procedural tomato is tagged `procedural_expert` at ingest.**
  `scripts/generate_blender.py` set `procedural:blender` on the output after
  registering it, so the `blender` generator was created with no paradigm and
  escaped `APP_HIDDEN_PARADIGMS` until `backfill_paradigms` ran. The source is
  now passed to `register_output`, and the next run heals an existing untagged
  row. The same script also ingests every seed it asked Blender for (`-n 12`
  used to run Blender twelve times and host ten), names a seed whose Blender
  run exited 0 without writing a GLB, removes its temporary directory, records
  a `None` path as one error instead of aborting the batch, and refuses a
  negative `limit` instead of dropping the last paths.
- **`scripts/render_thumbnails.py` loads every asset path, survives one
  storage error and refuses a negative `--limit`.** The asset path was spliced
  unencoded into the injected `<model-viewer>` markup, so a `#` or `?` in it
  ended the URL early (404, then a blank "captured anyway" thumbnail), a `"`
  added attributes to the element, and a literal `%25` fetched another file.
  It is now percent-encoded and set as an attribute value. A storage error
  while checking one output's existing thumbnail (an S3 403 or 5xx) aborted
  the whole run before anything rendered; it is now that output's error and
  the batch goes on. `--limit -1` rendered every output but the last and
  reported success; a negative limit is now a usage error.
- **The Python client no longer registers an output whose `meta` holds NaN or
  Infinity.** `Taxon3DClient.register_output` serialized `meta` with Python's
  default `json.dumps`, which writes those floats as bare `NaN`/`Infinity`,
  text that is not JSON. `POST /api/outputs` stored the output and then
  answered 500, and every later registration of the same asset (a dedup hit,
  which echoes the stored `meta`) answered 500 too. The client now raises
  `ValueError` before it uploads anything, as its JSON calls already did.
- **`scripts/purge_orphan_judge_votes.py --apply` failed on large orphan
  sets.** It deleted by `id IN (<every orphan id>)`, so more orphans than the
  driver's bind-parameter limit (32,766 on SQLite, 65,535 on Postgres via
  psycopg) raised `too many SQL variables` and nothing was purged. It now
  deletes with one statement on the orphan predicate, and `deleted` reports
  the rows the delete removed rather than the number found beforehand.
- **One non-finite score took down the whole fidelity board.** The scorer's
  card is read with `resp.json()`, which accepts a bare `NaN` or `Infinity`,
  and Postgres stores a float NaN as NaN. One such F-score, trait accuracy or
  completeness score made its paradigm's mean NaN, and `/api/fidelity.json`
  answered 500 for every taxon. The value is now left out of that axis (its
  coverage `n` does not count it), logged at ERROR naming the output, and the
  rest of the board renders.
- **Fidelity-board ties depended on database row order.** A paradigm's best
  model was the first top-scoring output in the order the completeness table
  happened to return, and paradigms tied on % complete and mean score kept that
  order, so a rescore could change either with the same scores. A tie now goes
  to the lowest output id, and tied paradigms are listed by name.
- **A failed demo-asset write no longer destroys the asset it was replacing.**
  `assets_gen.build_asset` and `build_degenerate` (used by `app.seed` and
  `scripts/reseed_gold.py`) let trimesh open the destination for writing,
  which truncates it first, so a write that failed part-way (a full disk, a
  file-size quota) left a truncated GLB where the previous good asset was, and
  a server reading `ASSET_DIR` during a reseed could serve a half-written one.
  The bytes now go to a temporary file in the same directory that replaces the
  destination only once complete. `build_asset` also wrote a GLB from OS
  entropy before refusing a `None` seed (and from a seed sequence before
  refusing a list) with `TypeError`; the seed is now checked before anything is
  written.
- **Text→3D generators no longer land on the Image→3D board.** A new
  generator is classified from its slug when the caller sets the output's
  source after `register_output`, which `scripts/generate_api_text.py` does.
  The slug keywords read `hunyuan`, `tripo` and `meshy` as Image→3D, so
  `fal:hunyuan3d-v3-text`, `fal:meshy-v6-text`, both Tripo text slugs and
  `replicate:hunyuan3d-3.1-text` were tagged `image_recon`, and the two Rodin
  text slugs were left unclassified. A slug ending in `-text` (the
  `TEXT_PROVIDERS` naming convention) is now `text_native`. An explicit source
  prefix still takes precedence. Existing rows keep their tag until
  `scripts/backfill_paradigms.py --commit` is run.
- **The multi-view recon's view cache could mix two NVS runs, or crash on a
  stray file.** `scripts/generate_multiview_recon.py` rewrote
  `view_0..view_<n-1>.png` over the old cache and left any higher-numbered
  view, so a `--refresh` that got fewer views, or a write that failed partway,
  left a cache the next run fed to the paid reconstruction as one set. The
  cache is now staged and swapped whole: a failed write keeps the old cache
  and leaves no temp file. Any `view_*.png` that is not `view_<digits>.png`
  (`view_final.png` crashed the read; `view_1_0.png` was read as view 10) is
  no longer read as a view. A subject whose task is not in the database now
  fails before the Replicate NVS call is paid for, the recon report counts
  the providers skipped for a missing key (it always said 0), and one
  subject's failure is printed against that subject while the others still
  run, with exit status 1.

- **The Blender tomato generator gave a negative seed its positive twin's
  plant, and could name a file it never wrote.** `random.seed` ignores an
  integer's sign, so `blender/gen_tomato.py -- out.glb -3` exported a GLB
  byte-identical to seed `3`. A negative seed now builds its own plant;
  every seed of 0 and up builds exactly the plant it did before. When the
  output path did not end in `.glb` (`-- plant 1`, `-- plant.gltf 1`),
  Blender's exporter wrote `plant.glb` but the script printed
  `EXPORTED plant`; the line now names the file on disk. Where the file is
  written is unchanged.
- **`scripts/prune_study_snapshots.py` could delete the only copy of a vote.**
  It built its SQLite URI from the raw path, so a `%`, `#` or `?` in a name
  made it read a different file (or create a stray empty one) and then delete
  the file it had not read; with no live DB in `--study-dir` it created an
  empty `arena-study.db`. It read the live DB without its WAL, so a vote a
  destructive step had just deleted still counted as held and the `PRE-`
  snapshot holding it was removed. It ignored a non-empty rollback journal
  (a `cp` taken mid-transaction), and it recognised the live DB by name, so
  the file behind a symlinked `arena-study.db` could be pruned as a
  snapshot. All four now protect the snapshot or refuse. One file it cannot
  stat or delete is reported as `FAILED` and the run goes on, exiting 1,
  where it used to abort the run and lose the report of what it had already
  deleted.
- **A taxon listed twice in a species panel was its own runner-up.**
  `species_id.classify_species` sent each copy to the softmax, so the
  duplicated taxon's probability was split between them and its margin was 0:
  a photo the model read as the claimed taxon by 3:1 came back with prob 0.43
  and failed `species_matches` for any `min_margin` above 0. A taxon is now
  classified once, and `zero_shot` scores a repeated label once, so its values
  sum to 1. Two different taxa that the template renders as the same prompt
  (a template with no `{}`) used to tie and rank in panel order, which passed
  the claim whenever it came first; they now raise a `ValueError` naming both,
  as does an empty panel, before the model runs.
- **`scripts/run_dgen.py` checks each taxon's rubric before paying for it.**
  A rubric whose `traits_json` did not parse stopped the whole run; one that
  parsed but was mis-shaped (not a list, a trait without a string `key`,
  `trait_class` or `expected`) spent every round on LLM and Blender calls
  that were then all recorded as `render_error`, and a resume counted the
  taxon as done; a duplicate trait key, or a rubric whose `task_id` named no
  task, crashed the run at promotion after the paid rounds. Each is now
  named on stderr before any call for that taxon, the other taxa still run,
  and the run exits 1. `--run-id` refuses to resume a run under a different
  `--model` (its rounds were attributed to the run's model but promoted
  under the new one), and `--max-rounds` below 1 is a usage error instead of
  a run that did nothing.
- **One NaN point no longer loses a whole point cloud.** A scan or GT cloud
  with a NaN or infinite point (or a coordinate past float32's range) was
  written to a GLB whose position bounds read `NaN` or `Infinity`, which is
  not JSON, so the viewer could not load any of the cloud; with
  `up_axis="z"` it also turned one coordinate of every point into NaN. Those
  points are now dropped with their colours and counted in a warning, and the
  rest of the cloud is written; a cloud with no finite point is refused.
- **`scripts/generate_infinigen.py` hosts every asset it generates.** `-n` above
  10 generated that many plants and then silently ingested only the first 10,
  because `main()` left `ingest_infinigen` at its default cap; it now ingests
  every OBJ the run produced. One non-path entry in `ingest_infinigen`'s list
  aborted the whole batch with a TypeError; it is now an `errors` entry for
  that item. A negative `limit` dropped the last assets instead of capping and
  is now a ValueError. An `--env-python` that exists but cannot be executed
  crashed with a traceback; it now exits 1 with the "is the infinigen env
  installed?" hint. The temporary generation directory is removed after a
  completed ingest; when generation or ingest fails it is kept and its path
  is printed.
- **Moderating a community submission acts once, and approval no longer
  renames an existing generator.** Approve and reject each checked that the
  submission was still `pending` and wrote afterwards, so two moderators (or
  a double-click) acting at the same moment could both succeed. Two approvals
  then made two arena outputs from one upload. An approval plus a rejection
  left the submission marked `rejected` while its output was in the arena.
  The second action is now refused with "Submission already …". Approving a
  submission whose generator slug already existed also overwrote that
  generator's display name with the name the submitter typed. The submitted
  name is now used only when the approval creates the generator. A
  submission whose reserved slot had lapsed no longer leaves its upload
  orphaned in storage: the slot is checked before anything is written.
- **Volume ingest no longer hosts a mesh made from something that is not a scan.**
  `volume_convert` read a single 2-D colour `.tif` (a photo or preview image,
  shape rows × columns × 3) as a three-slice volume and turned it into a mesh;
  it is now refused, as colour slices in a directory already were. A NIfTI
  whose header gives a NaN or infinite voxel size came back as a GLB with NaN
  or Infinity in its JSON chunk, which no viewer can parse; it is now refused.
  A volume with NaN voxels is refused for those voxels instead of as
  "threshold … outside volume range", and a sub-directory named like a slice
  (`thumbnails.tif`) no longer makes a directory of slices unreadable. Each is
  a `VolumeConvertError`, so `scripts/source_volumetric.py` skips that volume
  and hosts the rest of the batch.
- **One failed write turned the rest of an agentic batch into errors.**
  `scripts/generate_agentic.py` runs every (model, taxon) pair on one
  database session and counts a pair that raises as an error. A pair that
  failed while writing its row (a stale task id under `foreign_keys=ON`, a
  lock timeout) left that session needing a rollback, so every later pair
  raised `PendingRollbackError` and was counted as an error without being
  generated. The batch now rolls back the failed pair and goes on.
- **Two input-advisor runs started together no longer crash each other.**
  `scripts/advise_inputs.py` seeds `plant_morphology` on every run, and the
  seed read each subject and then inserted it if missing, so when a second
  run committed the same subject in between, the first died on the
  `subject_slug` UNIQUE constraint and lost every row it had added. Each
  insert now runs in its own SAVEPOINT; a subject another run created first
  is re-read and reconciled like an existing row (notes kept, form set to the
  seed and counted only if it differed).
- **`scripts/archive/strip_default_cube.py` deletes only the startup cube.**
  It measured each `Cube`/`Cube.NNN` mesh in its own local frame, so a cube
  primitive a model had moved or scaled with its object transform (a pot, a
  soil slab) was taken for the startup cube and deleted; it now measures every
  instance where the scene places it. A GLB holding a point cloud crashed it,
  and one unreadable or unverifiable file stopped the whole run: that file is
  now reported on stderr and left as it was, the rest are processed, and the
  exit status is 1. A failed rewrite no longer leaves a `.glb.tmp` behind, and
  an existing backup holding a different file is no longer overwritten.
- **One unreadable Objaverse row stopped the whole license backfill.**
  `scripts/backfill_licenses.py` read each Objaverse row's `meta_json` with
  `json.loads(...).get(...)`, so one row whose meta was not valid JSON, was
  not a JSON object, or held an `objaverse_uid` that was not a string, ended
  the run with a traceback and no row was relabelled. That row is now logged
  at ERROR naming it, counted as `objaverse_unreadable_meta` in the
  disposition, and its license is left as it is, like a uid that does not
  resolve. Every other row is still relabelled. The same script also
  reported an installed `objaverse` package that failed to import (for
  example, one of its own dependencies missing) as "not installed". Only a
  missing `objaverse` gets that hint now; any other import error is raised
  unchanged.
- **`scripts/source_scans.py`: a scan name that is not UTF-8 ended the whole
  import, and some scan files were never found.** A dataset unpacked on Linux
  can keep file names that are not valid UTF-8. The line naming such a file's
  error or skip was printed from inside the handler meant to keep one bad
  file from stopping the run, so on a UTF-8 console it raised there and ended
  the import; with `--render points` the file was also refused by the
  database. Such names are now stored and printed with a visible `\udcXX`
  escape. File discovery was case-sensitive: `scan.PLY` or
  `plant.OBJ` was left out without a word, and a directory named `plant.obj`
  was handed to the converter as a file; extensions now match in any case and
  only files are taken. A file name longer than 200 characters is cut to fit
  `model_output.title` (Postgres refused the row; the full name stays in the
  output's `scan_id`). `--limit` and `--max-faces` now refuse a negative
  value: `--limit -1` silently left out the last file, and `--max-faces -5`
  made every mesh fail its decimation.
- **Reference-photo provenance gate: malformed records and rows.** A sidecar
  whose `author`, `attribution`, `title` or `subject` was `null` (or a list,
  object or boolean) cleared its photo, because `str(None)` is not blank; those
  fields must now be text. A `license` that was not a string raised
  `AttributeError` out of the whole listing, and a sidecar that could not be
  read (dangling symlink, directory) raised `OSError`; the input-photo ballot
  only handles the gate's own error, so either one 500'd every ballot of an
  exempt task. A non-string license now clears nothing and the other records
  are still read; an unreadable record raises `ReferenceProvenanceError` naming
  it. The redistribution gates parsed every output's `meta_json` before asking
  whether it was a recon, so one third-party mesh with a corrupt meta bag
  aborted the export with a raw `JSONDecodeError`; non-recon rows are no longer
  read, and a recon whose meta is not a JSON object is refused with an error
  naming the output. The prompt/photo life-stage check matched substrings, so
  "immature" counted as "mature" (an immature tree corroborated a prompt calling
  it mature); it now matches whole words.
- **`scripts/commission_arena.py` refuses arguments that billed calls for
  nothing.** `--timeout 0` (or negative) made every sandboxed run time out
  before Blender started, so each cell billed its unaided and repair calls and
  was recorded as the model timing out; it is now refused at the parser, as
  are a negative `--max` or `--max-repairs`. A model named twice in `--roster`
  is now one contestant: the plan counted its cells twice, and a cell whose
  first call failed to dispatch was billed again in the same run.
  `--rerun-failed-of P` with `--protocol P` (the default `repair`) skipped
  every cell it selected and exited 0; it is now an error asking for a fresh
  `--protocol`.
- **A scope reply whose `is_plant` is not a boolean is refused, not guessed.**
  The scope pass read the classifier's `is_plant` by truthiness, so the string
  `"false"` stored a junk model as a plant (its traits were scored) and a
  `null` stored a plant as junk (every trait on it was dropped), and
  `scripts/scope_judge.py` never asked about that model again. Such a reply is
  now an error for that one output, which the next run retries; the rest of
  the batch is written as before.
- **`scripts/generate_helios.py` ingests every plant it generates.** `-n 12`
  ran the Helios binary twelve times but hosted only the first ten, because
  `ingest_helios` kept its default limit of 10. A relative `--bin tomato_gen`
  passed the existence check against the working directory and was then looked
  up on `PATH`, so every seed failed or a different binary ran; the checked
  file is now the one run. A binary that cannot be executed (not executable,
  wrong architecture) is a per-seed failure instead of a traceback. The OBJ
  scratch directory is removed on every exit path instead of being left in the
  temp dir. A negative `--max-faces` is refused before anything is generated,
  rather than failing every plant afterwards. In `ingest_helios`, one item
  that is not a path is counted as that item's error instead of aborting the
  batch, and a negative `limit` raises instead of dropping the last items.
- **A D-Gen run could not promote its best round when the trait judge named
  a trait twice.** `traits.parse_traits` returned every row of the judge's
  reply, so a repeated trait was counted twice in that round's fidelity, and
  `dgen.ingest_best` inserted both rows and failed on the one-verdict-per-trait
  constraint after every paid round had run. The parser now keeps the first
  row for each trait, which is the row the trait-judge batch already stored.
- **A rubric trait naming another taxon could pass the judgeability screen.**
  `traits.judgeable_reason` allows an off-taxon word (such as "arabidopsis") on
  that taxon's own rubric, but it checked only the first such word. So an
  Arabidopsis trait that also said "as in commelina" was accepted. Every match
  is now checked.
- **The scope pass no longer classifies an out-of-date contact sheet.**
  `scripts/scope_judge.py` asked the renderer for a fresh sheet and then
  read whatever file was on disk. When a mesh had changed since its sheet
  was drawn and the re-render failed, the old picture was sent to the VLM
  and its scope row stored, and the resumable pass never revisits a stored
  row. A failed render is now that output's error, named with the render's
  own message, and the rest of the batch goes on.
- **`scripts/add_reference_photo.py` writes a photo and its record whole or not at all.**
  With several destinations it checked each one only as it reached it, so a
  clash in the second refused after the first was already written, and a
  destination named twice refused itself after writing. It now checks every
  destination first, writes a repeated one once, and a failure part-way takes
  back what it wrote. Without `--force` a photo or record that appears after the
  check is refused instead of overwritten. A taxon that is empty, has edge
  whitespace or holds a path separator is refused (it wrote outside the
  reference folder, or a record that cleared a different file name than the
  photo). A missing `--image` is refused before any folder is made, and
  `--force` with `--image` pointing at the photo already ingested rewrites the
  record instead of failing with `SameFileError`.
- **The wave report missed a top voter just over the 20% threshold.**
  `scripts/analyse_wave.py` compared the pre-registered 20% dominance
  threshold against `top_voter_share` after rounding it to three places, so a
  voter holding 81 of 404 ballots (20.05%) rounded to 0.200 and the report
  printed no warning. The threshold is now judged on the unrounded share and
  carried in a new `top_voter_above_threshold` field of `analyse()`'s result;
  `top_voter_share` itself is unchanged.

- **The D-Gen cross-judge A/B (`scripts/run_dgen_ab.py`) reports what it judged.**
  `--run-id 0` judged every run, and any `--run-id` with no row wrote an
  empty report over the results doc; both now exit 2 having judged and
  written nothing. A judge that returned an empty reply was counted as an
  `inconsistent` verdict inside the A/B denominator; it is now an error row,
  excluded like any other failed judge call. The report is written as UTF-8,
  so an ASCII locale no longer crashes the write after every judge call has
  been paid for. An unset or blank `OPENROUTER_API_KEY` is a usage error
  before any work. `--backfill-from-tmp` now finds round-0 GLBs under an
  asset dir whose path holds `[`, `*` or `?`, and a copy that fails part-way
  no longer leaves a truncated baseline that later runs treat as real.
- **`generate_demeter.py` no longer files plants under the wrong subject or
  drops samples.** An unsupported `--species` (Demeter also ships tobacco)
  was attached to the Zea mays subject; it is now refused before any GPU
  run. More than ten `--samples` were all generated but only the first ten
  ingested; every generated sample is now ingested, and a sample named twice
  is generated once. The Demeter generator is created with its
  `procedural_expert` paradigm (it was left blank), a mesh with no faces is
  skipped instead of counted as an error, an interpreter that cannot be
  launched fails only its sample, and the temporary OBJ directory is removed.
- **The completeness validation misread two kinds of human note.**
  `scripts/validate_completeness.py` derives its human ground truth by finding
  keywords in the calibration notes. Two cases went wrong. First, a keyword was
  also found inside a longer "-less" word, so "just leafless sticks" (bare
  stems) was labelled an isolated organ instead of a partial organism, and
  "junk / fruitless" was labelled an isolated organ instead of a fragment.
  Second, a note whose words were separated by a doubled space, a line break or
  a non-breaking space matched nothing, so that output was dropped from the
  evaluation set. Now a keyword followed by "less" is not matched, and any run
  of whitespace is read as a single space.
- **AgriGen generation kept every plant asked for, and stated its paradigm.**
  `scripts/generate_agrigen.py -n N` ingested at most 10 of the N plants it
  generated, without saying so. It set `procedural:agrigen` on the output after
  registering it, so the generator was created with a blank paradigm and shown
  as an unclassified method; the source now goes to `register_output`, which
  also fills in a blank paradigm on an existing `agrigen` row. A venv
  interpreter that exists but cannot be executed now fails that one seed
  instead of the run, and a seed that exits 0 without writing a GLB is named.
  The temporary GLB directory is removed after the run.
- **`publish_hf_dataset.py` missed the stored write token when `HF_HOME` was
  set.** It read only `~/.cache/huggingface/token`, but `hf auth login` writes
  to `$HF_TOKEN_PATH`, `$HF_HOME/token` or `$XDG_CACHE_HOME/huggingface/token`
  when those are set, so on such a machine a read-scoped `$HF_TOKEN` was used
  instead and the publish was refused as "not 'write'". The stored token is
  now looked up where `huggingface_hub` puts it. The pre-upload tree check
  also refuses, with its own error naming `manifest.json`, a manifest that is
  not UTF-8 JSON, not an object, or whose `counts.meshes` is not a
  non-negative integer (a string `"2"` failed as "manifest says 2, tree holds
  2", and `true` passed for one mesh), and no longer accepts a directory in
  place of a required file or a `meshes/*.glb`.

- **The Objaverse pull loses no objects silently.** `scripts/source_objaverse.py`
  had several problems. It stored an object's bytes and then failed on an
  annotation whose `user` was null, which dropped the object and left its
  upload with no row. One malformed annotation (not an object, or a name or
  license that is not text) stopped the whole batch. Objects that failed
  showed up only in the printed log, so the report's counts did not add up to
  the uids pulled. A uid listed under two LVIS categories was counted, and
  scored, twice, and used up two places of `--limit`. A negative `--limit`
  pulled every uid except the last ones. Now the provenance is read before
  anything is stored, and each bad record counts as `failed` without stopping
  the others. The report gains a `failed` count, so every distinct uid is
  counted exactly once. Repeated uids are dropped before the limit is applied,
  and `--limit` must be at least 1.
- **The input grader read a 16-bit greyscale photo as a plain white background.**
  Pillow's RGB conversion clips 16-bit samples at 255, so every level above
  that read as white, and a busy background in a 16-bit greyscale PNG or TIFF
  passed the background check and graded `good`. Those photos are now scaled
  onto the 8-bit range before the corners are measured. The corner spread is
  also measured in float64: in float32 a flat background on a large photo read
  above 0 (0.02 at 48 MP, against the 0.12 threshold). Only the four corner
  regions are converted to float now; the whole frame as float32 was 12 bytes
  a pixel.
- **`scripts/reproduce_board.py` rebuilds the board by the site's rules again.**
  It fitted votes between two outputs of the same generator, which the site
  drops and the public `preferences.jsonl` still ships: a generator whose
  only votes were against itself topped the rebuilt board at about 41,000
  and pushed every other score to about -19,000. Those votes are now
  dropped. The file is read as UTF-8 whatever the locale (a non-ASCII task
  title crashed the load under `LC_ALL=C`; under cp1252 a non-ASCII slug was
  mangled). `--hub` writes the download to a temporary file and swaps it in
  when complete, so a dropped connection no longer leaves an empty
  `preferences.hub.jsonl`, or truncates the previous one.
- **Draco compression no longer leaves its partial output in the public bundle, and can no
  longer delete an original mesh.** `mesh_compress.compress_glb` removed its output only when
  the model changed or did not shrink. When `gltf-transform` failed, timed out or wrote a file
  that is not a binary GLB, the partial `<asset>.tmpdraco.glb` stayed in the export directory.
  It is now removed on every failure. A stale file already at the output path is cleared first,
  so it can no longer pass as this run's output. An output path that names the source (directly,
  through a symlink or as a hard link) is refused before the tool runs; before this, a refusal
  then deleted the original. `glb_json` now raises `MalformedGLB` (a `ValueError`), not a bare
  `RecursionError`, on a deeply nested JSON chunk. `toolchain_ready` now also requires Node >=
  20, the version the CLI needs, so the real-toolchain test skips under Node 18 instead of
  failing with a `SyntaxError`.
- **The A′ voter-SD script reads Bradley–Terry strengths on the right scale,
  and its upper bound no longer reports the edge of its search as a bound.**
  `scripts/paper/aprime_voter_sd.py` turned the leave-one-voter-out strengths
  into predictions with `sigmoid(s_a - s_b)`, but `_fit_strengths` returns
  multiplicative strengths, so the Bradley–Terry probability is
  `s_a / (s_a + s_b)`; a 10:1 strength ratio (91%) was read as a coin flip
  (52%). The point estimate and upper bound in `docs/paper/aprime-power.md`
  came from the old formula and need a re-run against the wave-2 database.
  `upper_bound_sd` returned the grid's largest value when that value was not
  ruled out (a "95% upper bound" of 3.0, or of 0.2 on a short grid, below a
  point estimate of 0.9), returned 0.0 when the whole grid was ruled out or
  empty, and kept the last passing value rather than the largest on an
  unsorted grid; it now returns the largest ruled-in value strictly inside the
  grid and raises `ValueError` otherwise. `--reps 0` was a `ZeroDivisionError`;
  `reps < 1`, an `alpha` outside (0, 1), and NaN or out-of-range `p`/`y` (which
  came out as a NaN SD, or were silently clipped) are now `ValueError`s naming
  the bad value.
- **Public export: gold attention-check rows are gated on every claim to their
  bytes.** A gold "good" row reuses a real output's GLB. When several non-gold
  outputs shared that path, the posture filter used whichever one the database
  returned first, so a commercial, non-commercial or hard-excluded asset could
  ship through its gold copy if a permissive row came first. Every one of them
  must now pass. A gold copy of a deny-listed or app-hidden generator's output
  (Helios, retrieval, procedural_expert, …) is now left out of the include set.
  Before, only the gold row's own calibration generator was checked. A misspelt
  `posture` passed to the posture filters is now refused even when the
  candidate set is empty or entirely gated. Before, it was refused only when an
  output reached the posture check, so with nothing left to check an export
  could run under no posture at all.
- **One unjudgeable literature trait no longer stops a taxon's rubric build.**
  `scripts/build_trait_rubrics.py` validates every trait and raised on the
  first one that is not visually judgeable, so a single extraction such as
  "unknown", "larger in shade" or a key naming Arabidopsis lost the taxon
  every trait the same call had quoted correctly and stopped the run. The
  literature tier now drops such a trait (logged at WARNING with its key,
  citation and reason) before de-duplicating keys. A quote, key or expected
  value of whitespace only is dropped too: a quote of " " passed the
  verbatim check against any text with a space in it. A blank source text
  no longer costs an LLM call, a blank `doi` falls through to the `pmid`,
  and the citation gate sends a paper whose citation only mentions
  "wikidata.org" to ghostcite instead of the URL resolver.
- **The SQLite schema self-heal is atomic and safe to run from two processes.**
  Rebuilding a pre-protocol `commission_attempt` table committed its rename
  before copying the rows, so a copy that failed (for example on a legacy row
  whose task had been deleted, which the app's foreign-key enforcement
  refused) left every row in `commission_attempt_stale` behind an empty table
  that later boots treated as current. The rebuild now runs in one
  transaction with foreign-key checks suspended, as SQLite's table-rebuild
  procedure requires: such rows are carried across, and any other failure
  leaves the DB as it was. The table and column heal now holds the write lock
  from its first check to its last change, so an app and a script booting on
  one stale file no longer fail with "duplicate column name" or "table
  already exists". A column added by the heal now gets the index its model
  declares. A text default is written as a SQL literal rather than with
  Python's `repr()`, which doubled backslashes and wrote newlines as `\n`.
- **One unreadable output no longer takes down a Spotlight page.** An output
  whose `meta_json` was not valid JSON, was JSON but not an object, or named
  an `input_image` that is not a path made `/spotlight/<slug>` a 500. That
  output's card is now listed with a badge naming the record and nothing read
  from it, the error is logged, and the other cards are served as before. A
  metric with only one side of the GT band stored also 500'd the page; the
  band now prints `?` for the missing side.
- **The Spotlight index badge counts the cards its page shows.** With two
  tasks sharing a subject's title, the "N models" badge summed both while the
  page listed one. Both now use the oldest task with that title.
- **A NaN chamfer is unscored on the Spotlight, not "scored".** It failed
  every band comparison, so its card was flagged ok.
- **`scripts/archive/rerun_cube_only_agentic.py` keeps one bad target from
  breaking the run.** It failed to start since its move into `archive/`
  (`No module named 'scripts'`). With SQLite's foreign keys on, deleting a
  cube-only output that something still references (a score or a vote) was
  refused and aborted the run after earlier targets' GLBs had been moved
  away, which left live rows pointing at missing files. One regeneration
  that raised, or one unreadable GLB, also aborted every later target. Such
  targets are now held untouched and reported (exit status 1), and the rest
  go ahead. A target with no taxon is no longer deleted and sent to a model
  as species `None`. Every row sharing a target's asset path is cleared, not
  only the first. The Blender preflight runs before anything is deleted. The
  pre-delete DB snapshot reads the path from the URL and opens the source
  read-only, so a missing path or a non-SQLite URL refuses instead of
  "backing up" an empty file. The target manifest is written atomically.

- **The calibration sampler is deterministic on every engine and no longer dies on a
  repeat.** `build_calibration_set` shuffled active tasks in whatever order the database
  returned them, so on Postgres the same seed could draw a different set; tasks are now
  read in id order. A negative `n_per_criterion` drew every pair but the last few (it
  sliced from the end) and is now a `ValueError`, raised before anything is deleted. A
  criterion listed twice, or a `replace=False` run whose draw met a pair already kept,
  aborted the whole build on the `uq_calibration_pair` constraint. A repeated criterion is
  now drawn once, and a pair already kept is skipped and not counted as created.
- **A stray vote winner no longer counts as a "second".** `calibration.canonical_label`
  read any winner other than `a`, `tie` or `bad` (for example `"A"`, `""` or `None`) as
  slot `b`, so a corrupt vote quietly shifted the human-vs-judge kappa and the judge's flip
  rate. It now raises `ValueError`. The kappa and the flip rate skip only the pair or swap
  group holding such a vote, log it at ERROR, and score the rest.
- **A commissioned GLB holding a line primitive kept its stray floor.** The
  scenery-floor strip `commission.run_bpy` applies (`app.mesh_subject`) read
  `.bounding_box` off every placed geometry. trimesh loads a glTF LINES
  primitive (Blender's loose edges) as a `Path3D`, which has none. So such a
  scene raised `AttributeError`, the run logged "scenery strip failed" and the
  `Plane`/`Soil` slab stayed in the output humans and the judge score. A mesh
  with no vertices crashed the same way, and so did a flat point cloud named
  like scenery. Every geometry type is now measured, and only triangle meshes
  can be floors. Four further fixes in the same module:
  - A mesh in the file that no node places no longer counts as "kept", so a
    floor under nothing else is not stripped into an empty render.
  - The scenery-name match is exact and ASCII, so `Plane\n` and `ſoil` no
    longer match.
  - `strip_named_geometry_from_glb` refuses a bare string of names instead of
    stripping single-letter geometries, and reports a repeated name once.
  - A failed rewrite no longer leaves `<name>.glb.tmp` beside the GLB.
- **The Study C′ export (`scripts/paper/cprime_export.py`) no longer half-writes, crashes on
  an unplanned structural reason, or miscounts unevaluated outputs.** A missing contact sheet
  was found while copying, after the sheets before it were written, so a failed re-run into an
  earlier export's directory left that export's manifest beside sheets of other outputs; every
  sheet is now checked first, nothing is written on failure, and the error names every missing
  sheet. A visible output rejected structurally as `too_small`, `non_finite` or `unreadable`
  raised `KeyError` and stopped the export; it is now counted under a new
  `excluded_structural_other` key. An output the gate rejected only because a predicate never
  scored it (no structural or no completeness row beside a semantic `ok`) was counted as a
  completeness-only reject; it is now `excluded_unevaluated`. A negative `sensitivity_n` is
  refused instead of selecting every main row but the last. The sampled frame is unchanged.
- **Objaverse sourcing read some NC/ND licences as public-safe and some
  tomato fruits as `other`.** `sourcing.public_safe` caught NonCommercial
  and NoDerivatives only as the bare tokens `nc`/`nd`, so a long-form label
  ("Attribution-NonCommercial", "NoDerivs") or one with the version glued on
  ("CC-BY-NC4.0") passed the maize pull's public-safe filter.
  `sourcing.label_depiction` excluded any name containing the letters "can"
  from `fruit`, so "Cherry tomato 3D scan" and "American tomato" read
  `other`; it now excludes only the words can/cans/canned/canning.
- **The difficulty scorecards dropped outputs, and tier assignment could not
  be repeated before a commit.** `paradigm_tier_scorecard` (the /difficulty
  paradigm grid and `/api/difficulty.json`) listed only registered paradigms
  and `unspecified`, so every output of a generator tagged with any other
  paradigm vanished; it now gets its own row, labelled by its raw value,
  after the registered ones. Both scorecards listed only the three tiers and
  `untiered`, so an output whose task held any other stored tier vanished;
  such a tier now gets its own block after `untiered`.
  `materialize_task_difficulty` (`scripts/assign_difficulty.py`) raised on the
  first task whose title yields no species slug, so no other task was
  materialized; that task is now listed in `skipped` and logged, and the
  script still refuses to finish quietly. `set_task_difficulty(commit=False)`
  called twice for one task failed on the `task_id` UNIQUE constraint instead
  of updating the row. Scorecard means are now exact: two chamfers near the
  float maximum no longer average to `inf`, and a mean never lies outside the
  values it averages.
- **The agentic renderer's failures were not the `RuntimeError` it
  promises.** `agentic.render_glb_png` raised `subprocess.TimeoutExpired`
  for a Blender that hung, `FileNotFoundError` for one that could not be
  started, and `UnicodeDecodeError` when Blender printed a byte that is not
  UTF-8, which also threw away a render that had finished. A hang or a
  missing Blender is now a `RuntimeError` naming it, and Blender's output is
  decoded with replacement.
- **The agentic render child was handed the database URL.**
  `agentic._render_env` dropped names containing KEY, TOKEN, SECRET or
  PASSWORD but passed `BIO3D_DATABASE_URL`, which carries the database
  password and which the generation sandbox drops by name. The render imports
  a GLB a model wrote, so it now uses the sandbox's own list.
- **One refused write failed every later pair of an agentic batch.** When
  the database refused `agentic.agentic_generate`'s write (a locked SQLite
  file, or on Postgres a model id too long for `generator.slug`), the
  session was left needing a rollback, so `scripts/generate_agentic.py`,
  which logs the error and goes on, failed every pair after it with
  `PendingRollbackError`; the GLB it had copied stayed in the asset dir with
  no row. Any failure now rolls the session back and removes the file that
  call copied, so the batch goes on. A render or vision failure also no
  longer leaves its new generator row for the next pair's commit to store.
- **The hero bake no longer shrinks a twinned point cloud to a few points.**
  `hero_points.largest_component` sized its link distance from the median
  distance to each point's nearest other point. When most points had an exact
  twin (split mesh vertices, repeated scan returns) that median was 0, so only
  twins were linked: one connected 1,200-point cloud was "isolated" to 4
  points. The spacing is now measured between distinct positions, and a cloud
  with no twins is isolated exactly as before. In the same module, a POSITION
  accessor narrower than VEC3 and a JSON chunk nested past the parser's depth
  are now a `MalformedGLB` naming the fault, not a two-column "positions"
  array or a `RecursionError`.
- **One unjudgeable Wikidata value no longer stops the morphology rubric load.**
  `build_morphology_rubric` checked only the authored traits for judgeability,
  so a Wikidata value such as "variable" or a blank label came back in the
  rubric (and could take the dedup slot of an authored trait).
  `scripts/author_morphology_rubrics.py --commit` then raised in
  `upsert_rubric` partway through its per-taxon loop, after earlier taxa had
  been written. That one db-tier trait is now logged at ERROR and dropped; the
  rest of the taxon's rubric is kept.
- **Semantic scoring kept paying for renders and VLM calls after losing its
  database.** When the database connection dropped part-way through a
  `scripts/score_semantic.py` chunk, `semantic.evaluate_outputs` recorded the
  dead session as one more output's error, so every output left in the chunk
  still cost a headless render and a VLM call before failing the same way, and
  the script's commit then raised anyway. The batch now stops at the first
  output that finds the session unwritable, raising the database error with a
  note naming that output and how many were left. A per-output write failure
  on a live connection is still that output's error only. A judge answer whose
  `verdict` is a JSON array or object is now a `ValueError` naming
  `record_admissibility`, as every other malformed tool call is, instead of a
  bare `TypeError: unhashable type`.
- **The live-vote harvest reads the study it is pointed at, at any size.**
  `scripts/harvest_live_votes.py` put the study path straight into a SQLite
  URI. A path containing `#`, `?` or `%` therefore opened a different file,
  and created it empty if it did not exist. The harvest then failed with
  "no such table: vote" and left that stray file behind. A backlog of more
  than 32,766 votes or sessions failed with "too many SQL variables", because
  every id went into one `IN (...)`. Two `--apply` runs in the same second
  gave both snapshots the same name, so the second overwrote the first. A
  backup that failed part-way left a partial file under a `PRE-HARVEST` name.
  A vote that landed in the study between the plan and the write raised a
  bare `IntegrityError` rather than the documented `HarvestConflict`. The
  dry-run's "gold among them" also counted comparisons the study already
  held. Each run also left its connection to the public database open.
- **A seen 4-up ballot no longer retires a task that still has fresh ones.**
  When a session had already been shown a task's least-sampled 4-up ballot,
  the k-wise picker gave up on that paradigm group even if it held a fifth
  model, or another output of one of the four, that made a ballot the session
  had not seen, so the voter was moved to another task or dropped to a
  pairwise ballot. It now serves the next least-sampled unseen 4-up ballot from
  the same group first.
- **A line break in an asset's attribution added a line to the release
  LICENSE.** `dataset.render_license` writes one `license | attribution |
  source` line per tuple, and wrote the fields verbatim, so an attribution
  copied from upstream metadata with a newline in it split its tuple, and the
  tail read as a provenance line of its own (an unlabeled third-party asset
  could print a line claiming CC0). Each run of line breaks in a field is now
  folded to one space; a field without one is written exactly as before.
- **`scripts/generate_partcrafter.py` failed on relative paths and missed a
  failed decimate.** A relative `--image`, `--pc-python` or `--pc-dir` passed
  the script's existence checks, then reached PartCrafter, which runs from
  `--pc-dir`, so the photo, the interpreter or PartCrafter's own `src`
  package was looked for in the wrong directory and the run failed after
  setup. Paths are now made absolute first (symlinks are not followed, so a
  venv's `bin/python` stays in its env). Blender exits 0 when its `-P` script
  raises, so a decimate whose glTF import or export failed went on to an
  ingest of a file that was never written, logged an ingest error and exited
  0. Blender now gets `--python-exit-code 1`, and a missing decimated GLB
  exits 1 before anything is ingested. The temporary work directory, which
  holds the full-resolution and decimated GLBs, is now removed on every exit.
  In `ingest_partcrafter`, an item that is not a `(path, n_parts)` pair is
  now that item's error instead of aborting the rest of the batch.
- **Text→3D generators were filed on the image-reconstruction board.**
  `scripts/generate_api_text.py` set an output's `api:text:` source after
  registering it, so the generator's paradigm was chosen from its slug alone,
  and the Hunyuan3D, Tripo and Meshy text slugs read as `image_recon`. A
  paradigm that is not blank is never healed later, so those generators stayed
  on the wrong board. The source is now passed at registration and they are
  `text_native`. Generators created before this fix keep their paradigm until
  `scripts/backfill_paradigms.py --commit` is run. In the same script, one
  taxon whose subject task is missing no longer stops the run for the
  others: it is skipped and named, and the run exits 1.
- **The CLIP/BioCLIP probe reads each domain's verdict off that domain's items.**
  `scripts/probe_clip_bioclip.py` scored the render GO/NO-GO over photo items
  too: photo BioCLIP never predicts `wrong_species`, so every photo labelled
  `wrong_species` was a render false negative (a perfect render result read as
  recall 0.50 and NO-GO, and a run with no renders printed a NO-GO instead of
  NO DATA), and render hits counted as in-domain photo results. One unreadable
  asset or VLM error now fails only that item, which is named and listed in the
  report, and the run exits 1 after writing it, where it used to abort with no
  report after the paid calls. A `--runid` that cannot name one file (a `/`, a
  NUL, over 255 bytes, or not UTF-8) is refused before any model loads, and a
  render item with `"shown_as": null` is checked against its own taxon, not
  "None".
- **`generate_xfrog.py` reported a failed Blender conversion as nothing at all.**
  Blender exits 0 when its `-P` script raises unless `--python-exit-code` is
  set, so a stage whose FBX→GLB conversion crashed wrote no GLB and was
  dropped without a message. Blender is now told to exit 1, and a stage that
  exits 0 with no GLB is named. An `OSError` on one stage (such as a binary
  that cannot be executed) no longer aborts the rest of the run, a repeated
  `--stages` entry is converted once, and the `xfrog_*` work directory of
  converted GLBs is removed when the run ends instead of being left in the
  temp dir. Xfrog generators are now created with the `retrieval` paradigm
  their `found:xfrog` source classifies as, instead of none.
- **One unwritable completeness row no longer loses the whole scoring batch.**
  `scripts/score_completeness.py` and `score_completeness_from_sheets.py`
  wrote no row until the final commit, so an output deleted while the batch
  ran was reported as scored, and then the commit failed and discarded every
  row in the batch (each one a paid VLM call). Each output's row is now written
  as it is scored; that output is reported as an error and the rest are kept.
- **The recon-reliability flag now fires at exactly its threshold.** A taxon
  whose text→3D and recon means differ by exactly the threshold (0.7 against
  0.3 at the default 0.4) was not flagged on `/difficulty`,
  `/api/difficulty.json`, `scripts/flag_recon_reliability.py` or the export
  advisory, because of floating-point rounding. Taxa with equal gaps are now
  listed by name rather than in an order that changed between processes.
- **A flaky link could still end a bundle upload on the HEAD.**
  `scripts/import_public.py` retried each PUT up to four times, but the
  `size()` HEAD that decides whether to upload ran once, and the S3 backend
  re-raises every fault that is not a 404. One bad TLS record on a HEAD ended
  the release. The HEAD now gets the same retries and backoff as the PUT.
  The import also closes the database engine it opens, including when the
  row phase fails.
- **The Study A′ power script refuses inputs it used to answer wrongly.**
  `scripts/paper/aprime_power.py` turned a positive effect into a negative
  one when the baseline rate was above its 0.999 ceiling, and returned NaN
  for a baseline outside (0, 1) or a visual-arm rate at or below 0 (or raised
  `ZeroDivisionError` at a baseline of exactly 1). These are now a
  `ValueError` naming the input. A simulated wave with both arms constant at
  the same value returned a NaN p-value; it is now 1.0. `power` with
  `n_sims < 1` divided by zero or returned -0.0, and `--sims 0` crashed
  mid-run; both are now refused up front. `solve_voters` returned the first
  grid point reaching the target rather than the smallest when the grid was
  not sorted. The module docstring no longer documents a `--check-glmm`
  option that never existed. Results for valid inputs are unchanged, bit for
  bit.
- **The Study C′ ingest reads rater sheets as spreadsheets save them, and reports the
  frame it sampled.** `scripts/paper/cprime_ingest.py` crashed with `KeyError: 'anon_id'`
  on a CSV that starts with a UTF-8 BOM, which Excel's and Google Sheets' CSV exports
  write. If one item had two different labels, the last one was kept without a warning.
  A label with an empty id was silently dropped, and an id with whitespace around it left
  its item unresolved. The file is now read as UTF-8 with an optional BOM and ids are
  stripped. A missing column, a label with no id or a conflicting second label raises
  `ValueError` naming the file and line. `population_est` rounded each item's weight
  before summing, so `sem_also_completeness` (30 of 91) read 90 and `sem_only_other`
  (13 of 18) read 13. It is now the Horvitz–Thompson sum of 1/π. `--structural` applied
  every label in its file, though its help says it overrides only the struct_* items. It
  now overrides only those. Any other id it holds is listed on stderr and in
  `results.json` as `structural_ignored`.
- **`promote_generators.py` no longer misfiles or drops rows when ids
  disagree.** A generator the target already held under another id had its
  outputs written with the source id, credited to whatever generator the target
  keeps there; a source id the target uses for another slug passed the dry-run
  and then died on a raw `IntegrityError`. A target commission attempt with the
  same id but another generator made the source's attempt be skipped as
  "already promoted", so a failed attempt could vanish and inflate pass@1, and a
  failed attempt on a task the target lacks was written as an orphan. Each case
  now stops the run, dry-run included, with a `PromoteError` naming the
  generator, row or task. A missing `--source` or `--target` path is an error
  instead of a new empty database file; the source is opened read-only, and an
  apply holds the target's write lock from its checks to its commit. An
  unclassified output-referencing table whose key is not called `output_id`, or
  any table whose name needs quoting, no longer crashes the run.
- **The Mode-C calibration CSV round-trip (`scripts/calibration_labels.py`).**
  `ingest` read a labelled sheet saved with a byte-order mark (Excel's "CSV
  UTF-8", many editors) as a sheet with no `output_id` column and died with
  `KeyError`; it now reads UTF-8 with or without the mark. `export` wrote the
  CSV in the locale's encoding, so under an ASCII locale a taxon such as
  `Musa × paradisiaca` crashed it mid-file; it now always writes UTF-8.
  `export` sampled every judge's verdicts, so one trait two judges had seen
  could be shown to the labeller twice and counted twice against the one
  verdict `ingest` pairs with; it now samples only `judge.JUDGE_MODEL`'s.
  `--classes "color, habit"` silently sampled no habit rows; names are now
  stripped, and a name that matches nothing is warned about. One rubric whose
  `traits_json` did not parse, or held an entry with no key or a non-string
  `expected`, aborted the whole export; that rubric's part is now named on
  stderr, its verdicts are left out and counted, and the rest is sampled.

- **Rubric authoring's Wikidata tier found nothing, and one bad trait stopped
  the run.** `scripts/build_trait_rubrics.py` looked the taxon up as
  `'Zea mays'@en`, but Wikidata stores taxon names (P225) as plain strings,
  which a language-tagged literal never matches, so every `--live` run (and
  `scripts/author_morphology_rubrics.py --commit`) got an empty db tier
  without a word. The name is now a plain, escaped literal, and when two items
  share the name only the cited item's properties are read. A source trait
  that fails validation (an unjudgeable quote such as "glandular trichomes",
  a missing field, a value of the wrong type) is now dropped and named on
  stderr; before, it raised out of the build and stopped the run with every
  later taxon unwritten. A taxon may name itself in its own rubric
  ("arabidopsis" for *Arabidopsis thaliana*), as `build_morphology_rubric`
  already allowed. `upsert_rubric` refuses a rubric that repeats a trait key.
  ghostcite output of the wrong shape (no findings list, `with_doi` sent as
  text) is a tool error, no longer a verified citation, and a ghostcite
  timeout fails that one citation instead of the run. `--dry-run`'s
  `est. LLM calls` no longer counts a result with nothing to cite. A citation
  URL that cannot be probed is named on stderr.
- **A model's share card no longer fails on a line break in its name, and no
  longer denies votes the model has.** `GET /og/models/{slug}.png` answered
  500 when the model name or method held a line feed (PIL refuses to measure
  it) or another paragraph separator such as a CR (raqm's layout fails); the
  leaderboard card did the same for its scope label. Each card line is now
  drawn with its whitespace collapsed to single spaces. A model whose votes
  had produced no rank yet (a "both bad" vote counts as a vote but never
  enters the Bradley–Terry fit) read "No blind votes yet" on its card and in
  its og:description; it now states the vote count and that there is no rank
  yet. One vote or one model now reads "1 blind human vote" and "1 model
  ranked", the unrated card's evidence line is cut to the card's width like
  every other line, `og.fit_font` no longer returns a size below its floor
  when the size span is odd, and with no DejaVu font installed the cards keep
  their font sizes (PIL's default face at the requested size, with a logged
  warning) instead of drawing every line at 10px.

- **Concurrent arena requests no longer 500 in the vote-integrity layer.**
  The in-process rate limiter's periodic sweep iterated its key map while
  other request threads added to it, so a vote could fail with "dictionary
  changed size during iteration"; the captcha cache could raise `KeyError`
  when a full cache evicted a session between two steps of one lookup; and
  two concurrent first requests from one new session could both insert its
  `voter_session` row, failing the second with an integrity error and losing
  its vote. The limiter and the cache now hold a lock, and the row insert
  runs in a savepoint that reads back the row the other request created.
- **A session cookie can no longer spend another client's per-IP budget.**
  The per-session vote limit used the session cookie verbatim as its key, so
  a cookie set to `ip:<address>` drew down that address's vote, ballot or
  submission budget. Session keys now carry their own `vote:sid:` namespace.
- **A sub-second `BIO3D_VOTE_RATE_WINDOW` no longer breaks the Redis limiter.**
  It truncated the window to 0 seconds and divided by zero on every request
  (a negative window set a negative TTL, which deletes the counter). Redis
  windows are now at least one second.
- **`scripts/reproduce_board.py` rebuilt a different board when the export held
  same-generator votes.** The site never fits a vote between two outputs of
  one generator, but the public `preferences.jsonl` keeps them, and the
  Bradley-Terry fit counted each as a free win (three such votes moved a
  1090/910 pair to 1028/972) and as two games. The fit now drops a
  self-match from the scores, the game counts and the bootstrap. A ballot
  `groups` list that does not have one label per match is now refused with a
  `ValueError` instead of silently bootstrapping only the matches it covers.
- **Admin forms refuse bad input instead of answering 500.** On `/admin`,
  creating a category, criterion or generator with a slug that already exists
  is now a 409 naming the slug. A task with an unknown `category_id`, or an
  output upload with an unknown `task_id` or `generator_id`, is now a 400
  naming the field. An id outside the database's integer range on any admin
  form or `/admin/outputs/…` / `/admin/submissions/…` URL is now a 422 (SQLite
  raised OverflowError past 64 bits). An upload the database refuses no longer
  leaves an orphan file under `uploads/`: the row is inserted before the file
  is written.
- **An LOD the export could not vouch for no longer survives, or aborts the
  export.** `mesh_lod.generate_lod` removed `dst` only on its two integrity
  refusals. A draco stage that failed or timed out after writing, or wrote
  bytes that were not a GLB, left that file at `x.lod.glb` in the reused
  export directory. An unreadable LOD also raised a bare `ValueError`,
  which neither `write_best_lod` nor the export's per-mesh handler treats as
  a refusal, so one broken toolchain output stopped the whole export. A
  draco stage that exited 0 without writing was read as success whenever an
  earlier export's LOD already sat at `dst`. `dst` is now cleared before the
  pipeline and on every failure, an unreadable LOD is refused as
  `LodChangedTheModel` (the texture tier is tried, and the export counts it and
  ships the full mesh), and a destination equal to the source raises before
  anything is touched.
- **The Mode-C labeler no longer loses saved labels when a save fails.**
  `scripts/label_server.py` truncated its label store and then rewrote it row by
  row, so an error partway through (a full disk, or a note like "café" under an
  ASCII locale) left only the rows written so far and every earlier label was
  gone. The store is now written to a temp file and renamed into place, so a
  failed save keeps the previous file. That save now answers with a JSON error
  the page shows; before, it was a plain-text 500 the page ignored, and the
  label still counted as done although it never reached disk. A malformed
  `/api/save` body is a 400 instead of a 500, a fractional or boolean
  `output_id` (e.g. `1.9`, which was truncated to 1) is refused rather than
  labelling another row, and a `--seed` path that does not exist is reported
  instead of skipped in silence.
- **Image-to-3D outputs from SAM 3D and Pixal3D reach the arena vote pool.**
  `scripts/generate_api_recon.py` set each output's `api:` source after
  registering it, so the generator was classified from its slug alone, and a
  slug with no model keyword (`fal:sam-3d`, `fal:pixal3d`) got no paradigm:
  its outputs were hosted but never served for voting. The source is now
  passed to registration, and an existing blank generator is tagged
  `image_recon` on its next run. In the same script, `--only ","` (a
  selection naming no slug) now stops with an error instead of a silent
  zero-generated run, and a scorer failure that broke the database session
  is no longer also counted as a provider error.
- **A failed `--force` re-source could show new photos under old credits.**
  `scripts/source_reference_gallery.py` downloaded new photos over
  `1.jpg`, `2.jpg`, … in place. If a download failed part-way, the old
  manifest stayed, with its `passed_qa: true` verdicts and the old
  photographers' credit, so photos nobody had checked were shown to voters
  credited to someone else. Photos are now downloaded into a staging
  directory and moved in only when all of them have arrived. Numbered photos
  the new manifest no longer lists are removed, and a failed run leaves no
  files behind. The same script also:
  - filled a gallery short when iNaturalist's observation pool repeated the
    curated photos, although the pool held enough;
  - returned one photo when asked for none (`--n 0` and negative counts are
    now refused);
  - applied its per-taxon pool rules only to the exact roster spelling, so
    `--taxa rosa` filled the rose gallery from iNaturalist's wild pool
    instead of Wikimedia Commons, and `danaus plexippus` let caterpillars in.

- **A second D-Gen run no longer overwrites the first run's promoted GLB.**
  `ingest_best` saved every promoted round as `dgen/<generator>_<task>.glb`, so
  running `run_dgen.py` again for the same model replaced the file an earlier
  run's arena output still served: that output then showed the new plant under
  the old trait verdicts. The file is now named per run
  (`dgen/<generator>_<task>_run<run_id>.glb`); existing outputs keep their
  paths. A task with no trait rubric is now refused before the GLB is copied
  or an output is written, rather than after.
- **The D-Gen critique keeps the error the script died on.** A failed round's
  error was cut to its first 1500 characters before it went back to the model,
  and Blender's stderr opens with start-up output and ends with the exception,
  so a long log reached the model without the line it had to fix. The critique
  now keeps the last 1500 characters, as the commission repair prompt does.
- **Ingestion `meta` the app could not serve back is a 400, not a stored row
  and a 500.** `POST /api/outputs` and `POST /api/submit` parsed `meta` with
  `json.loads`, which accepts `NaN`, `Infinity`, `1e999` and a lone-surrogate
  escape (`"\ud800"`) that no JSON reply can render. `/api/outputs` committed
  the output and then answered 500, and so did every retry, since the
  duplicate check serves the same meta back; `/api/submit` queued it. An
  integer over 4,300 digits was a 500 on both, and so was JSON nested more
  than about 1,000 levels deep, which parses but overflows FastAPI's encoder
  when served back. All of these are now a 400 and nothing is stored; `meta`
  may nest at most 500 levels (`MAX_JSON_DEPTH`). `/api/traits.json` likewise
  names a rubric holding such JSON in its own entry instead of failing the
  whole listing.
- **`/api/submissions` listed in-flight upload reservations.** With no
  `status` filter it served the `reserved` rows the submit route holds while
  an upload is read (or that a worker left behind if it died mid-upload), as
  submissions with no slug and an `asset_url` of the bare prefix. They are now
  listed only with `?status=reserved`.
- **The `/benchmark` default task and the task pickers had no defined order.**
  `/benchmark` defaults to "the first scored task, else the first task", and
  that list, `/api/tasks` and the `/submit` picker were read with no
  `ORDER BY`. SQLite returns those rows by id; Postgres need not, so the
  default could change between requests. They are now ordered by task id.
- **Reference-gallery QA no longer misreads photo identities.** The check
  that keeps a reconstruction's own input photo out of its reference gallery
  read a Commons photo's page id as an iNaturalist photo id, so a Commons
  photo could be hidden as the input it is not. It also read a Commons URL's
  query string as part of the file name, so an input fetched with `?...` was
  never matched to its gallery copy, and it read the digits of a Flickr
  account or a query parameter as an iNaturalist photo. A gallery entry with a
  non-text `url` stopped QA for its whole gallery; it is now judged by its
  `photo_id`. A padded `photo_id` now matches, a repeated taxon in the BioCLIP
  panel no longer zeroes the species margin, and a composition check that
  returned no verdict now fails the photo as the other checks already did.
- **A public bundle with 4-up ballot votes could not be imported.** Each
  comparison resolved from a 4-up ballot carries `ballot_id`, a foreign key to
  `kballot`, and `scripts/export_public.py` never shipped that table. An import
  into a database that enforces foreign keys, which the public Postgres
  instance does, refused the whole bundle. The bundle now carries the ballots
  behind the comparisons it ships, and no others.
- **The export's reference-gallery copy follows the manifest the app reads.** A
  gallery `manifest.json` that parsed but was not a list either crashed the
  export with a bare `TypeError` (`null`) or shipped an empty gallery without a
  word (an object). It now fails as an unreadable manifest that names the
  taxon. A `file` entry that is absolute or climbs out with `..` could copy
  another taxon's photo, one its own manifest withholds, into the bundle. It is
  now skipped with a warning. A `file` in a subfolder, a key the app already
  serves, crashed the export and now ships.
- **The export no longer dies or leaves partial files while staging meshes.**
  Stamping the LOD flag on a `meta_json` that was valid JSON but not an object
  raised `TypeError` partway through the asset loop. When gltf-transform failed
  after writing part of its output, the half-written `*.tmpdraco.glb` or
  `*.lod.glb` stayed under `assets/`, which the importer uploads in full. The
  export still stops on that failure, but it now removes the partial file.

- **Sketchfab ingest (`scripts/generate_sketchfab.py`) no longer leaks its work
  dir or can print the token.** Every run left its temp dir of archives,
  extracted textures and GLBs behind (about 100 MB per heavy scan); it is now
  removed when the run ends, including on failure. `SKETCHFAB_TOKEN` was not
  stripped, unlike the token file, so a trailing newline made every request
  fail with an error that quoted the token; it is now stripped, and a token
  that still contains control characters is refused without being printed.
  A negative `--max-faces` or `--max-tex` decimated every mesh to 2% (or every
  texture to 1 px) and is now a usage error. An unknown `--only` slug, and an
  asset Blender converted without writing a GLB, are now named in the output
  instead of dropped silently. In `ingest_sketchfab`, a malformed record is
  counted under `errors` instead of aborting the batch, a record missing a
  field no longer leaves its upload orphaned in storage, and a negative
  `limit` is a `ValueError` instead of dropping the last item.

- **The VLM judge's batch run no longer repeats a comparison or judges a stale sheet.**
  `scripts/judge_vlm.py --batch` queued every unjudged work row, so the calibration
  ladder's multi4 rows, which the full grid also emits, went into a batch twice: in
  one batch the Message Batches API refuses the repeated `custom_id` and the whole run
  stops, and across batches the vote was written twice. A task id given twice to
  `--tasks` was also walked twice. Each ordered comparison is now queued and written
  once. A contact sheet whose re-render failed was read from the stale file still on
  disk and judged; the run now counts it as that pair's render error. A missing task
  or criterion in a batch run is that row's error instead of stopping the run.
  `--dry-run` without `--sample` was ignored and the paid run went ahead; it is now
  refused before any client is built.
- **A public deploy booted with an empty base URL.** The start-up guard
  refused only the localhost default, so `BIO3D_PUBLIC_BASE_URL` set to
  `""`, whitespace or `/` started a public instance whose canonical links,
  share cards, sitemap and OAuth `redirect_uri` were all relative. Such a
  value is now refused like an unset one, and surrounding whitespace is
  trimmed from the base URL.
- **A password or query string could pass a real database as a test copy.**
  `config.is_safe_test_db_target`, which the write scripts use to refuse a
  non-copy database, looked for its `test`, `/tmp/`, `:memory:` and
  `bio3d_test_` markers anywhere in the URL, so a password such as
  `my_test_pw` or a parameter such as `?sslrootcert=/tmp/ca.pem` marked a
  production database as disposable. It now reads the URL without its
  password and query string.
- **The Hugging Face export no longer drops a task over a space, or leaves a half-written tree.**
  `scripts/export_hf_dataset.py --tasks "Fern, Moss"` asked for the task `" Moss"`, which
  matched nothing, so Moss silently fell out of the dataset and the export reported success.
  Names in `--tasks` and `--generators` are now trimmed and empty ones dropped. A `--dry-run`
  now refuses a cleared output whose mesh file is missing, as the real run always did, and one
  refusal names every missing mesh. A real run that fails partway (a missing mesh, a full disk)
  now removes the files it wrote, so a retry no longer hits the "non-empty directory" refusal.
  The dataset card quotes each viewer config name, so YAML cannot read a table name as a
  boolean or null.
- **Default timestamps are stored as UTC on every database.** The default
  behind every `created`, `updated`, `computed` and auto-hide `hidden_at`
  column produced a timezone-aware value, while the columns store naive UTC.
  On a Postgres server whose `TimeZone` is not UTC, each such timestamp was
  stored as the server's local wall time and read back hours off. On any
  database, a row written in the current session could not be ordered against
  the same rows read back, so the leaderboard trend series raised
  `TypeError` on a session holding a freshly written vote. The default now
  produces naive UTC. Rows already written on a non-UTC Postgres keep their
  shifted values.
- **A 4-up ballot submitted twice at once was counted twice.** `/api/kvote`
  checked that a ballot was unresolved and wrote its best-beats-loser votes
  later, so two concurrent requests for one ballot (a double tap, a client
  retry) both expanded it into the leaderboard. The ballot is now claimed with
  one conditional update first; the second request gets the existing 409
  "Ballot already resolved".
- **Calibration and gold ballots 500'd on an output whose `meta_json` was
  JSON but not an object.** The LOD check called `.get` on whatever the row
  decoded to. Such a row now reads as "no LOD", as unparseable meta already
  did.
- **An id too large for the database was a 500.** `/api/vote`, `/api/kvote`,
  `/api/flag` and `/media/o/{id}` passed request ids straight to the driver,
  which raises for a value the integer column cannot hold (past 2^63 on
  SQLite, 2^31 on Postgres). They now answer the route's own 404.
- **Mesh revalidation ignored list and weak `If-None-Match` forms.** The
  media routes compared the header with `==`, so `"x", "y"`, `W/"x"` and `*`
  (all valid under RFC 9110) re-downloaded a mesh the client or cache
  already held. They now use the weak comparison and answer 304.
- **`/media/o/{id}.lod.{ext}` served the full mesh of a non-GLB output.**
  No LOD exists for those formats, and the route is documented to 404 rather
  than fall back to the full asset; it now does.
- **Commission harness: edge inputs no longer score the model for our failure.**
  A script fenced as ```` ```py ````, ```` ```Python ```` or ```` ```python3 ````, or
  with CRLF line ends, kept its fence line and failed on line 1 as the model's
  `script_error`. A non-Python block before the script made the parser return the
  prose between them. Both now read the script. One non-UTF-8 byte in the
  script's output, or a non-ASCII character in the script under a non-UTF-8
  locale, raised out of the sandbox and the cell was counted as
  `dispatch_failed` (no row, re-billed on every resume). The sandbox now
  passes text as UTF-8 both ways. A lone surrogate in a reply crashed the
  attempt's database write and aborted the whole batch; it is now U+FFFD. A
  run that exported nothing was scored on a GLB an earlier repair round left at
  the same path; that file is now removed before each run. Any environment
  variable whose value is a URL carrying a password (such as
  `BIO3D_PUBLIC_DATABASE_URL` or `BIO3D_REDIS_URL`) is no longer passed to the
  untrusted script. A Blender that is not executable now fails the preflight as
  a `HarnessError`, the same way a missing one does.
- **A failed `python -m app.seed --force` left an empty database.** The
  wipe was committed before the reseed began, so a reseed that failed
  part-way (for example, an unreachable remote storage bucket on the first
  upload) left the database with neither the old rows nor the demo data. The
  wipe and the reseed are now one transaction, so a failed reseed leaves
  the database as it was.
- **One bad bundled benchmark entry could break the seed or misreport it.**
  `seed_all` loaded `app/data/benchmarks/manifest.json` in one call inside one
  `except`. The entries before a bad one stayed written while the summary
  said nothing loaded, and the bad entry's own category, task and generator
  were kept. If the database refused the bad entry (a null title), the seed
  then failed with `PendingRollbackError`. Each entry now loads in its own
  savepoint. A bad entry is rolled back alone and logged at ERROR, and the
  summary's new `failed` list names it. The manifest shipped today is empty,
  so no shipped seed was affected.
- **A shared cache could serve the AI-judge board as a bare fragment.**
  `/leaderboard/judge` answers with its unstyled fragment when a request
  carries `X-Requested-With`, but that answer had the page's
  `Cache-Control: public` and no `Vary` naming the header. An edge cache
  could therefore store the fragment under the page's own URL and serve it
  to every visitor. Both answers now send `Vary: X-Requested-With`, and a
  fragment chosen by the header alone is `private, no-store`. A fragment
  chosen by `?fragment=1`, which is the URL leaderboard.js fetches, is still
  cached.
- **`/leaderboard?paradigm=` rendered boards for internal modalities.** The
  query form rendered a public, cacheable board for an app-hidden or unknown
  modality. `/leaderboard/{modality}` and `/api/leaderboard?paradigm=` both
  answer 404 for those, and the query form now does too.
- **A session cookie the site never issued was used as the session.** Any
  `bio3d_session` value was taken as the voter's session id. An empty value
  put every client that sent it in one shared session. A value longer than 64
  characters failed every write on Postgres, which enforces the column width.
  A value that is not the 32-hex id the site issues is now replaced with a
  new one.
- **A trait rubric of the wrong JSON shape gave an anonymous 500.**
  `/trait/{id}` raised a bare `TypeError` or `AttributeError` when a rubric's
  `traits_json` parsed but was not a list, or was a list holding an item that
  is not an object (a string or `null`). It now raises a `ValueError` naming
  the rubric, and the item, as it already did for JSON that does not parse.
- **The dataset page listed release `v10` below `v9`.** Release directories
  were sorted as plain strings, so the JSON-LD `version` could name an older
  release. Numbers in release names are now compared as numbers.
- **Avatar initials could be three or four letters.** A name starting with a
  letter that upper-cases to two (`ß`, `ﬁ`) gave a three- or four-letter
  model tile. Names are now upper-cased before the initials are taken.
- **Two more stored-JSON shapes no longer fail a whole caller or ballot.**
  A scope row whose `parts_json` is a list holding something other than a
  part name (`["foliage", 3]`, `[["fruit"]]`) reached `is_assessable`, where
  a nested list raised in every trait-scoring caller; it is now logged and
  that output reads as not scoped yet, as a non-list already does. On a
  taxon that shows its input photo, an output whose `input_image` was a list
  or object answered 500 on every ballot of the taxon; that output's photo is
  now skipped and the ballot is served.
- **Kingdom boards printed vote counts as decimals before the first
  recompute.** The live kingdom board showed "3.0" in the Votes column and
  "27.0 more votes → firm", where the cached board shows 3. Both paths now
  give the count.
- **Two generators could share one display label.** Same-named generators
  are told apart by the end of their slug, and two slugs can share that end
  (`xfrog-rose`, `sketchfab-rose`). Both read "Rose · rose", and `/models`,
  which matches rows by this label, showed one generator's numbers on the
  other's card. Such pairs now show their full slugs.
- **`/difficulty` kept a re-tiered task's votes in its old tier.** The
  per-tier judge ranking was memoised on the judge votes alone, so after a
  task's difficulty tier changed it stayed in the old tier until a judge vote
  landed or the process restarted. The tier map is now part of the memo key.
- **Community submissions are bounded and their provenance is server-owned.**
  `POST /api/submit` used the vote budget (60 requests a minute per session,
  no per-IP cap) although each request can store a 50 MB upload until a
  moderator acts on it. It now has its own limit per session and per client
  IP (`BIO3D_SUBMIT_RATE_LIMIT`, default 5 per window) and refuses a session
  holding more than `BIO3D_SUBMIT_MAX_PENDING` (default 5) unmoderated
  submissions. The slot is reserved before the upload is read, so concurrent
  requests from one session cannot all pass the cap. A `meta` field that was not a JSON object returned a 500 after
  the upload had been written to storage; it is now a 400 and nothing is
  stored. `meta` keys can no longer overwrite the server-computed `sha256`,
  `submitted` flag or geometry stats that moderators read.
- **A non-ASCII admin token was a 500, not a 401.** The admin token check
  compared `str` values with `hmac.compare_digest`, which raises on non-ASCII
  input, so such a token in the login form, the `X-Admin-Token` header or the
  admin cookie (on a hidden output's media URL) crashed the request. Tokens
  are now compared as UTF-8 bytes.
- **A non-ASCII admin token was a server error.** Every admin check passed
  the presented token to `hmac.compare_digest` as a `str`, which raises
  `TypeError` unless both strings are ASCII. One non-ASCII character in the
  public `POST /admin/login` form, the `X-Admin-Token` header or the admin
  cookie on a hidden asset answered 500 instead of 401 (or 404). The token is
  now compared as UTF-8 bytes, by one helper both routers share.
- **A write script printed the database password for two URL forms.**
  `dbguard.redact_url` masked the password only when the username was
  non-empty and held no `@`, but SQLAlchemy reads a password after an empty
  username (`postgresql://:pw@host`) and after an unencoded `@` in one
  (Azure's `user@server` logins). `confirm_write_target` printed those URLs
  with the password in clear. The redaction now uses SQLAlchemy's own
  userinfo grammar.
- **Four GLB readers crashed on a malformed glTF JSON chunk.** The untextured
  audit, the export's texture downscale, the Draco fidelity check and the LOD
  triangle count indexed a GLB's JSON as the glTF schema promises, so a JSON
  array, a null mesh or a string where a list belongs raised a bare
  `AttributeError` or `TypeError`. The audit is documented to answer False for
  malformed input, and the export names the asset only on a `ValueError`, so
  one bad file aborted the export without saying which. The readers now share
  `app/gltf_shape.py` (the walk `hero_points` already used since #194), which
  raises `MalformedGLB`, a `ValueError` naming the field.
- **`scripts/shoot_spotlight.py` failed on every run, and passed under
  `python -O`.** It checked the `/spotlight` index for "Subject Spotlight",
  which the page now renders as "Subject spotlight", so the check never
  passed. Its checks were `assert`s, which `python -O` removes: it then
  reported "All real-execution checks passed." for any server. The index
  check now also requires a link to the seeded subject, and the checks raise
  explicitly. Other fixes: the server is started with internal pages on, so a
  shell with `BIO3D_INTERNAL_PAGES=false` no longer 404s every route. A
  server that exits at startup is reported straight away, and once it has
  exited, another process answering on its port no longer counts as ready.
  A server that ignores
  the terminate signal is killed, and its timeout no longer hides the check
  failure. A page answered with a 2xx other than 200 fails, as the docstring
  says. Probe responses are closed. The temp DB and the GLB scratch
  directory are removed (the screenshot is kept).
- **Reference-gallery QA stopped with a bare `StopIteration`.**
  `reference_qa.assess_composition` and `assess_subject` took the first
  tool_use block with `next()`, so a response with no tool call (a refusal,
  or a `max_tokens` stop) ended `scripts/qa_reference_gallery.py` with no
  message, and another tool's block was read as the forced one. Both now
  match the block by name and raise `ValueError("no record_... tool_use
  block in response")`, as every other forced-tool parser does.
- **A license label's export answer depended on how often it was
  backfilled.** `normalize_license` matched Objaverse short codes before
  stripping a trailing note and collapsing separators, so `by (Sketchfab,
  author)` and `by_sa` came out as `BY` and `BY-SA`, which the next pass maps
  to `CC-BY-4.0` and `CC-BY-SA-4.0`. `scripts/backfill_licenses.py`, which
  says it is idempotent, stored a different license on its second run, and
  the export gate excluded the row until then. A note that spans lines was
  kept the same way, and a label that was only a note gave `""` instead of
  None. The function now cleans the label first and matches the code on the
  cleaned form, so one pass gives what any later pass leaves.
- **The allowlisted `ODbL-1.0` could never pass a license gate.** Every gate
  asks whether `normalize_license(label)` is in `REDISTRIBUTABLE_LICENSES`,
  and normalizing uppercased the label to `ODBL-1.0`, which the allowlist
  does not contain. An ODbL-labelled asset or reference photo was excluded
  even though the allowlist names its license. An allowlisted id now
  normalizes to its own spelling. No label outside the allowlist is admitted;
  no ODbL asset is in the corpus today.
- **An agentic run whose renderer or vision call failed was recorded as
  finished.** `agentic.agentic_generate` caught any exception in a revise
  round and stopped refining, so a broken Blender render, a failed vision
  dispatch or a `HarnessError` from the sandbox stored the model's one-shot
  mesh as its agentic output (`ok`, one iteration). The pair was then burned:
  a re-run returned `skipped_exists`. These failures now raise and record
  nothing, as `commission.run_batch` already does; a model's invalid
  revision still keeps the last valid mesh.
- **Ingest reported success for an output the arena would never show.**
  `ingest.register_output` ran the structural admissibility hook under
  `except Exception: pass`. A bad asset is already recorded as a reject
  inside the hook, so the `pass` hid only the hook itself failing: the
  output was created with no structural verdict, and the fail-closed gate
  kept it from every voter while the upload looked fine. Such a failure now
  propagates. Ingest's duplicate check also skipped an existing output whose
  `meta_json` did not parse, which stored the same bytes a second time; it
  now raises, naming the output, as it does for a NULL `meta_json` or one
  that parses to something other than an object.
- **A corrupt recon-input sidecar let its photo back in as a reference.**
  `reference_qa.recon_input_photo_ids` skipped a `*_ref*.json` sidecar it
  could not read or parse, or that was not an object. That photo then never
  entered the exclusion set, so gallery QA could pass a copy of a recon's
  own input photo as an independent reference. Such a sidecar now raises,
  naming the file.
- **A corrupt provenance record was reported as a missing one.**
  `reference_provenance.cleared_reference_images` skipped a sidecar that did
  not parse (`except Exception: continue`), so the release gate said a photo
  `has no cleared CC provenance record` when it had one, and never named the
  broken file. It now raises `ReferenceProvenanceError` with the sidecar's
  path and the parse error. On an exempt task's ballot, where that raise
  would fail every ballot, the record is logged at ERROR and no input photo
  is shown.
- **A corrupt gallery manifest hid a taxon's reference photos until the next
  deploy.** `service._gallery_manifest` returned no gallery when the
  manifest existed but did not parse, and the result is cached for the life
  of the process, so repairing the file changed nothing until a restart. A
  manifest that does not read as a list now raises, naming it, and is not
  cached; a ballot that draws the taxon logs it at ERROR and shows no
  gallery rather than failing. The same module read two other stored JSON
  columns as empty when they did not parse: `ModelScope.parts_json` (every
  part-requiring trait then dropped out of the output's score) and a
  commission attempt's `mesh_stats_json` (left out of the board's vertex
  median). An unreadable scope is logged at ERROR naming the output, which
  then reads as not scoped yet; an unreadable attempt makes that model's
  `/procedural` median an error naming the attempt, logged, while the other
  rows are unaffected. A value that parses but has the wrong shape (`null`,
  a number, an object where a list belongs) is treated as unreadable in the
  same way; before, it raised a bare `AttributeError`/`TypeError` or passed
  through as data. That includes the exempt-task ballot's `meta_json` skip,
  which caught a row that did not parse but not one that parsed to a list.
- **A storage error on a structure sidecar scored the output against the
  wrong record.** `structure_records.load_sidecar` read the sidecar under
  `except Exception: return None`, so a 403 or 5xx on a sidecar that exists
  looked like "no sidecar yet" and the organ-fidelity score used the
  species' seed record instead. Absence is now asked of `storage.exists()`,
  which already re-raises everything but a not-found, and a failed read
  propagates.
- **A structure-scorer error body was stored as "no botanical reference".**
  `structure_service.score_and_store` read any card with a null
  `botanical_fidelity` as an honest N/A, but the contract's N/A carries a
  `note`. A card with neither (an error body, a changed schema) is now
  stored as `error`, naming the keys it did carry. An output whose
  `meta_json` did not parse was likewise read as having no species and left
  N/A on the organ axis; it is now recorded as that output's `error`, naming
  it, and logged at ERROR, while `rescore_all` goes on with the rest. A
  `meta_json` that parses to a non-object gets the same named error.
- **A recon-scorer card with no measurement was stored as scored.**
  `recon_service.score_and_store` read a card's `metrics` block as `{}` when
  it was missing or null, so an error body was stored as `ok` with every
  measure null: `rescore_all` counted it as scored, and `recon_confounds`
  could offer its null pins as the task's reproducibility record. Such a
  card is now stored as `error`, naming the keys it carried. The method
  board's organ detail likewise read unparseable `OrganMetric.attributes`
  as empty; that method's organ note now names the output, logged at ERROR,
  and the rest of the board renders. Detail that parses to something other
  than an object is named the same way instead of reaching the board as-is.
- **A broken open_clip install was reported as not installed.**
  `species_id.available` caught any exception from `import open_clip`, so an
  install that failed to load (torch unable to open a CUDA library raises
  `OSError`) read as absent: gallery QA printed that open_clip was
  unavailable and skipped the BioCLIP check, and the input-subject backfill
  asked for an install that was already there. Only `ImportError` now means
  absent; any other failure propagates.
- **An unreadable untextured flag kept a grey blob in the vote pool.**
  `sourcing.is_untextured_output` read a `meta_json` that did not parse as
  "not flagged", so a flagged geometry-only output stayed in matchmaking and
  in the judges' work lists, and one that parsed to something other than an
  object (`null`, `[]`, a number) raised a bare `AttributeError`. A
  single-output read now raises, naming the output, for either shape.
  Passes over every output (the Mode-A leaderboards, the vote pool,
  the completeness and semantic work lists, the judge scripts) log the row at
  ERROR naming it and leave it out, so one bad row cannot 500 every
  leaderboard or serve the blob to a voter.
- **A template that named a missing static file rendered a dead link.**
  The templates' `asset()` helper (`web_common._asset_url`) returned a bare
  `/static/<name>` when the file did not exist, so a typo rendered fine and
  404'd in every browser with nothing in the server log. It now raises
  `FileNotFoundError` with the path.
- **/models linked a method with no board to a 404 (#195).** A section of the
  model directory offered "view the ... board" for any paradigm that was not
  empty or app-hidden, but `/leaderboard/{modality}` serves only paradigms the
  registry knows, and nothing on the ingest path checks a paradigm against it.
  A generator with an unregistered paradigm got a link to a 404. Such a
  section now says it has no board, by the same rule the route uses.
- **A failed novel-view download became a view image (#195).**
  `image3d.NvsReplicateTransport.poll` fetched each output image without
  checking its HTTP status, so an expired output URL's 404 page, or a 5xx
  body left after the retries, came back as a view's bytes, and
  `scripts/generate_multiview_recon.py` cached it as `view_<i>.png` and sent
  it to the multi-view reconstruction. A failed download now raises
  `httpx.HTTPStatusError`, as every other image3d download does.
- **The input-photo species backfill crashed on a Postgres database
  (#195).** `input_verify.scan_and_flag --apply` stored each mismatch's flag
  reason as `input subject reads as '…', not claimed '…'`, but
  `output_flag.reason` is `VARCHAR(32)`: SQLite ignores the width, Postgres
  refuses the value, so `scripts/verify_input_subjects.py --apply` raised
  `StringDataRightTruncation` on the first mismatch and flagged nothing. The
  flag now carries the short code `input_subject_mismatch`, as every other
  flag writer does; what the photo reads as stays in the printed triage list.

- **Downscaling a GLB's textures moved views that live outside it
  (#195).** `texture_downscale.downscale_glb` read and re-laid-out every
  bufferView as if it were in the GLB's own binary chunk. A view in a second
  buffer (a `.bin` file beside the GLB) had its `byteOffset` rewritten to a
  place in the chunk and the chunk's bytes at its old offset copied in, so the
  geometry it held pointed at the wrong bytes of its own file, silently. An
  image kept there was decoded from the chunk's bytes instead. Views in other
  buffers are now left exactly as they are, and their images are skipped. A
  GLB whose views are all in its own buffer comes out byte for byte as before.
- **The per-difficulty judge ranking fitted a generator against itself
  (#195).** `service.tier_perceptual_ranking` had no same-generator check, so
  a judge vote between two outputs of one generator reached the
  Bradley-Terry fit as a model beating itself, adding games to its count on
  /difficulty. The VLM-judge and human boards already skip such a vote; this
  ranking now does too.

- **The per-difficulty judge ranking on /difficulty crashed or ranked deleted
  generators (#195).** `service.tier_perceptual_ranking` let a judge vote
  through when its outputs' generator rows were gone (paradigm `None`), so a
  tier holding such a vote beside a live one raised `TypeError` sorting
  `None` against a paradigm, and on its own the missing generators were
  ranked and shown by id. Such a vote is now skipped as dangling.

- **A judge vote whose generator row is gone crashed the VLM-judge boards
  (#195).** `service._judge_matches_for_scope` read `.paradigm` off the
  generator of each judged output, so on a database holding an output whose
  generator was deleted it raised `AttributeError`, and with it every judge
  recompute and kingdom judge board that reads that scope. Such a vote is
  now skipped as dangling, as the human boards already skip it.

- **The leaderboard's trend sparkline counted votes against a deleted
  generator (#195).** `service.generator_trend_series` read a generator row
  that no longer exists as paradigm `""`, which is also an untagged
  generator's paradigm, so on a database holding such orphan rows a vote
  between an untagged generator and an output whose generator was deleted
  was drawn in the sparkline (and the missing generator got a series of its
  own), while the Bradley-Terry fit beside it skips that vote. The sparkline
  now skips it too, so the trend and the rank are computed from the same
  votes.

- **A commissioned GLB holding points or lines crashed the mesh check
  (#195).** `commission.is_valid_mesh` read `.faces` off every geometry in
  the file, but trimesh loads a glTF POINTS or LINES primitive as a
  `PointCloud` or `Path3D`, which have none, so such a file raised
  `AttributeError` instead of being measured. `run_batch` took that for a
  dispatch failure: no attempt row, counted `dispatch_failed`, and the cell
  billed again on the next run. Only triangle meshes are counted now: points
  or lines alone are an `invalid_mesh` with zero counts, and beside a mesh
  they are left out of its counts.

- **A trait verdict whose rationale was not a string reached the database
  (#195).** `traits.parse_traits` reads the trait judge's `record_traits`
  call and checked each row's key and verdict, but returned its `rationale`
  as the model sent it. A non-string rationale (an object, a number) failed
  `scripts/trait_judge.py`'s insert with a database binding error that
  named no tool or field, and in D-Gen it was carried through scoring to
  `ingest_best`'s write. It is now refused at the parser with a `ValueError`
  naming the trait and the type, as a malformed verdict already was; the
  output's verdicts are not written, as before, and the output is judged
  again on the next run. A null rationale is now `""`, as an absent one
  already was. Rows outside the rubric are still ignored unread. Found while
  pinning the function's 28 surviving mutants with exact-value tests.
- **`pytest -q` after the README quick start failed four tests.** The
  `*_crops_wired` tests skip a reference photo only when the corpus is absent,
  and took "corpus present" from `data/assets` existing. That directory is
  created by importing `app.database` and filled with demo GLBs by
  `python -m app.seed`, so following the README's Quick start and then its
  Tests section failed four tests on a missing `data/assets/reference/*.jpg`.
  The check now looks at the directory the entry points into, which only the
  corpus provides; with the corpus present, a missing photo still fails.
- **Documented commands that no longer ran as written.** A docs check ran every
  command in `README.md` and `docs/` in a fresh checkout. The fixes: the reproduce
  commands for `score_semantic.py`, `score_structural.py` and `run_dgen.py` gain
  the `--apply` that `app/dbguard.py` now requires (without it each is a dry run
  that exits 2); the Study C′ export's `tee` could not create
  `export_counts.json` (a dated procedural correction in the preregistration);
  the design handoff named a prototype file that does not exist; the coverage
  log's `--crop {pinus,arabidopsis}` expands to two values for a one-value flag. The README now says how to reach the admin tools
  (`/admin/login`; `/admin` answers 401 until you sign in), that rendering
  contact sheets needs Playwright (in no requirements file), and gives the test
  count as ~2,700, not ~2,000.
- **One semantic verdict that could not be written lost the rest of its
  chunk (#195).** `semantic.evaluate_outputs` caught a failed database write
  as that output's error and went on, but the failed flush had already rolled
  back the session's transaction. An output deleted after
  `scripts/score_semantic.py` built its work list (each output costs a render
  and a VLM call, so a run can take hours) fails its verdict's foreign key:
  every later output in the 25-output chunk then paid for its VLM call and
  failed, the chunk's summary still counted the verdicts written before it,
  and the script's commit raised, so those were lost too and the run stopped.
  A failed write of the advisory flag left the verdict behind without it: the
  output counted as scored and as an error, and, holding a current verdict, was
  never queued again, so its flag was never written. Each output's verdict and
  flag are now written in one SAVEPOINT: a write that fails undoes that
  output's rows only, it is one error, and the run goes on. On the SQLite
  database the script uses, each output's rows are now committed when the
  output finishes rather than at the end of its chunk, so a killed run loses
  at most the output in flight. Found while pinning the function's 31
  surviving mutants with exact-value tests.
- **A scan sent in as a mesh with no colour came out grey (#195).**
  `points_to_glb` turns a `.ply` or `.xyz` scan into the point-cloud GLB the
  site shows (`scripts/source_scans.py --render points`). For a mesh file it
  took the points' colours from trimesh's `vertex_colors`, which, for a mesh
  whose file holds no colour, is trimesh's default grey (102, 102, 102) for
  every vertex. That grey was written into the GLB as the scan's own colour, so
  such a scan was drawn dark grey where the same points saved as a cloud were
  drawn in the viewer's default white. A mesh's colours are now read only when
  its file defines some; a mesh with vertex or face colours, and every cloud,
  converts exactly as before. GLBs already hosted are not re-converted. Found
  while pinning the function's 33 surviving mutants with exact-value tests.
- **A gallery check that returned no verdict passed the photo (#195).**
  `qa_reference_image` turns the gallery QA checks' results into the
  `passed_qa` a manifest records. It read a species, subject or independence
  result with no `ok` as approving (`.get("ok", True)`), and a composition
  result with no `isolated` as not isolated: the default-true reading #147
  removed from `passed_qa` itself, one step earlier. A result that does not
  carry its verdict now fails the photo. No check returns such a result today,
  so no verdict the gallery script writes changes; what is gone is a pass that
  was waiting for the first check to leave its flag out. Found while pinning
  the function's 36 surviving mutants with exact-value tests: the last nine
  could only be killed by asserting that pass.
- **Rubric sourcing left abstracts it had fetched unread (#195).**
  `literature_grounded_traits` cut the literature search's results to its cap
  of five before passing over the ones with no abstract or nothing to cite, so
  each such result among the first five cost the taxon one of its five
  readings, and results six to eight, which the live search fetches every time,
  were never read at all. `scripts/build_trait_rubrics.py --dry-run` estimates
  the LLM calls as the results with an abstract, capped at five, so a `--live`
  run could make fewer calls than its dry run printed, down to none, and so
  write a thinner rubric or refuse to write one. The cap now counts
  publications read: a `--live` run reads up to five of the results it can
  use, which is the dry run's estimate, and makes more LLM calls than before
  only where it used to fall short of that, never more than five per taxon. A
  taxon whose first five results are all usable is sourced exactly as before.
  Found while pinning the function's 37 surviving mutants with exact-value
  tests.
- **The photo grader read a yes/no flag that was not a boolean by its
  truthiness (#195).** `_parse_grade` passed the three flags of a
  `record_input_grade` call (`background_ok`, `view_matches_recipe`,
  `fill_ok`) through `bool()`, so a call that sent the string `"false"` or
  `"no"` came back as a yes, with no "VLM: … is false" reason in the grade,
  and a `null` came back as a no the grader never gave. A flag that is not a
  JSON boolean is now refused like the call's other malformed fields (a
  `ValueError` naming the flag and the type it carries), so the input advisor
  records `vlm_error: ValueError` for that photo and falls back to its
  heuristic verdict, as it already did for a growth form or verdict outside
  the tool's enum. Calls whose flags are booleans are unchanged. Found while
  pinning the function's 35 surviving mutants with exact-value tests.
- **A negative accessor index in a GLB was read from the end of the accessor
  list (#195).** `mesh_lod.triangle_count` checked each `indices` and
  `POSITION` reference only against the number of accessors, and Python reads
  a negative list index from the end. So `"indices": -1` counted the file's
  last accessor, whatever it held, as that primitive's triangles, and a
  number that reached back past the start of the list (any negative one, in a
  file with no accessors) raised a bare `IndexError`. `check_lod` takes both
  sides of its 2% triangle floor from this count: a 100,000-triangle source
  that said `"indices": -1` and whose last accessor held 90 elements read as
  30 triangles, under the 1,000 below which the floor is waived, and an LOD
  that kept 300 of them was accepted. A negative reference now names no
  accessor, the same as one past the end: the primitive is counted from its
  vertices, or not at all when `POSITION` names none either. A file whose
  references are all in range counts exactly as before. Found while pinning
  the function's 44 surviving mutants with exact-value tests.
- **A GLB whose accessor pointed outside its BIN chunk was not refused as a
  malformed file (#195).** `hero_points._accessor` checked that an accessor's
  `count` and byte offsets were non-negative integers, then read that range
  without comparing it with the bytes the file holds. With a count or offset
  too large for a C integer, `points_arrays` and `mesh_arrays` raised an
  `OverflowError` from inside numpy, not the `ValueError` these readers raise
  for a bad file; with a smaller overrun they raised numpy's "buffer is
  smaller than requested size", which names neither the fault nor the
  accessor. Both are now a `MalformedGLB` (a `ValueError`) that names the
  accessor, the bytes it needs and the size of the chunk. A GLB that was read
  before is read the same. Found while pinning the function's 35 surviving
  mutants with exact-value tests.
- **A sandbox that could not start was recorded as the model failing (#195).**
  When the program `run_bpy` was told to run did not exist, it returned status
  `error`, which is what a model's failed attempt looks like. A commission
  sweep sent the model "blender binary not found" twice as an error to repair
  in its script, then recorded an `error` attempt against it, which counts in
  pass@1 on /procedural and takes the pair's one row for that protocol; a
  D-Gen run recorded an `error` iteration per round the same way. The message
  named Blender even when the missing program was the sandbox wrapper.
  `run_bpy` now raises `HarnessError` when its command cannot be started at
  all (missing or not executable), so a commission sweep or D-Gen run stops
  with nothing recorded, as a sweep already does when the sandbox preflight or
  our own export fails. Found while pinning the function's 112 surviving
  mutants with exact-value tests.
- **A `.nii` or slice directory that is not a 3-D volume crashed, or was
  refused for the wrong reason (#195).** A CIFTI-2 file (`.dscalar.nii`,
  `.dtseries.nii`) is named `.nii` and nibabel opens it, but it holds no voxel
  grid: `volume_to_glb` raised `AttributeError: 'Cifti2Header' object has no
  attribute 'get_zooms'` instead of the `VolumeConvertError` it documents, so
  `scripts/source_volumetric.py` counted the file as an error, not a skip. A
  NIfTI with one, two, four or more axes (a 2-D image, a time series, one
  volume saved as X by Y by Z by 1) was handed to marching cubes as it was, the
  1-D and 2-D ones with a unit voxel spacing that was made up, and refused
  there as "marching cubes produced no surface: Input volume should be a 3D
  numpy array."; so was a directory whose slices are colour images, or which
  holds one multipage stack. The loader now refuses each of these itself and
  says why: `unreadable NIfTI: ...`, `expected a 3-D NIfTI volume, got shape
  (...)`, `expected 2-D TIFF slices, got a stack of shape (...)`. None of these
  inputs produced a mesh before, so nothing that converted is refused now, and
  a 3-D volume loads exactly as before. Found while pinning `_load_volume`'s
  43 surviving mutants with exact-value tests.
- **A directory of TIFF slices was stacked in text order, and one of `.TIF`
  slices was refused (#195).** `volume_to_glb` on a directory sorted its `.tif`
  slices as text and then appended the `.tiff` ones, so `s10.tif` was stacked
  before `s2.tif` and every `.tif` before any `.tiff`: with unpadded slice
  numbers, or the two extensions mixed, the volume was scrambled and a mesh
  still came out, with no error. A directory whose slices end in `.TIF` or
  `.TIFF` was refused as holding "no .tif/.tiff slices", though a single file
  of that name loaded. The directory reader now takes every slice whatever the
  case of its extension, in the order tifffile's own sequence reader uses: by
  name, each run of digits read as a number. A directory of zero-padded,
  lowercase slices of one extension loads exactly as before.
  `scripts/source_volumetric.py` hands the converter files, never a directory,
  so only a direct call on a directory was affected. Found while pinning
  `_load_volume`'s 43 surviving mutants with exact-value tests.
- **One extracted trait with no usable `expected` value stopped a taxon's
  rubric build (#195).** `parse_extracted` screened the key, class and quote of
  each entry of a `record_extracted_traits` call and passed `expected` on as it
  came: missing, empty, null, or a list, number or object. The rubric build
  (`scripts/build_trait_rubrics.py`) reads `expected` of every trait, so a list
  or a number there raised a bare `AttributeError` in its de-duplication, and a
  missing, null or empty value a `ValueError` in its validation; either way the
  taxon lost every trait the same call had quoted correctly. Such an entry is
  now dropped, as an entry with no key, no scored class or no verbatim quote
  already was. Entries that state a value are unchanged. Found while pinning
  the function's 36 surviving mutants with exact-value tests.
- **An image naming a bufferView the file does not have was relabelled as
  WebP, or stopped the export (#195).** `texture_downscale.downscale_glb`
  skipped an image whose `bufferView` index was past the last view and checked
  nothing else about it. An index of -1 passed, and Python read it as the last
  view: the image was counted as resized and relabelled `image/webp` while no
  view's bytes had changed. Any other negative index, and one that is not an
  integer (`"1"`, `1.0`), raised an IndexError or TypeError; the public export
  catches ValueError there to name the asset, so these ended it with a
  traceback that names none. Such an image is now skipped and its entry left
  as it came, as an index past the end already was, and a file with nothing
  else to shrink is returned untouched. Files whose images name real views are
  unchanged. Found while pinning the function's 70 surviving mutants with
  exact-value tests.
- **A texture whose transparency is not an alpha channel came back opaque
  (#195).** `texture_downscale.downscale_glb`, which shrinks textures for the
  public export and the texture LOD, chose between RGBA and RGB by looking for
  an alpha band. A PNG can also keep its transparency in a tRNS chunk: a
  palette with alpha, or one colour or grey level marked see-through. An
  oversized texture of that kind was re-encoded as opaque RGB, so whatever it
  cut away came back solid. The choice now follows Pillow's
  `has_transparency_data`, which covers all three, and the texture keeps its
  transparency. Textures with an alpha channel and opaque textures encode to
  the same bytes as before. Found while pinning the function's 70 surviving
  mutants with exact-value tests.
- **A long `Retry-After` held an image-to-3D request for as long as the provider
  said (#195).** `image3d._send_with_retry` slept the header's number as given,
  on each retry, so a maintenance page's `Retry-After: 3600` held one fal,
  Replicate or NVS request for four hours before its 503 came back. The budget
  of the generate functions (300 s by default) is only checked between polls,
  so it could not cut the wait short; and a value of 9223372037 or more raised
  `OverflowError` from `time.sleep`. The wait is now the header's number up to
  60 s: a longer one waits 60 s and asks again, so a provider that keeps asking
  for more gets its error back after four waits, 240 s. One case is worse than
  before: a request the provider would have served after more than four minutes
  used to complete, however long that took, and now fails at that point. Waits
  of a minute or less are unchanged.
- **A `Retry-After` of digits that are not ASCII ended an image-to-3D job with a
  `ValueError` (#195).** The fal, Replicate and NVS transports retry through
  `image3d._send_with_retry`, which read the header as a wait whenever
  `str.isdigit()` was true of it. That is also true of "²" or "①", which
  `float()` cannot read, so a 429, 500, 502, 503 or 504, or a flaky 403,
  carrying one raised `ValueError: could not convert string to float` instead
  of being retried. Only ASCII digits (HTTP's delay-seconds) are now read as a
  wait; any other value leaves the exponential backoff in place, as an
  HTTP-date already did. Digits of other scripts that `float()` could read ("٣"
  was a 3 s wait) now get the backoff too. Found while pinning the function's
  38 surviving mutants with exact-value tests.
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
- **The trait judge (`scripts/trait_judge.py`) judged stale sheets, ignored
  `--max` and ended on one bad rubric.** When a contact sheet's re-render
  failed, the old sheet (a picture of the mesh before its last rewrite) was
  still sent to the VLM and verdicts were stored on it; the render failure now
  fails that output. `--max N` counted only outputs that wrote a verdict, so a
  judge that answered with nothing new, or whose answer failed to parse, let
  every queued output through to the paid API; it now caps the outputs sent to
  the judge. A rubric whose `traits_json` parsed but was not a list of traits
  with string `key` and `trait_class` stopped the whole run (and `--dry-run`)
  with a `KeyError`/`TypeError`; that rubric is now logged at ERROR and its
  task left out, and a rubric that does not parse is logged instead of being
  skipped silently. A task named twice (`--tasks 7,7`, or two rubrics on one
  task) was queued twice and doubled the dry-run estimate. The summary's
  `written` count included rows rolled back when an output failed part-way or
  lost a race with a concurrent run.
- **A failed spotlight render no longer replaces the model's critic note.**
  `scripts/render_spotlight.py` recorded a failed render by writing
  `render failed: <exception>` into `Critique.critic_note`, which the public
  spotlight page shows as the critique, and a later good render left it there.
  The failure now sets `status="error"` and is printed to stderr with the
  output id; a good render clears a note this script stored that way. One bad
  output no longer stops the batch: an id with no output (the foreign key
  refused the error row), a locked database, or a `Critique` row inserted at
  the same moment by `render_thumbnails.py` each raised out of the loop. The
  capture now finds GLBs whose file names hold `#`, `?`, `%`, `"` or `\`,
  refuses a path outside the asset directory instead of rendering a different
  file, and closes its page on a timeout and its browser, Playwright driver
  and local server when the run ends.
- **The home and arena hero counts and the README headline leave out
  app-hidden generators.** `_hero_stats` counted every `kind="model"`
  generator, and every visible output, including the internal-only generators
  the rest of the app never shows (`config.APP_HIDDEN_GENERATOR_SLUGS`, e.g.
  `trellis`, plus the hidden sources and paradigms); `scripts/readme_stats.py`
  counted their outputs and listed them as entrants. Both now exclude
  `service.app_hidden_generator_ids()`, the set every other public page
  already hides.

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
