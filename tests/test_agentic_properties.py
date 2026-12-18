"""Property tests for `app.agentic`'s main invariants (2026-12-15 module review).

Every test is derandomized, so a failure is the same example on every run. No Blender, GPU or
network is used: every model call, sandbox run and render is an in-process stand-in, and each
`agentic_generate` example gets its own in-memory database (tests/_service_db.py).

Invariants:
- `agentic_slug` is a path- and URL-safe slug, and a fixpoint of itself.
- `_render_env` keeps exactly the parent's non-secret names, as the generation sandbox does.
- `critique_prompt` names every required organ of a known taxon, with its count when > 1.
- `vision_complete` sends the image's exact bytes, sleeps 1, 2, 4... between failed attempts,
  and makes at most `max_retries` attempts.
- `agentic_generate` adopts exactly the valid revisions, renders the latest valid mesh each
  round, stores that mesh, and on a failure at any stage stores nothing (no row, no generator,
  no file) and leaves the session usable.
"""

from __future__ import annotations

import base64
import json
import re
import sys
import tempfile
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from app import agentic, commission
from app.models import Category, Generator, ModelOutput, Task
from app.organ_inventory import ORGAN_INVENTORY

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _service_db import close_db, new_db  # noqa: E402


def _settings(n: int):
    return settings(
        max_examples=n,
        derandomize=True,
        database=None,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
    )


FAST = _settings(300)
SLOW = _settings(60)

_SLUG_TAIL = re.compile(r"(?:[a-z0-9]+(?:-[a-z0-9]+)*)?")

# --- agentic_slug -------------------------------------------------------------------------------


@FAST
@given(st.text())
def test_agentic_slug_is_a_safe_fixpoint(model_id):
    slug = agentic.agentic_slug(model_id)

    assert slug.startswith("agentic-")
    tail = slug[len("agentic-") :]
    assert _SLUG_TAIL.fullmatch(tail), slug
    assert agentic.agentic_slug(tail) == slug  # slugging a slug changes nothing


@FAST
@given(st.text(alphabet=st.characters(max_codepoint=127)))
def test_agentic_slug_ignores_ascii_case(model_id):
    # ASCII only: Unicode case maps are not one-to-one ("ß".upper() is "SS").
    assert agentic.agentic_slug(model_id.upper()) == agentic.agentic_slug(model_id.lower())


@pytest.mark.parametrize(
    ("model_id", "slug"),
    [
        ("openai/gpt-5.1", "agentic-openai-gpt-5-1"),
        ("anthropic/claude-opus-4.8", "agentic-anthropic-claude-opus-4-8"),
        ("x-ai/grok-4.20", "agentic-x-ai-grok-4-20"),
        ("Qwen/Qwen3:free", "agentic-qwen-qwen3-free"),
        ("--a//b--", "agentic-a-b"),
        ("../../etc/passwd", "agentic-etc-passwd"),
        ("", "agentic-"),
    ],
)
def test_agentic_slug_table(model_id, slug):
    assert agentic.agentic_slug(model_id) == slug


# --- _render_env --------------------------------------------------------------------------------

_ENV_NAME = st.text(
    alphabet=st.characters(blacklist_characters="=\x00", blacklist_categories=("Cs",)),
    min_size=1,
    max_size=24,
)
_SECRETISH = st.sampled_from(
    ["BIO3D_DATABASE_URL", "OPENROUTER_API_KEY", "gh_token", "Db_Password", "A_SECRET_B"]
)


@FAST
@given(st.dictionaries(st.one_of(_ENV_NAME, _SECRETISH), st.text(max_size=8), max_size=12))
def test_render_env_keeps_exactly_the_non_secret_names(monkeypatch, env):
    monkeypatch.setattr(agentic.os, "environ", env)

    out = agentic._render_env("/in.glb", "/out.png")

    def secret(k):
        return k in commission._SECRET_ENV_EXACT or any(
            m in k.upper() for m in commission._SECRET_ENV_MARKERS
        )

    kept = {k: v for k, v in env.items() if not secret(k)}
    assert out == {**kept, "IN_GLB": "/in.glb", "OUT_PNG": "/out.png"}
    sandbox = commission._sandbox_env("/x.glb", base_env=env)
    assert {k: v for k, v in out.items() if k not in ("IN_GLB", "OUT_PNG")} == {
        k: v for k, v in sandbox.items() if k != "OUT_GLB"
    }


# --- critique_prompt ----------------------------------------------------------------------------


@pytest.mark.parametrize("species", sorted(ORGAN_INVENTORY))
def test_critique_names_every_required_organ_of_a_known_taxon(species):
    common = commission.SPECIES_COMMON[species]
    prompt = agentic.critique_prompt(species, common)

    assert f"of a {common} ({species})" in prompt
    for organ in ORGAN_INVENTORY[species].organs:
        if not organ.required:
            continue
        shown = f"{organ.visual} (×{organ.complement})" if organ.complement > 1 else organ.visual
        assert shown in prompt
    assert "every structure it should have" not in prompt
    assert prompt.endswith("No explanation, no markdown.")


@FAST
@given(st.text(max_size=40), st.text(max_size=40))
def test_critique_of_an_unknown_taxon_asks_for_every_structure(species, common):
    if species in ORGAN_INVENTORY:
        return
    prompt = agentic.critique_prompt(species, common)

    assert f"of a {common} ({species})" in prompt
    assert "a specimen should show every structure it should have)" in prompt


# --- vision_complete ----------------------------------------------------------------------------


class _Resp:
    def __init__(self, text):
        self.text = text

    def raise_for_status(self):
        pass

    def json(self):
        return {"choices": [{"message": {"content": self.text}}]}


@FAST
@given(
    image=st.binary(max_size=256),
    max_retries=st.integers(min_value=1, max_value=6),
    failures=st.integers(min_value=0, max_value=7),
)
def test_vision_complete_retries_with_doubling_backoff(image, max_retries, failures):
    calls, sleeps = [], []
    errors = [ConnectionError(f"attempt {i}") for i in range(failures)]

    def post(url, *, headers, json, timeout):
        calls.append(json)
        if len(calls) <= failures:
            raise errors[len(calls) - 1]
        return _Resp("reply")

    if failures < max_retries:
        out = agentic.vision_complete(
            post, "m", "p", image, api_key="k", max_retries=max_retries, sleep_fn=sleeps.append
        )
        assert out == "reply"
        assert len(calls) == failures + 1
        assert sleeps == [2**i for i in range(failures)]
    else:
        with pytest.raises(ConnectionError) as caught:
            agentic.vision_complete(
                post, "m", "p", image, api_key="k", max_retries=max_retries, sleep_fn=sleeps.append
            )
        assert caught.value is errors[max_retries - 1]
        assert len(calls) == max_retries
        assert sleeps == [2**i for i in range(max_retries - 1)]

    for sent in calls:
        url = sent["messages"][0]["content"][1]["image_url"]["url"]
        assert url.startswith("data:image/png;base64,")
        assert base64.b64decode(url.split(",", 1)[1], validate=True) == image


# --- agentic_generate ---------------------------------------------------------------------------

# A revision is either a valid mesh (its vertex count) or one of run_bpy's failure statuses.
_REVISION = st.one_of(
    st.integers(min_value=1, max_value=10**6),
    st.sampled_from(["invalid_mesh", "script_error", "timeout", "error"]),
)


class _Harness:
    """Stand-ins for the four injected functions. `outcomes[i]` decides run i: an int is a valid
    mesh with that many vertices (its file holds `mesh-i`), a string is that failure status."""

    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.runs, self.renders, self.visions, self.completes = [], [], [], []

    def complete(self, prompt):
        self.completes.append(prompt)
        return "```python\nbuild()\n```"

    def vision(self, prompt, png):
        self.visions.append((prompt, png))
        return f"```python\nrevise({len(self.visions)})\n```"

    def run(self, script, out_glb):
        i = len(self.runs)
        self.runs.append((script, out_glb))
        outcome = self.outcomes[i]
        if isinstance(outcome, int):
            Path(out_glb).write_bytes(f"mesh-{i}".encode())
            return {"status": "ok", "glb_path": out_glb, "mesh_stats": {"vertices": outcome}}
        return {"status": outcome, "glb_path": None, "mesh_stats": {}}

    def render(self, glb_path):
        self.renders.append(Path(glb_path).read_bytes())
        return b"png:" + Path(glb_path).read_bytes()


def _db_with_task():
    db = new_db()
    cat = Category(slug="plants", name="P")
    db.add(cat)
    db.flush()
    task = Task(category_id=cat.id, title="t", prompt="p")
    db.add(task)
    db.commit()
    return db, task.id


def _generate(db, task_id, h, asset_dir, n_iters):
    return agentic.agentic_generate(
        db,
        model_id="lab/model-1",
        task_id=task_id,
        species="Zea mays",
        common="maize (corn)",
        complete_fn=h.complete,
        vision_fn=h.vision,
        run_fn=h.run,
        render_fn=h.render,
        asset_dir=asset_dir,
        n_iters=n_iters,
    )


@SLOW
@given(v0=st.integers(min_value=1, max_value=10**6), revisions=st.lists(_REVISION, max_size=5))
def test_agentic_generate_adopts_exactly_the_valid_revisions(v0, revisions):
    outcomes = [v0, *revisions]
    n_iters = len(outcomes)
    h = _Harness(outcomes)
    db, task_id = _db_with_task()
    try:
        with tempfile.TemporaryDirectory() as asset_dir:
            rep = _generate(db, task_id, h, asset_dir, n_iters)

            valid = [i for i, o in enumerate(outcomes) if isinstance(o, int)]
            expected_vertices = [outcomes[i] for i in valid]
            assert rep == {
                "status": "ok",
                "model_id": "lab/model-1",
                "task_id": task_id,
                "n_iterations": len(valid),
                "output_id": rep["output_id"],
            }
            # One generation, then one render + critique + run per revise round.
            assert len(h.completes) == 1 and len(h.runs) == n_iters
            assert len(h.visions) == len(h.renders) == n_iters - 1
            # Each round renders the latest valid mesh before it.
            for rnd in range(1, n_iters):
                latest = max(i for i in valid if i < rnd)
                assert h.renders[rnd - 1] == f"mesh-{latest}".encode()
                assert h.visions[rnd - 1][1] == b"png:" + f"mesh-{latest}".encode()
            # The stored GLB is the last valid mesh, and the row says how it got there.
            (out,) = db.query(ModelOutput).all()
            assert out.asset_path == f"agentic/agentic-lab-model-1_{task_id}.glb"
            stored = (Path(asset_dir) / out.asset_path).read_bytes()
            assert stored == f"mesh-{valid[-1]}".encode()
            assert json.loads(out.meta_json) == {
                "model_id": "lab/model-1",
                "modality": "agentic",
                "n_iterations": len(valid),
                "iter_vertices": expected_vertices,
            }
            assert (out.source, out.title) == ("agentic:lab/model-1", "lab/model-1 (agentic)")
            # A second call for the pair spends nothing.
            h2 = _Harness(outcomes)
            again = _generate(db, task_id, h2, asset_dir, n_iters)
            assert again == {
                "status": "skipped_exists",
                "model_id": "lab/model-1",
                "task_id": task_id,
            }
            assert h2.completes == h2.runs == []
    finally:
        close_db(db)


@SLOW
@given(
    status=st.sampled_from(["invalid_mesh", "script_error", "timeout", "error"]),
    n_iters=st.integers(min_value=1, max_value=4),
)
def test_a_failed_first_mesh_spends_no_revision_and_stores_no_output(status, n_iters):
    h = _Harness([status] * n_iters)
    db, task_id = _db_with_task()
    try:
        with tempfile.TemporaryDirectory() as asset_dir:
            rep = _generate(db, task_id, h, asset_dir, n_iters)
            assert rep == {"status": status, "model_id": "lab/model-1", "task_id": task_id}
            assert len(h.runs) == 1 and h.renders == [] and h.visions == []
            assert db.query(ModelOutput).count() == 0
            assert list(Path(asset_dir).rglob("*")) == []
    finally:
        close_db(db)


class _Boom(RuntimeError):
    pass


@SLOW
@given(
    n_iters=st.integers(min_value=1, max_value=4),
    stage=st.sampled_from(["complete", "run", "render", "vision", "commit"]),
    at=st.integers(min_value=0, max_value=3),
)
def test_a_failure_at_any_stage_stores_nothing_and_the_session_goes_on(n_iters, stage, at):
    h = _Harness([7] * n_iters)
    # Fail the `at`-th call of the stage (clamped to the calls that stage gets).
    stage_calls = {"complete": 1, "run": n_iters, "render": n_iters - 1, "vision": n_iters - 1}
    if stage != "commit" and stage_calls[stage] == 0:
        return  # with one iteration there is no render or critique to fail
    target = min(at, stage_calls.get(stage, 1) - 1)
    seen = {"n": 0}

    def failing(fn):
        def wrapper(*a):
            if seen["n"] == target:
                raise _Boom(stage)
            seen["n"] += 1
            return fn(*a)

        return wrapper

    db, task_id = _db_with_task()
    try:
        with tempfile.TemporaryDirectory() as asset_dir:
            kw = dict(
                model_id="lab/model-1",
                task_id=task_id,
                species="Zea mays",
                common="maize (corn)",
                complete_fn=h.complete,
                vision_fn=h.vision,
                run_fn=h.run,
                render_fn=h.render,
                asset_dir=asset_dir,
                n_iters=n_iters,
            )
            if stage == "commit":
                real_commit = db.commit
                db.commit = failing(real_commit)
            else:
                kw[f"{stage}_fn"] = failing(kw[f"{stage}_fn"])

            with pytest.raises(_Boom):
                agentic.agentic_generate(db, **kw)
            if stage == "commit":
                db.commit = real_commit

            db.commit()  # what the batch's next pair does
            assert db.query(ModelOutput).count() == 0
            assert db.query(Generator).count() == 0
            assert [p for p in Path(asset_dir).rglob("*") if p.is_file()] == []

            # The pair is still open, and the same session records it.
            rep = _generate(db, task_id, _Harness([7] * n_iters), asset_dir, n_iters)
            assert rep["status"] == "ok" and rep["n_iterations"] == n_iters
            assert db.query(ModelOutput).count() == 1
    finally:
        close_db(db)
