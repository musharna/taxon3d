"""Shared seed + Message-Batches fake for the scripts/judge_vlm.py tests.

Every seed mints its own uniquely-tagged category/task/generators, so tests that share the
suite's one SQLite file never see each other's rows, and every count is scoped to the task the
seed returns (other test files leave active tasks behind that the full grid would also walk).
"""

from __future__ import annotations

import uuid
from types import SimpleNamespace as NS

from app.models import Category, Criterion, Generator, ModelOutput, Task


def overall(db) -> Criterion:
    crit = db.query(Criterion).filter_by(slug="overall").first()
    if crit is None:
        crit = Criterion(slug="overall", name="Overall", description="d")
        db.add(crit)
        db.flush()
    return crit


def seed_task(db, gen_of_output, *, active=False):
    """One task whose outputs belong to the named generators, one label per output.

    Inactive by default: enumerate_sample ignores `active`, and an active task left behind
    would join the full grid that other test files run over every active task.

    `["a", "a", "b"]` makes two outputs of generator a and one of b. Returns
    (task, [output ids in creation order], {output_id: generator_id}, criterion)."""
    tag = uuid.uuid4().hex[:10]
    cat = Category(slug=f"jvr-{tag}", name="C")
    db.add(cat)
    db.flush()
    crit = overall(db)
    task = Task(category_id=cat.id, title=f"jvr-{tag}", prompt="p", active=active)
    db.add(task)
    db.flush()
    gens: dict[str, int] = {}
    out_ids: list[int] = []
    gen_of: dict[int, int] = {}
    for idx, label in enumerate(gen_of_output):
        if label not in gens:
            g = Generator(slug=f"jvr-{tag}-{label}", name=f"{tag}-{label}")
            db.add(g)
            db.flush()
            gens[label] = g.id
        o = ModelOutput(
            task_id=task.id,
            generator_id=gens[label],
            asset_path=f"jvr/{tag}/{idx}.glb",
            asset_format="glb",
            source="api:fal:trellis",
        )
        db.add(o)
        db.flush()
        out_ids.append(o.id)
        gen_of[o.id] = gens[label]
    db.commit()
    return task, out_ids, gen_of, crit


def key(row) -> tuple:
    return (row["swap_group"], row["output_a_id"], row["output_b_id"])


class StrictBatches:
    """A fake `client.messages.batches` that enforces what the real Batch API enforces.

    The Message Batches API refuses a create whose requests repeat a `custom_id` (each must be
    unique within the batch), so this fake refuses it too: a fake that accepted it would hide a
    whole-run abort. retrieve() reports 'ended'; results() yields one succeeded verdict per
    request, answering with the tool the request forced."""

    def __init__(self, winner="a"):
        self.winner = winner
        self.batches: list[list[dict]] = []

    def create(self, requests):
        reqs = list(requests)
        ids = [r["custom_id"] for r in reqs]
        if len(ids) != len(set(ids)):
            raise ValueError("400 invalid_request_error: custom_id must be unique in a batch")
        self.batches.append(reqs)
        return NS(id=f"batch_{len(self.batches)}")

    def retrieve(self, batch_id):
        return NS(id=batch_id, processing_status="ended")

    def results(self, batch_id):
        reqs = self.batches[int(batch_id.split("_")[1]) - 1]
        for r in reqs:
            tool = r["params"]["tool_choice"]["name"]
            block = NS(type="tool_use", name=tool, input={"winner": self.winner, "rationale": "r"})
            yield NS(
                custom_id=r["custom_id"],
                result=NS(type="succeeded", message=NS(content=[block])),
            )
