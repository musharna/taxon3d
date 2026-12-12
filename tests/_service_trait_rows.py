"""Trait rows for the `app.service` Mode-C exact-value tests (#195), on `tests/_service_db.py`'s
private database: one rubric per task, verdicts keyed as the scorer writes them."""

from __future__ import annotations

from app.models import TraitRubric, TraitVerdict


def rubric(db, t, taxon: str = "Rosa") -> TraitRubric:
    r = TraitRubric(taxon=taxon, task_id=t.id, traits_json="[]")
    db.add(r)
    db.flush()
    return r


def verdict(db, o, r, key: str, cls: str, v: str, judge: str = "judge-a") -> TraitVerdict:
    tv = TraitVerdict(
        output_id=o.id, rubric_id=r.id, trait_key=key, trait_class=cls, verdict=v, judge_model=judge
    )
    db.add(tv)
    db.flush()
    return tv
