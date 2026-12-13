"""Exact values for `service.completeness_rows`, the rows of /api/completeness.json.

No test compared its rows whole, so the taxon lookup through the output's task rubric, the
`None`s for a missing rubric or a deleted output, and every key of a row could change unseen.
This compares the whole list on a private in-memory database.
"""

from __future__ import annotations

from app import service
from app.models import Completeness
from tests._service_db import cat, close_db, fk_off, gen, new_db, out, task
from tests._service_trait_rows import rubric


def test_the_whole_list():
    db = new_db()
    try:
        assert service.completeness_rows(db) == []
        c = cat(db, "plants")
        with_rubric, without = task(db, c), task(db, c)
        rubric(db, with_rubric, taxon="Rosa rugosa")
        g1, g2 = gen(db, "g1"), gen(db, "g2")
        o1, o2 = out(db, with_rubric, g1), out(db, without, g2)
        db.add_all(
            [
                Completeness(output_id=o1.id, category="complete", score=0.75),
                Completeness(output_id=o2.id, category="fragment", score=None),
            ]
        )
        fk_off(db)
        db.add(Completeness(output_id=9999, category="partial-organism", score=0.5))
        db.commit()
        assert service.completeness_rows(db) == [
            {
                "output_id": o1.id,
                "taxon": "Rosa rugosa",
                "generator_id": g1.id,
                "category": "complete",
                "score": 0.75,
            },
            {
                "output_id": o2.id,
                "taxon": None,
                "generator_id": g2.id,
                "category": "fragment",
                "score": None,
            },
            {
                "output_id": 9999,
                "taxon": None,
                "generator_id": None,
                "category": "partial-organism",
                "score": 0.5,
            },
        ]
    finally:
        close_db(db)
