"""Exact value for `service.accepted_trait_classes`, the kappa-gated classes scoring counts.

No test read it beside a class that failed the gate, so the `accepted` filter could change
unseen. This compares the whole set on a private in-memory database.
"""

from __future__ import annotations

from app import service
from app.models import TraitCalibration
from tests._service_db import close_db, new_db


def test_only_accepted_classes():
    db = new_db()
    try:
        assert service.accepted_trait_classes(db) == set()
        db.add_all(
            [
                TraitCalibration(trait_class="color", kappa=0.8, n=30, accepted=True),
                TraitCalibration(trait_class="habit", kappa=0.2, n=30, accepted=False),
                TraitCalibration(trait_class="organ_shape", kappa=0.7, n=25, accepted=True),
            ]
        )
        db.commit()
        assert service.accepted_trait_classes(db) == {"color", "organ_shape"}
    finally:
        close_db(db)
