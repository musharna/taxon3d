"""Exact values for `service.generator_display_names`, the label every board shows.

Its tests read one or two labels off the shared corpus, so the "via <provider>" rule (shown only
when a base name is shared), the slug suffix that separates names still colliding (and its
first-dash split), and the label of a generator with no outputs could change unseen. One
roster here exercises each rule and the whole map is compared with a literal.
"""

from __future__ import annotations

import pytest

from app import service
from tests._service_db import cat, close_db, gen, new_db, out, task


@pytest.fixture
def db():
    s = new_db()
    yield s
    close_db(s)


def test_the_whole_map(db):
    t = task(db, cat(db, "plants"))
    rows = [
        ("trellis-fal", "TRELLIS (fal)", "api:fal"),
        ("trellis-rep", "TRELLIS (Replicate)", "api:replicate"),
        ("hunyuan-fal", "Hunyuan3D v3 (fal)", "api:fal"),
        ("rodin-fal", "Rodin (fal)", "recon:fal"),
        ("rodin", "Rodin", "bio3d-arena"),
        ("xfrog-AG15-s2", "XfrogPlants (botanical)", "found:xfrog"),
        ("xfrog-AG16", "XfrogPlants (botanical)", "found:xfrog"),
        ("dupa", "Dup", "bio3d-arena"),
        ("dupb", "Dup", "bio3d-arena"),
        ("solo", "Solo (fal)", None),
    ]
    ids = {}
    for slug, name, source in rows:
        g = gen(db, slug, name)
        ids[slug] = g.id
        if source is not None:
            out(db, t, g, source=source)
    db.commit()
    assert service.generator_display_names(db) == {
        ids["trellis-fal"]: "TRELLIS via fal",
        ids["trellis-rep"]: "TRELLIS via Replicate",
        ids["hunyuan-fal"]: "Hunyuan3D v3",
        ids["rodin-fal"]: "Rodin via fal",
        ids["rodin"]: "Rodin",
        ids["xfrog-AG15-s2"]: "XfrogPlants (botanical) · AG15-s2",
        ids["xfrog-AG16"]: "XfrogPlants (botanical) · AG16",
        ids["dupa"]: "Dup · dupa",
        ids["dupb"]: "Dup · dupb",
        ids["solo"]: "Solo (fal)",
    }


def test_no_generators_is_an_empty_map(db):
    assert service.generator_display_names(db) == {}
