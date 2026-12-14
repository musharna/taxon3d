"""Row builders and fakes for the `app.recon_service` exact-value tests (#195).

The private in-memory database comes from `tests._service_db` (see its docstring for why the
shared suite database cannot be compared whole). These add the Mode-B rows: a ReconTask binding,
a Metric with every column the boards read, an OrganMetric, and a storage fake that records the
paths it is asked for and hands back a fixed URL per path, so no real asset directory or bucket
is touched.
"""

from __future__ import annotations

from app.models import Metric, OrganMetric, Rating, ReconTask


def recon(db, t, slug: str, name: str = "") -> ReconTask:
    rt = ReconTask(task_id=t.id, species_slug=slug, species_name=name)
    db.add(rt)
    db.flush()
    return rt


def metric(db, o, **kw) -> Metric:
    m = Metric(output_id=o.id, **kw)
    db.add(m)
    db.flush()
    return m


def organ(db, o, **kw) -> OrganMetric:
    om = OrganMetric(output_id=o.id, **kw)
    db.add(om)
    db.flush()
    return om


def rating(db, g, c, *, category=None, bt: float = 1000.0, n_games: int = 5) -> Rating:
    r = Rating(
        generator_id=g.id,
        category_id=category.id if category is not None else None,
        criterion_id=c.id,
        bt_score=bt,
        n_games=n_games,
    )
    db.add(r)
    db.flush()
    return r


def count_name_scans(monkeypatch) -> list:
    """Wrap the real `generator_display_names` as recon_service sees it; returns the call log.

    The scan reads every generator, so a board builds it once and threads it through
    `_gen_name`; a board that rescans per row returns the same labels, only slower."""
    from app import recon_service

    real = recon_service.generator_display_names
    log = []

    def counted(db):
        log.append(db)
        return real(db)

    monkeypatch.setattr(recon_service, "generator_display_names", counted)
    return log


class FakeStorage:
    """A storage backend stand-in: `read` returns `blobs[path]` (or raises a missing-file
    error), `url_for` returns `/u/<path>`, `exists` checks `present`. Every call is logged."""

    def __init__(self, blobs=None, present=()):
        self.blobs = dict(blobs or {})
        self.present = set(present)
        self.calls: list[tuple[str, str]] = []

    def read(self, path):
        self.calls.append(("read", path))
        if path not in self.blobs:
            raise FileNotFoundError(f"no asset at {path}")
        return self.blobs[path]

    def url_for(self, path):
        self.calls.append(("url_for", path))
        return f"/u/{path}"

    def exists(self, path):
        self.calls.append(("exists", path))
        return path in self.present
