"""Exact values for `recon_service.agreement`, the vote-versus-metric panel of a recon task.

One database holds every case the collapse and the rating lookup separate: a method with two
recons (its best counts), a category-scoped 'overall' rating beside a global one (scoped wins),
a global rating alone, a rating with no games, one with a single game, a rating under another
criterion and under another category, and recons that are gold, errored, unscored, chamfer-less
or on another task. The whole returned dict is compared with a literal, then each status
boundary (empty, insufficient, no_votes, ok at exactly two), a rating only in another category,
a generator whose row is gone, and the scoped-over-global preference under a query plan that
reads ratings in storage order, each on its own database.
"""

from __future__ import annotations

import pytest
from sqlalchemy import select, text

from app import recon_service
from app.models import Generator, Rating
from tests._recon_db import count_name_scans, metric, rating
from tests._service_db import cat, close_db, crit, fk_off, gen, new_db, out, task


@pytest.fixture
def db():
    s = new_db()
    yield s
    close_db(s)


def _scored(db, t, g, chamfer, **kw):
    o = out(db, t, g, **kw)
    metric(db, o, status="ok", chamfer=chamfer)
    return o


def test_whole_panel(db, monkeypatch):
    scans = count_name_scans(monkeypatch)
    overall, other_crit = crit(db, "overall"), crit(db, "other")
    plants, fungi = cat(db, "plants"), cat(db, "fungi")
    t, other_task = task(db, plants, "T"), task(db, plants, "Other")
    ga, gb, gc, gd, ge, gf, gg = (
        gen(db, s, s.upper()) for s in ("ga", "gb", "gc", "gd", "ge", "gf", "gg")
    )

    # Never entries, stored first so a skip that ended the scan would lose every entry: gold,
    # errored, unscored, no chamfer, another task.
    _scored(db, t, ge, 0.001, is_gold=True)
    metric(db, out(db, t, ge), status="error", chamfer=0.002)
    out(db, t, ge)
    metric(db, out(db, t, gf), status="ok", chamfer=None)
    _scored(db, other_task, gf, 0.003)
    _scored(db, t, ga, 0.3)
    _scored(db, t, ga, 0.1)  # GA's best: replaces 0.3
    _scored(db, t, ga, 0.2)  # not better: kept at 0.1
    _scored(db, t, gb, 0.2)
    _scored(db, t, gc, 0.4)
    _scored(db, t, gd, 0.05)
    _scored(db, t, gg, 0.3)

    rating(db, ga, overall, category=None, bt=900)  # global, stored first
    rating(db, ga, overall, category=plants, bt=1200)  # category-scoped: preferred
    rating(db, ga, other_crit, category=plants, bt=5000)  # another criterion: ignored
    rating(db, gb, overall, category=None, bt=1300, n_games=3)  # global only: used
    rating(db, gc, overall, category=plants, bt=2000, n_games=0)  # no games: no vote rank
    rating(db, gc, overall, category=fungi, bt=9000, n_games=9)  # another category: ignored
    rating(db, gd, overall, category=plants, bt=1000, n_games=1)
    rating(db, gg, overall, category=plants, bt=1100)
    rating(db, ge, overall, category=plants, bt=9999)  # no entry: never ranked
    db.commit()

    # Metric ranks GD .05, GA .1, GB .2, GG .3, GC .4; vote ranks GB 1300, GA 1200, GG 1100,
    # GD 1000. Common (1,4) (2,2) (3,1) (4,3): Pearson -0.4.
    assert recon_service.agreement(db, t.id) == {
        "status": "ok",
        "spearman": -0.4,
        "n": 4,
        "n_methods": 5,
        "rows": [
            {"generator": "GD", "metric_rank": 1, "vote_rank": 4, "disagree": True},
            {"generator": "GA", "metric_rank": 2, "vote_rank": 2, "disagree": False},
            {"generator": "GB", "metric_rank": 3, "vote_rank": 1, "disagree": True},
            {"generator": "GG", "metric_rank": 4, "vote_rank": 3, "disagree": True},
            {"generator": "GC", "metric_rank": 5, "vote_rank": None, "disagree": False},
        ],
    }
    assert scans == [db]  # one name scan for the whole panel, not one per method


def _plan_in_storage_order(db):
    """Steer SQLite off its MULTI-INDEX OR plan for the rating lookup.

    That plan reads the `category_id = ?` term before the `IS NULL` term, so it returns the
    scoped rating first with or without the ORDER BY; Postgres (a supported backend) makes no
    such promise. Planner statistics that call the (generator, category, criterion) and
    category indexes unselective make SQLite read the criterion index instead, in storage
    order, so only the ORDER BY puts the scoped rating first."""
    db.execute(text("ANALYZE"))
    db.execute(
        text(
            "UPDATE sqlite_stat1 SET stat = '1000000 1000000 1000000 1000000' "
            "WHERE idx = 'sqlite_autoindex_rating_1'"
        )
    )
    db.execute(
        text("UPDATE sqlite_stat1 SET stat = '1000000 1000000' WHERE idx = 'ix_rating_category_id'")
    )
    db.execute(text("ANALYZE sqlite_schema"))
    db.commit()


def test_the_scoped_rating_wins_whatever_order_the_database_reads_them_in(db):
    c = crit(db, "overall")
    plants = cat(db, "plants")
    t = task(db, plants)
    ga, gb = gen(db, "ga", "GA"), gen(db, "gb", "GB")
    _scored(db, t, ga, 0.1)
    _scored(db, t, gb, 0.2)
    rating(db, ga, c, category=None, bt=2000)  # global, stored first: would put GA first
    rating(db, ga, c, category=plants, bt=900)  # scoped: GA second
    rating(db, gb, c, category=plants, bt=1000)
    db.commit()
    _plan_in_storage_order(db)
    # The plan really reads the global row first: the lookup without its ORDER BY gets it.
    unordered = select(Rating.bt_score).where(
        Rating.generator_id == ga.id,
        Rating.criterion_id == c.id,
        (Rating.category_id == plants.id) | (Rating.category_id.is_(None)),
    )
    assert db.execute(unordered).scalars().first() == 2000

    assert recon_service.agreement(db, t.id)["rows"] == [
        {"generator": "GA", "metric_rank": 1, "vote_rank": 2, "disagree": True},
        {"generator": "GB", "metric_rank": 2, "vote_rank": 1, "disagree": True},
    ]


def test_a_rating_in_another_category_only_is_no_vote(db):
    c = crit(db, "overall")
    fungi, plants = cat(db, "fungi"), cat(db, "plants")
    t = task(db, plants)
    ga, gb = gen(db, "ga", "GA"), gen(db, "gb", "GB")
    _scored(db, t, ga, 0.1)
    _scored(db, t, gb, 0.2)
    rating(db, ga, c, category=plants, bt=1000)
    rating(db, gb, c, category=fungi, bt=1100, n_games=9)  # votes, but not in this category
    db.commit()
    assert recon_service.agreement(db, t.id) == {
        "status": "no_votes",
        "spearman": None,
        "n": 1,
        "n_methods": 2,
        "rows": [
            {"generator": "GA", "metric_rank": 1, "vote_rank": 1, "disagree": False},
            {"generator": "GB", "metric_rank": 2, "vote_rank": None, "disagree": False},
        ],
    }
    # Positive control: the same votes in this task's category count.
    rating(db, gb, c, category=plants, bt=1100)
    db.commit()
    assert recon_service.agreement(db, t.id)["status"] == "ok"


def test_a_method_whose_generator_row_is_gone_is_listed_under_its_id(db, monkeypatch):
    scans = count_name_scans(monkeypatch)
    crit(db, "overall")
    t = task(db, cat(db, "plants"))
    _scored(db, t, gen(db, "ga", "GA"), 0.2)
    fk_off(db)
    _scored(db, t, Generator(id=4242), 0.1)
    db.commit()
    assert [r["generator"] for r in recon_service.agreement(db, t.id)["rows"]] == ["4242", "GA"]
    assert scans == [db]


def test_empty_when_nothing_is_scored(db):
    crit(db, "overall")
    t = task(db, cat(db, "plants"))
    g = gen(db, "ga", "GA")
    out(db, t, g)
    db.commit()
    assert recon_service.agreement(db, t.id) == {
        "status": "empty",
        "spearman": None,
        "n": 0,
        "n_methods": 0,
        "rows": [],
    }
    assert recon_service.agreement(db, 9999)["status"] == "empty"


def test_one_method_is_insufficient_even_with_votes(db):
    c = crit(db, "overall")
    plants = cat(db, "plants")
    t = task(db, plants)
    ga = gen(db, "ga", "GA")
    _scored(db, t, ga, 0.1)
    rating(db, ga, c, category=plants, bt=1100)
    db.commit()
    assert recon_service.agreement(db, t.id) == {
        "status": "insufficient",
        "spearman": None,
        "n": 1,
        "n_methods": 1,
        "rows": [{"generator": "GA", "metric_rank": 1, "vote_rank": 1, "disagree": False}],
    }


def test_two_methods_one_voted_is_no_votes_and_two_voted_is_ok(db):
    c = crit(db, "overall")
    plants = cat(db, "plants")
    t = task(db, plants)
    ga, gb = gen(db, "ga", "GA"), gen(db, "gb", "GB")
    _scored(db, t, ga, 0.1)
    _scored(db, t, gb, 0.2)
    rating(db, gb, c, category=plants, bt=1100)
    db.commit()
    assert recon_service.agreement(db, t.id) == {
        "status": "no_votes",
        "spearman": None,
        "n": 1,
        "n_methods": 2,
        "rows": [
            {"generator": "GA", "metric_rank": 1, "vote_rank": None, "disagree": False},
            # GB is the only voted method, first among them both ways: the vote-less GA above it
            # is no disagreement (it used to be badged, ranked 2 by the metric over all methods).
            {"generator": "GB", "metric_rank": 2, "vote_rank": 1, "disagree": False},
        ],
    }
    # Positive control: a vote for the second method makes exactly two in common: ok.
    rating(db, ga, c, category=plants, bt=1000)
    db.commit()
    assert recon_service.agreement(db, t.id) == {
        "status": "ok",
        "spearman": -1.0,
        "n": 2,
        "n_methods": 2,
        "rows": [
            {"generator": "GA", "metric_rank": 1, "vote_rank": 2, "disagree": True},
            {"generator": "GB", "metric_rank": 2, "vote_rank": 1, "disagree": True},
        ],
    }


def test_with_no_overall_criterion_no_rating_counts(db):
    other = crit(db, "other")
    plants = cat(db, "plants")
    t = task(db, plants)
    ga, gb = gen(db, "ga", "GA"), gen(db, "gb", "GB")
    _scored(db, t, ga, 0.1)
    _scored(db, t, gb, 0.2)
    rating(db, ga, other, category=plants, bt=1000)
    rating(db, gb, other, category=plants, bt=1100)
    db.commit()
    result = recon_service.agreement(db, t.id)
    assert (result["status"], result["n"], result["spearman"]) == ("no_votes", 0, None)
    assert [r["vote_rank"] for r in result["rows"]] == [None, None]
