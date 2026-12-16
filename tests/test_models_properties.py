"""Invariants of the schema declared in `app/models.py`, checked over every table it declares.

Table-driven where the input is the schema itself (every table, every default, every unique
key), and Hypothesis where the input is data (key values, timestamps, text). Each test builds its
own SQLite database, so nothing here reads or writes the suite's shared one.

- A row carrying only its required columns gets every declared default, and every timestamp
  default is the naive UTC the column stores (see tests/test_models_timestamps.py for why).
- The DDL defaults on `commission_attempt` describe a row written by a tool that never heard of
  `protocol` as a legacy row, as the model's docstring says.
- Every declared unique key refuses a second row with the same key and accepts one that differs
  in any single column of it.
- Timestamps and Unicode text are stored and read back unchanged.
- Every value a producer module writes from a fixed vocabulary fits its column's declared width,
  which Postgres enforces and SQLite does not.
"""

from __future__ import annotations

import datetime as dt

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from sqlalchemy import Boolean, DateTime, Float, Integer, String, Text, create_engine, select, text
from sqlalchemy.exc import IntegrityError

from app import models
from app.models import Base

SETTINGS = settings(
    max_examples=40,
    derandomize=True,
    database=None,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
)

TABLES = sorted(Base.metadata.tables.values(), key=lambda t: t.name)

_TEXT = st.characters(blacklist_categories=("Cs",))  # a lone surrogate is not encodable text


def _one_table_engine(table):
    eng = create_engine("sqlite://")
    table.create(eng)
    return eng


def _required(col) -> bool:
    """A column an INSERT must name: NOT NULL with no Python or DDL default, and not a generated
    integer primary key."""
    if col.nullable or col.default is not None or col.server_default is not None:
        return False
    return not (col.primary_key and isinstance(col.type, Integer))


def _filler(col, i: int):
    t = col.type
    if isinstance(t, Boolean):
        return False
    if isinstance(t, Integer):
        return i
    if isinstance(t, Float):
        return 0.5
    if isinstance(t, DateTime):
        return dt.datetime(2026, 1, 1)
    if isinstance(t, (String, Text)):
        v = f"v{i}"
        return v[: t.length] if getattr(t, "length", None) else v
    raise AssertionError(f"no filler for {col.table.name}.{col.name}: {t!r}")


def _minimal_row(table, i: int = 1) -> dict:
    return {c.name: _filler(c, i) for c in table.columns if _required(c)}


def test_the_schema_is_what_these_tests_walk():
    """Guards the walk below: a table added without a filler type would be skipped silently."""
    assert len(TABLES) == len(Base.metadata.tables) >= 30
    for table in TABLES:
        _minimal_row(table)  # raises for a column type the filler cannot build


@pytest.mark.parametrize("table", TABLES, ids=lambda t: t.name)
def test_a_minimal_row_gets_every_declared_default(table):
    eng = _one_table_engine(table)
    before = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
    with eng.begin() as conn:
        conn.execute(table.insert().values(**_minimal_row(table)))
    after = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
    with eng.connect() as conn:
        row = conn.execute(select(table)).mappings().one()
    eng.dispose()

    for col in table.columns:
        got = row[col.name]
        if col.default is None:
            if not _required(col) and col.server_default is None and not col.primary_key:
                assert got is None, f"{table.name}.{col.name}"
            continue
        if col.default.is_callable:
            # The only callable default is the timestamp; anything else needs its own check.
            assert col.default.arg.__wrapped__ is models._utcnow, f"{table.name}.{col.name}"
            assert got.tzinfo is None, f"{table.name}.{col.name}"
            assert before <= got <= after, f"{table.name}.{col.name}"
        else:
            assert got == col.default.arg, f"{table.name}.{col.name}"


# Defaults a docstring or comment in models.py promises, as literals: the walk above only proves
# the declared default is applied, so a changed declaration would pass it.
DOCUMENTED_DEFAULTS = [
    (models.VoterSession, "trust", 1.0),  # "trust starts at 1.0 (benefit of the doubt)"
    (models.VoterSession, "captcha_verified", False),
    (models.VoterSession, "cohort", None),  # "NULL = ambient traffic"
    (models.VoterSession, "user_id", None),  # "NULL = anonymous"
    (models.Generator, "is_anonymous", True),  # "Anonymized while voting is in progress"
    (models.ModelOutput, "source", "bio3d-arena"),
    (models.ModelOutput, "external_url", None),  # "null ⇒ hosted locally"
    (models.ModelOutput, "hidden_at", None),  # "every existing/new output defaults to visible"
    (models.ModelOutput, "is_gold", False),
    (models.Rating, "elo", 1000.0),
    (models.Rating, "bt_score", 1000.0),
    (models.Rating, "category_id", None),  # "category_id NULL → global"
    (models.KBallot, "resolved", False),
    (models.KBallot, "best_output_id", None),
    (models.Submission, "status", "pending"),
    (models.OrganMetric, "status", "scored"),
    (models.Metric, "status", "ok"),
    (models.CommissionAttempt, "protocol", "legacy"),
    (models.CommissionAttempt, "status_oneshot", ""),  # "'' on a legacy row"
    (models.CommissionAttempt, "rounds", 0),  # "0 on legacy rows: not counted"
    (models.Admissibility, "admit", True),
    (models.ModelScope, "is_plant", True),
    (models.TraitCalibration, "accepted", False),
    (models.DGenIteration, "is_best", False),
]


@pytest.mark.parametrize(
    "model,column,expected",
    DOCUMENTED_DEFAULTS,
    ids=[f"{m.__tablename__}.{c}" for m, c, _ in DOCUMENTED_DEFAULTS],
)
def test_a_documented_default_holds(model, column, expected):
    table = model.__table__
    eng = _one_table_engine(table)
    with eng.begin() as conn:
        conn.execute(table.insert().values(**_minimal_row(table)))
    with eng.connect() as conn:
        got = conn.execute(select(table.c[column])).scalar_one()
    eng.dispose()
    assert got == expected and type(got) is type(expected)


def test_commission_attempt_ddl_defaults_mark_a_foreign_write_as_legacy():
    """A raw INSERT that names none of the protocol columns (scripts/promote_generators.py copies
    the table over sqlite3) is a legacy-protocol row with an unknown one-shot and no rounds."""
    table = models.CommissionAttempt.__table__
    eng = _one_table_engine(table)
    with eng.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO commission_attempt (task_id, model_id, status, error, script,"
                " mesh_stats_json, duration_ms, created) VALUES (1, 'm', 'ok', '', '', '{}', 0,"
                " '2026-01-01 00:00:00')"
            )
        )
        got = conn.execute(text("SELECT protocol, status_oneshot, rounds FROM commission_attempt"))
        assert tuple(got.one()) == ("legacy", "", 0)
    eng.dispose()


def _unique_keys():
    seen = set()
    for table in TABLES:
        keys = [tuple(c.name for c in uc.columns) for uc in table.constraints if _is_unique(uc)]
        keys += [(c.name,) for c in table.columns if c.unique]
        keys += [tuple(i.columns.keys()) for i in table.indexes if i.unique]
        for key in keys:
            if (table.name, frozenset(key)) not in seen:
                seen.add((table.name, frozenset(key)))
                yield pytest.param(table, key, id=f"{table.name}:{'+'.join(key)}")


def _is_unique(constraint) -> bool:
    from sqlalchemy import PrimaryKeyConstraint, UniqueConstraint

    if isinstance(constraint, UniqueConstraint):
        return True
    # A natural (non-integer) primary key is a unique key the app writes itself.
    return isinstance(constraint, PrimaryKeyConstraint) and not all(
        isinstance(c.type, Integer) for c in constraint.columns
    )


UNIQUE_KEYS = list(_unique_keys())


def test_every_declared_unique_key_is_walked():
    names = {p.id for p in UNIQUE_KEYS}
    # Spot-check the identities the docstrings rely on.
    assert "commission_attempt:model_id+task_id+protocol" in names
    assert "rating:generator_id+category_id+criterion_id" in names
    assert "vote:comparison_id" in names
    assert "voter_session:session_id" in names
    assert "admissibility:output_id+predicate" in names


def _value(col):
    t = col.type
    if isinstance(t, Integer):
        return st.integers(-(2**31), 2**31 - 1)
    if isinstance(t, (String, Text)):
        return st.text(_TEXT, min_size=1, max_size=getattr(t, "length", None) or 80)
    raise AssertionError(f"no key strategy for {col.table.name}.{col.name}: {t!r}")


def _other(col, v):
    """A value of the column's type that differs from v and still fits the column."""
    if isinstance(v, int):
        return v + 1 if v < 2**31 - 1 else v - 1
    width = getattr(col.type, "length", None)
    if width is None or len(v) < width:
        return v + "x"
    return ("y" if v[0] != "y" else "z") + v[1:]


@pytest.mark.parametrize("table,key", UNIQUE_KEYS)
@SETTINGS
@given(data=st.data())
def test_a_unique_key_refuses_a_duplicate_and_admits_a_neighbour(table, key, data):
    cols = [table.c[name] for name in key]
    values = {c.name: data.draw(_value(c), label=c.name) for c in cols}
    changed = data.draw(st.sampled_from(cols), label="changed")
    eng = _one_table_engine(table)
    try:
        with eng.begin() as conn:
            conn.execute(table.insert().values(**{**_minimal_row(table, 1), **values}))
        with pytest.raises(IntegrityError), eng.begin() as conn:
            conn.execute(table.insert().values(**{**_minimal_row(table, 2), **values}))
        neighbour = {**values, changed.name: _other(changed, values[changed.name])}
        with eng.begin() as conn:
            conn.execute(table.insert().values(**{**_minimal_row(table, 3), **neighbour}))
            assert conn.execute(select(table)).all().__len__() == 2
    finally:
        eng.dispose()


_TIMESTAMP_TABLE = models.Vote.__table__


@SETTINGS
@given(when=st.datetimes(min_value=dt.datetime(1, 1, 1), max_value=dt.datetime(9999, 12, 31)))
def test_a_naive_timestamp_round_trips_exactly(when):
    eng = _one_table_engine(_TIMESTAMP_TABLE)
    with eng.begin() as conn:
        conn.execute(
            _TIMESTAMP_TABLE.insert().values(
                comparison_id=1, winner="a", session_id="s", created=when
            )
        )
    with eng.connect() as conn:
        got = conn.execute(select(_TIMESTAMP_TABLE.c.created)).scalar_one()
    eng.dispose()
    assert got == when
    assert got.tzinfo is None


@SETTINGS
@given(
    name=st.text(_TEXT, max_size=models.Category.__table__.c.name.type.length),
    description=st.text(_TEXT, max_size=2000),
)
def test_unicode_text_round_trips_exactly(name, description):
    table = models.Category.__table__
    eng = _one_table_engine(table)
    with eng.begin() as conn:
        conn.execute(table.insert().values(slug="s", name=name, description=description))
    with eng.connect() as conn:
        got = conn.execute(select(table.c.name, table.c.description)).one()
    eng.dispose()
    assert tuple(got) == (name, description)


def test_utcnow_never_runs_backwards_and_stays_naive():
    stamps = [models._utcnow() for _ in range(200)]
    assert all(s.tzinfo is None for s in stamps)
    assert stamps == sorted(stamps)


def _vocabularies():
    from app import difficulty, judge, kingdoms, morphology, paradigms, traits

    m = models
    return [
        ("task_difficulty.tier", m.TaskDifficulty.tier, difficulty.TIERS),
        ("taxon_difficulty.tier", m.TaxonDifficulty.tier, difficulty.TIERS),
        ("generator.paradigm", m.Generator.paradigm, paradigms.PARADIGMS),
        ("kingdom_rating.kingdom", m.KingdomRating.kingdom, kingdoms.KINGDOMS),
        ("kingdom_judge_rating.kingdom", m.KingdomJudgeRating.kingdom, kingdoms.KINGDOMS),
        ("plant_morphology.growth_form", m.PlantMorphology.growth_form, morphology.GROWTH_FORMS),
        ("trait_verdict.verdict", m.TraitVerdict.verdict, traits.VERDICTS),
        ("judge_vote.judge_model", m.JudgeVote.judge_model, [judge.JUDGE_MODEL]),
        ("judge_rating.judge_model", m.JudgeRating.judge_model, [judge.JUDGE_MODEL]),
    ]


@pytest.mark.parametrize(
    "name,attr,vocab", _vocabularies(), ids=lambda v: v if isinstance(v, str) else ""
)
def test_a_fixed_vocabulary_fits_its_column(name, attr, vocab):
    width = getattr(attr.property.columns[0].type, "length", None)
    vocab = list(vocab)
    assert vocab, name
    if width is None:  # Text: unbounded, nothing to overflow
        return
    too_long = [v for v in vocab if len(v) > width]
    assert too_long == [], f"{name} is VARCHAR({width}); Postgres refuses {too_long}"
