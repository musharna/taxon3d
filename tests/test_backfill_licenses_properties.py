"""Property and exact tests for scripts/backfill_licenses.py.

The pass is run over hand-built rows through a stand-in session (it only calls
`db.execute(select(...)).scalars().all()`), so Hypothesis can try thousands of row sets without a
database. `main()` runs on a private SQLite file with a stand-in `objaverse` module: nothing here
touches the network.
"""

from __future__ import annotations

import json
import sys
import types
import uuid
from types import SimpleNamespace as NS

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

import scripts.backfill_licenses as backfill_mod
from app.database import Base
from app.licensing import REDISTRIBUTABLE_LICENSES, normalize_license
from app.models import Generator, ModelOutput, Task
from app.public_export import HARD_EXCLUDE_SOURCES
from scripts.backfill_licenses import CC0, _is_own_cc0, _objaverse_uid, backfill_licenses

PROPS = settings(
    max_examples=300,
    derandomize=True,
    database=None,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)


class _FakeDB:
    def __init__(self, rows):
        self.rows = rows

    def execute(self, _stmt):
        return NS(scalars=lambda: NS(all=lambda: list(self.rows)))


UIDS = ["AAA", "BBB", "CCC", "ünï", ""]
LABELS = [
    None,
    "",
    "by",
    "by-nc",
    "by_sa",
    "cc0",
    "CC BY 4.0",
    "CC-BY-NC-ND 4.0",
    "by (Sketchfab, a-user)",
    "odbl-1.0",
    "XfrogPlants commercial (purchased)",
    "L-Py (CeCILL-C)",
    "(note only)",
]
label = st.one_of(st.sampled_from(LABELS), st.text(max_size=20))
source = st.one_of(
    st.sampled_from(sorted(HARD_EXCLUDE_SOURCES)),
    st.sampled_from(["bio3d-arena", "commissioned", "infinigen", "objaverse", "objaverse"]),
    st.sampled_from(["crops3d", "sketchfab", "api:tripo", "recon:x", "frontier:x", "", None]),
    st.builds(
        lambda p, t: p + t, st.sampled_from(["agentic:", "procedural:"]), st.text(max_size=8)
    ),
    st.text(max_size=12),
)
meta_json = st.one_of(
    st.builds(lambda u: json.dumps({"objaverse_uid": u}), st.sampled_from(UIDS)),
    st.sampled_from(["{}", "", '{"other": 1}', "{bad", "[]", "null", "3", '"AAA"']),
    st.builds(
        lambda v: json.dumps({"objaverse_uid": v}),
        st.one_of(st.integers(), st.lists(st.text(max_size=3), max_size=2)),
    ),
    st.text(max_size=10),
)
row = st.builds(lambda s, lic, m: NS(source=s, license=lic, meta_json=m), source, label, meta_json)
rows = st.lists(row, max_size=12)
lookup_table = st.dictionaries(st.sampled_from(UIDS), label, max_size=5)


def _number(rs):
    for i, r in enumerate(rs):
        r.id = i
    return rs


def _uid_or_none(r):
    try:
        return _objaverse_uid(r)
    except ValueError:
        return None


@PROPS
@given(rows, lookup_table)
def test_each_row_gets_what_its_source_and_lookup_say(rs, table):
    """The pass's contract, row by row: hard-excludes untouched; our own sources CC0; objaverse the
    normalized per-uid license when it resolves, else unchanged; everything else normalized only.
    It never raises, whatever the row holds."""
    rs = _number(rs)
    before = [r.license for r in rs]
    backfill_licenses(_FakeDB(rs), objaverse_license_for=table.get)
    for r, old in zip(rs, before):
        src = r.source or ""
        if src in HARD_EXCLUDE_SOURCES:
            assert r.license == old
        elif src == "objaverse":
            uid = _uid_or_none(r)
            resolved = normalize_license(table.get(uid)) if uid and table.get(uid) else None
            assert r.license == (resolved or old)
        elif _is_own_cc0(src):
            assert r.license == CC0
        else:
            assert r.license in (old, normalize_license(old))


@PROPS
@given(rows, lookup_table)
def test_a_second_run_changes_nothing(rs, table):
    """Idempotent, as the module says: a re-run stores what the first run stored."""
    rs = _number(rs)
    backfill_licenses(_FakeDB(rs), objaverse_license_for=table.get)
    first = [r.license for r in rs]
    backfill_licenses(_FakeDB(rs), objaverse_license_for=table.get)
    assert [r.license for r in rs] == first


@PROPS
@given(rows)
def test_normalize_only_rows_keep_their_gate_answer(rs):
    """Rows the pass only normalizes (not ours, not objaverse, not hard-excluded) are never moved
    across the redistribution gate: normalizing is a fixpoint, so the gate reads the same id."""
    rs = _number(rs)
    before = [r.license for r in rs]
    backfill_licenses(_FakeDB(rs), objaverse_license_for=lambda uid: None)
    for r, old in zip(rs, before):
        src = r.source or ""
        if src in HARD_EXCLUDE_SOURCES or src == "objaverse" or _is_own_cc0(src):
            continue
        assert normalize_license(r.license) == normalize_license(old)
        assert (normalize_license(r.license) in REDISTRIBUTABLE_LICENSES) == (
            normalize_license(old) in REDISTRIBUTABLE_LICENSES
        )


@PROPS
@given(rows, lookup_table)
def test_the_disposition_accounts_for_every_classified_row_once(rs, table):
    """Each hard-excluded, objaverse and own row is counted exactly once, under its own family of
    keys; normalize-only rows are counted only when their label changed."""
    rs = _number(rs)
    before = [r.license for r in rs]
    disp = backfill_licenses(_FakeDB(rs), objaverse_license_for=table.get)
    srcs = [r.source or "" for r in rs]
    hard = sum(s in HARD_EXCLUDE_SOURCES for s in srcs)
    obj = sum(s == "objaverse" for s in srcs)
    own = sum(s not in HARD_EXCLUDE_SOURCES and s != "objaverse" and _is_own_cc0(s) for s in srcs)
    changed_other = sum(
        r.license != old
        for r, old, s in zip(rs, before, srcs)
        if s not in HARD_EXCLUDE_SOURCES and s != "objaverse" and not _is_own_cc0(s)
    )
    assert disp.get("hard_exclude_untouched", 0) == hard
    assert sum(v for k, v in disp.items() if k.startswith("objaverse")) == obj
    assert disp.get("own_or_llm_or_procedural->CC0", 0) == own
    assert sum(v for k, v in disp.items() if k.startswith("normalized:")) == changed_other
    assert all(v > 0 for v in disp.values())


def test_an_unreadable_bag_is_counted_and_logged_beside_good_rows(caplog):
    """Exact disposition for a mixed set, including the unreadable bag's own key and the ERROR
    line that names the row."""
    rs = _number(
        [
            NS(source="objaverse", license="by", meta_json="{bad"),
            NS(source="objaverse", license="by", meta_json='{"objaverse_uid": "AAA"}'),
            NS(source="objaverse", license="by", meta_json='{"objaverse_uid": "ZZZ"}'),
            NS(source="found:xfrog", license="x", meta_json="{bad"),
            NS(source="procedural:lpy", license=None, meta_json="[]"),
            NS(source="sketchfab", license="CC BY 4.0", meta_json="{}"),
            NS(source="sketchfab", license="CC-BY-4.0", meta_json="{}"),
        ]
    )
    with caplog.at_level("ERROR", logger=backfill_mod.__name__):
        disp = backfill_licenses(_FakeDB(rs), objaverse_license_for={"AAA": "by-nc"}.get)
    assert disp == {
        "objaverse_unreadable_meta": 1,
        "objaverse:CC-BY-NC-4.0": 1,
        "objaverse_unresolved": 1,
        "hard_exclude_untouched": 1,
        "own_or_llm_or_procedural->CC0": 1,
        "normalized:CC-BY-4.0": 1,
    }
    assert [r.license for r in rs] == [
        "by",
        "CC-BY-NC-4.0",
        "by",
        "x",
        CC0,
        "CC-BY-4.0",
        "CC-BY-4.0",
    ]
    assert [rec.getMessage() for rec in caplog.records] == [
        "output 0: meta_json is not valid JSON (Expecting property name enclosed in double "
        "quotes: line 1 column 2 (char 1)); license left as 'by'"
    ]


@pytest.mark.parametrize(
    ("meta", "expected"),
    [
        ('{"objaverse_uid": "AAA"}', "AAA"),
        ('{"objaverse_uid": ""}', None),
        ('{"objaverse_uid": null}', None),
        ("{}", None),
        ("", None),
    ],
)
def test_objaverse_uid_reads_a_valid_bag(meta, expected):
    assert _objaverse_uid(NS(id=1, meta_json=meta)) == expected


@pytest.mark.parametrize(
    ("meta", "message"),
    [
        ("[]", "output 9: meta_json is a list, not an object"),
        ("null", "output 9: meta_json is a NoneType, not an object"),
        ('{"objaverse_uid": 7}', "output 9: objaverse_uid 7 is not a string"),
        ('{"objaverse_uid": ["A"]}', "output 9: objaverse_uid ['A'] is not a string"),
    ],
)
def test_objaverse_uid_refuses_an_unreadable_bag_naming_the_row(meta, message):
    with pytest.raises(ValueError) as e:
        _objaverse_uid(NS(id=9, meta_json=meta))
    assert str(e.value) == message


@pytest.mark.parametrize(
    ("src", "own"),
    [
        ("bio3d-arena", True),
        ("commissioned", True),
        ("infinigen", True),
        ("agentic:openai/gpt-5.1", True),
        ("procedural:lpy", True),
        ("procedural:demeter", False),  # hard-excluded even though it is procedural
        ("procedural:agrigen", False),
        ("found:xfrog", False),
        ("objaverse", False),
        ("crops3d", False),
        ("api:tripo", False),
        ("", False),
        (None, False),
    ],
)
def test_is_own_cc0(src, own):
    assert _is_own_cc0(src) is own


# --- main() on a private SQLite copy -------------------------------------------------------


@pytest.fixture
def copy_db(tmp_path, monkeypatch):
    url = f"sqlite:///{tmp_path}/bio3d_test_backfill_copy.db"
    engine = create_engine(url, future=True)
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine, future=True)
    monkeypatch.setattr(backfill_mod.config, "DATABASE_URL", url)
    monkeypatch.setattr(backfill_mod, "SessionLocal", Session)
    yield Session
    engine.dispose()


def _add(db, source, license_, meta=None):
    from tests.factories import a_category_id

    g = Generator(slug=f"g-{uuid.uuid4().hex}", name="g", kind="model", paradigm="p")
    db.add(g)
    db.flush()
    t = Task(title=f"t-{uuid.uuid4().hex[:8]}", prompt="p", category_id=a_category_id(db))
    db.add(t)
    db.flush()
    o = ModelOutput(
        task_id=t.id,
        generator_id=g.id,
        asset_path="x.glb",
        asset_format="glb",
        source=source,
        license=license_,
        meta_json=json.dumps(meta or {}),
    )
    db.add(o)
    db.flush()
    return o.id


def _licenses(Session):
    with Session() as db:
        return dict(db.execute(select(ModelOutput.id, ModelOutput.license)).all())


def _fake_objaverse(monkeypatch, anns):
    calls = []

    def load_annotations(uids):
        calls.append(sorted(uids))
        return {u: anns[u] for u in uids if u in anns}

    monkeypatch.setitem(
        sys.modules, "objaverse", types.SimpleNamespace(load_annotations=load_annotations)
    )
    return calls


def test_main_dry_run_reports_and_writes_nothing(copy_db, monkeypatch, capsys):
    with copy_db() as db:
        a = _add(db, "objaverse", "by", {"objaverse_uid": "AAA"})
        b = _add(db, "commissioned", None)
        db.commit()
    calls = _fake_objaverse(monkeypatch, {"AAA": {"license": "by-nc"}})
    monkeypatch.setattr(sys, "argv", ["backfill_licenses.py"])
    assert backfill_mod.main() == 0
    assert json.loads(capsys.readouterr().out) == {
        "committed": False,
        "disposition": {"objaverse:CC-BY-NC-4.0": 1, "own_or_llm_or_procedural->CC0": 1},
    }
    assert calls == [["AAA"]]
    assert _licenses(copy_db) == {a: "by", b: None}


def test_main_commit_persists(copy_db, monkeypatch, capsys):
    with copy_db() as db:
        a = _add(db, "objaverse", "by", {"objaverse_uid": "AAA"})
        b = _add(db, "sketchfab", "CC BY 4.0")
        db.commit()
    _fake_objaverse(monkeypatch, {"AAA": {"license": "by-sa"}})
    monkeypatch.setattr(sys, "argv", ["backfill_licenses.py", "--commit"])
    assert backfill_mod.main() == 0
    assert json.loads(capsys.readouterr().out)["committed"] is True
    assert _licenses(copy_db) == {a: "CC-BY-SA-4.0", b: "CC-BY-4.0"}


def test_main_without_objaverse_rows_never_imports_objaverse(copy_db, monkeypatch, capsys):
    """No uid to resolve: the objaverse package is not needed, so its absence is no error."""
    with copy_db() as db:
        _add(db, "objaverse", "by")  # no uid in the bag
        db.commit()
    monkeypatch.setitem(sys.modules, "objaverse", None)  # importing it would fail
    monkeypatch.setattr(sys, "argv", ["backfill_licenses.py"])
    assert backfill_mod.main() == 0
    assert json.loads(capsys.readouterr().out)["disposition"] == {"objaverse_unresolved": 1}


def test_main_with_objaverse_missing_exits_with_the_hint(copy_db, monkeypatch):
    with copy_db() as db:
        _add(db, "objaverse", "by", {"objaverse_uid": "AAA"})
        db.commit()
    monkeypatch.setitem(sys.modules, "objaverse", None)
    monkeypatch.setattr(sys, "argv", ["backfill_licenses.py", "--commit"])
    with pytest.raises(SystemExit, match="pip install objaverse"):
        backfill_mod.main()


def test_the_real_lookup_reads_the_annotation_license(monkeypatch):
    _fake_objaverse(monkeypatch, {"AAA": {"license": "by"}, "BBB": {}})
    look = backfill_mod._objaverse_lookup({"AAA", "BBB", "CCC"})
    assert (look("AAA"), look("BBB"), look("CCC")) == ("by", None, None)
