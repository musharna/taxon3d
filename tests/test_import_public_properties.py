"""Property tests for scripts/import_public.py's main invariants.

Derandomized, like tests/test_property_fuzz.py, so a failure reproduces on every machine. All
storage is in-process and the Postgres path runs against a recording fake connection.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import tempfile
from pathlib import Path, PurePosixPath

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from app.models import Generator, ModelOutput, Rating
from scripts import import_public
from scripts.export_public import EXPORT_MODELS

PROPS = settings(
    max_examples=60,
    derandomize=True,
    database=None,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)

# File names a bundle could plausibly carry, unicode included. No path separators, NUL or
# surrogates (a POSIX filesystem refuses them), and never "." or "..".
_NAME = st.text(
    alphabet=st.characters(blacklist_categories=("Cs", "Cc"), blacklist_characters="/\\\x00"),
    min_size=1,
    max_size=12,
).filter(lambda s: s not in (".", "..") and len(s.encode()) < 200)


class _Mem:
    remote = True

    def __init__(self, objects=None):
        self.objects: dict[str, bytes] = dict(objects or {})
        self.puts: list[str] = []

    def size(self, rel):
        return len(self.objects[rel]) if rel in self.objects else None

    def read(self, rel):
        return self.objects[rel]

    def save(self, rel, data):
        self.puts.append(rel)
        self.objects[rel] = data


def _write_bundle(root: Path, assets: dict[tuple[str, ...], bytes], gt: dict[str, bytes]):
    b = root / "bundle"
    (b / "assets").mkdir(parents=True)
    (b / "gt").mkdir()
    for parts, data in assets.items():
        p = b / "assets" / Path(*parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    for name, data in gt.items():
        (b / "gt" / name).write_bytes(data)
    return b


_ASSETS = st.dictionaries(
    st.tuples(_NAME, _NAME).map(lambda t: ("d" + t[0], t[1])), st.binary(max_size=8), max_size=6
)
_GT = st.dictionaries(_NAME, st.binary(max_size=8), max_size=3)


@PROPS
@given(assets=_ASSETS, gt=_GT)
def test_bundle_asset_keys_are_unique_relative_posix_and_map_back(assets, gt):
    with tempfile.TemporaryDirectory() as d:
        b = _write_bundle(Path(d), assets, gt)
        pairs = list(import_public._bundle_assets(b))

    keys = [k for k, _ in pairs]
    assert len(keys) == len(set(keys)) == len(assets) + len(gt)
    for key, local in pairs:
        pp = PurePosixPath(key)
        assert not pp.is_absolute() and ".." not in pp.parts
        if key.startswith("gt/"):
            assert local.parent.name == "gt" and pp.name == local.name
        else:
            assert local.relative_to(b / "assets").as_posix() == key
    expected = {"/".join(p) for p in assets} | {f"gt/{n}" for n in gt}
    assert set(keys) == expected


# Pre-existing remote state per key: absent, same size, or a different size.
_REMOTE = st.sampled_from(["absent", "same", "different"])


@PROPS
@given(assets=_ASSETS, gt=_GT, data=st.data())
def test_upload_converges_and_a_rerun_is_a_no_op(assets, gt, data):
    with tempfile.TemporaryDirectory() as d:
        b = _write_bundle(Path(d), assets, gt)
        local = {k: p.read_bytes() for k, p in import_public._bundle_assets(b)}
        remote = {}
        for k, v in local.items():
            state = data.draw(_REMOTE, label=k)
            if state == "same":
                remote[k] = v
            elif state == "different":
                remote[k] = v + b"-stale"
        store = _Mem(remote)

        first = import_public._upload_assets(b, store)
        store.puts.clear()
        second = import_public._upload_assets(b, store)

    n = len(local)
    assert first["uploaded"] + first["already_present"] == n
    assert first["replaced"] == sum(1 for k in local if k in remote and remote[k] != local[k])
    assert first["replaced"] <= first["uploaded"]
    assert all(store.objects[k] == v for k, v in local.items())
    assert second == {"uploaded": 0, "already_present": n, "replaced": 0}
    assert store.puts == []


@PROPS
@given(attempts=st.integers(1, 6), failures=st.integers(0, 8))
def test_retrying_succeeds_iff_failures_fit_the_budget(attempts, failures, monkeypatch_session):
    slept: list[int] = []
    monkeypatch_session.setattr(import_public.time, "sleep", slept.append)
    calls = []

    def op():
        calls.append(1)
        if len(calls) <= failures:
            raise OSError("transient")
        return "ok"

    if failures < attempts:
        assert import_public._retrying(op, "op", attempts) == "ok"
        assert len(calls) == failures + 1
        assert slept == [2**i for i in range(1, failures + 1)]
    else:
        with pytest.raises(OSError, match="transient"):
            import_public._retrying(op, "op", attempts)
        assert len(calls) == attempts
        assert slept == [2**i for i in range(1, attempts)]


@pytest.fixture(scope="module")
def monkeypatch_session():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()


@PROPS
@given(st.integers(max_value=0))
def test_retrying_refuses_a_budget_that_cannot_try_once(attempts):
    with pytest.raises(ValueError, match="attempts must be >= 1"):
        import_public._retrying(lambda: "never", "op", attempts)


_DATETIMES = st.one_of(
    st.datetimes(),
    st.datetimes(timezones=st.just(dt.timezone.utc)),
    st.datetimes(
        timezones=st.builds(
            dt.timezone,
            st.timedeltas(dt.timedelta(hours=-23), dt.timedelta(hours=23)).map(
                lambda t: dt.timedelta(minutes=t // dt.timedelta(minutes=1))
            ),
        )
    ),
)


@PROPS
@given(when=_DATETIMES, slug=_NAME)
def test_coerce_datetimes_inverts_the_exporters_isoformat(when, slug):
    """export_public._row_to_dict writes every datetime with .isoformat(); the importer must
    read back the exact same instant, leave every other column alone, and not mutate its input."""
    row = {"id": 3, "asset_path": slug, "created": when.isoformat()}
    before = dict(row)
    out = import_public._coerce_datetimes(ModelOutput, row)

    assert row == before, "the input row was mutated"
    assert out["created"] == when and out["created"].utcoffset() == when.utcoffset()
    assert {k: v for k, v in out.items() if k != "created"} == {
        k: v for k, v in row.items() if k != "created"
    }


@PROPS
@given(value=st.one_of(st.none(), st.datetimes()))
def test_coerce_datetimes_passes_non_strings_through(value):
    out = import_public._coerce_datetimes(ModelOutput, {"created": value, "hidden_at": None})
    assert out["created"] is value and out["hidden_at"] is None


def test_coerce_datetimes_touches_only_datetime_columns():
    """A string in a non-DateTime column must survive even when it parses as an ISO date."""
    out = import_public._coerce_datetimes(Rating, {"id": 1, "elo": 1.0, "updated": "2026-01-02"})
    assert out["updated"] == dt.datetime(2026, 1, 2)
    out = import_public._coerce_datetimes(Generator, {"slug": "2026-01-02"})
    assert out["slug"] == "2026-01-02"


_TABLE_NAMES = [m.__tablename__ for m in EXPORT_MODELS]


@PROPS
@given(
    present=st.dictionaries(
        st.sampled_from(_TABLE_NAMES + ["not_a_table"]), st.integers(0, 5), max_size=8
    )
)
def test_plan_names_each_known_table_once_in_import_order(present):
    with tempfile.TemporaryDirectory() as d:
        b = Path(d)
        tables = {name: [{"id": i} for i in range(n)] for name, n in present.items()}
        (b / "rows.json").write_text(json.dumps(tables))
        lines = import_public.describe_bundle_plan(b, rows=True)

    assert lines[0] == f"bundle: {b}"
    body = lines[1:]
    expected = [n for n in _TABLE_NAMES if n in present]
    assert [ln.split(":")[0].strip() for ln in body] == expected
    for ln, name in zip(body, expected):
        n = present[name]
        if name in import_public.BOARD_CACHE_TABLES:
            assert ln == f"  {name}: DELETE every existing row, then insert {n}"
        else:
            assert ln == f"  {name}: merge {n} rows by primary key"


def test_plan_without_rows_json_says_the_import_would_raise(tmp_path):
    lines = import_public.describe_bundle_plan(tmp_path, rows=True)
    assert lines[1].startswith("  rows.json missing at ") and lines[1].endswith("would raise")


def test_plan_for_assets_only_never_reads_rows_json(tmp_path):
    (tmp_path / "rows.json").write_text("not json at all")
    lines = import_public.describe_bundle_plan(tmp_path, rows=False)
    assert lines == [
        f"bundle: {tmp_path}",
        "rows: skipped (--assets-only); blobs would be synced to storage",
    ]


class _PgConn:
    dialect = type("d", (), {"name": "postgresql"})()

    def __init__(self, seqs):
        # seqs: [(table, last_value, max_id)]
        self.seqs = seqs
        self.setvals: list[tuple[str, int]] = []

    def execute(self, stmt, params=None):
        sql = str(stmt)
        if "pg_sequences" in sql:
            rows = [
                type(
                    "r",
                    (),
                    {"sequencename": f"{t}_id_seq", "last_value": lv, "tbl": t, "col": "id"},
                )()
                for t, lv, _ in self.seqs
            ]
            return type("R", (), {"all": lambda self_: rows})()
        if "setval" in sql:
            self.setvals.append((params["s"], params["v"]))
            return None
        for t, _, mx in self.seqs:
            if f'from "{t}"' in sql:
                return type("R", (), {"scalar": lambda self_, mx=mx: mx})()
        raise AssertionError(sql)


_IDS = st.one_of(st.none(), st.integers(-5, 10_000))


@PROPS
@given(
    seqs=st.dictionaries(
        st.from_regex(r"[a-z]{1,8}", fullmatch=True), st.tuples(_IDS, _IDS), max_size=6
    )
)
def test_sequences_are_advanced_exactly_when_they_lag(seqs):
    conn = _PgConn([(t, lv, mx) for t, (lv, mx) in seqs.items()])
    fixed = import_public.sync_id_sequences(conn)

    lagging = {t: mx for t, (lv, mx) in seqs.items() if mx is not None and (lv or 0) < mx}
    assert fixed == lagging
    assert sorted(conn.setvals) == sorted((f"{t}_id_seq", mx) for t, mx in lagging.items())


@PROPS
@given(tables=st.dictionaries(st.sampled_from(_TABLE_NAMES), st.just([]), max_size=4))
def test_import_bundle_refuses_any_rows_json_the_manifest_does_not_hash(tables):
    """The checksum is the only integrity check on rows.json: one flipped byte must refuse the
    whole bundle before anything is written."""
    with tempfile.TemporaryDirectory() as d:
        b = _write_bundle(Path(d), {("d", "a.glb"): b"x"}, {})
        rows = json.dumps(tables).encode()
        (b / "rows.json").write_bytes(rows)
        (b / "manifest.json").write_text(
            json.dumps({"sha256": hashlib.sha256(rows + b" ").hexdigest()})
        )
        store = _Mem()
        with pytest.raises(import_public.BundleChecksumError):
            import_public.import_bundle(b, database_url="sqlite://", storage=store)
        assert store.puts == []

        (b / "manifest.json").write_text(json.dumps({"sha256": hashlib.sha256(rows).hexdigest()}))
        assert import_public.import_bundle(
            b, database_url="sqlite://", storage=store, rows=False
        ) == {
            "uploaded": 1,
            "already_present": 0,
            "replaced": 0,
        }
