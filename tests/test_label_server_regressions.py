"""Regression tests for the Mode-C browser labeler's store writes and HTTP seams
(scripts/label_server.py).

Each fix has a test that failed on the code before it and a positive control beside it that
the valid path still works. The FastAPI app runs in-process through TestClient; `main` runs
with uvicorn mocked, so nothing here opens a socket, starts a subprocess server or touches
the network.
"""

from __future__ import annotations

import csv
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from scripts import label_server as ls
from scripts.label_server import (
    STORE_FIELDS,
    build_app,
    load_store,
    main,
    next_unlabeled,
    write_store,
)

REPO = Path(__file__).resolve().parent.parent
SAMPLE_FIELDS = ["output_id", "trait_key", "trait_class", "taxon", "expected", "contact_sheet"]


def _rows(sheet: str = ""):
    return [
        {
            "output_id": 1,
            "trait_key": "a",
            "trait_class": "color",
            "taxon": "Rosa",
            "expected": "red",
            "contact_sheet": sheet,
        },
        {
            "output_id": 2,
            "trait_key": "b",
            "trait_class": "habit",
            "taxon": "Zea",
            "expected": "tall",
            "contact_sheet": "",
        },
    ]


def _client(rows, store, store_csv):
    return TestClient(build_app(rows, store, store_csv), raise_server_exceptions=False)


# --------------------------------------------------------------------------- #
# write_store: a failed rewrite must not destroy the labels already on disk    #
# --------------------------------------------------------------------------- #


def test_write_store_failure_mid_write_keeps_the_previous_store(tmp_path, monkeypatch):
    """The store was opened with "w" (truncated) and then written row by row, so any error
    after the truncate (disk full, an unencodable note) left a file holding only the rows
    written so far: every label saved before was gone from disk."""
    rows = _rows()
    store_csv = tmp_path / "filled.csv"
    saved = {(2, "b"): {"human_verdict": "absent", "note": "kept"}}
    write_store(store_csv, rows, saved)
    before = store_csv.read_bytes()

    real_writerow = csv.DictWriter.writerow

    def failing_writerow(self, rowdict):
        if rowdict.get("output_id") == 1:
            raise OSError(28, "No space left on device")
        return real_writerow(self, rowdict)

    monkeypatch.setattr(csv.DictWriter, "writerow", failing_writerow)
    grown = {**saved, (1, "a"): {"human_verdict": "present_correct", "note": ""}}
    with pytest.raises(OSError):
        write_store(store_csv, rows, grown)

    assert store_csv.read_bytes() == before
    assert load_store(store_csv) == saved
    assert sorted(p.name for p in tmp_path.iterdir()) == ["filled.csv"]  # no temp file left


def test_write_store_replaces_the_file_with_the_new_rows(tmp_path):
    """Positive control: a successful rewrite replaces the old contents in sample order."""
    rows = _rows()
    store_csv = tmp_path / "filled.csv"
    write_store(store_csv, rows, {(2, "b"): {"human_verdict": "absent", "note": ""}})
    write_store(
        store_csv,
        rows,
        {
            (1, "a"): {"human_verdict": "present_wrong", "note": "green"},
            (2, "b"): {"human_verdict": "absent", "note": ""},
        },
    )
    got = list(csv.DictReader(store_csv.open(newline="")))
    assert [(r["output_id"], r["human_verdict"], r["note"]) for r in got] == [
        ("1", "present_wrong", "green"),
        ("2", "absent", ""),
    ]
    assert list(got[0]) == STORE_FIELDS
    assert sorted(p.name for p in tmp_path.iterdir()) == ["filled.csv"]


def test_unencodable_note_in_a_non_utf8_locale_keeps_the_previous_store(tmp_path):
    """The real-world trigger: under an ASCII locale the store is written in ASCII, and a
    note like "café" raised UnicodeEncodeError after the truncate, wiping the store."""
    script = textwrap.dedent(
        """
        import locale, sys
        from pathlib import Path
        sys.path.insert(0, sys.argv[1])
        e_acute = "\\u00e9"
        if e_acute.encode(locale.getpreferredencoding(False), "replace") == e_acute.encode():
            print("SKIP"); raise SystemExit(0)
        from scripts.label_server import load_store, write_store
        rows = [
            {"output_id": 1, "trait_key": "a", "trait_class": "c", "taxon": "",
             "expected": "", "contact_sheet": ""},
            {"output_id": 2, "trait_key": "b", "trait_class": "c", "taxon": "",
             "expected": "", "contact_sheet": ""},
        ]
        p = Path(sys.argv[2])
        write_store(p, rows, {(2, "b"): {"human_verdict": "absent", "note": "kept"}})
        try:
            write_store(p, rows, {
                (1, "a"): {"human_verdict": "absent", "note": "caf\\u00e9"},
                (2, "b"): {"human_verdict": "absent", "note": "kept"},
            })
        except UnicodeEncodeError:
            pass
        print(sorted(load_store(p)))
        """
    )
    env = {**os.environ, "LC_ALL": "C", "LANG": "C", "PYTHONUTF8": "0", "PYTHONCOERCECLOCALE": "0"}
    out = subprocess.run(
        [sys.executable, "-c", script, str(REPO), str(tmp_path / "filled.csv")],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    if out == "SKIP":
        pytest.skip("this platform's C locale encodes 'é'")
    assert out == "[(2, 'b')]"


# --------------------------------------------------------------------------- #
# /api/save: a failed write is reported and rolled back                       #
# --------------------------------------------------------------------------- #


def test_save_that_cannot_write_returns_json_error_and_rolls_back(tmp_path):
    """The label went into the in-memory store before the write; when the write raised, the
    client got a plain-text 500 (its `res.json()` throws, so the click silently did nothing)
    while /api/rows went on counting the row as labeled although nothing reached disk."""
    store: dict = {}
    c = _client(_rows(), store, tmp_path / "missing-dir" / "filled.csv")
    r = c.post("/api/save", json={"output_id": 1, "trait_key": "a", "verdict": "absent"})
    assert r.status_code == 500
    assert "error" in r.json()
    assert store == {}
    assert c.get("/api/rows").json()["progress"]["labeled"] == 0


def test_clear_that_cannot_write_restores_the_label(tmp_path):
    label = {"human_verdict": "absent", "note": "n"}
    store = {(1, "a"): dict(label)}
    c = _client(_rows(), store, tmp_path / "missing-dir" / "filled.csv")
    r = c.post("/api/save", json={"output_id": 1, "trait_key": "a", "verdict": ""})
    assert r.status_code == 500
    assert "error" in r.json()
    assert store == {(1, "a"): label}


def test_save_writes_and_clear_removes(tmp_path):
    """Positive control: a writable store saves, overwrites and clears a label on disk."""
    store: dict = {}
    store_csv = tmp_path / "filled.csv"
    c = _client(_rows(), store, store_csv)
    version = c.get("/api/rows").json()["version"]
    body = {
        "output_id": 1,
        "trait_key": "a",
        "verdict": " Absent ",
        "note": " x ",
        "version": version,
    }
    r = c.post("/api/save", json=body)
    assert r.status_code == 200 and r.json()["ok"] is True
    assert r.json()["progress"]["labeled"] == 1
    assert load_store(store_csv) == {(1, "a"): {"human_verdict": "absent", "note": "x"}}
    r = c.post("/api/save", json={**body, "verdict": ""})
    assert r.status_code == 200
    assert store == {} and load_store(store_csv) == {}


# --------------------------------------------------------------------------- #
# /api/save: a malformed body is a 400 naming the problem, not a 500          #
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"trait_key": "a", "verdict": "absent"},
        {"output_id": 1, "verdict": "absent"},
        {"output_id": "x", "trait_key": "a", "verdict": "absent"},
        {"output_id": None, "trait_key": "a", "verdict": "absent"},
        {"output_id": [1], "trait_key": "a", "verdict": "absent"},
        {"output_id": 1, "trait_key": ["a"], "verdict": "absent"},
        {"output_id": 1, "trait_key": None, "verdict": "absent"},
        {"output_id": 1, "trait_key": "a", "verdict": 3},
        {"output_id": 1, "trait_key": "a", "verdict": "absent", "note": 5},
    ],
    ids=[
        "empty",
        "no-output_id",
        "no-trait_key",
        "output_id-not-a-number",
        "output_id-null",
        "output_id-list",
        "trait_key-list",
        "trait_key-null",
        "verdict-number",
        "note-number",
    ],
)
def test_save_malformed_body_is_400_and_stores_nothing(tmp_path, body):
    store: dict = {}
    store_csv = tmp_path / "filled.csv"
    r = _client(_rows(), store, store_csv).post("/api/save", json=body)
    assert r.status_code == 400
    assert "error" in r.json()
    assert store == {} and not store_csv.exists()


@pytest.mark.parametrize("output_id", [1.9, 1.5, True, False], ids=["1.9", "1.5", "true", "false"])
def test_save_non_integer_output_id_does_not_label_another_row(tmp_path, output_id):
    """int() truncated 1.9 to 1 and read true as 1, so the label landed on output 1."""
    store: dict = {}
    r = _client(_rows(), store, tmp_path / "f.csv").post(
        "/api/save", json={"output_id": output_id, "trait_key": "a", "verdict": "absent"}
    )
    assert r.status_code == 400
    assert store == {}


@pytest.mark.parametrize("output_id", [2, "2", " 2 ", 2.0], ids=["int", "str", "padded", "float"])
def test_save_accepts_an_integral_output_id(tmp_path, output_id):
    """Positive control: an int, a numeric string or an integral float still names row 2."""
    store: dict = {}
    r = _client(_rows(), store, tmp_path / "f.csv").post(
        "/api/save", json={"output_id": output_id, "trait_key": "b", "verdict": "absent"}
    )
    assert r.status_code == 200
    assert store == {(2, "b"): {"human_verdict": "absent", "note": ""}}


def test_save_null_verdict_and_note_clear_the_label(tmp_path):
    """JSON null for verdict/note keeps meaning "blank", as `or ""` read it before."""
    store = {(1, "a"): {"human_verdict": "absent", "note": ""}}
    r = _client(_rows(), store, tmp_path / "f.csv").post(
        "/api/save", json={"output_id": 1, "trait_key": "a", "verdict": None, "note": None}
    )
    assert r.status_code == 200
    assert store == {}


def test_save_unknown_row_bad_verdict_and_stale_version(tmp_path):
    store: dict = {}
    c = _client(_rows(), store, tmp_path / "f.csv")
    assert c.post("/api/save", json={"output_id": 9, "trait_key": "a"}).status_code == 404
    r = c.post("/api/save", json={"output_id": 1, "trait_key": "a", "verdict": "maybe"})
    assert r.status_code == 400 and "maybe" in r.json()["error"]
    r = c.post(
        "/api/save",
        json={"output_id": 1, "trait_key": "a", "verdict": "absent", "version": "nope"},
    )
    assert r.status_code == 409 and r.json() == {"stale": True}
    assert store == {}


# --------------------------------------------------------------------------- #
# Other routes                                                                #
# --------------------------------------------------------------------------- #


def test_index_rows_and_image_routes(tmp_path):
    sheet = tmp_path / "1.png"
    sheet.write_bytes(b"\x89PNG\r\n\x1a\nfake")
    store = {(1, "a"): {"human_verdict": "absent", "note": "n"}}
    c = _client(_rows(str(sheet)), store, tmp_path / "f.csv")
    assert "Mode-C labeler" in c.get("/").text
    d = c.get("/api/rows").json()
    assert [r["output_id"] for r in d["rows"]] == [1, 2]
    assert d["rows"][0]["human_verdict"] == "absent" and d["rows"][1]["human_verdict"] == ""
    assert d["start"] == 1 and d["vocab"] == sorted(ls.VOCAB)
    assert len(d["version"]) == 12
    r = c.get("/img/1")
    assert r.status_code == 200 and r.content == sheet.read_bytes()
    assert c.get("/img/2").status_code == 404  # blank contact_sheet
    assert c.get("/img/99").status_code == 404
    assert c.get("/img/abc").status_code == 422


def test_rows_start_is_zero_when_everything_is_labeled(tmp_path):
    rows = _rows()
    store = {
        (r["output_id"], r["trait_key"]): {"human_verdict": "absent", "note": ""} for r in rows
    }
    assert _client(rows, store, tmp_path / "f.csv").get("/api/rows").json()["start"] == 0


# --------------------------------------------------------------------------- #
# next_unlabeled: a negative `after` must not index from the end              #
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("after", [-2, -3, -10])
def test_next_unlabeled_below_minus_one_starts_at_the_first_row(after):
    """range(after + 1, n) began at a negative i, so rows[i] read from the END of the list
    and the function returned a negative index (or skipped unlabeled rows)."""
    rows = _rows()
    assert next_unlabeled(rows, {}, after=after) == 0
    store = {(1, "a"): {"human_verdict": "absent", "note": ""}}
    assert next_unlabeled(rows, store, after=after) == 1


def test_next_unlabeled_default_and_past_the_end():
    """Positive control: the documented calls are unchanged."""
    rows = _rows()
    assert next_unlabeled(rows, {}) == 0
    assert next_unlabeled(rows, {}, after=0) == 1
    assert next_unlabeled(rows, {}, after=1) is None
    assert next_unlabeled(rows, {}, after=50) is None
    assert next_unlabeled([], {}) is None


# --------------------------------------------------------------------------- #
# main: --seed that does not exist is said, not silently ignored              #
# --------------------------------------------------------------------------- #


def _write_csv(path, rows, fields):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


@pytest.fixture
def fake_uvicorn(monkeypatch):
    calls = []

    class _Uvicorn:
        @staticmethod
        def run(app, **kw):
            calls.append((app, kw))

    monkeypatch.setitem(sys.modules, "uvicorn", _Uvicorn)
    return calls


def _main_files(tmp_path):
    sample = tmp_path / "sample.csv"
    _write_csv(
        sample,
        [{k: str(v) for k, v in r.items()} for r in _rows()],
        SAMPLE_FIELDS,
    )
    return sample, tmp_path / "filled.csv"


def test_main_missing_seed_is_reported(tmp_path, capsys, fake_uvicorn):
    """`--seed` naming a file that does not exist was skipped with no output at all, so a
    typo in the path meant re-labeling every row the seed held with no hint why. It is now
    a usage error: said on stderr, and the server never starts."""
    sample, store = _main_files(tmp_path)
    missing = tmp_path / "no-such-seed.csv"
    with pytest.raises(SystemExit) as exc:
        main(["--sample", str(sample), "--store", str(store), "--seed", str(missing)])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert str(missing) in err and "does not exist" in err
    assert fake_uvicorn == []


def test_main_seeds_writes_store_and_serves(tmp_path, capsys, fake_uvicorn):
    """Positive control: an existing seed is merged, written to the store and reported."""
    sample, store = _main_files(tmp_path)
    seed = tmp_path / "seed.csv"
    _write_csv(
        seed,
        [{"output_id": "2", "trait_key": "b", "human_verdict": "absent", "note": "s"}],
        ["output_id", "trait_key", "human_verdict", "note"],
    )
    main(["--sample", str(sample), "--store", str(store), "--seed", str(seed), "--port", "9999"])
    out = capsys.readouterr()
    assert "seeded 1 prior verdicts" in out.out and "1 already labeled" in out.out
    assert out.err == ""
    assert load_store(store) == {(2, "b"): {"human_verdict": "absent", "note": "s"}}
    (_app, kw) = fake_uvicorn[0]
    assert kw["host"] == "127.0.0.1" and kw["port"] == 9999


def test_main_without_seed_does_not_write_the_store(tmp_path, capsys, fake_uvicorn):
    sample, store = _main_files(tmp_path)
    main(["--sample", str(sample), "--store", str(store)])
    assert not store.exists()
    assert "loaded 2 rows; 0 already labeled" in capsys.readouterr().out


def test_load_store_skips_blank_verdicts(tmp_path):
    p = tmp_path / "filled.csv"
    _write_csv(
        p,
        [
            {"output_id": "1", "trait_key": "a", "human_verdict": " ", "note": "x"},
            {"output_id": "2", "trait_key": "b", "human_verdict": " ABSENT ", "note": " n "},
        ],
        ["output_id", "trait_key", "human_verdict", "note"],
    )
    assert load_store(p) == {(2, "b"): {"human_verdict": "absent", "note": "n"}}


def test_main_seed_with_nothing_new_leaves_the_store_unwritten(tmp_path, capsys, fake_uvicorn):
    sample, store = _main_files(tmp_path)
    seed = tmp_path / "seed.csv"
    _write_csv(
        seed,
        [{"output_id": "7", "trait_key": "z", "human_verdict": "absent"}],  # not in sample
        ["output_id", "trait_key", "human_verdict"],
    )
    main(["--sample", str(sample), "--store", str(store), "--seed", str(seed)])
    assert "seeded 0 prior verdicts" in capsys.readouterr().out
    assert not store.exists()
