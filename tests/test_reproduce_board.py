"""scripts/reproduce_board.py rebuilds the leaderboard from the public `preferences.jsonl` alone,
with the same Bradley-Terry code the site runs. The point is that a reader with only the
Hugging Face table can check the published board; so the script must need nothing but that file."""

from __future__ import annotations

import builtins
import http.client
import io
import json

import pytest

import scripts.reproduce_board as rb
from scripts.reproduce_board import load_preferences, rebuild


def _row(a, b, winner, criterion="overall", voter="v1"):
    return {
        "output_a_id": 1,
        "output_b_id": 2,
        "winner": winner,
        "criterion": criterion,
        "task_title": "t",
        "a_generator_slug": a,
        "b_generator_slug": b,
        "a_license": "",
        "b_license": "",
        "a_mesh_available": True,
        "b_mesh_available": True,
        "voter": voter,
        "cohort": None,
        "created": "2026-01-01T00:00:00",
    }


def test_rebuild_orders_generators_by_wins(tmp_path):
    rows = [_row("A", "B", "a")] * 6 + [_row("B", "C", "a")] * 6 + [_row("A", "C", "a")] * 6
    p = tmp_path / "preferences.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    prefs = load_preferences(p)
    board = rebuild(prefs, criterion="overall", bootstrap=0)
    slugs = [r["slug"] for r in board]
    assert slugs == ["A", "B", "C"]
    assert board[0]["n_games"] == 12 and board[2]["n_games"] == 12
    assert board[0]["bt_score"] > board[1]["bt_score"] > board[2]["bt_score"]


def test_ties_split_and_bad_votes_are_dropped(tmp_path):
    rows = [_row("A", "B", "tie")] * 4 + [_row("A", "B", "bad")] * 3
    p = tmp_path / "p.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    board = rebuild(load_preferences(p), criterion="overall", bootstrap=0)
    by = {r["slug"]: r for r in board}
    # A tie is credited as one win EACH WAY and app/ranking.py counts every credited match, so
    # 4 ties are 8 games per side — the same figure the site's board shows. 'bad' adds nothing.
    assert by["A"]["n_games"] == 8 and by["B"]["n_games"] == 8
    assert abs(by["A"]["bt_score"] - by["B"]["bt_score"]) < 1e-6


def test_other_criteria_do_not_leak_into_a_board(tmp_path):
    rows = [_row("A", "B", "a")] * 5 + [_row("B", "A", "a", criterion="visual_quality")] * 50
    p = tmp_path / "p.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    board = rebuild(load_preferences(p), criterion="overall", bootstrap=0)
    assert [r["slug"] for r in board] == ["A", "B"]


# --------------------------------------------------------------------------- regressions
#
# Each test below failed on the unfixed script; the positive control next to it pins the valid
# path. The fits use bootstrap=0 unless the bootstrap itself is under test: it is deterministic
# (seeded) either way, but 0 keeps them fast.


def test_self_generator_votes_never_reach_the_fit():
    """The site drops a vote whose two outputs came from the SAME generator before the fit
    (`app/service.py::_scope_rows`, "a model beating itself"), and the export ships those
    historic votes anyway, because it filters by `_published_vote_filters` only. The script
    fed them to Bradley-Terry: a generator whose only votes were against itself topped the
    board at ~41,000 and dragged every other score to about -19,000."""
    base = [_row("A", "B", "a")] * 4 + [_row("B", "A", "a")] * 2
    selfish = base + [_row("A", "A", "a")] * 5 + [_row("A", "A", "tie")] * 3
    assert rebuild(selfish, criterion="overall", bootstrap=0) == rebuild(
        base, criterion="overall", bootstrap=0
    )


def test_a_generator_with_only_self_votes_is_not_on_the_board():
    prefs = [_row("A", "B", "a")] * 4 + [_row("B", "A", "a")] * 2 + [_row("C", "C", "tie")] * 2
    board = rebuild(prefs, criterion="overall", bootstrap=0)
    assert [r["slug"] for r in board] == ["A", "B"]
    # Positive control: the A/B fit is the ordinary one, not pushed out to ±19,000.
    assert 1000 < board[0]["bt_score"] < 1100 and 900 < board[1]["bt_score"] < 1000
    assert board[0]["n_games"] == board[1]["n_games"] == 6


def _locale_open(encoding):
    """`open` as it behaves under a non-UTF-8 locale: a text-mode open with no `encoding`
    gets the locale's codec (ASCII under LC_ALL=C with UTF-8 mode off, cp1252 on Windows)."""
    real_open = builtins.open

    def fake(file, mode="r", *args, **kwargs):
        if "b" not in mode and kwargs.get("encoding") is None:
            kwargs["encoding"] = encoding
        return real_open(file, mode, *args, **kwargs)

    return fake


def test_load_preferences_reads_utf8_whatever_the_locale(tmp_path, monkeypatch):
    """`scripts/export_hf_dataset.py` writes preferences.jsonl as UTF-8 with
    `ensure_ascii=False`, so task titles carry raw non-ASCII bytes. Read with the locale's
    codec, the whole load died on the first such title under LC_ALL=C (UnicodeDecodeError)."""
    rows = [
        {**_row("A", "B", "a"), "task_title": "Pinus × hybrid — 松"},
        {**_row("A", "B", "b"), "task_title": "plain ascii"},
    ]
    p = tmp_path / "p.jsonl"
    p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", "utf-8")
    monkeypatch.setattr(rb, "open", _locale_open("ascii"), raising=False)
    got = rb.load_preferences(p)
    assert [r["task_title"] for r in got] == ["Pinus × hybrid — 松", "plain ascii"]


def test_load_preferences_decodes_utf8_rather_than_mojibake(tmp_path, monkeypatch):
    """Under cp1252 the same bytes decoded WITHOUT an error, into mojibake: a non-ASCII slug
    then no longer matched the live board's slug in `--compare`."""
    p = tmp_path / "p.jsonl"
    p.write_text(json.dumps(_row("Ä-gen", "B", "a"), ensure_ascii=False) + "\n", "utf-8")
    monkeypatch.setattr(rb, "open", _locale_open("cp1252"), raising=False)
    assert rb.load_preferences(p)[0]["a_generator_slug"] == "Ä-gen"


class _Resp(io.BytesIO):
    """A urlopen() response: a context manager with read()."""


class _Truncated(_Resp):
    def read(self, *a):
        raise http.client.IncompleteRead(b'{"partial":')


def test_fetch_hub_leaves_no_partial_file_when_the_download_dies(tmp_path, monkeypatch):
    """`open(dest, "wb")` ran before the body was read, so a connection dropped mid-download
    left an empty preferences.hub.jsonl behind. Re-run on that file, the script printed an
    empty board and exited 0."""
    monkeypatch.setattr(rb.urllib.request, "urlopen", lambda *a, **k: _Truncated())
    dest = tmp_path / "preferences.hub.jsonl"
    with pytest.raises(http.client.IncompleteRead):
        rb.fetch_hub(dest)
    assert list(tmp_path.iterdir()) == []


def test_fetch_hub_failure_keeps_the_previous_download(tmp_path, monkeypatch):
    dest = tmp_path / "preferences.hub.jsonl"
    dest.write_bytes(b"previous good copy\n")
    monkeypatch.setattr(rb.urllib.request, "urlopen", lambda *a, **k: _Truncated())
    with pytest.raises(http.client.IncompleteRead):
        rb.fetch_hub(dest)
    assert dest.read_bytes() == b"previous good copy\n"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["preferences.hub.jsonl"]


def test_fetch_hub_writes_the_body_and_names_itself(tmp_path, monkeypatch):
    seen = {}

    def fake_urlopen(req, timeout):
        seen["url"], seen["ua"], seen["timeout"] = (
            req.full_url,
            req.get_header("User-agent"),
            timeout,
        )
        return _Resp(b'{"x": 1}\n')

    monkeypatch.setattr(rb.urllib.request, "urlopen", fake_urlopen)
    dest = tmp_path / "preferences.hub.jsonl"
    dest.write_bytes(b"stale\n")
    assert rb.fetch_hub(dest) == dest
    assert dest.read_bytes() == b'{"x": 1}\n'
    assert sorted(p.name for p in tmp_path.iterdir()) == ["preferences.hub.jsonl"]
    assert seen == {"url": rb.HUB_URL, "ua": rb.UA["User-Agent"], "timeout": 120}
