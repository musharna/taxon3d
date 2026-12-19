"""Properties of scripts/reproduce_board.py, and its CLI end to end.

`rebuild` documents the site's rules (`app/service.py::_matches_for_scope`): a tie is one win each
way, a `bad` vote and a self-generator vote are dropped, other criteria do not count, and a
generator is on the board only with at least one game. Hypothesis checks those rules over random
vote tables rather than the handful of hand-built ones in tests/test_reproduce_board.py.

No network: every `urlopen` is replaced by a hand-built response. Every Hypothesis test is
derandomized, bounded and writes no example database, as in tests/test_property_fuzz.py.
"""

from __future__ import annotations

import io
import json
import runpy
import sys
import tempfile
from collections import Counter
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import scripts.reproduce_board as rb


def _settings(n: int):
    return settings(
        max_examples=n,
        derandomize=True,
        database=None,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
    )


FAST = _settings(150)
SLOW = _settings(40)

SLUGS = ["A", "B", "C", "Ä-gen", "松"]
WINNERS = ["a", "b", "tie", "bad", "?"]  # "?" stands for any value the site does not count
CRITERIA = ["overall", "visual_quality"]
VOTERS = ["v1", "v2", "v3"]


def _pref(a, b, winner, criterion="overall", voter="v1"):
    return {
        "a_generator_slug": a,
        "b_generator_slug": b,
        "winner": winner,
        "criterion": criterion,
        "voter": voter,
    }


pref = st.builds(
    _pref,
    st.sampled_from(SLUGS),
    st.sampled_from(SLUGS),
    st.sampled_from(WINNERS),
    st.sampled_from(CRITERIA),
    st.sampled_from(VOTERS),
)
prefs_st = st.lists(pref, max_size=30)


def _counted(prefs, criterion):
    """The votes the site's rules let into the fit."""
    return [
        r
        for r in prefs
        if r["criterion"] == criterion
        and r["a_generator_slug"] != r["b_generator_slug"]
        and r["winner"] in ("a", "b", "tie")
    ]


# --------------------------------------------------------------------------- rebuild


@FAST
@given(prefs_st, st.sampled_from(CRITERIA))
def test_board_shape_and_game_counts_follow_the_site_rules(prefs, criterion):
    board = rb.rebuild(prefs, criterion=criterion, bootstrap=0)
    expected = Counter()
    for r in _counted(prefs, criterion):
        # One game per counted vote, a tie included (it is fitted as a win each way).
        expected[r["a_generator_slug"]] += 1
        expected[r["b_generator_slug"]] += 1
    assert {r["slug"]: r["n_games"] for r in board} == dict(expected)
    assert board == sorted(board, key=lambda r: (-r["bt_score"], r["slug"]))
    # No bootstrap: the interval collapses onto the point estimate.
    assert all(r["bt_lower"] == r["bt_score"] == r["bt_upper"] for r in board)


@SLOW
@given(
    prefs_st,
    st.lists(st.sampled_from(["bad", "?", "self"]), max_size=8),
    st.sampled_from(["voter", "ballot"]),
)
def test_votes_the_site_drops_change_nothing_including_the_intervals(prefs, junk, cluster):
    """A `bad` vote, an uncounted winner value and a self-generator vote leave the board, CIs
    included, exactly as it was. Their slugs are drawn from the table so they add no player."""
    present = sorted(
        {r["a_generator_slug"] for r in prefs} | {r["b_generator_slug"] for r in prefs}
    )
    if not present:
        return
    extra = []
    for n, kind in enumerate(junk):
        s = present[n % len(present)]
        t = present[(n + 1) % len(present)]
        if kind == "self":
            extra.append(_pref(s, s, "a", voter="new-voter"))
        else:
            extra.append(_pref(s, t, kind, voter="new-voter"))
    kw = dict(criterion="overall", bootstrap=5, cluster=cluster)
    if cluster == "voter":
        # Interleaving is safe for voter clusters: the resampler keys groups by first MATCH, and a
        # dropped vote makes none. Ballot keys are the row index, so only appending is neutral.
        mixed = [r for pair in zip(prefs, extra) for r in pair] + prefs[len(extra) :]
        mixed += extra[len(prefs) :]
    else:
        mixed = prefs + extra
    assert rb.rebuild(mixed, **kw) == rb.rebuild(prefs, **kw)


@FAST
@given(prefs_st)
def test_swapping_sides_is_the_same_vote(prefs):
    """Showing a pair as (B, A) instead of (A, B) is display order, not evidence."""
    flip = {"a": "b", "b": "a"}
    swapped = [
        {
            **r,
            "a_generator_slug": r["b_generator_slug"],
            "b_generator_slug": r["a_generator_slug"],
            "winner": flip.get(r["winner"], r["winner"]),
        }
        for r in prefs
    ]
    one = {r["slug"]: r for r in rb.rebuild(prefs, criterion="overall", bootstrap=0)}
    two = {r["slug"]: r for r in rb.rebuild(swapped, criterion="overall", bootstrap=0)}
    assert one.keys() == two.keys()
    for s in one:
        assert one[s]["n_games"] == two[s]["n_games"]
        # The MM sums run in a different order, so the last rounded digit may differ.
        assert abs(one[s]["bt_score"] - two[s]["bt_score"]) <= 0.2


@SLOW
@given(prefs_st, st.sampled_from(["voter", "ballot"]))
def test_rebuild_is_deterministic(prefs, cluster):
    kw = dict(criterion="overall", bootstrap=4, cluster=cluster)
    assert rb.rebuild(prefs, **kw) == rb.rebuild(prefs, **kw)


@FAST
@given(st.lists(st.sampled_from(SLUGS), min_size=2, max_size=2, unique=True), st.integers(1, 6))
def test_more_wins_rank_higher(pair, wins):
    a, b = pair
    prefs = [_pref(a, b, "a")] * (wins + 1) + [_pref(a, b, "b")] * wins
    board = rb.rebuild(prefs, criterion="overall", bootstrap=0)
    assert [r["slug"] for r in board] == [a, b]
    assert board[0]["bt_score"] > board[1]["bt_score"]


def _spy_groups(monkeypatch):
    seen = {}
    real = rb.ranking.bradley_terry

    def spy(players, matches, **kw):
        seen["matches"], seen["groups"] = list(matches), list(kw["groups"])
        return real(players, matches, **kw)

    monkeypatch.setattr(rb.ranking, "bradley_terry", spy)
    return seen


def test_voter_cluster_groups_every_vote_one_voter_cast(monkeypatch):
    seen = _spy_groups(monkeypatch)
    prefs = [
        _pref("A", "B", "a", voter="v1"),
        _pref("A", "B", "tie", voter="v2"),
        _pref("B", "A", "a", voter="v1"),
    ]
    rb.rebuild(prefs, criterion="overall", bootstrap=0, cluster="voter")
    assert seen["groups"] == [0, 1, 1, 0]
    assert len(seen["matches"]) == 4


def test_ballot_cluster_gives_each_vote_its_own_group(monkeypatch):
    seen = _spy_groups(monkeypatch)
    prefs = [
        _pref("A", "B", "a", voter="v1"),
        _pref("A", "B", "tie", voter="v1"),
        _pref("B", "A", "a", voter="v1"),
    ]
    rb.rebuild(prefs, criterion="overall", bootstrap=0, cluster="ballot")
    # A tie's two halves are one vote, so they share a group.
    assert seen["groups"] == [0, 1, 1, 2]


def test_empty_table_is_an_empty_board():
    assert rb.rebuild([], criterion="overall") == []


# --------------------------------------------------------------------------- load_preferences

json_value = st.recursive(
    st.none() | st.booleans() | st.integers() | st.text(),
    lambda kids: st.lists(kids, max_size=3) | st.dictionaries(st.text(), kids, max_size=3),
    max_leaves=8,
)


@FAST
@given(
    st.lists(st.dictionaries(st.text(), json_value, max_size=4), max_size=6),
    st.lists(st.sampled_from(["", " ", "\t", "  \r"]), max_size=6),
    st.booleans(),
)
def test_load_preferences_round_trips_jsonl(rows, blanks, ascii_only):
    """Every object written comes back, in order; blank and whitespace-only lines are skipped."""
    lines = [json.dumps(r, ensure_ascii=ascii_only) for r in rows]
    for n, b in enumerate(blanks):
        lines.insert(n % (len(lines) + 1), b)
    buf = ("\n".join(lines) + "\n").encode("utf-8")
    # A fresh directory per example: pytest's tmp_path is function-scoped, and Hypothesis would
    # reuse one file across every example it generates.
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "p.jsonl"
        path.write_bytes(buf)
        assert rb.load_preferences(path) == rows


def test_load_preferences_names_bad_json(tmp_path):
    p = tmp_path / "p.jsonl"
    p.write_text('{"ok": 1}\n{not json\n', encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        rb.load_preferences(p)


# --------------------------------------------------------------------------- compare


class _Resp(io.BytesIO):
    pass


def _serve(monkeypatch, payload, seen=None):
    def fake_urlopen(req, timeout):
        if seen is not None:
            seen.append((req.full_url, req.get_header("User-agent"), timeout))
        return _Resp(json.dumps(payload).encode())

    monkeypatch.setattr(rb.urllib.request, "urlopen", fake_urlopen)


board_row = st.builds(
    lambda s, score: {"slug": s, "bt_score": score},
    st.sampled_from(SLUGS),
    st.floats(-5000, 5000, allow_nan=False).map(lambda x: round(x, 1)),
)


@FAST
@given(
    st.lists(board_row, max_size=5, unique_by=lambda r: r["slug"]),
    st.lists(board_row, max_size=5, unique_by=lambda r: r["slug"]),
)
def test_compare_partitions_the_slugs_and_reports_the_deltas(ours, live):
    with pytest.MonkeyPatch.context() as mp:
        _serve(mp, {"rows": live})
        c = rb.compare(ours, "https://example.invalid/api/leaderboard")
    live_by = {r["slug"]: r["bt_score"] for r in live}
    ours_slugs = {r["slug"] for r in ours}
    assert set(c["deltas"]) == ours_slugs & set(live_by)
    assert c["compared"] == len(c["deltas"])
    assert c["only_here"] == sorted(ours_slugs - set(live_by))
    assert c["only_live"] == sorted(set(live_by) - ours_slugs)
    for r in ours:
        if r["slug"] in live_by:
            assert c["deltas"][r["slug"]] == round(r["bt_score"] - live_by[r["slug"]], 1)
    assert c["max_abs_delta"] == max((abs(d) for d in c["deltas"].values()), default=0.0)


def test_compare_sends_our_user_agent_and_tolerates_a_rowless_response(monkeypatch):
    seen = []
    _serve(monkeypatch, {"boards": []}, seen)
    c = rb.compare([{"slug": "A", "bt_score": 1000.0}], "https://example.invalid/x")
    assert seen == [("https://example.invalid/x", rb.UA["User-Agent"], 60)]
    assert c == {
        "compared": 0,
        "only_here": ["A"],
        "only_live": [],
        "max_abs_delta": 0.0,
        "deltas": {},
    }


# --------------------------------------------------------------------------- main (the CLI)


def _write_prefs(path: Path) -> Path:
    rows = [_pref("A", "B", "a")] * 5 + [_pref("B", "C", "a")] * 5 + [_pref("A", "C", "tie")]
    rows += [_pref("A", "A", "a"), _pref("A", "B", "bad")]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _run(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["reproduce_board.py", *argv])
    return rb.main()


def test_main_prints_a_table(tmp_path, monkeypatch, capsys):
    p = _write_prefs(tmp_path / "p.jsonl")
    assert _run(monkeypatch, str(p), "--bootstrap", "0") == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0] == "criterion=overall  preferences=13  cluster=voter"
    assert out[1].split() == ["#", "generator", "BT", "lo", "hi", "games"]
    assert [line.split()[1] for line in out[2:]] == ["A", "B", "C"]
    assert [int(line.split()[-1]) for line in out[2:]] == [6, 10, 6]


def test_main_emits_json(tmp_path, monkeypatch, capsys):
    p = _write_prefs(tmp_path / "p.jsonl")
    assert _run(monkeypatch, str(p), "--bootstrap", "0", "--json", "--cluster", "ballot") == 0
    out = json.loads(capsys.readouterr().out)
    assert out["criterion"] == "overall" and out["n_preferences"] == 13
    assert [r["slug"] for r in out["rows"]] == ["A", "B", "C"]
    assert "compare" not in out


def test_main_without_a_source_is_a_usage_error(monkeypatch, capsys):
    with pytest.raises(SystemExit) as e:
        _run(monkeypatch)
    assert e.value.code == 2
    assert "give a preferences.jsonl path or --hub" in capsys.readouterr().err


def test_main_hub_downloads_into_the_working_directory(tmp_path, monkeypatch, capsys):
    body = _write_prefs(tmp_path / "src.jsonl").read_bytes()
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    seen = []

    def fake_urlopen(req, timeout):
        seen.append(req.full_url)
        return _Resp(body)

    monkeypatch.setattr(rb.urllib.request, "urlopen", fake_urlopen)
    assert _run(monkeypatch, "--hub", "--bootstrap", "0", "--json") == 0
    assert seen == [rb.HUB_URL]
    assert sorted(p.name for p in work.iterdir()) == ["preferences.hub.jsonl"]
    assert json.loads(capsys.readouterr().out)["n_preferences"] == 13


def test_main_compare_in_table_and_json_modes(tmp_path, monkeypatch, capsys):
    p = _write_prefs(tmp_path / "p.jsonl")
    live = {"rows": [{"slug": "A", "bt_score": 1000.0}, {"slug": "Z", "bt_score": 900.0}]}
    _serve(monkeypatch, live)
    url = "https://example.invalid/api/leaderboard"
    assert _run(monkeypatch, str(p), "--bootstrap", "0", "--compare", url) == 0
    text = capsys.readouterr().out
    assert f"compared 1 generators with {url}" in text
    assert "only here: ['B', 'C']\nonly live: ['Z']" in text

    assert _run(monkeypatch, str(p), "--bootstrap", "0", "--compare", url, "--json") == 0
    c = json.loads(capsys.readouterr().out)["compare"]
    assert c["compared"] == 1 and c["only_live"] == ["Z"]


def test_main_compare_with_identical_boards_prints_no_only_lines(tmp_path, monkeypatch, capsys):
    p = _write_prefs(tmp_path / "p.jsonl")
    rows = rb.rebuild(rb.load_preferences(p), criterion="overall", bootstrap=0)
    _serve(monkeypatch, {"rows": rows})
    assert _run(monkeypatch, str(p), "--bootstrap", "0", "--compare", "https://e.invalid") == 0
    text = capsys.readouterr().out
    assert "max |delta| = 0.0" in text and "only here" not in text


def test_running_the_file_as_a_script_exits_with_mains_status(tmp_path, monkeypatch, capsys):
    p = _write_prefs(tmp_path / "p.jsonl")
    monkeypatch.setattr(sys, "argv", ["reproduce_board.py", str(p), "--bootstrap", "0"])
    with pytest.raises(SystemExit) as e:
        runpy.run_path(rb.__file__, run_name="__main__")
    assert e.value.code == 0
    assert "criterion=overall" in capsys.readouterr().out
