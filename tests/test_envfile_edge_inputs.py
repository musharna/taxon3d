"""`app.envfile` on the inputs its other tests never gave it.

`app.config` calls `load_env_file(ROOT)` at import, so anything this module raises on stops every
script, the server and the test suite from starting, and anything it misreads changes what every
consumer sees. Each test below is a regression for one such input, beside a positive control that
the well-formed form of the same file still loads:

- a line with an empty name (`=value`) or a NUL byte made `os.environ` raise (`OSError: Invalid
  argument`, `ValueError: embedded null byte`) after the lines above it were already set;
- a UTF-8 byte-order mark (Windows Notepad writes one) became part of the first name, so the first
  key never loaded under its own name and a database variable on that line slipped past the guard;
- `export<TAB>KEY=…`, which every shell accepts, loaded as a variable named `export\\tKEY`, so the
  key was invisible and the database guard did not see a database variable written that way;
- `str.splitlines` also breaks at form feed, vertical tab, NEL, U+2028 and U+2029, so a value
  holding one was cut short and the rest of it read as a separate line;
- a worktree whose `.git` file holds a relative `gitdir:` (git >= 2.48 writes one with
  `--relative-paths`) was resolved against the current directory, not the worktree;
- a `.git` pointer naming a checkout whose directory name is not valid UTF-8 raised
  `UnicodeDecodeError`.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from app.envfile import UnsafeEnvFile, find_env_file, load_env_file, parse_env_file

PROBE = "TAXON3D_ENVFILE_EDGE_PROBE"


@pytest.fixture
def probe_env():
    """The real process environment, with PROBE absent before and after the test."""
    os.environ.pop(PROBE, None)
    yield os.environ
    os.environ.pop(PROBE, None)


# ------------------------------------------------------------- lines os.environ cannot hold


@pytest.mark.parametrize("bad", ["=orphan", "  = orphan", "export =orphan"])
def test_a_line_with_an_empty_name_is_skipped_and_the_rest_loads(tmp_path, probe_env, bad):
    (tmp_path / ".env").write_text(f"{bad}\n{PROBE}=ok\n", encoding="utf-8")

    assert load_env_file(tmp_path) == [PROBE]
    assert probe_env[PROBE] == "ok"
    assert "" not in probe_env


def test_parse_drops_a_pair_with_no_name():
    assert parse_env_file("=orphan\nKEY=value\n= also\n") == {"KEY": "value"}


@pytest.mark.parametrize(
    "bad",
    [f"{PROBE}_NUL=a\x00b", f"{PROBE}\x00X=value"],
    ids=["nul-in-value", "nul-in-name"],
)
def test_a_pair_holding_a_nul_byte_is_not_loaded_and_the_rest_is(tmp_path, probe_env, bad):
    (tmp_path / ".env").write_text(f"{bad}\n{PROBE}=ok\n", encoding="utf-8")

    assert load_env_file(tmp_path) == [PROBE]
    assert probe_env[PROBE] == "ok"
    assert f"{PROBE}_NUL" not in probe_env


def test_a_database_variable_with_a_nul_byte_is_still_refused(tmp_path):
    """Leaving an unloadable pair out must not let a database variable past the guard."""
    (tmp_path / ".env").write_text("BIO3D_DB_PATH=/srv/study\x00.db\n", encoding="utf-8")
    with pytest.raises(UnsafeEnvFile, match="BIO3D_DB_PATH"):
        load_env_file(tmp_path, {})


# ------------------------------------------------------------------------- byte-order mark


def test_a_byte_order_mark_is_not_part_of_the_first_name(tmp_path):
    (tmp_path / ".env").write_text("FIRST=1\nSECOND=2\n", encoding="utf-8-sig")
    environ: dict[str, str] = {}

    assert load_env_file(tmp_path, environ) == ["FIRST", "SECOND"]
    assert environ == {"FIRST": "1", "SECOND": "2"}


def test_a_byte_order_mark_before_a_comment_keeps_it_a_comment(tmp_path):
    (tmp_path / ".env").write_text("# OLD=retired\nKEY=1\n", encoding="utf-8-sig")
    environ: dict[str, str] = {}

    assert load_env_file(tmp_path, environ) == ["KEY"]
    assert environ == {"KEY": "1"}


def test_a_byte_order_mark_does_not_hide_a_database_variable(tmp_path):
    (tmp_path / ".env").write_text("BIO3D_DATABASE_URL=sqlite:///x.db\n", encoding="utf-8-sig")
    environ: dict[str, str] = {}
    with pytest.raises(UnsafeEnvFile, match="BIO3D_DATABASE_URL"):
        load_env_file(tmp_path, environ)
    assert environ == {}


# -------------------------------------------------------------- `export` and any whitespace


@pytest.mark.parametrize("sep", ["\t", " \t ", "\t\t"])
def test_export_followed_by_any_whitespace_is_dropped(sep):
    assert parse_env_file(f"export{sep}KEY=value\n") == {"KEY": "value"}


def test_a_name_that_merely_starts_with_export_is_kept():
    text = "exporter=1\nEXPORT_DIR=/x\nexport=2\nexport_tab\t=3\n"
    assert parse_env_file(text) == {
        "exporter": "1",
        "EXPORT_DIR": "/x",
        "export": "2",
        "export_tab": "3",
    }


def test_a_tab_exported_database_variable_is_refused(tmp_path):
    (tmp_path / ".env").write_text("export\tBIO3D_DB_PATH=/srv/study.db\n", encoding="utf-8")
    with pytest.raises(UnsafeEnvFile, match="BIO3D_DB_PATH"):
        load_env_file(tmp_path, {})


# ------------------------------------------------------------------------- line boundaries


@pytest.mark.parametrize(
    "inner", ["\x0b", "\x0c", "\x1c", "\x1d", "\x1e", "\x85", "\u2028", "\u2029"]
)
def test_only_newlines_end_a_line(inner):
    text = f"NOTE=before{inner}after\nNEXT=2\n"
    assert parse_env_file(text) == {"NOTE": f"before{inner}after", "NEXT": "2"}


def test_a_value_holding_a_unicode_separator_does_not_become_a_second_pair():
    text = "NOTE=see\u2028OTHER=injected\n"
    assert parse_env_file(text) == {"NOTE": "see\u2028OTHER=injected"}


@pytest.mark.parametrize("eol", ["\n", "\r\n", "\r"])
def test_every_newline_convention_still_ends_a_line(eol):
    text = eol.join(["A=1", "# comment", "", "B=2", ""])
    assert parse_env_file(text) == {"A": "1", "B": "2"}


def test_a_file_with_crlf_endings_loads_without_carriage_returns(tmp_path):
    (tmp_path / ".env").write_bytes(b"A=1\r\nB='two'\r\n")
    environ: dict[str, str] = {}
    assert load_env_file(tmp_path, environ) == ["A", "B"]
    assert environ == {"A": "1", "B": "two"}


# ------------------------------------------------------------------- worktree `.git` pointer


def _relative_worktree(tmp_path: Path) -> tuple[Path, Path]:
    main = tmp_path / "repo"
    (main / ".git" / "worktrees" / "wt").mkdir(parents=True)
    (main / ".env").write_text("KEY=main\n", encoding="utf-8")
    wt = tmp_path / "wt"
    wt.mkdir()
    # what `git worktree add --relative-paths` writes: relative to the worktree directory
    (wt / ".git").write_text("gitdir: ../repo/.git/worktrees/wt\n", encoding="utf-8")
    return main, wt


def test_a_relative_gitdir_is_resolved_from_the_worktree_not_the_cwd(tmp_path, monkeypatch):
    main, wt = _relative_worktree(tmp_path)
    elsewhere = tmp_path / "somewhere" / "else"
    elsewhere.mkdir(parents=True)
    monkeypatch.chdir(elsewhere)

    found = find_env_file(wt)
    assert found is not None
    assert found == (main / ".env").resolve()

    environ: dict[str, str] = {}
    assert load_env_file(wt, environ) == ["KEY"]
    assert environ == {"KEY": "main"}


def test_a_relative_gitdir_never_picks_up_a_cwd_env(tmp_path, monkeypatch):
    """Resolved against the cwd, the pointer found a decoy .env that only matched by accident."""
    main, wt = _relative_worktree(tmp_path)
    (main / ".env").unlink()
    decoy = tmp_path / "decoy"
    (decoy / "inner").mkdir(parents=True)
    (decoy / "repo").mkdir()
    (decoy / "repo" / ".env").write_text("KEY=decoy\n", encoding="utf-8")
    monkeypatch.chdir(decoy / "inner")

    assert find_env_file(wt) is None


def test_an_absolute_gitdir_is_returned_as_written(tmp_path):
    """Positive control: an absolute pointer is not rewritten (no symlink resolution)."""
    main = tmp_path / "repo"
    (main / ".git" / "worktrees" / "wt").mkdir(parents=True)
    (main / ".env").write_text("KEY=main\n", encoding="utf-8")
    wt = tmp_path / "wt"
    wt.mkdir()
    (wt / ".git").write_text(f"gitdir: {main / '.git' / 'worktrees' / 'wt'}\n", encoding="utf-8")
    assert find_env_file(wt) == main / ".env"


def test_a_checkout_whose_name_is_not_utf8_resolves(tmp_path):
    raw = os.fsencode(tmp_path) + b"/caf\xe9"  # a Latin-1 directory name: not valid UTF-8
    main = Path(os.fsdecode(raw))
    try:
        (main / ".git" / "worktrees" / "wt").mkdir(parents=True)
    except (OSError, UnicodeEncodeError):  # pragma: no cover - a filesystem that refuses it
        pytest.skip("this filesystem does not accept a non-UTF-8 name")
    (main / ".env").write_text("KEY=main\n", encoding="utf-8")
    wt = tmp_path / "wt"
    wt.mkdir()
    (wt / ".git").write_bytes(b"gitdir: " + raw + b"/.git/worktrees/wt\n")

    assert find_env_file(wt) == main / ".env"
    environ: dict[str, str] = {}
    assert load_env_file(wt, environ) == ["KEY"]
    assert environ == {"KEY": "main"}
