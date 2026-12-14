"""`envfile.find_env_file`, pinned to exact values (nightly mutation survivors, #195).

test_envfile.py follows a worktree pointer only to a main checkout that HAS a .env. Nothing
checked the main checkout without one (the pointer must not hand back a path that is not
there), a `.git` file that is not a pointer, a pointer with no `.git` directory in it, a `.env`
that is a directory, or a checkout path that is not ASCII. Each test compares the exact path or
None.

`read_text` with no encoding decodes with the locale's codec. The suite runs under a UTF-8
locale, where that cannot be told apart from UTF-8, so `_latin1_locale` stands in for a
machine whose locale is Latin-1: a read that names no encoding is decoded as Latin-1.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from app.envfile import find_env_file


def _worktree(tmp_path: Path, main_name: str = "repo", *, main_env: bool = True):
    main = tmp_path / main_name
    (main / ".git" / "worktrees" / "wt").mkdir(parents=True)
    if main_env:
        (main / ".env").write_text("KEY=main\n", encoding="utf-8")
    wt = tmp_path / "wt"
    wt.mkdir()
    pointer = f"gitdir: {main / '.git' / 'worktrees' / 'wt'}\n"
    (wt / ".git").write_text(pointer, encoding="utf-8")
    return main, wt


@pytest.fixture
def _latin1_locale(monkeypatch):
    real = Path.read_text

    def read_text(self, encoding=None, errors=None, **kw):
        return real(self, encoding=encoding or "latin-1", errors=errors, **kw)

    monkeypatch.setattr(Path, "read_text", read_text)


def test_the_root_own_env_file_is_returned(tmp_path):
    (tmp_path / ".env").write_text("KEY=local\n", encoding="utf-8")
    (tmp_path / ".git").mkdir()
    assert find_env_file(tmp_path) == tmp_path / ".env"


def test_no_env_file_and_no_git_gives_none(tmp_path):
    assert find_env_file(tmp_path) is None


def test_a_main_checkout_without_env_gives_none(tmp_path):
    (tmp_path / ".git").mkdir()  # .git is a directory: not a worktree pointer
    assert find_env_file(tmp_path) is None
    (tmp_path / ".env").write_text("KEY=1\n", encoding="utf-8")
    assert find_env_file(tmp_path) == tmp_path / ".env"


def test_an_env_directory_is_not_an_env_file(tmp_path):
    (tmp_path / ".env").mkdir()
    assert find_env_file(tmp_path) is None


def test_worktree_resolves_the_main_checkout_env(tmp_path):
    main, wt = _worktree(tmp_path)
    assert find_env_file(wt) == main / ".env"


def test_worktree_whose_main_checkout_has_no_env_gives_none(tmp_path):
    main, wt = _worktree(tmp_path, main_env=False)
    assert find_env_file(wt) is None
    # positive control: the same layout once the main checkout has its .env
    (main / ".env").write_text("KEY=main\n", encoding="utf-8")
    assert find_env_file(wt) == main / ".env"


def test_pointer_whitespace_is_ignored(tmp_path):
    main, wt = _worktree(tmp_path)
    (wt / ".git").write_text(f"\n  gitdir:   {main / '.git' / 'worktrees' / 'wt'}  \n\n")
    assert find_env_file(wt) == main / ".env"


def test_a_git_file_that_is_not_a_gitdir_pointer_gives_none(tmp_path):
    main, wt = _worktree(tmp_path)
    (wt / ".git").write_text(f"worktree: {main / '.git' / 'worktrees' / 'wt'}\n")
    assert find_env_file(wt) is None


def test_a_pointer_with_no_git_directory_in_it_gives_none(tmp_path):
    main, wt = _worktree(tmp_path)
    (tmp_path / "elsewhere" / "worktrees" / "wt").mkdir(parents=True)
    (tmp_path / ".env").write_text("KEY=decoy\n")  # a parent's .env must not be picked up
    (wt / ".git").write_text(f"gitdir: {tmp_path / 'elsewhere' / 'worktrees' / 'wt'}\n")
    assert find_env_file(wt) is None


def test_the_nearest_git_directory_on_the_pointer_wins(tmp_path):
    outer = tmp_path / "outer"
    inner = outer / ".git" / "modules" / "inner"
    (inner / ".git" / "worktrees" / "wt").mkdir(parents=True)
    (outer / ".env").write_text("KEY=outer\n")
    (inner / ".env").write_text("KEY=inner\n")
    wt = tmp_path / "wt"
    wt.mkdir()
    (wt / ".git").write_text(f"gitdir: {inner / '.git' / 'worktrees' / 'wt'}\n")
    assert find_env_file(wt) == inner / ".env"


@pytest.mark.usefixtures("_latin1_locale")
def test_a_non_ascii_checkout_path_resolves_under_any_locale(tmp_path):
    main, wt = _worktree(tmp_path, main_name="café-répo")
    assert find_env_file(wt) == main / ".env"
