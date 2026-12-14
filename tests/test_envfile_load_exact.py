"""`envfile.load_env_file`, pinned to exact values (nightly mutation survivors, #195).

test_envfile.py always passes its own `environ` dict, so the default (the real `os.environ`,
which is what `app.config` uses at import) was never exercised. It matches the refusal with the
variable's name only, so the message's explanation could say anything. This file covers both,
the whole returned list, and a non-ASCII value read under a Latin-1 locale stand-in (see
test_envfile_find_exact.py for why the stand-in is needed).
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from app.envfile import UnsafeEnvFile, load_env_file

PROBE = "TAXON3D_ENVFILE_LOAD_PROBE"


def _write(root: Path, text: str) -> Path:
    path = root / ".env"
    path.write_text(text, encoding="utf-8")
    return path


def test_without_an_environ_argument_the_process_environment_is_filled(tmp_path, monkeypatch):
    monkeypatch.delenv(PROBE, raising=False)  # restored (removed) after the test
    _write(tmp_path, f"{PROBE}=from-file\n")

    assert load_env_file(tmp_path) == [PROBE]
    assert os.environ[PROBE] == "from-file"

    # and the process environment still wins over the file
    monkeypatch.setenv(PROBE, "from-shell")
    assert load_env_file(tmp_path) == []
    assert os.environ[PROBE] == "from-shell"


def test_returns_only_the_names_it_set_in_file_order(tmp_path):
    _write(tmp_path, "C=3\nA=1\nPRESENT=file\nEMPTY_IN_SHELL=file\nB=2\n")
    environ = {"PRESENT": "shell", "EMPTY_IN_SHELL": "", "OTHER": "kept"}

    assert load_env_file(tmp_path, environ) == ["C", "A", "B"]
    assert environ == {
        "PRESENT": "shell",
        "EMPTY_IN_SHELL": "",  # set-but-empty is still set: the shell wins
        "OTHER": "kept",
        "C": "3",
        "A": "1",
        "B": "2",
    }


def test_no_env_file_returns_an_empty_list_and_changes_nothing(tmp_path):
    environ = {"OTHER": "kept"}
    assert load_env_file(tmp_path, environ) == []
    assert environ == {"OTHER": "kept"}


def test_refusal_names_every_database_variable_sorted_and_sets_nothing(tmp_path):
    path = _write(
        tmp_path,
        "SAFE=1\nBIO3D_DB_PATH=/srv/study.db\nBIO3D_DATABASE_URL=sqlite:///x.db\n",
    )
    environ: dict[str, str] = {}

    with pytest.raises(UnsafeEnvFile) as exc:
        load_env_file(tmp_path, environ)

    assert str(exc.value) == (
        f"{path} sets ['BIO3D_DATABASE_URL', 'BIO3D_DB_PATH'] — a .env must never choose the "
        "database. The test suite drops and recreates every table, so a file that silently "
        "repoints it at the study DB destroys it. Set these in the shell, for the one command "
        "that needs them."
    )
    assert environ == {}  # not even SAFE: the whole file is refused

    # positive control: the same file without the database variables loads
    _write(tmp_path, "SAFE=1\n")
    assert load_env_file(tmp_path, environ) == ["SAFE"]
    assert environ == {"SAFE": "1"}


def test_a_non_ascii_value_loads_intact_under_any_locale(tmp_path, monkeypatch):
    real = Path.read_text

    def read_text(self, encoding=None, errors=None, **kw):
        # Latin-1 locale stand-in: a read that names no encoding gets Latin-1.
        return real(self, encoding=encoding or "latin-1", errors=errors, **kw)

    monkeypatch.setattr(Path, "read_text", read_text)
    _write(tmp_path, "GREETING=naïve café ✓\n")
    environ: dict[str, str] = {}

    assert load_env_file(tmp_path, environ) == ["GREETING"]
    assert environ == {"GREETING": "naïve café ✓"}
