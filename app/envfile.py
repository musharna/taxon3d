# app/envfile.py
"""Load the repo's .env into os.environ.

Why this exists: OPENROUTER_API_KEY was set in the repo's .env and was still invisible to every
script. Nothing loaded it — each consumer does a bare `os.environ["OPENROUTER_API_KEY"]` and no
dotenv dependency was ever installed — and because .env is gitignored, a git worktree does not
even receive a copy. The key was simultaneously "set" and unreadable, repeatedly.

Two rules keep it safe:
  1. The real environment ALWAYS wins. A value already in the environment is never overwritten,
     so `env -u FOO` and per-command overrides keep behaving exactly as before.
  2. A .env may NEVER choose the database. See DB_DESTINATION_VARS below.
"""

from __future__ import annotations

import os
import re
from collections.abc import MutableMapping
from pathlib import Path


class UnsafeEnvFile(RuntimeError):
    """A .env that would silently redirect the database. Always fatal — never a warning."""


# Variables that decide WHICH DATABASE the process opens. A .env is invisible at the call site,
# and the test suite drops and recreates every table — a file silently repointing this at the
# study DB is exactly how the study DB was destroyed on 2026-06-28. Choosing the database must
# stay an explicit act of the invoking shell, so a .env that declares one is a hard error.
DB_DESTINATION_VARS = frozenset({"BIO3D_DATABASE_URL", "BIO3D_DB_PATH", "BIO3D_DATA_DIR"})


# Only a newline ends a line, as in a shell. `str.splitlines` also breaks at form feed, vertical
# tab, NEL, U+2028 and U+2029, which cut a value holding one short and read the rest as a new line.
_LINE_END = re.compile(r"\r\n|\r|\n")

# As in a shell, a `#` starts a comment only after a space or tab: `URL=https://x/#top` keeps its
# fragment, `KEY=sk-abc  # rotated` is just `sk-abc`. A quoted value keeps every `#` inside it.
_INLINE_COMMENT = re.compile(r"[ \t]+#")


def _quoted(value: str) -> bool:
    return len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'"


def parse_env_file(text: str) -> dict[str, str]:
    """KEY=VALUE per line. Skips blanks, #-comments and lines with no name before the `=`;
    tolerates `export` (followed by any whitespace), surrounding quotes and a trailing
    ` # comment` after an unquoted (or quoted) value."""
    pairs: dict[str, str] = {}
    for raw in _LINE_END.split(text):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line[:6] == "export" and line[6:7].isspace():  # `export<space or tab>KEY=…`
            line = line[6:].lstrip()
        key, sep, value = line.partition("=")
        key, value = key.strip(), value.strip()
        if not sep or not key:
            continue
        if not _quoted(value):
            value = _INLINE_COMMENT.split(value, maxsplit=1)[0]
        if _quoted(value):
            value = value[1:-1]
        pairs[key] = value
    return pairs


def find_env_file(root: Path) -> Path | None:
    """The .env governing `root`: its own, else the main checkout's when `root` is a worktree.

    A worktree's `.git` is a FILE reading `gitdir: <main>/.git/worktrees/<name>`, so the main
    checkout is the parent of that `.git` directory. Following it is what lets a worktree see the
    gitignored .env that only ever exists in the main checkout."""
    local = root / ".env"
    if local.is_file():
        return local

    pointer = root / ".git"
    if pointer.is_file():
        # The pointer holds a path, and a path is bytes: decode it the way the OS will encode it
        # back, so a checkout whose directory name is not valid UTF-8 still resolves.
        text = os.fsdecode(pointer.read_bytes()).strip()
        if text.startswith("gitdir:"):
            gitdir = Path(text[len("gitdir:") :].strip())
            if not gitdir.is_absolute():
                # git (`worktree add --relative-paths`) writes it relative to the worktree,
                # not to whatever directory this process happens to run in.
                gitdir = (root / gitdir).resolve()
            for parent in gitdir.parents:
                if parent.name == ".git":
                    candidate = parent.parent / ".env"
                    return candidate if candidate.is_file() else None
    return None


def load_env_file(root: Path, environ: MutableMapping[str, str] | None = None) -> list[str]:
    """Populate `environ` from the repo's .env; return the names actually set. A value already
    present is left alone (rule 1). Raises UnsafeEnvFile if the file names a database (rule 2).
    A pair holding a NUL byte cannot be an environment variable and is left out; the rest load."""
    env = os.environ if environ is None else environ
    path = find_env_file(root)
    if path is None:
        return []

    # utf-8-sig: a byte-order mark (Windows editors write one) is not part of the first name.
    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        # A bare decode error names neither the file nor the fix, and it stops every import of
        # app.config. PowerShell's `>` and `Out-File` write UTF-16, the usual way this happens.
        raise ValueError(
            f"{path} is not UTF-8 text ({exc.reason} at byte {exc.start}); re-save it as UTF-8 "
            "(in PowerShell: Set-Content -Encoding utf8)"
        ) from exc
    pairs = parse_env_file(text)
    if unsafe := DB_DESTINATION_VARS & pairs.keys():
        raise UnsafeEnvFile(
            f"{path} sets {sorted(unsafe)} — a .env must never choose the database. The test "
            "suite drops and recreates every table, so a file that silently repoints it at the "
            "study DB destroys it. Set these in the shell, for the one command that needs them."
        )

    # After the guard, so an unloadable pair can never hide a database variable from it.
    loaded = [k for k, v in pairs.items() if k not in env and "\x00" not in k + v]
    for key in loaded:
        env[key] = pairs[key]
    return loaded
