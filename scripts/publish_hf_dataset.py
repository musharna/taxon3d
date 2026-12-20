"""Upload an exported Taxon3D dataset tree to the Hugging Face Hub.

Separate from `export_hf_dataset.py` on purpose: that script decides WHICH BYTES may leave the
machine, and this one only moves an already-cleared tree. Keeping the upload out of the exporter
means no future change to publishing can quietly widen what the gate chain admits.

Creates the repo PRIVATE. Flipping a dataset public is the one step here with no undo — the Hub
indexes fast and a fetched copy cannot be recalled — so it is left to a human in the web UI.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Mapping
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

#: Files that must exist in a tree before it is allowed to upload. A partial export (interrupted
#: mesh copy, missing card) is otherwise indistinguishable from a complete one at this layer, and
#: the failure would only be visible after the bytes were already public.
REQUIRED = ("README.md", "TRANSFORM.md", "manifest.json", "outputs.jsonl", "admissibility.jsonl")


def resolve_write_token(
    env: Mapping[str, str] | None = None, token_file: Path | None = None
) -> str:
    """Return a token that can actually write, preferring the stored CLI token over `$HF_TOKEN`.

    This inverts `huggingface_hub`'s own precedence, deliberately. That library reads `$HF_TOKEN`
    first, and a machine can easily export a READ-scoped token there while a WRITE-scoped one sits
    in `~/.cache/huggingface/token` from an earlier `hf auth login` — which is exactly the state
    this repo's dev machine was in. Under the library's order every upload 403s, and the error
    names permissions rather than precedence, so it reads as a broken account rather than the
    wrong one of two tokens being picked up.

    The stored file wins because `hf auth login` is the deliberate act of granting write access;
    an exported env var is more often inherited from a shell profile nobody has revisited. Callers
    that want the env var can pass `--token-file` pointing elsewhere.

    The stored file is wherever `hf auth login` wrote it: see `stored_token_path`.
    """
    env = os.environ if env is None else env
    token_file = stored_token_path(env) if token_file is None else token_file

    if token_file.exists():
        stored = token_file.read_text().strip()
        if stored:
            return stored
    from_env = (env.get("HF_TOKEN") or "").strip()
    if from_env:
        return from_env
    raise RuntimeError(
        f"no Hugging Face token found: {token_file} is absent or empty and $HF_TOKEN is unset. "
        "Run `hf auth login` with a WRITE-scoped token."
    )


def stored_token_path(env: Mapping[str, str]) -> Path:
    """Where `hf auth login` stores its token, resolved the way `huggingface_hub` resolves it.

    `$HF_TOKEN_PATH`, else `$HF_HOME/token`, else `$XDG_CACHE_HOME/huggingface/token`, else
    `~/.cache/huggingface/token`, each with `~` and `$VARS` expanded (an empty variable counts as
    unset, where the library would resolve a relative `token`). Reading only the last of
    these handed back `$HF_TOKEN` on any machine with HF_HOME set, though `hf auth login` had
    stored a write token there: the exact mix-up `resolve_write_token` exists to prevent.
    """
    path = env.get("HF_TOKEN_PATH")
    if not path:
        home = env.get("HF_HOME")
        if not home:
            cache = env.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
            home = os.path.join(cache, "huggingface")
        home = os.path.expandvars(os.path.expanduser(home))
        path = os.path.join(home, "token")
    return Path(os.path.expandvars(os.path.expanduser(path)))


def assert_tree_complete(tree: Path) -> dict:
    """Raise unless `tree` looks like a finished export; return its manifest.

    Checked here rather than trusted from the exporter because the two run at different times: a
    tree can be half-deleted, half-copied, or simply the wrong directory by the time anyone
    uploads it.
    """
    if not tree.is_dir():
        raise RuntimeError(f"{tree} is not a directory")
    # `is_file`, not `exists`: an empty directory named README.md is not a dataset card, and
    # `upload_folder` would ship the tree without one.
    missing = [name for name in REQUIRED if not (tree / name).is_file()]
    if missing:
        raise RuntimeError(f"{tree} is not a complete export — missing {', '.join(missing)}")

    # Every way the manifest can be unreadable is the same refusal, a RuntimeError naming the
    # file: a truncated write, a non-object, or a `counts.meshes` that is not a count. A string
    # "2" used to fail as "manifest says 2, tree holds 2", and `true` passed for one mesh.
    try:
        manifest = json.loads((tree / "manifest.json").read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"{tree / 'manifest.json'} is not valid UTF-8 JSON: {exc}") from exc
    if not isinstance(manifest, dict):
        raise RuntimeError(
            f"{tree / 'manifest.json'} is a JSON {type(manifest).__name__}, not an object"
        )
    counts = manifest.get("counts", {})
    expected = counts.get("meshes") if isinstance(counts, dict) else None
    if expected is None:
        raise RuntimeError(
            "manifest.json has no counts.meshes — refusing to upload a tree I cannot verify"
        )
    if type(expected) is not int or expected < 0:
        raise RuntimeError(
            f"manifest.json counts.meshes is {expected!r}, not a non-negative integer — "
            "refusing to upload a tree I cannot verify"
        )
    meshes_dir = tree / "meshes"
    meshes = [p for p in meshes_dir.glob("*.glb") if p.is_file()] if meshes_dir.is_dir() else []
    if len(meshes) != expected:
        raise RuntimeError(
            f"mesh count mismatch: manifest says {expected}, tree holds {len(meshes)}. "
            "Re-run the export rather than uploading a partial corpus."
        )
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tree", default="data/hf_export", help="exported dataset directory")
    ap.add_argument("--repo", required=True, help="e.g. musharna/taxon3d-corpus-v1")
    ap.add_argument("--token-file", default=None, help="override the stored-token path")
    ap.add_argument("--dry-run", action="store_true", help="verify and print, upload nothing")
    args = ap.parse_args()

    tree = Path(args.tree)
    manifest = assert_tree_complete(tree)
    acct = manifest.get("accounting", {})
    print(f"tree      : {tree}")
    print(f"counts    : {manifest.get('counts')}")
    print(f"accounting: {acct}")

    token = resolve_write_token(token_file=Path(args.token_file) if args.token_file else None)

    from huggingface_hub import HfApi

    api = HfApi(token=token)
    who = api.whoami()
    role = ((who.get("auth") or {}).get("accessToken") or {}).get("role")
    print(f"user      : {who.get('name')}  token role: {role}")
    if role != "write":
        raise RuntimeError(
            f"token role is {role!r}, not 'write' — create a WRITE token at "
            "https://huggingface.co/settings/tokens and `hf auth login` with it."
        )

    if args.dry_run:
        print("\ndry run — nothing uploaded")
        return 0

    # `private=True` only applies to a repo this call creates; `exist_ok` hands back an existing
    # one as it is. So the repo line reports what `repo_info` reads, never what was requested.
    url = api.create_repo(repo_id=args.repo, repo_type="dataset", private=True, exist_ok=True)
    api.upload_folder(
        repo_id=args.repo,
        repo_type="dataset",
        folder_path=str(tree),
        commit_message="Taxon3D corpus: admissibility-gated organism meshes and verdicts",
    )
    private = bool(api.repo_info(repo_id=args.repo, repo_type="dataset").private)
    print(f"repo      : {url} ({'PRIVATE' if private else 'PUBLIC'})")
    print(f"\nuploaded. Review at https://huggingface.co/datasets/{args.repo}")
    print(visibility_line(private))
    return 0


def visibility_line(private: bool) -> str:
    """Report the repo's ACTUAL visibility after upload. This used to claim privacy
    unconditionally, which was false from the day the dataset went public (2026-08-25) and cost
    a verification round trip on every later publish."""
    if private:
        return "It is PRIVATE. Flip it public yourself in Settings once you have looked it over."
    return "It is PUBLIC: this upload is live to anyone right now."


if __name__ == "__main__":
    raise SystemExit(main())
