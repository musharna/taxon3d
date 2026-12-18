"""Edge cases, the `main()` flow and property tests for `scripts/publish_hf_dataset.py`.

`huggingface_hub` is never reached: `main()` runs against a recording fake `HfApi` injected into
`sys.modules`, so no token is read from the machine and nothing goes over the network.
"""

import json
import sys
import types
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from scripts import publish_hf_dataset as pub

PROPS = settings(
    max_examples=200,
    derandomize=True,
    database=None,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)


def _tree(root: Path, *, meshes: int = 2, manifest: object = "auto") -> Path:
    """A complete export tree under `root`; `manifest` replaces the manifest's JSON value."""
    d = root / "tree"
    (d / "meshes").mkdir(parents=True, exist_ok=True)
    for i in range(meshes):
        (d / "meshes" / f"{i}.glb").write_bytes(b"glTF-fake")
    for name in pub.REQUIRED:
        (d / name).write_text("x")
    value = {"counts": {"meshes": meshes}, "accounting": {}} if manifest == "auto" else manifest
    (d / "manifest.json").write_text(json.dumps(value))
    return d


# ---------------------------------------------------------------- the stored token's location


@pytest.fixture
def empty_home(tmp_path, monkeypatch):
    """A HOME with no `~/.cache/huggingface/token`, so the machine's real token is never read."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    return home


def test_stored_token_under_hf_home_beats_a_read_scoped_env_var(tmp_path, empty_home):
    """`hf auth login` writes to `$HF_HOME/token` when HF_HOME is set.

    The helper's whole job is preferring that stored write token over `$HF_TOKEN`; reading only
    `~/.cache/huggingface/token` handed back the env var on any machine with HF_HOME set.
    """
    hf_home = tmp_path / "hf_home"
    hf_home.mkdir()
    (hf_home / "token").write_text("hf_WRITE_token\n")
    env = {"HF_HOME": str(hf_home), "HF_TOKEN": "hf_READ_token"}
    assert pub.resolve_write_token(env=env) == "hf_WRITE_token"


def test_stored_token_at_hf_token_path_wins(tmp_path, empty_home):
    """`$HF_TOKEN_PATH` names the stored token file outright and outranks HF_HOME."""
    tf = tmp_path / "elsewhere" / "tok"
    tf.parent.mkdir()
    tf.write_text("hf_WRITE_token")
    (tmp_path / "hf_home").mkdir()
    (tmp_path / "hf_home" / "token").write_text("hf_OTHER")
    env = {"HF_TOKEN_PATH": str(tf), "HF_HOME": str(tmp_path / "hf_home"), "HF_TOKEN": "hf_READ"}
    assert pub.resolve_write_token(env=env) == "hf_WRITE_token"


def test_stored_token_under_xdg_cache_home_wins(tmp_path, empty_home):
    xdg = tmp_path / "xdg"
    (xdg / "huggingface").mkdir(parents=True)
    (xdg / "huggingface" / "token").write_text("hf_WRITE_token")
    env = {"XDG_CACHE_HOME": str(xdg), "HF_TOKEN": "hf_READ"}
    assert pub.resolve_write_token(env=env) == "hf_WRITE_token"


def test_default_stored_token_location_is_still_read(empty_home):
    """POSITIVE CONTROL: with none of the location variables set, `~/.cache/huggingface/token`."""
    (empty_home / ".cache" / "huggingface").mkdir(parents=True)
    (empty_home / ".cache" / "huggingface" / "token").write_text("hf_WRITE_token\n")
    assert pub.resolve_write_token(env={"HF_TOKEN": "hf_READ"}) == "hf_WRITE_token"


def test_hf_home_with_a_tilde_is_expanded(empty_home):
    (empty_home / "hfh").mkdir()
    (empty_home / "hfh" / "token").write_text("hf_WRITE_token")
    assert pub.resolve_write_token(env={"HF_HOME": "~/hfh", "HF_TOKEN": "x"}) == "hf_WRITE_token"


def test_explicit_token_file_outranks_every_location_variable(tmp_path, empty_home):
    (tmp_path / "hf_home").mkdir()
    (tmp_path / "hf_home" / "token").write_text("hf_FROM_HOME")
    tf = tmp_path / "explicit"
    tf.write_text("hf_EXPLICIT")
    env = {"HF_HOME": str(tmp_path / "hf_home"), "HF_TOKEN": "hf_env"}
    assert pub.resolve_write_token(env=env, token_file=tf) == "hf_EXPLICIT"


def test_missing_token_error_names_the_path_actually_checked(tmp_path, empty_home):
    env = {"HF_HOME": str(tmp_path / "hf_home")}
    with pytest.raises(RuntimeError, match="hf_home"):
        pub.resolve_write_token(env=env)


@pytest.mark.parametrize(
    "env",
    [
        {},
        {"HF_HOME": "/srv/hf"},
        {"HF_HOME": "~/hfh"},
        {"XDG_CACHE_HOME": "/xdg"},
        {"XDG_CACHE_HOME": "/xdg", "HF_HOME": "/srv/hf"},
        {"HF_TOKEN_PATH": "/etc/tok", "HF_HOME": "/srv/hf"},
        {"HF_TOKEN_PATH": "~/tok"},
    ],
    ids=["none", "hf_home", "hf_home_tilde", "xdg", "xdg_and_hf_home", "token_path", "tilde_path"],
)
def test_stored_token_path_agrees_with_huggingface_hub(env, empty_home):
    """The oracle is the library itself: the path `hf auth login` writes is the one we read."""
    pytest.importorskip("huggingface_hub")
    import os
    import subprocess

    clean = {
        k: v
        for k, v in os.environ.items()
        if k not in ("HF_HOME", "HF_TOKEN_PATH", "XDG_CACHE_HOME")
    }
    clean.update(env, HOME=str(empty_home))
    out = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            "import huggingface_hub.constants as c; print(c.HF_TOKEN_PATH)",
        ],
        env=clean,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert pub.stored_token_path(env) == Path(out)


# ---------------------------------------------------------------- malformed manifests


@pytest.mark.parametrize(
    "manifest",
    [
        [1, 2],
        "a string",
        None,
        {"counts": None},
        {"counts": [3]},
        {"counts": "meshes"},
    ],
    ids=["list", "str", "null", "counts-null", "counts-list", "counts-str"],
)
def test_manifest_of_the_wrong_shape_is_refused_as_runtime_error(tmp_path, manifest):
    """Every refusal is a RuntimeError naming manifest.json, not an AttributeError traceback."""
    with pytest.raises(RuntimeError, match="manifest.json"):
        pub.assert_tree_complete(_tree(tmp_path, manifest=manifest))


def test_manifest_that_is_not_json_is_refused_as_runtime_error(tmp_path):
    d = _tree(tmp_path)
    (d / "manifest.json").write_text('{"counts": {"meshes": 2')  # truncated mid-write
    with pytest.raises(RuntimeError, match="manifest.json"):
        pub.assert_tree_complete(d)


@pytest.mark.parametrize("value", ["2", 2.5, True, -1, [2], {"n": 2}])
def test_mesh_count_that_is_not_a_non_negative_int_is_refused(tmp_path, value):
    """A string "2" read as a mismatch "manifest says 2, tree holds 2"; `true` passed for 1 mesh."""
    n = 1 if value is True else 2
    with pytest.raises(RuntimeError, match="counts.meshes"):
        pub.assert_tree_complete(_tree(tmp_path, meshes=n, manifest={"counts": {"meshes": value}}))


def test_integral_float_mesh_count_from_a_hand_edit_is_refused_too(tmp_path):
    """JSON `2.0` is not what the exporter writes; refuse it rather than guess."""
    with pytest.raises(RuntimeError, match="counts.meshes"):
        pub.assert_tree_complete(_tree(tmp_path, meshes=2, manifest={"counts": {"meshes": 2.0}}))


def test_zero_meshes_with_no_meshes_dir_is_a_complete_tree(tmp_path):
    """POSITIVE CONTROL for the count checks: 0 is a valid count, and needs no meshes/ dir."""
    d = _tree(tmp_path, meshes=0)
    (d / "meshes").rmdir()
    assert pub.assert_tree_complete(d)["counts"]["meshes"] == 0


def test_well_formed_manifest_is_returned_whole(tmp_path):
    """POSITIVE CONTROL: extra keys survive, so main() can print accounting from it."""
    m = {"counts": {"meshes": 2, "outputs": 7}, "accounting": {"shipped": 2}, "version": 1}
    assert pub.assert_tree_complete(_tree(tmp_path, manifest=m)) == m


def test_non_utf8_manifest_is_refused_as_runtime_error(tmp_path):
    d = _tree(tmp_path)
    (d / "manifest.json").write_bytes(b'{"counts": {"meshes": 2}, "x": "\xff"}')
    with pytest.raises(RuntimeError, match="manifest.json"):
        pub.assert_tree_complete(d)


# ---------------------------------------------------------------- directories posing as files


@pytest.mark.parametrize("name", ["README.md", "TRANSFORM.md", "outputs.jsonl"])
def test_required_name_that_is_a_directory_is_refused(tmp_path, name):
    """`exists()` accepted an (empty) directory called README.md: the upload shipped no card."""
    d = _tree(tmp_path)
    (d / name).unlink()
    (d / name).mkdir()
    with pytest.raises(RuntimeError, match=name):
        pub.assert_tree_complete(d)


def test_directory_named_like_a_mesh_is_not_counted(tmp_path):
    """A `meshes/9.glb/` directory made 1 real mesh match a manifest of 2."""
    d = _tree(tmp_path, meshes=1, manifest={"counts": {"meshes": 2}})
    (d / "meshes" / "9.glb").mkdir()
    with pytest.raises(RuntimeError, match="mesh count mismatch"):
        pub.assert_tree_complete(d)


def test_every_missing_required_file_is_named_at_once(tmp_path):
    d = _tree(tmp_path)
    for name in ("README.md", "admissibility.jsonl"):
        (d / name).unlink()
    with pytest.raises(RuntimeError) as exc:
        pub.assert_tree_complete(d)
    assert "README.md, admissibility.jsonl" in str(exc.value)


def test_missing_tree_is_refused(tmp_path):
    with pytest.raises(RuntimeError, match="not a directory"):
        pub.assert_tree_complete(tmp_path / "absent")


# ---------------------------------------------------------------- main(), with a fake HfApi


class FakeApi:
    """Records every call; answers whoami/repo_info from class attributes set per test."""

    role: object = "write"
    private: object = True
    calls: list = []

    def __init__(self, token=None):
        FakeApi.calls.append(("init", token))

    def whoami(self):
        FakeApi.calls.append(("whoami",))
        return {"name": "someone", "auth": {"accessToken": {"role": FakeApi.role}}}

    def create_repo(self, **kw):
        FakeApi.calls.append(("create_repo", kw))
        return f"https://huggingface.co/datasets/{kw['repo_id']}"

    def upload_folder(self, **kw):
        FakeApi.calls.append(("upload_folder", kw))

    def repo_info(self, **kw):
        FakeApi.calls.append(("repo_info", kw))
        return types.SimpleNamespace(private=FakeApi.private)


@pytest.fixture
def fake_hub(monkeypatch, tmp_path, empty_home):
    FakeApi.role, FakeApi.private, FakeApi.calls = "write", True, []
    mod = types.ModuleType("huggingface_hub")
    mod.HfApi = FakeApi
    monkeypatch.setitem(sys.modules, "huggingface_hub", mod)
    for var in ("HF_TOKEN", "HF_HOME", "HF_TOKEN_PATH", "XDG_CACHE_HOME"):
        monkeypatch.delenv(var, raising=False)
    tf = tmp_path / "tok"
    tf.write_text("hf_WRITE_token\n")
    return tf


def _run(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["publish_hf_dataset.py", *argv])
    return pub.main()


def test_main_uploads_the_tree_to_a_private_dataset(monkeypatch, tmp_path, fake_hub, capsys):
    tree = _tree(tmp_path)
    rc = _run(monkeypatch, "--tree", str(tree), "--repo", "o/r", "--token-file", str(fake_hub))
    assert rc == 0
    assert FakeApi.calls == [
        ("init", "hf_WRITE_token"),
        ("whoami",),
        (
            "create_repo",
            {"repo_id": "o/r", "repo_type": "dataset", "private": True, "exist_ok": True},
        ),
        (
            "upload_folder",
            {
                "repo_id": "o/r",
                "repo_type": "dataset",
                "folder_path": str(tree),
                "commit_message": "Taxon3D corpus: admissibility-gated organism "
                "meshes and verdicts",
            },
        ),
        ("repo_info", {"repo_id": "o/r", "repo_type": "dataset"}),
    ]
    out = capsys.readouterr().out
    assert "token role: write" in out
    assert pub.visibility_line(True) in out
    assert "hf_WRITE_token" not in out  # the token is never printed


def test_main_reports_an_already_public_repo_as_public(monkeypatch, tmp_path, fake_hub, capsys):
    FakeApi.private = False
    _run(
        monkeypatch, "--tree", str(_tree(tmp_path)), "--repo", "o/r", "--token-file", str(fake_hub)
    )
    out = capsys.readouterr().out
    assert pub.visibility_line(False) in out and "It is PRIVATE" not in out


def test_main_dry_run_checks_the_token_and_uploads_nothing(monkeypatch, tmp_path, fake_hub):
    rc = _run(
        monkeypatch,
        "--tree",
        str(_tree(tmp_path)),
        "--repo",
        "o/r",
        "--token-file",
        str(fake_hub),
        "--dry-run",
    )
    assert rc == 0
    assert [c[0] for c in FakeApi.calls] == ["init", "whoami"]


@pytest.mark.parametrize("role", ["read", "fineGrained", None])
def test_main_refuses_a_token_that_is_not_write_scoped(monkeypatch, tmp_path, fake_hub, role):
    FakeApi.role = role
    with pytest.raises(RuntimeError, match="not 'write'"):
        _run(
            monkeypatch,
            "--tree",
            str(_tree(tmp_path)),
            "--repo",
            "o/r",
            "--token-file",
            str(fake_hub),
        )
    assert [c[0] for c in FakeApi.calls] == ["init", "whoami"]


def test_main_refuses_an_incomplete_tree_before_touching_the_hub(monkeypatch, tmp_path, fake_hub):
    tree = _tree(tmp_path)
    (tree / "README.md").unlink()
    with pytest.raises(RuntimeError, match="README.md"):
        _run(monkeypatch, "--tree", str(tree), "--repo", "o/r", "--token-file", str(fake_hub))
    assert FakeApi.calls == []


def test_main_without_token_file_reads_the_stored_cli_token(monkeypatch, tmp_path, fake_hub):
    hf_home = tmp_path / "hfh"
    hf_home.mkdir()
    (hf_home / "token").write_text("hf_STORED")
    monkeypatch.setenv("HF_HOME", str(hf_home))
    monkeypatch.setenv("HF_TOKEN", "hf_READ")
    _run(monkeypatch, "--tree", str(_tree(tmp_path)), "--repo", "o/r", "--dry-run")
    assert FakeApi.calls[0] == ("init", "hf_STORED")


def test_main_handles_a_whoami_without_auth(monkeypatch, tmp_path, fake_hub):
    """An anonymous whoami shape has no `auth`; that is a refusal, not a KeyError."""
    monkeypatch.setattr(FakeApi, "whoami", lambda self: {"name": None, "auth": None})
    with pytest.raises(RuntimeError, match="None"):
        _run(
            monkeypatch,
            "--tree",
            str(_tree(tmp_path)),
            "--repo",
            "o/r",
            "--token-file",
            str(fake_hub),
        )


def test_script_entry_point_exits_with_mains_return_code(monkeypatch, tmp_path, fake_hub):
    import runpy

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "x",
            "--tree",
            str(_tree(tmp_path)),
            "--repo",
            "o/r",
            "--token-file",
            str(fake_hub),
            "--dry-run",
        ],
    )
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(Path(pub.__file__)), run_name="__main__")
    assert exc.value.code == 0


# ---------------------------------------------------------------- properties

_tokens = st.text(
    alphabet=st.characters(min_codepoint=33, max_codepoint=126), min_size=1, max_size=40
)
_pad = st.text(alphabet=" \t\r\n", max_size=4)


@PROPS
@given(
    stored=st.one_of(st.none(), st.tuples(_pad, st.one_of(st.just(""), _tokens), _pad)),
    env_tok=st.one_of(st.none(), st.tuples(_pad, st.one_of(st.just(""), _tokens), _pad)),
)
def test_property_token_precedence(tmp_path_factory, stored, env_tok):
    """The stored token wins when non-blank, else the env var, else RuntimeError; always stripped."""
    d = tmp_path_factory.mktemp("tok")
    tf = d / "token"
    if stored is not None:
        tf.write_text("".join(stored))
    env = {} if env_tok is None else {"HF_TOKEN": "".join(env_tok)}
    want = None
    if stored is not None and stored[1]:
        want = stored[1]
    elif env_tok is not None and env_tok[1]:
        want = env_tok[1]
    if want is None:
        with pytest.raises(RuntimeError, match="hf auth login"):
            pub.resolve_write_token(env=env, token_file=tf)
    else:
        assert pub.resolve_write_token(env=env, token_file=tf) == want


@PROPS
@given(
    on_disk=st.integers(0, 6),
    claimed=st.integers(-3, 9),
    extra=st.lists(st.sampled_from(["a.GLB", "b.txt", "c.glb.bak"]), unique=True),
)
def test_property_tree_accepted_iff_counts_match(tmp_path_factory, on_disk, claimed, extra):
    """Only `*.glb` files count, and the tree passes exactly when that count equals the claim."""
    d = _tree(
        tmp_path_factory.mktemp("t"), meshes=on_disk, manifest={"counts": {"meshes": claimed}}
    )
    for name in extra:
        (d / "meshes" / name).write_bytes(b"x")
    if claimed == on_disk:
        assert pub.assert_tree_complete(d)["counts"]["meshes"] == claimed
    else:
        with pytest.raises(RuntimeError):
            pub.assert_tree_complete(d)


_json = st.recursive(
    st.none()
    | st.booleans()
    | st.integers(-5, 5)
    | st.floats(allow_nan=False)
    | st.text(max_size=5),
    lambda kids: (
        st.lists(kids, max_size=3) | st.dictionaries(st.text(max_size=6), kids, max_size=3)
    ),
    max_leaves=8,
)


@PROPS
@given(
    manifest=st.one_of(
        _json,
        st.fixed_dictionaries({"counts": _json}),
        st.fixed_dictionaries({"counts": st.fixed_dictionaries({"meshes": _json})}),
    )
)
def test_property_any_manifest_is_accepted_or_refused_with_runtime_error(
    tmp_path_factory, manifest
):
    """No JSON value makes the gate crash with anything but its own RuntimeError."""
    d = _tree(tmp_path_factory.mktemp("m"), meshes=1, manifest=manifest)
    try:
        got = pub.assert_tree_complete(d)
    except RuntimeError:
        return
    assert got == manifest
    meshes = got["counts"]["meshes"]
    assert type(meshes) is int and meshes == 1


@PROPS
@given(missing=st.sets(st.sampled_from(pub.REQUIRED)))
def test_property_every_missing_required_file_is_named(tmp_path_factory, missing):
    d = _tree(tmp_path_factory.mktemp("r"))
    for name in missing:
        (d / name).unlink()
    if not missing:
        assert pub.assert_tree_complete(d)
        return
    with pytest.raises(RuntimeError) as exc:
        pub.assert_tree_complete(d)
    for name in missing:
        assert name in str(exc.value)


@given(st.booleans())
def test_property_visibility_line_names_exactly_one_state(private):
    line = pub.visibility_line(private)
    assert ("PRIVATE" in line) is private
    assert ("PUBLIC" in line) is (not private)
