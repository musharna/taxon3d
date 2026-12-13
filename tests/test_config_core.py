"""Exact-value tests for the functions in app.config (#195 mutation sweep).

The module-level settings are read once at import; these tests cover the functions, which
read their module globals at call time, so each test sets those globals with monkeypatch.
"""

import pytest

from app import config


# --- _valid_semantic_mode -----------------------------------------------------------------


def test_valid_semantic_mode_names_the_variable_the_choices_and_the_bad_value():
    with pytest.raises(ValueError) as exc:
        config._valid_semantic_mode("Gate")
    assert str(exc.value) == (
        "BIO3D_SEMANTIC_ADMISSIBILITY_MODE must be one of off|advisory|gate, got 'Gate'"
    )
    # positive control: each valid mode comes back unchanged
    assert [config._valid_semantic_mode(m) for m in ("off", "advisory", "gate")] == [
        "off",
        "advisory",
        "gate",
    ]


# --- is_safe_test_db_target ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        # /tmp/ alone marks a throwaway: no :memory:, no bio3d_test_, no "test" path token
        ("sqlite:////tmp/arena.db", True),
        ("sqlite:////var/tmp/arena.db", True),
        ("SQLITE:////TMP/ARENA.DB", True),
        # "tmp" that is not the /tmp/ directory is not a marker
        ("sqlite:////srv/tmpdata/arena.db", False),
        ("sqlite:////srv/data/tmp", False),
    ],
)
def test_is_safe_test_db_target_takes_a_tmp_directory_as_throwaway(value, expected):
    assert config.is_safe_test_db_target(value) is expected


# --- ensure_dirs --------------------------------------------------------------------------


def test_ensure_dirs_creates_missing_parents_and_is_idempotent(monkeypatch, tmp_path):
    # The two trees are separate so each mkdir has to create its own missing parents.
    data = tmp_path / "d1" / "d2" / "data"
    assets = tmp_path / "a1" / "a2" / "assets"
    monkeypatch.setattr(config, "DATA_DIR", data)
    monkeypatch.setattr(config, "ASSET_DIR", assets)

    assert config.ensure_dirs() is None
    assert data.is_dir() and assets.is_dir()

    (assets / "keep.txt").write_text("x")
    assert config.ensure_dirs() is None  # a second call over existing directories is a no-op
    assert (assets / "keep.txt").read_text() == "x"
    assert sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*")) == [
        "a1",
        "a1/a2",
        "a1/a2/assets",
        "a1/a2/assets/keep.txt",
        "d1",
        "d1/d2",
        "d1/d2/data",
    ]


def test_ensure_dirs_creates_the_default_layout(monkeypatch, tmp_path):
    # The layout config itself builds: assets live under the data directory.
    assert config.ASSET_DIR == config.DATA_DIR / "assets"
    data = tmp_path / "fresh" / "data"
    monkeypatch.setattr(config, "DATA_DIR", data)
    monkeypatch.setattr(config, "ASSET_DIR", data / "assets")
    config.ensure_dirs()
    config.ensure_dirs()
    assert sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*")) == [
        "fresh",
        "fresh/data",
        "fresh/data/assets",
    ]
