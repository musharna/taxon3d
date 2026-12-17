"""The agentic render child gets the generation sandbox's environment, minus the same secrets.

Found in the 2026-12-15 review of `app/agentic.py`: `_render_env` dropped names containing
KEY/TOKEN/SECRET/PASSWORD but passed `BIO3D_DATABASE_URL`, which `commission._sandbox_env` drops by
name because it carries the database password. The render child imports a GLB a model authored,
so it is held to the same rule.
"""

from __future__ import annotations

from app import agentic, commission


def test_the_render_env_drops_the_database_url_as_the_sandbox_does(monkeypatch):
    monkeypatch.setenv("BIO3D_DATABASE_URL", "postgresql://arena:s3cret@db/arena")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-x")
    monkeypatch.setenv("BIO3D_ASSET_DIR", "/data/assets")  # control: not a secret, kept

    env = agentic._render_env("/in.glb", "/out.png")

    assert "BIO3D_DATABASE_URL" not in env
    assert "OPENROUTER_API_KEY" not in env
    assert env["BIO3D_ASSET_DIR"] == "/data/assets"
    assert env["IN_GLB"] == "/in.glb" and env["OUT_PNG"] == "/out.png"


def test_the_render_env_and_the_sandbox_env_drop_the_same_names(monkeypatch):
    names = {
        "PATH": "/usr/bin",
        "HOME": "/home/arena",
        "BIO3D_DATABASE_URL": "sqlite:////data/arena.db",
        "OPENROUTER_API_KEY": "sk",
        "hf_token": "t",
        "DB_PASSWORD": "p",
        "AWS_SECRET_ACCESS_KEY": "s",
        "BIO3D_ASSET_DIR": "/data/assets",
    }
    monkeypatch.setattr(agentic.os, "environ", names)

    render = agentic._render_env("/in.glb", "/out.png")
    sandbox = commission._sandbox_env("/out.glb", base_env=names)

    assert {k: v for k, v in render.items() if k not in ("IN_GLB", "OUT_PNG")} == {
        k: v for k, v in sandbox.items() if k != "OUT_GLB"
    }
    assert render == {
        "PATH": "/usr/bin",
        "HOME": "/home/arena",
        "BIO3D_ASSET_DIR": "/data/assets",
        "IN_GLB": "/in.glb",
        "OUT_PNG": "/out.png",
    }
