"""CLI audit: exit codes, stdout vs stderr, --help, bad flags and missing arguments.

Every script here is driven in-process through its own `main()` with `sys.argv` (or an argv
list) set by the test. Nothing reaches the network, a GPU, Blender or a paid API: each such
call is replaced with a recorder, and every file a script writes is redirected under tmp_path.

Tests marked `xfail(strict=True)` reproduce a real bug: they assert the behaviour the script's
own docstring or help promises, fail on the current code, and will turn into an XPASS (a
failure, because strict) the day the bug is fixed, so the marker has to come off with the fix.
Each one sits beside a positive control showing the valid path still works.
"""

from __future__ import annotations

import json
import sys

import pytest


# --- scripts that take no arguments: `--help` must not run the job -------------------------
#
# A user who types `script.py --help` expects usage text and exit 0. These scripts never read
# argv, so `--help` runs the whole job: it overwrites a tracked file and, for fetch_benchmarks,
# goes to the network.


def _readme_stats_setup(monkeypatch, tmp_path):
    from scripts import readme_stats

    out = tmp_path / "readme.json"
    monkeypatch.setattr(readme_stats, "OUT", out)
    monkeypatch.setattr(
        readme_stats,
        "compute",
        lambda db: {"outputs_votable": 7, "entrants": 3, "tasks_active": 2, "votes": 11},
    )

    class _FixedDate:
        @staticmethod
        def today():
            import datetime

            return datetime.date(2026, 12, 15)

    monkeypatch.setattr(readme_stats, "date", _FixedDate)
    return readme_stats, out


def test_readme_stats_without_arguments_writes_the_snapshot(monkeypatch, tmp_path, capsys):
    readme_stats, out = _readme_stats_setup(monkeypatch, tmp_path)
    monkeypatch.setattr(sys, "argv", ["readme_stats.py"])
    assert readme_stats.main() == 0
    expected = {
        "outputs_votable": 7,
        "entrants": 3,
        "tasks_active": 2,
        "votes": 11,
        "measured": "2026-12-15",
    }
    assert json.loads(out.read_text()) == expected
    assert json.loads(capsys.readouterr().out) == expected


@pytest.mark.xfail(
    strict=True,
    reason="readme_stats.py ignores argv: --help overwrites docs/stats/readme.json",
)
def test_readme_stats_help_prints_usage_and_writes_nothing(monkeypatch, tmp_path, capsys):
    readme_stats, out = _readme_stats_setup(monkeypatch, tmp_path)
    monkeypatch.setattr(sys, "argv", ["readme_stats.py", "--help"])
    with pytest.raises(SystemExit) as exc:
        readme_stats.main()
    assert exc.value.code == 0
    assert "usage" in capsys.readouterr().out.lower()
    assert not out.exists()


def _fetch_benchmarks_setup(monkeypatch, tmp_path):
    from scripts import fetch_benchmarks

    assets = tmp_path / "assets"
    manifest = tmp_path / "manifest.json"
    monkeypatch.setattr(fetch_benchmarks, "ASSETS", assets)
    monkeypatch.setattr(fetch_benchmarks, "MANIFEST", manifest)
    manifest.write_text("[]\n")
    urls: list[str] = []

    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b"HEADER    UBIQUITIN\n"

    def _urlopen(url, timeout):
        urls.append(url)
        return _Resp()

    monkeypatch.setattr(fetch_benchmarks.urllib.request, "urlopen", _urlopen)
    return fetch_benchmarks, assets, manifest, urls


def test_fetch_benchmarks_without_arguments_fetches_and_records(monkeypatch, tmp_path, capsys):
    fetch_benchmarks, assets, manifest, urls = _fetch_benchmarks_setup(monkeypatch, tmp_path)
    monkeypatch.setattr(sys, "argv", ["fetch_benchmarks.py"])
    assert fetch_benchmarks.main() == 0
    assert urls == ["https://files.rcsb.org/download/1UBQ.pdb"]
    assert (assets / "1ubq.pdb").read_bytes() == b"HEADER    UBIQUITIN\n"
    assert json.loads(manifest.read_text()) == [
        {
            "task_slug": "1ubq-fold",
            "category": "proteins",
            "title": "Ubiquitin (1UBQ) — real fold reference",
            "prompt": "Ubiquitin, 76 residues — a benchmark reference fold.",
            "generator_slug": "rcsb-experimental",
            "generator_name": "RCSB experimental",
            "file": "assets/1ubq.pdb",
            "format": "pdb",
            "source": "https://www.rcsb.org/structure/1UBQ",
            "license": "CC0",
            "attribution": "RCSB PDB (1UBQ)",
        }
    ]
    assert capsys.readouterr().out == "  + 1UBQ\nmanifest now has 1 entries\n"


@pytest.mark.xfail(
    strict=True,
    reason="fetch_benchmarks.py ignores argv: --help downloads from RCSB and rewrites manifest.json",
)
def test_fetch_benchmarks_help_prints_usage_and_fetches_nothing(monkeypatch, tmp_path, capsys):
    fetch_benchmarks, assets, manifest, urls = _fetch_benchmarks_setup(monkeypatch, tmp_path)
    monkeypatch.setattr(sys, "argv", ["fetch_benchmarks.py", "--help"])
    with pytest.raises(SystemExit) as exc:
        fetch_benchmarks.main()
    assert exc.value.code == 0
    assert "usage" in capsys.readouterr().out.lower()
    assert urls == []
    assert manifest.read_text() == "[]\n"
