"""Tests for scripts/agrigen_runner.py — the script run under AgriGen's own interpreter.

AgriGen is not installed here (and must never be imported into this venv), so every test plants a
fake `agrigen` package in `sys.modules`: the trait schema records its kwargs, the generator and the
glTF writer are stubs. No subprocess, GPU or network is touched.
"""

import signal
import sys
import time
import types

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from scripts import agrigen_runner as runner


class _Rec:
    """Stands in for every agrigen.traits.schema pydantic model: keeps its kwargs."""

    def __init__(self, **kw):
        self.__dict__.update(kw)


class _FakeGenerator:
    calls: list = []
    behaviour = None  # None → return geometry; an Exception → raise it; a float → sleep that long

    def generate(self, traits, *, seed, target_points):
        _FakeGenerator.calls.append((traits, seed, target_points))
        b = _FakeGenerator.behaviour
        if isinstance(b, BaseException):
            raise b
        if isinstance(b, float):
            time.sleep(b)
        return {"geom": True}


def _fake_write_gltf(geom, traits, path):
    path.write_bytes(b"glTF" + b"\x00" * 12)
    return path


_FAKE_MODULES = (
    "agrigen",
    "agrigen.traits",
    "agrigen.traits.schema",
    "agrigen.formats",
    "agrigen.formats.gltf_writer",
    "agrigen.generation",
    "agrigen.generation.unified",
    "agrigen.generation.unified.generator",
)


def _install_fakes(mp):
    mods = {}
    for name in _FAKE_MODULES:
        mods[name] = types.ModuleType(name)
        mp.setitem(sys.modules, name, mods[name])
    schema = mods["agrigen.traits.schema"]
    schema.TraitValue = schema.TraitVector = schema.UniversalTraits = _Rec
    schema.MonocotTraits = _Rec
    mods["agrigen.formats.gltf_writer"].write_gltf = _fake_write_gltf
    mods["agrigen.generation.unified.generator"].UnifiedGenerator = _FakeGenerator
    _FakeGenerator.calls = []
    _FakeGenerator.behaviour = None
    return mods


@pytest.fixture
def fake_agrigen(monkeypatch):
    """Install a fake agrigen package and keep SIGALRM state from leaking out of the test."""
    mods = _install_fakes(monkeypatch)
    before = signal.getsignal(signal.SIGALRM)
    yield mods
    # A leaked alarm would SystemExit the pytest process minutes later: always disarm here.
    signal.alarm(0)
    signal.signal(signal.SIGALRM, before)


def _run(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["agrigen_runner.py", *argv])
    return runner.main()


# --- regression: the walltime guard must not outlive main() ---------------------------------


def test_main_disarms_walltime_alarm_on_success(fake_agrigen, monkeypatch, tmp_path):
    before = signal.getsignal(signal.SIGALRM)
    assert _run(monkeypatch, str(tmp_path / "t.glb")) == 0
    # Seen failing on the unfixed code: ~300 s were still on the ITIMER_REAL clock, so an
    # in-process caller got SystemExit(2) from the lambda five minutes after main() returned.
    assert signal.getitimer(signal.ITIMER_REAL)[0] == 0.0
    assert signal.getsignal(signal.SIGALRM) is before


def test_main_disarms_walltime_alarm_when_generation_raises(fake_agrigen, monkeypatch, tmp_path):
    before = signal.getsignal(signal.SIGALRM)
    _FakeGenerator.behaviour = RuntimeError("descriptor not found")
    with pytest.raises(RuntimeError, match="descriptor not found"):
        _run(monkeypatch, str(tmp_path / "t.glb"))
    assert signal.getitimer(signal.ITIMER_REAL)[0] == 0.0
    assert signal.getsignal(signal.SIGALRM) is before
    assert not (tmp_path / "t.glb").exists()


def test_walltime_guard_still_aborts_a_hung_generation(fake_agrigen, monkeypatch, tmp_path, capsys):
    # Positive control: the guard is still armed *during* generation and exits 2 with its message.
    monkeypatch.setattr(runner, "WALLTIME_S", 1)
    _FakeGenerator.behaviour = 5.0
    with pytest.raises(SystemExit) as ei:
        _run(monkeypatch, str(tmp_path / "t.glb"))
    assert ei.value.code == 2
    assert "ABORT: agrigen_runner walltime guard" in capsys.readouterr().err
    assert signal.getitimer(signal.ITIMER_REAL)[0] == 0.0
    assert not (tmp_path / "t.glb").exists()


def test_walltime_alarm_is_armed_while_generating(fake_agrigen, monkeypatch, tmp_path):
    seen = {}

    def gen(self, traits, *, seed, target_points):
        seen["remaining"] = signal.getitimer(signal.ITIMER_REAL)[0]
        seen["handler"] = signal.getsignal(signal.SIGALRM)
        return {}

    monkeypatch.setattr(_FakeGenerator, "generate", gen)
    assert _run(monkeypatch, str(tmp_path / "t.glb")) == 0
    assert 0 < seen["remaining"] <= runner.WALLTIME_S
    assert callable(seen["handler"])


def test_walltime_abort_writes_message_and_exits_2(capsys):
    with pytest.raises(SystemExit) as ei:
        runner._walltime_abort(signal.SIGALRM, None)
    assert ei.value.code == 2
    assert capsys.readouterr().err == "ABORT: agrigen_runner walltime guard\n"


# --- regression: the usage line names every crop the CLI accepts -----------------------------


def test_docstring_usage_lists_every_crop():
    usage = next(line for line in runner.__doc__.splitlines() if line.startswith("Usage:"))
    for crop in runner._TRAITS:
        assert crop in usage, f"--crop {crop} is accepted but missing from {usage!r}"


# --- happy path / argument plumbing -----------------------------------------------------------


def test_main_defaults(fake_agrigen, monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    assert _run(monkeypatch) == 0
    traits, seed, target_points = _FakeGenerator.calls[-1]
    assert (seed, target_points) == (42, 20_000)
    assert traits.scientific_name == "Solanum lycopersicum"
    assert (tmp_path / "tomato.glb").exists()
    assert capsys.readouterr().out == "WROTE tomato.glb (16 bytes)\n"


@pytest.mark.parametrize(
    "crop, name, growth_form",
    [
        ("tomato", "Solanum lycopersicum", "dicot_crop"),
        ("maize", "Zea mays", "monocot_grass"),
        ("rose", "Rosa canina", "shrub"),
    ],
)
def test_main_passes_crop_seed_and_points(
    fake_agrigen, monkeypatch, tmp_path, crop, name, growth_form
):
    out = tmp_path / f"{crop}.glb"
    assert _run(monkeypatch, str(out), "7", "123", "--crop", crop) == 0
    traits, seed, target_points = _FakeGenerator.calls[-1]
    assert (seed, target_points) == (7, 123)
    assert traits.scientific_name == name
    assert traits.universal.growth_form == growth_form
    assert out.read_bytes().startswith(b"glTF")


def test_main_rejects_unknown_crop_before_touching_agrigen(monkeypatch, tmp_path, capsys):
    before = signal.getsignal(signal.SIGALRM)
    with pytest.raises(SystemExit) as ei:
        _run(monkeypatch, str(tmp_path / "x.glb"), "--crop", "pine")
    assert ei.value.code == 2
    assert "invalid choice" in capsys.readouterr().err
    assert signal.getsignal(signal.SIGALRM) is before
    assert signal.getitimer(signal.ITIMER_REAL)[0] == 0.0


@pytest.mark.parametrize("bad", ["x", "1.5", ""])
def test_main_rejects_non_integer_seed(monkeypatch, tmp_path, bad):
    with pytest.raises(SystemExit) as ei:
        _run(monkeypatch, str(tmp_path / "x.glb"), bad)
    assert ei.value.code == 2


def test_main_handles_unicode_output_path(fake_agrigen, monkeypatch, tmp_path, capsys):
    out = tmp_path / "tomate_ñ_番茄.glb"
    assert _run(monkeypatch, str(out), "0", "1") == 0
    assert out.exists()
    assert str(out) in capsys.readouterr().out


def test_main_propagates_writer_failure(fake_agrigen, monkeypatch, tmp_path):
    def boom(geom, traits, path):
        raise OSError("disk full")

    monkeypatch.setattr(fake_agrigen["agrigen.formats.gltf_writer"], "write_gltf", boom)
    with pytest.raises(OSError, match="disk full"):
        _run(monkeypatch, str(tmp_path / "t.glb"))
    assert signal.getitimer(signal.ITIMER_REAL)[0] == 0.0


# --- trait factories --------------------------------------------------------------------------


@pytest.mark.parametrize("crop", sorted(runner._TRAITS))
def test_trait_factories_build_fresh_vectors(fake_agrigen, crop):
    a, b = runner._TRAITS[crop](), runner._TRAITS[crop]()
    assert a is not b and a.universal is not b.universal  # no shared mutable state across calls
    assert a.trait_vector_hash == f"bio3d_{crop}"
    assert a.generated_at.tzinfo is not None
    assert a.low_confidence_traits == [] and a.low_confidence_traits is not b.low_confidence_traits
    assert 0 < a.overall_confidence <= 1
    u = a.universal
    for tv in (u.plant_height_cm, u.stem_diameter_mm, u.leaf_area_cm2):
        assert tv.value > 0 and 0 < tv.confidence <= 1


def test_species_ids_are_distinct(fake_agrigen):
    ids = [f().species_id for f in runner._TRAITS.values()]
    assert len(ids) == len(set(ids))


def test_maize_carries_monocot_namespace(fake_agrigen):
    t = runner._maize_traits()
    assert t.monocot.culm_height_cm.value == t.universal.plant_height_cm.value
    assert t.universal.internode_length_cm.value > 0


# --- property-based invariants ----------------------------------------------------------------


@settings(max_examples=60, deadline=None, derandomize=True, database=None)
@given(
    crop=st.sampled_from(sorted(runner._TRAITS)),
    seed=st.integers(min_value=-(2**63), max_value=2**63),
    points=st.integers(min_value=-(2**31), max_value=2**31),
)
def test_cli_ints_reach_the_generator_unchanged(tmp_path_factory, crop, seed, points):
    # Any integer the CLI accepts (negatives included: argparse treats "-5" as a positional when
    # no option looks like a number) reaches UnifiedGenerator.generate verbatim, and main()
    # leaves no alarm armed behind it whatever it was given.
    out = tmp_path_factory.mktemp("prop") / f"{crop}.glb"
    before = signal.getsignal(signal.SIGALRM)
    with pytest.MonkeyPatch.context() as mp:
        _install_fakes(mp)
        try:
            mp.setattr(sys, "argv", ["r", str(out), str(seed), str(points), "--crop", crop])
            assert runner.main() == 0
            traits, got_seed, got_points = _FakeGenerator.calls[-1]
            assert (got_seed, got_points) == (seed, points)
            assert traits.trait_vector_hash == f"bio3d_{crop}"
            assert out.exists()
            assert signal.getitimer(signal.ITIMER_REAL)[0] == 0.0
            assert signal.getsignal(signal.SIGALRM) is before
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, before)


def test_script_entry_point_exits_with_main_status(fake_agrigen, monkeypatch, tmp_path):
    import runpy

    out = tmp_path / "entry.glb"
    monkeypatch.setattr(sys, "argv", ["agrigen_runner.py", str(out), "--crop", "rose"])
    with pytest.raises(SystemExit) as ei:
        runpy.run_path(runner.__file__, run_name="__main__")
    assert ei.value.code == 0
    assert out.exists()
