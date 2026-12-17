"""Exact-value tests for app.species_id (mutation sweep, #195).

No GPU, no weights and no network: `open_clip` and `torch` are replaced in `sys.modules`
for the length of a test, so the module's lazy imports pick up the stand-ins whether or not
the real packages are installed.

`_Tensor` is numpy underneath and follows torch's rules where they differ from numpy's (a
squeeze of a dim that is not 1 is a no-op, `keepdim`/`dim` must be a bool/int, tensors on two
devices do not mix, a CUDA tensor has no `.numpy()`). `test_stub_tensor_agrees_with_torch`
checks each of those rules against real torch wherever torch is installed (CI installs it with
open_clip_torch), so the stand-in cannot quietly encode a belief torch does not share.
"""

from __future__ import annotations

import io
import sys
import types

import numpy as np
import pytest
from PIL import Image

from app import species_id


def test_available_follows_whether_open_clip_imports(monkeypatch):
    monkeypatch.setitem(sys.modules, "open_clip", types.ModuleType("open_clip"))
    assert species_id.available() is True
    monkeypatch.setitem(sys.modules, "open_clip", None)  # `import open_clip` raises ImportError
    assert species_id.available() is False


def test_an_install_that_is_there_but_broken_raises_not_reads_as_absent(monkeypatch):
    """`except Exception: return False` read a broken install (torch failing to load a CUDA
    library raises OSError on import) as "not installed": gallery QA then printed that open_clip
    was unavailable and skipped the BioCLIP check, and the input-subject backfill told the
    operator to install a package that was already there."""
    import importlib.abc
    import importlib.util

    class _Loader(importlib.abc.Loader):
        def create_module(self, spec):
            return None

        def exec_module(self, module):
            raise OSError("libcudart.so.12: cannot open shared object file")

    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name == "open_clip":
                return importlib.util.spec_from_loader(name, _Loader())
            return None

    monkeypatch.delitem(sys.modules, "open_clip", raising=False)
    monkeypatch.setattr(sys, "meta_path", [_Finder(), *sys.meta_path])
    with pytest.raises(OSError, match="libcudart"):
        species_id.available()


# --- a torch stand-in -------------------------------------------------------------------


class _Tensor:
    def __init__(self, a, device="cpu"):
        self.a = np.asarray(a, dtype=np.float32)
        self.device = device

    @property
    def shape(self):
        return tuple(self.a.shape)

    def to(self, device):
        return _Tensor(self.a, self.device if device is None else device)  # to(None): no move

    def unsqueeze(self, dim):
        if type(dim) is not int:
            raise TypeError(f"unsqueeze(): argument 'dim' must be int, not {type(dim).__name__}")
        return _Tensor(np.expand_dims(self.a, dim), self.device)

    def squeeze(self, dim):
        if type(dim) is not int:
            raise TypeError("squeeze() received an invalid combination of arguments")
        if self.a.shape[dim] != 1:
            return _Tensor(self.a, self.device)  # torch leaves a dim that is not 1
        return _Tensor(np.squeeze(self.a, axis=dim), self.device)

    def norm(self, dim=None, keepdim=False):
        if type(keepdim) is not bool:
            raise TypeError(f"argument 'keepdim' must be bool, not {type(keepdim).__name__}")
        if dim is not None and type(dim) is not int:
            raise TypeError(f"argument 'dim' must be int, not {type(dim).__name__}")
        return _Tensor(np.linalg.norm(self.a, axis=dim, keepdims=keepdim), self.device)

    def _op(self, other, fn):
        if isinstance(other, _Tensor):
            if other.device != self.device:
                raise RuntimeError("Expected all tensors to be on the same device")
            other = other.a
        try:
            return _Tensor(fn(self.a, other), self.device)
        except ValueError as e:  # numpy's broadcast/matmul shape error is torch's RuntimeError
            raise RuntimeError(str(e)) from e

    def __truediv__(self, other):
        return self._op(other, np.divide)

    def __rtruediv__(self, other):
        return self._op(other, lambda a, b: np.divide(b, a))

    def __mul__(self, other):
        return self._op(other, np.multiply)

    __rmul__ = __mul__

    def __matmul__(self, other):
        return self._op(other, np.matmul)

    @property
    def T(self):
        return _Tensor(self.a.T, self.device)

    def cpu(self):
        return _Tensor(self.a, "cpu")

    def numpy(self):
        if self.device != "cpu":
            raise TypeError(f"can't convert {self.device} device type tensor to numpy")
        return self.a.copy()


class _NoGrad:
    enabled = True

    def __enter__(self):
        _NoGrad.enabled = False

    def __exit__(self, *exc):
        _NoGrad.enabled = True


#: Text features by label: unit directions at known angles to the image feature (0.6, 0.8).
_TEXT_FEATURES = {
    "a photo of Zea mays.": [1.0, 0.0],  # cos 0.6
    "a photo of Rosa canina.": [0.0, 2.0],  # cos 0.8 (a norm of 2 must be divided out)
    "a photo of Pinus sylvestris.": [-4.0, 3.0],  # cos 0.0
}
_LABELS = list(_TEXT_FEATURES)


class _Model:
    """CLIP-shaped: encode_image wants [1, 3, 1, 1] on the model's device and returns the
    first two channels; encode_text looks a label's row up by its token id."""

    def __init__(self, device):
        self.device = device

    def _check(self, t, shape):
        assert not _NoGrad.enabled, "a forward pass outside torch.no_grad()"
        if not isinstance(t, _Tensor):
            raise TypeError(f"expected a tensor, got {type(t).__name__}")
        if t.device != self.device:
            raise RuntimeError("Expected all tensors to be on the same device")
        if t.shape[1:] != shape[1:] or (shape[0] is not None and t.shape[0] != shape[0]):
            raise RuntimeError(f"expected input of shape {shape}, got {t.shape}")

    def encode_image(self, t):
        self._check(t, (1, 3, 1, 1))
        return _Tensor(t.a.reshape(1, 3)[:, :2], self.device)

    def encode_text(self, t):
        self._check(t, (None, 1))
        rows = [_TEXT_FEATURES[_LABELS[int(i)]] for i in t.a[:, 0]]
        return _Tensor(rows, self.device)


def _tokenizer(labels):
    if not isinstance(labels, list):
        raise TypeError(f"expected a list of str, got {type(labels).__name__}")
    return _Tensor([[_LABELS.index(lab)] for lab in labels])  # on the CPU, as open_clip's is


def _preprocess(img):
    """open_clip 3.3.0's eval transform in its order: resize/crop, THEN convert to RGB
    (MaybeConvertMode), then to a [3, H, W] tensor (left unscaled here)."""
    if not isinstance(img, Image.Image):
        raise TypeError(f"expected a PIL image, got {type(img).__name__}")
    rgb = img.resize((1, 1), Image.BICUBIC).convert("RGB")
    return _Tensor(np.asarray(rgb, dtype=np.float32).transpose(2, 0, 1))


@pytest.fixture
def fake_torch(monkeypatch):
    torch = types.ModuleType("torch")
    torch.no_grad = _NoGrad
    monkeypatch.setitem(sys.modules, "torch", torch)
    return torch


def _bundle(device):
    return (_Model(device), _preprocess, _tokenizer, device)


def _png():
    """A 2x1 RGBA render: one opaque pixel and one transparent one with colour under it.
    Converted to RGB first, as species_id does, the 1x1 resize is the mean (60, 80, 0), so
    the image feature is (0.6, 0.8). Resized with its alpha (no conversion) it is (0, 79, 0)."""
    im = Image.new("RGBA", (2, 1))
    im.putpixel((0, 0), (0, 80, 0, 255))
    im.putpixel((1, 0), (120, 80, 0, 0))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


# torch's rules the stand-in relies on, each checked against real torch when it is installed.
_RULES = {
    "to(None) keeps the device": lambda t: str(t.to(None).device),
    "unsqueeze(None) is refused": lambda t: t.unsqueeze(None),
    "unsqueeze(0)": lambda t: t.unsqueeze(0).shape,
    "squeeze(None) is refused": lambda t: t.squeeze(None),
    "squeeze of a dim that is not 1 is a no-op": lambda t: t.unsqueeze(0).squeeze(1).shape,
    "squeeze(0)": lambda t: t.unsqueeze(0).squeeze(0).shape,
    "norm keepdim=None is refused": lambda t: t.norm(dim=-1, keepdim=None),
    "norm dim=None is the whole tensor": lambda t: t.norm(dim=None, keepdim=True).numpy(),
    "norm dim=-1 keepdim": lambda t: t.norm(dim=-1, keepdim=True).numpy(),
    "norm dim=-2 keepdim": lambda t: t.norm(dim=-2, keepdim=True).numpy(),
    "rows over a norm without keepdim do not broadcast": lambda t: (t / t.norm(dim=-1)).numpy(),
    "scalar times, matmul and transpose": lambda t: (100.0 * t @ t.T).numpy(),
    "scalar over a tensor": lambda t: (100.0 / t).numpy(),
}


def _outcome(fn, t):
    try:
        out = fn(t)
    except (TypeError, RuntimeError) as e:
        return ("raises", type(e).__name__)
    if isinstance(out, str):
        return ("value", out)
    if hasattr(out, "numpy"):  # a rule that should have raised returned a tensor
        out = out.numpy()
    return ("value", np.round(np.asarray(out, dtype=np.float64), 4).tolist())


def test_stub_tensor_agrees_with_torch():
    torch = pytest.importorskip("torch")
    rows = [[3.0, 4.0], [1.0, 2.0], [2.0, 0.5]]  # 3 x 2: no dim of 1 to hide a broadcast
    for name, fn in _RULES.items():
        real = _outcome(fn, torch.tensor(rows))
        stub = _outcome(fn, _Tensor(rows))
        assert stub == real, name


# --- _logits ------------------------------------------------------------------------------


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_logits_are_100_x_the_cosine_per_label(fake_torch, device):
    out = species_id._logits(_bundle(device), _png(), _LABELS)
    assert out.dtype == np.float64 and out.shape == (3,)
    np.testing.assert_allclose(out, [60.0, 80.0, 0.0], rtol=0, atol=1e-4)


def test_logits_of_one_label_is_a_one_element_array(fake_torch):
    out = species_id._logits(_bundle("cpu"), _png(), ["a photo of Rosa canina."])
    assert out.dtype == np.float64 and out.shape == (1,)
    np.testing.assert_allclose(out, [80.0], rtol=0, atol=1e-4)


# --- zero_shot ----------------------------------------------------------------------------


def _logits_returning(monkeypatch, z):
    """Replace _logits with a recorder that answers `z`; returns the list of calls."""
    calls = []

    def fake(bundle, png, labels):
        calls.append((bundle, png, labels))
        return np.array(z, dtype=np.float64)

    monkeypatch.setattr(species_id, "_logits", fake)
    return calls


def test_zero_shot_is_a_softmax_that_survives_large_logits(monkeypatch):
    # exp(700) is finite but exp(1400) is not: the max must be taken off before exp.
    calls = _logits_returning(monkeypatch, [0.0, 700.0, 699.0])
    bundle, png, labels = object(), b"png-bytes", ["x", "y", "z"]
    out = species_id.zero_shot(bundle, png, labels)
    d = 1.0 + np.exp(-1.0)
    assert list(out) == ["x", "y", "z"]
    assert out == {
        "x": pytest.approx(np.exp(-700.0) / d, rel=1e-12, abs=0),
        "y": pytest.approx(1.0 / d, rel=1e-12, abs=0),
        "z": pytest.approx(np.exp(-1.0) / d, rel=1e-12, abs=0),
    }
    assert all(type(v) is float for v in out.values())
    assert len(calls) == 1
    assert calls[0][0] is bundle and calls[0][1] is png and calls[0][2] == ["x", "y", "z"]


# --- embed_image --------------------------------------------------------------------------


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_embed_image_is_the_unit_image_feature_as_float32(fake_torch, device):
    v = species_id.embed_image(_bundle(device), _png())
    assert v.dtype == np.float32 and v.shape == (2,)
    np.testing.assert_allclose(v, [0.6, 0.8], rtol=0, atol=1e-6)


# --- species_rep_score --------------------------------------------------------------------


def test_species_rep_score_is_the_species_labels_probability(monkeypatch):
    calls = _logits_returning(monkeypatch, [np.log(3.0), 0.0])  # softmax (3/4, 1/4)
    bundle, png = object(), b"png-bytes"
    s = species_id.species_rep_score(bundle, png, common="tomato", taxon="Solanum lycopersicum")
    assert s == pytest.approx(0.75, rel=1e-12, abs=0)
    assert len(calls) == 1
    assert calls[0][0] is bundle and calls[0][1] is png
    assert calls[0][2] == [
        "a clear, identifiable photo of tomato (Solanum lycopersicum)",
        "an unrelated or unidentifiable image",
    ]


# --- classify_species ---------------------------------------------------------------------


def _approx(x):
    return pytest.approx(x, rel=1e-12, abs=0)


def test_classify_species_ranks_a_panel_of_three(monkeypatch):
    # softmax of (0, ln 4, ln 2) is (1/7, 4/7, 2/7)
    calls = _logits_returning(monkeypatch, [0.0, np.log(4.0), np.log(2.0)])
    bundle, png = object(), b"png-bytes"
    out = species_id.classify_species(bundle, png, ["Zea mays", "Rosa canina", "Pinus sylvestris"])
    assert out == {
        "top": "Rosa canina",
        "prob": _approx(4 / 7),
        "margin": _approx(2 / 7),  # top minus the runner-up, not minus the last
        "ranked": [
            ("Rosa canina", _approx(4 / 7)),
            ("Pinus sylvestris", _approx(2 / 7)),
            ("Zea mays", _approx(1 / 7)),
        ],
    }
    assert len(calls) == 1
    assert calls[0][0] is bundle and calls[0][1] is png
    assert calls[0][2] == [
        "a photo of Zea mays.",
        "a photo of Rosa canina.",
        "a photo of Pinus sylvestris.",
    ]


def test_classify_species_of_two_takes_the_margin_over_the_other(monkeypatch):
    calls = _logits_returning(monkeypatch, [0.0, np.log(3.0)])  # (1/4, 3/4)
    out = species_id.classify_species(
        object(), b"png", ["Zea mays", "Rosa canina"], template="{} in the field"
    )
    assert out == {
        "top": "Rosa canina",
        "prob": _approx(0.75),
        "margin": _approx(0.5),
        "ranked": [("Rosa canina", _approx(0.75)), ("Zea mays", _approx(0.25))],
    }
    assert calls[0][2] == ["Zea mays in the field", "Rosa canina in the field"]


def test_classify_species_of_one_has_no_runner_up(monkeypatch):
    _logits_returning(monkeypatch, [5.0])
    out = species_id.classify_species(object(), b"png", ["Zea mays"])
    assert out == {
        "top": "Zea mays",
        "prob": _approx(1.0),
        "margin": _approx(1.0),  # against a runner-up of 0
        "ranked": [("Zea mays", _approx(1.0))],
    }
