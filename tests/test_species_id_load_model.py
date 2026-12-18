"""`species_id.load_model` against stand-ins for open_clip and torch: no weights, GPU or network.

The real function downloads ~1.7 GB from the Hugging Face hub; here `open_clip` and `torch` are
replaced in `sys.modules`, so its lazy imports pick up recorders, and the lru_cache is cleared
around each test so a stand-in bundle never outlives it.
"""

from __future__ import annotations

import sys
import types

import pytest

from app import species_id


class _Model:
    def __init__(self, log):
        self.log = log

    def to(self, device):
        self.log.append(("to", device))
        return self

    def eval(self):
        self.log.append(("eval",))
        return self


@pytest.fixture
def stubs(monkeypatch):
    log: list[tuple] = []
    cuda = {"available": False}

    open_clip = types.ModuleType("open_clip")

    def create_model_and_transforms(name, **kw):
        log.append(("create", name, kw))
        return _Model(log), "train-transform", f"preprocess<{name}>"

    def get_tokenizer(name):
        log.append(("tokenizer", name))
        return f"tokenizer<{name}>"

    open_clip.create_model_and_transforms = create_model_and_transforms
    open_clip.get_tokenizer = get_tokenizer

    torch = types.ModuleType("torch")
    torch.cuda = types.SimpleNamespace(is_available=lambda: cuda["available"])

    monkeypatch.setitem(sys.modules, "open_clip", open_clip)
    monkeypatch.setitem(sys.modules, "torch", torch)
    species_id.load_model.cache_clear()
    yield log, cuda
    species_id.load_model.cache_clear()


def test_a_named_model_loads_its_pretrained_tag_on_the_cpu(stubs):
    log, _ = stubs
    model, preprocess, tokenizer, device = species_id.load_model("clip")
    assert (preprocess, tokenizer, device) == (
        "preprocess<ViT-L-14>",
        "tokenizer<ViT-L-14>",
        "cpu",
    )
    assert isinstance(model, _Model)
    assert log == [
        ("create", "ViT-L-14", {"pretrained": "laion2b_s32b_b82k"}),
        ("tokenizer", "ViT-L-14"),
        ("to", "cpu"),
        ("eval",),
    ]


def test_a_hub_model_is_loaded_by_its_whole_spec_on_cuda_when_there_is_one(stubs):
    log, cuda = stubs
    cuda["available"] = True
    _, preprocess, tokenizer, device = species_id.load_model("bioclip")
    spec = "hf-hub:imageomics/bioclip-2"
    assert (preprocess, tokenizer, device) == (f"preprocess<{spec}>", f"tokenizer<{spec}>", "cuda")
    assert log == [("create", spec, {}), ("tokenizer", spec), ("to", "cuda"), ("eval",)]


def test_a_model_is_loaded_once_per_process(stubs):
    log, _ = stubs
    first = species_id.load_model("clip")
    assert species_id.load_model("clip") is first
    assert [e for e in log if e[0] == "create"] == [
        ("create", "ViT-L-14", {"pretrained": "laion2b_s32b_b82k"})
    ]


def test_an_unknown_kind_is_a_key_error_that_loads_nothing(stubs):
    log, _ = stubs
    with pytest.raises(KeyError) as e:
        species_id.load_model("dinov2")
    assert e.value.args == ("dinov2",)
    assert log == []
