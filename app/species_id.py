"""CLIP / BioCLIP species-identity capability. torch + open_clip are imported lazily so the
rest of the app (and non-GPU tests) never pay the import. Models are cached per-process."""

from __future__ import annotations

import functools
import io

MODELS = {
    "clip": "ViT-L-14/laion2b_s32b_b82k",  # generic OpenCLIP — strong compositional prompts
    "bioclip": "hf-hub:imageomics/bioclip-2",  # verify latest at build; prefer bioclip-2
}


def available() -> bool:
    """Whether open_clip is installed. Only ImportError means "not installed": an install that
    is there but fails to load (torch's CUDA libraries, a binary mismatch) raises, rather than
    reading as absent and having callers skip the species check or ask for an install."""
    try:
        import open_clip  # noqa: F401
    except ImportError:
        return False
    return True


@functools.lru_cache(maxsize=4)
def load_model(kind: str):
    import open_clip
    import torch

    spec = MODELS[kind]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if spec.startswith("hf-hub:"):
        model, _, preprocess = open_clip.create_model_and_transforms(spec)
        tokenizer = open_clip.get_tokenizer(spec)
    else:
        name, pretrained = spec.split("/", 1)
        model, _, preprocess = open_clip.create_model_and_transforms(name, pretrained=pretrained)
        tokenizer = open_clip.get_tokenizer(name)
    model = model.to(device).eval()
    return (model, preprocess, tokenizer, device)


def _logits(bundle, png: bytes, labels: list[str]):
    """Raw image·text cosine similarities (scaled) as a numpy array, one per label."""
    import torch
    from PIL import Image

    model, preprocess, tokenizer, device = bundle
    img = Image.open(io.BytesIO(png)).convert("RGB")
    with torch.no_grad():
        img_t = preprocess(img).unsqueeze(0).to(device)
        txt_t = tokenizer(labels).to(device)
        img_f = model.encode_image(img_t)
        txt_f = model.encode_text(txt_t)
        img_f = img_f / img_f.norm(dim=-1, keepdim=True)
        txt_f = txt_f / txt_f.norm(dim=-1, keepdim=True)
        sims = (100.0 * img_f @ txt_f.T).squeeze(0)
        return sims.cpu().numpy().astype("float64")


def zero_shot(bundle, png: bytes, labels: list[str]) -> dict[str, float]:
    """Softmax over `labels`, as {label: probability}. A label listed more than once is scored
    once: the dict can hold it only once, so a second copy in the softmax would take mass that
    no returned value shows. Raises ValueError for no labels, before the model runs."""
    import numpy as np

    labels = list(dict.fromkeys(labels))
    if not labels:
        raise ValueError("zero_shot: no labels")
    z = _logits(bundle, png, labels)
    e = np.exp(z - z.max())
    p = e / e.sum()
    return {lab: float(pi) for lab, pi in zip(labels, p)}


def embed_image(bundle, png: bytes):
    import torch
    from PIL import Image

    model, preprocess, _, device = bundle
    img = Image.open(io.BytesIO(png)).convert("RGB")
    with torch.no_grad():
        f = model.encode_image(preprocess(img).unsqueeze(0).to(device))
        f = f / f.norm(dim=-1, keepdim=True)
        return f.squeeze(0).cpu().numpy().astype("float32")


def species_rep_score(bundle, png: bytes, *, common: str, taxon: str) -> float:
    """DEPRECATED — the binary "is this {species}?" vs "unidentifiable" framing is degenerate
    (2026-07-06 probe: scored ~1.0 for every organism photo incl. deliberate species mismatches,
    because any organism photo beats "unidentifiable" regardless of species). Use
    `classify_species` (multi-class) instead — probe: 13/13 correct. Retained only so the historic
    probe script still imports; do NOT use in new code."""
    labels = [
        f"a clear, identifiable photo of {common} ({taxon})",
        "an unrelated or unidentifiable image",
    ]
    return zero_shot(bundle, png, labels)[labels[0]]


def classify_species(
    bundle, png: bytes, panel: list[str], *, template: str = "a photo of {}."
) -> dict:
    """Multi-class species classification against a `panel` of candidate taxa — BioCLIP's strong
    mode (2026-07-06 probe: 13/13 correct, and it classifies a cross-labeled foil by its TRUE
    content). Returns {"top": taxon, "prob": float, "margin": float, "ranked": [(taxon, p), ...]}
    where margin = top prob minus runner-up prob. A caller verifies a claimed species by checking
    top == claimed (optionally with a margin floor).

    A taxon listed more than once is classified once (a second copy would split its mass and be
    its own runner-up). Raises ValueError, before the model runs, for an empty panel or for two
    different taxa that `template` renders as the same prompt: the model cannot tell them apart,
    so the ranking between them would be the panel's order."""
    taxon_of: dict[str, str] = {}  # label -> taxon, in panel order
    for t in dict.fromkeys(panel):
        lab = template.format(t)
        if lab in taxon_of:
            raise ValueError(
                f"classify_species: taxa {taxon_of[lab]!r} and {t!r} both read as {lab!r}"
            )
        taxon_of[lab] = t
    if not taxon_of:
        raise ValueError("classify_species: the panel is empty")
    probs = zero_shot(bundle, png, list(taxon_of))
    ranked = sorted(
        ((t, probs[lab]) for lab, t in taxon_of.items()), key=lambda kv: kv[1], reverse=True
    )
    top_taxon, top_p = ranked[0]
    runner = ranked[1][1] if len(ranked) > 1 else 0.0
    return {"top": top_taxon, "prob": top_p, "margin": top_p - runner, "ranked": ranked}
