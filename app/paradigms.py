"""The paradigm dimension: which 3D-creation approach a generator uses. Pure module (no DB)
so the vocabulary + predicates are unit-tested and shared by the model, backfill, matchmaking,
rating aggregation, and UI. Ranking is ALWAYS within a single paradigm value."""

from __future__ import annotations

# Present in the data today (backfill assigns these):
BACKFILL_PARADIGMS: tuple[str, ...] = (
    "image_recon",
    "capture_scan",
    "procedural_llm",
    "procedural_expert",
    "retrieval",
)
# Reserved so the enum is stable as future tracks land:
_RESERVED: tuple[str, ...] = ("text_native", "video", "texturing", "agentic", "sketch")
PARADIGMS: tuple[str, ...] = BACKFILL_PARADIGMS + _RESERVED

DISPLAY_NAMES: dict[str, str] = {
    "image_recon": "Image→3D reconstruction",
    "capture_scan": "Scan / capture",
    "procedural_llm": "LLM procedural (code-gen)",
    "procedural_expert": "Expert / simulation procedural",
    "retrieval": "Retrieved asset",
    "text_native": "Text→3D (native)",
    "video": "Video→3D / 4D",
    "texturing": "Texturing / editing",
    "agentic": "Agentic 3D",
    "sketch": "Sketch→3D",
}

# Short labels for the compact segmented tab control on /leaderboard — the full DISPLAY_NAMES
# are long enough that 7 of them wrap the pill row onto two lines (the design's is one tight row).
SHORT_NAMES: dict[str, str] = {
    "image_recon": "Image→3D",
    "capture_scan": "Scan",
    "procedural_llm": "LLM proc.",
    "procedural_expert": "Expert proc.",
    "retrieval": "Retrieved",
    "text_native": "Text→3D",
    "video": "Video→3D",
    "texturing": "Texturing",
    "agentic": "Agentic",
    "sketch": "Sketch→3D",
}


# One plain-language line per modality for the leaderboard hub cards / board headers.
WHAT_THIS_MEASURES: dict[str, str] = {
    "image_recon": "One or more photos reconstructed into a 3D mesh.",
    "text_native": "A text prompt turned directly into 3D.",
    "procedural_llm": "An LLM writes code (e.g. Blender) that builds the 3D model.",
    "agentic": "An agent renders, critiques, and revises its own 3D model in a loop.",
    "capture_scan": "A real organism captured to 3D by photogrammetry / scanning.",
    "video": "Video frames turned into a moving 3D model.",
    "texturing": "Adding surface detail or edits to an existing 3D model.",
    "retrieval": "A pre-existing human-made asset retrieved from a library.",
    "procedural_expert": "Hand-authored rule-based / simulation generators.",
    "sketch": "A sketch turned into 3D.",
}


def classify_paradigm(slug: str, kind: str, sources: set[str]) -> str | None:
    """Return a paradigm for a generator, or None if no rule matches. Rule order: the
    ``openrouter-`` slug prefix (an LLM code-gen entrant) first, then source-prefix rules (how the
    asset entered the arena), then slug rules. Source prefixes outranking slug keywords is
    load-bearing: an ``api:fal:x-text`` image source must not be read as text→3D.

    A slug ending in ``-text`` is a text→3D provider (the ``app.image3d.TEXT_PROVIDERS`` naming
    convention), so it is text_native even with no source. That rule runs before the model-name
    keywords: ``fal:meshy-v6-text`` carries ``meshy`` (→ image_recon), and ingest classifies from
    the slug alone whenever the caller sets ``out.source`` after ``register_output`` returns.

    ``kind`` is accepted for the callers' uniform signature and does not affect the result.
    Shared by the backfill script, promote (which auto-heals a blank paradigm at the study
    boundary), and at-ingest tagging. ``sources`` is a collection; a bare ``str`` raises
    ``TypeError``."""
    if isinstance(sources, (str, bytes)):
        # A bare string would be iterated one character at a time, so no source rule could match.
        raise TypeError(
            f"sources must be a collection of source strings, not "
            f"{type(sources).__name__} {sources!r}"
        )
    s = slug.lower()
    src = {x.lower() for x in sources}

    def any_src_prefix(*prefixes: str) -> bool:
        return any(h.startswith(p) for h in src for p in prefixes)

    if s.startswith("openrouter-"):
        return "procedural_llm"
    if any_src_prefix("procedural:"):
        return "procedural_expert"
    if any_src_prefix("found:"):
        return "retrieval"
    if any_src_prefix("scan:", "ct:", "mri:"):
        return "capture_scan"
    if any_src_prefix("api:text:"):  # text→3D (a text PROMPT input) — must precede the api: rule
        return "text_native"
    if any_src_prefix("agentic:"):
        return "agentic"
    if any_src_prefix("api:"):
        return "image_recon"
    if s.endswith("-text"):  # a text→3D provider slug; must precede the model-name keywords
        return "text_native"
    if any(k in s for k in ("lpy", "l-py", "lsystem", "infinigen", "procedural", "helios")):
        return "procedural_expert"
    if "sketchfab" in s or "objaverse" in s:
        return "retrieval"
    if any(
        k in s
        for k in (
            "hunyuan",
            "tripo",
            "triposr",
            "partcrafter",
            "meshy",
            "trellis",
            "hyper3d",
            "recon",
            "instantmesh",
        )
    ):
        return "image_recon"
    if any(k in s for k in ("icrisat", "romi", "scan")):
        return "capture_scan"
    return None


def is_valid_paradigm(p: str) -> bool:
    return p in PARADIGMS


def same_paradigm(a: str, b: str) -> bool:
    """True iff two paradigm values are equal. Empty==empty is True (all-untagged generators
    form one group pre-backfill, keeping matchmaking backward-compatible); empty vs a tagged
    value is False so a half-backfilled state never silently crosses paradigms."""
    return a == b
