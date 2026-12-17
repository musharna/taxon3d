"""Rubric trait sources: Wikidata (db tier) + retrieval-grounded literature (llm tier).

Pure cores with INJECTED network functions (mirrors app/judge.py / app/traits.py) so units
test without network. scripts/build_trait_rubrics.py wires the real SPARQL / Europe PMC /
Anthropic clients behind --live. Every emitted trait carries a resolvable citation; no trait
claim or citation comes from model recall."""

from __future__ import annotations

import logging
from urllib.parse import urlsplit

from .judge import JUDGE_MODEL
from .tool_payload import list_field, tool_input
from .traits import SCORED_CLASSES, judgeable_reason

log = logging.getLogger(__name__)

# Verified Wikidata morphology properties (probed live 2026-06-29) → (trait_class, key).
# Wikidata is a thin, high-confidence backbone; most visual traits come from the llm tier.
WIKIDATA_PROPERTY_MAP: dict[str, tuple[str, str]] = {
    "P4000": ("organ_shape", "wd_fruit_type"),  # has fruit type
    "P12616": ("organ_shape", "wd_leaf_morphology"),  # leaf morphology
    "P3739": ("inflorescence", "wd_inflorescence"),  # inflorescence
    "P2827": ("color", "wd_flower_color"),  # flower color
}


def _stated(value) -> bool:
    """A string with something in it besides whitespace: what a trait's key, expected value
    and quote must each be. " " is not a stated value, and as a quote it is "verbatim" in any
    text that has a space."""
    return isinstance(value, str) and bool(value.strip())


def wikidata_traits(taxon: str, *, sparql_fn) -> list[dict]:
    """db-tier traits from the taxon's Wikidata item. `sparql_fn(taxon)` returns
    {"qid": "Q23501", "props": {"P4000": "berry", ...}} or None when the taxon has no item.
    Maps only WIKIDATA_PROPERTY_MAP entries that are present and non-empty."""
    rec = sparql_fn(taxon)
    if not rec or not rec.get("qid"):
        return []
    qid = rec["qid"]
    citation = f"https://www.wikidata.org/wiki/{qid}"
    out: list[dict] = []
    for pid, value in (rec.get("props") or {}).items():
        mapping = WIKIDATA_PROPERTY_MAP.get(pid)
        if mapping is None or not value:
            continue
        trait_class, key = mapping
        if trait_class not in SCORED_CLASSES:  # defensive: map must stay valid
            continue
        out.append(
            {
                "key": key,
                "trait_class": trait_class,
                "type": "categorical",
                "expected": value,
                "visual": True,
                "citation": citation,
                "source_detail": qid,
                "quote": f"{pid}={value}",
            }
        )
    return out


# ---------------------------------------------------------------------------
# llm tier: retrieval-grounded extraction
# ---------------------------------------------------------------------------

EXTRACT_TOOL = {
    "name": "record_extracted_traits",
    "description": "Record botanical traits EXPLICITLY STATED in the provided source text.",
    "input_schema": {
        "type": "object",
        "properties": {
            "traits": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "key": {"type": "string", "description": "short snake_case id"},
                        "trait_class": {"type": "string", "enum": sorted(SCORED_CLASSES)},
                        "expected": {
                            "type": "string",
                            "description": "the expected visible value, e.g. 'red', 'compound'",
                        },
                        "quote": {
                            "type": "string",
                            "description": "VERBATIM span from the source text stating this trait",
                        },
                    },
                    "required": ["key", "trait_class", "expected", "quote"],
                },
            }
        },
        "required": ["traits"],
    },
}


def build_extract_messages(taxon: str, source_text: str) -> list[dict]:
    text = (
        f"Below is source text about the plant {taxon}. Extract only VISUALLY-OBSERVABLE "
        "morphological traits the text EXPLICITLY states (color, organ shape, leaf arrangement, "
        "inflorescence, presence of structures, relative proportions). For each trait give a "
        "short key, a trait_class, the expected visible value, and a VERBATIM quote from the "
        "text. Do not infer traits the text does not state. Call record_extracted_traits.\n\n"
        f"Source text:\n{source_text}"
    )
    return [{"role": "user", "content": [{"type": "text", "text": text}]}]


def parse_extracted(resp, source_text: str, *, citation: str, source_detail: str) -> list[dict]:
    for block in getattr(resp, "content", []):
        if (
            getattr(block, "type", None) == "tool_use"
            and getattr(block, "name", "") == "record_extracted_traits"
        ):
            out: list[dict] = []
            data = tool_input(block, "record_extracted_traits")
            for r in list_field(data, "traits", "record_extracted_traits"):
                # Same screen as before, applied to every field this reads: an entry that
                # cannot become a cited trait (no usable key, class, expected value or verbatim
                # quote) is dropped, as an unscored class or a paraphrased quote already was.
                if not isinstance(r, dict):
                    continue
                key = r.get("key")
                tc = r.get("trait_class")
                quote = r.get("quote", "")
                expected = r.get("expected")
                if not isinstance(tc, str) or tc not in SCORED_CLASSES:
                    continue
                if not _stated(quote) or quote not in source_text:
                    continue  # anti-hallucination: must be verbatim
                if not _stated(key):
                    continue
                if not _stated(expected):
                    continue  # no stated value: nothing to check a model against
                out.append(
                    {
                        "key": key,
                        "trait_class": tc,
                        "type": "categorical",
                        "expected": expected,
                        "visual": True,
                        "citation": citation,
                        "source_detail": source_detail,
                        "quote": quote,
                    }
                )
            return out
    return []


def _pub_citation(pub: dict) -> str | None:
    """The first of the publication's doi, pmid and title that is stated, as stripped text.
    A blank doi is no citation, so the pmid after it is used (it used to win and cite " ")."""
    for field in ("doi", "pmid", "title"):
        value = pub.get(field)
        if not value:
            continue
        text = str(value).strip()
        if text:
            return text
    return None


def literature_grounded_traits(
    taxon: str, *, search_fn, resolve_fn, llm_client, max_pubs: int = 5
) -> list[dict]:
    """llm-tier traits: read up to max_pubs of the publications search_fn finds, in its order.
    To read one is to resolve its source text and have the LLM extract only traits it can
    quote from that text. A publication with no text (or only whitespace) or nothing to cite
    costs no LLM call and does not count toward max_pubs; once max_pubs have been read, no
    later one is resolved. Citation = the publication. A trait that is not visually judgeable
    is dropped (logged at WARNING with its reason) before the key de-duplication, so it neither
    stops the rubric build (which refuses one) nor takes its key from a later publication's
    usable trait."""
    traits: list[dict] = []
    seen_keys: set[str] = set()
    # max_pubs caps the publications read (one LLM call each), not the search results looked
    # at: a result that is passed over must not use up a reading.
    read = 0
    for pub in search_fn(taxon) or []:
        if read >= max_pubs:
            break
        text = resolve_fn(pub)
        if not _stated(text):
            continue
        citation = _pub_citation(pub)
        if citation is None:
            continue
        read += 1
        resp = llm_client.messages.create(
            model=JUDGE_MODEL,
            max_tokens=1500,
            tools=[EXTRACT_TOOL],
            tool_choice={"type": "tool", "name": "record_extracted_traits"},
            messages=build_extract_messages(taxon, text),
        )
        for t in parse_extracted(resp, text, citation=citation, source_detail=citation):
            reason = judgeable_reason(t)
            if reason is not None:
                log.warning(
                    "dropped extracted trait %r from %s: not visually judgeable (%s)",
                    t["key"],
                    citation,
                    reason,
                )
                continue
            if t["key"] in seen_keys:
                continue
            seen_keys.add(t["key"])
            traits.append(t)
    return traits


# ---------------------------------------------------------------------------
# citation verification gate
# ---------------------------------------------------------------------------


def _is_wikidata(citation) -> bool:
    """True when the citation is a URL on wikidata.org or one of its subdomains. A paper whose
    citation merely mentions "wikidata.org" is a paper, and goes to ghostcite."""
    if not isinstance(citation, str):
        return False
    try:
        host = urlsplit(citation.strip()).hostname or ""
    except ValueError:  # e.g. "http://[bad": not a URL, so not a Wikidata URL
        return False
    return host == "wikidata.org" or host.endswith(".wikidata.org")


def verify_citations(traits, *, ghostcite_fn, resolve_fn) -> list[dict]:
    """Drop any trait whose citation can't be verified. Wikidata URLs must resolve;
    paper citations must be ghostcite-verified AND not retracted."""
    kept: list[dict] = []
    for t in traits:
        cite = t.get("citation") or ""
        if _is_wikidata(cite):
            if resolve_fn(cite):
                kept.append(t)
            continue
        res = ghostcite_fn(cite) or {}
        if res.get("verified") and not res.get("retracted"):
            kept.append(t)
    return kept
