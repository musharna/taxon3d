"""`commission.slug_for_model`, the generator slug a commissioned model is filed under.

app/variants.py and the ingesters depend on its exact form. Its tests never gave it a model id
that leaves a hyphen at either end, so mutmut (#195) showed that stripping whitespace instead of
hyphens there survived. Each test here compares exact slugs. The one mutant left is equivalent:
`strip("XX-XX")` strips "X" as well as "-", and the string it strips is lowercased by then.
"""

from __future__ import annotations

from app import commission


def test_a_model_id_is_lowercased_and_each_run_of_other_characters_becomes_one_hyphen():
    assert commission.slug_for_model("anthropic/claude-opus-4.8") == (
        "openrouter-anthropic-claude-opus-4-8"
    )
    assert commission.slug_for_model("Qwen/Qwen3.6-Plus") == "openrouter-qwen-qwen3-6-plus"
    assert commission.slug_for_model("x-ai/grok  4.20:free") == "openrouter-x-ai-grok-4-20-free"


def test_hyphens_left_at_either_end_are_dropped():
    assert commission.slug_for_model("/google/gemini-3-pro/") == "openrouter-google-gemini-3-pro"
    assert commission.slug_for_model("--m--") == "openrouter-m"
