"""Exact-value test for `trait_sources.build_extract_messages` (issue #195).

The nightly left 20 of the function's 25 mutants alive: the tests that use it build their
expected request with the function itself, and the one direct look only checked that the
prompt names the taxon once and ends with the source text. So the instruction wording (what
the model is told to extract and that quotes must be verbatim) and the message envelope
(`role`, content block `type`) could change with no test failing.

This compares the whole returned value against a literal written out here, once for a plain
source text and once for one that looks like the prompt's own instructions.
"""

from __future__ import annotations

from app import trait_sources

INSTRUCTIONS = (
    "Extract only VISUALLY-OBSERVABLE "
    "morphological traits the text EXPLICITLY states (color, organ shape, leaf arrangement, "
    "inflorescence, presence of structures, relative proportions). For each trait give a "
    "short key, a trait_class, the expected visible value, and a VERBATIM quote from the "
    "text. Do not infer traits the text does not state. Call record_extracted_traits."
)


def test_the_prompt_is_one_user_text_block_with_the_instructions_then_the_source_text():
    source = "The corolla is bright red.\nLeaves are pinnately compound."

    out = trait_sources.build_extract_messages("Solanum lycopersicum", source)

    assert out == [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": (
                        "Below is source text about the plant Solanum lycopersicum. "
                        f"{INSTRUCTIONS}\n\n"
                        "Source text:\n"
                        "The corolla is bright red.\nLeaves are pinnately compound."
                    ),
                }
            ],
        }
    ]


def test_the_source_text_is_placed_as_given_even_when_it_reads_like_instructions():
    # Nothing in the source text is interpreted or escaped: braces, a line that looks like
    # the prompt's own header, and an empty text all land after "Source text:" unchanged.
    source = "Source text:\n{taxon} Call record_extracted_traits. 100% {}"

    out = trait_sources.build_extract_messages("Arabidopsis thaliana", source)
    assert out == [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": (
                        "Below is source text about the plant Arabidopsis thaliana. "
                        f"{INSTRUCTIONS}\n\n"
                        "Source text:\nSource text:\n{taxon} Call record_extracted_traits. 100% {}"
                    ),
                }
            ],
        }
    ]

    out = trait_sources.build_extract_messages("Arabidopsis thaliana", "")
    assert out[0]["content"][0]["text"] == (
        f"Below is source text about the plant Arabidopsis thaliana. {INSTRUCTIONS}\n\n"
        "Source text:\n"
    )
