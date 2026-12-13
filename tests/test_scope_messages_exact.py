"""scope._img and scope.build_scope_messages, pinned to the exact request turn (#195).

Nothing compared the image block or the prompt text, so any word of the scope classifier's
instructions, the image's media type or the turn's role could change with no test failing.
The whole turn is compared with a literal here."""

from __future__ import annotations

from app import scope

_SHEET = "iVBORw0KGgoAAAANSUhEUg=="


def test_img_is_a_base64_png_image_block():
    assert scope._img(_SHEET) == {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": _SHEET},
    }


_EXPECTED_TEXT = (
    "You are inspecting an AI-generated 3D model intended to depict: Solanum lycopersicum.\n"
    "Generation task: a ripe tomato on the vine\n\n"
    "The image is a contact sheet of the model from several angles on a neutral gray "
    "background. Report ONLY what the model actually depicts — do NOT assume parts that a "
    "real plant of this species would normally have.\n\n"
    "Set is_plant=false if it is not a recognizable plant or plant part (a junk blob, a "
    "random object, or an unrecognizable mess).\n\n"
    "In visible_parts include each of these that is CLEARLY present:\n"
    "- whole_plant: the overall plant architecture is visible — you can see how the whole "
    "plant is built (stem with leaves arranged on it), not just one detached organ\n"
    "- foliage: leaves or needles\n"
    "- flower: flowers, petals, or a flower cluster / tassel / spike\n"
    "- fruit: a fruit, berry, pod, hip, silique, or seed pod\n"
    "- cone: a conifer cone\n"
    "- stem_or_trunk: a stem, trunk, culm, or bark surface\n\n"
    "Example: a model that is a single tomato fruit → is_plant=true, "
    "visible_parts=[fruit] (NOT whole_plant, NOT foliage)."
)


def test_build_scope_messages_is_one_user_turn_of_text_then_the_sheet():
    msgs = scope.build_scope_messages("Solanum lycopersicum", "a ripe tomato on the vine", _SHEET)
    assert msgs == [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": _EXPECTED_TEXT},
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/png", "data": _SHEET},
                },
            ],
        }
    ]
