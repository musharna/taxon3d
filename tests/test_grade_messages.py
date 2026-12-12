"""`input_grade._build_grade_messages`, pinned to exact values (nightly mutation survivors, #195).

`_build_grade_messages` builds the one user turn the photo grader receives in `grade_with_vlm`:
an instruction prompt that names the expected growth form and that form's capture recipe, then
the photo. The only test that reached it (test_input_grade.py) took the image block out of the
turn and read its `media_type`, so the nightly mutation run left 28 of the function's mutants
alive: every word and letter case of the prompt, each recipe field's place in it, the blank line
before the instructions, the turn's role and the text block's keys could all change with no test
failing. Every test here compares the whole turn, so a change to any of those fails one of them.

The recipes are built here rather than read from `morphology.STRATEGY`, so an edit to a growth
form's authored recipe does not read as a change to the prompt; each field holds a value no other
field or argument holds, so a field that moves to another field's place is seen.
"""

from __future__ import annotations

from app.input_grade import _build_grade_messages
from app.morphology import StrategyEntry

# The prompt, cut where the growth form and the recipe go in. Written out in full: the grade is
# only as good as this question, so an edit to it should arrive as a change here.
_OPENING = (
    "You are grading ONE photo as the input for single-image to 3D reconstruction of a plant.\n"
    "Expected growth form: "
)
_INSTRUCTIONS = (
    "\n\n"
    "First classify the plant's growth form. Then judge the photo AGAINST THE RECIPE FOR THE "
    "GROWTH FORM YOU OBSERVE: is the background plain/separable, does the view match that "
    "recipe, does the subject fill the frame? Do NOT penalize a top-down view for a rosette — "
    "that is correct for a radially-flat plant. Then call record_input_grade."
)


def _entry(capture_view, background, framing, min_px) -> StrategyEntry:
    """A recipe whose fields the prompt does not read are set to say so."""
    return StrategyEntry(
        capture_view=capture_view,
        background=background,
        framing=framing,
        recon_mode="not in the prompt",
        nvs_pose_hint="not in the prompt",
        expected_failure="not in the prompt",
        min_px=min_px,
    )


def _turn(text: str, data: str, media_type: str) -> list[dict]:
    """The one user turn the grader receives: the prompt, then the photo."""
    return [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": text},
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": media_type, "data": data},
                },
            ],
        }
    ]


def test_the_recipe_for_the_expected_form_is_written_into_the_prompt_field_by_field():
    entry = _entry("top-down", "a white card", "subject centred", 1024)
    assert _build_grade_messages("/9j/4AAQ", "rosette", entry, "image/jpeg") == _turn(
        _OPENING
        + "rosette. Recommended capture for this form — view: top-down; a white card; "
        + "subject centred; >=1024px."
        + _INSTRUCTIONS,
        "/9j/4AAQ",
        "image/jpeg",
    )


def test_another_form_and_format_change_only_their_own_places_in_the_turn():
    """Every argument differs from the test above, so each is seen to land where it is read
    and nowhere else."""
    entry = _entry("front, full height", "grey sweep", "fills the frame", 512)
    assert _build_grade_messages("iVBORw0KGgo=", "graminoid", entry, "image/png") == _turn(
        _OPENING
        + "graminoid. Recommended capture for this form — view: front, full height; grey sweep; "
        + "fills the frame; >=512px."
        + _INSTRUCTIONS,
        "iVBORw0KGgo=",
        "image/png",
    )
