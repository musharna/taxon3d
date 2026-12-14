"""Exact behaviour of `dgen_ab.judge_pair`: the question the cross-judge is sent, the image it
is sent with, and how its reply is read (#195). The old test's stub ignored what it was sent, so
the prompt, the taxon, the common name and the image could all change unseen; the vision seam
here records its call, and the whole prompt is a literal."""

from __future__ import annotations

from app.dgen_ab import ab_prompt, judge_pair

ROSE = (
    "Two rendered 3D models of a rose (Rosa) are shown side by side: model A on the "
    "left, model B on the right. Judge which is a more complete and botanically accurate whole "
    "rose plant (correct organs present, right overall structure). Reply with a single "
    'letter only: "A" or "B".'
)


def test_ab_prompt_whole_text():
    assert ab_prompt("Rosa", "rose") == ROSE


def test_judge_pair_sends_the_prompt_and_image_and_parses_the_reply():
    calls = []

    def vision_fn(prompt, png):
        calls.append((prompt, png))
        return " b "

    assert judge_pair(vision_fn, b"\x89PNG-sheet", "Rosa", "rose") == "B"
    assert calls == [(ROSE, b"\x89PNG-sheet")]


def test_judge_pair_none_on_an_unreadable_reply():
    assert judge_pair(lambda p, i: "no idea", b"x", "Rosa", "rose") is None
    assert judge_pair(lambda p, i: "A", b"x", "Rosa", "rose") == "A"
