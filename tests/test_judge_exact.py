"""Exact-value tests for app.judge (mutation sweep, #195).

Each test pins the whole value a function returns or sends, written out by hand, so a
change to any key, string, default or argument is a failure rather than a pass. The judge
client is an in-process recorder: no network, no API key.
"""

from __future__ import annotations

from app import judge


def test_swap_group_id_is_the_first_16_hex_of_sha1_of_the_sorted_key():
    # sha1("1:10:20:3:multi4") = 798419287ffe35035f38bda6406b2b8e903e1a9a, worked out apart
    # from the code. Both orders of the two outputs give the same id.
    assert judge.swap_group_id(1, 10, 20, 3, "multi4") == "798419287ffe3503"
    assert judge.swap_group_id(1, 20, 10, 3, "multi4") == "798419287ffe3503"
    # sha1("7:5:9:2:single") = 3c1cf4a4fae75db1e4e1aac18752c3e74cba4229
    assert judge.swap_group_id(7, 9, 5, 2, "single") == "3c1cf4a4fae75db1"


def test_img_is_a_base64_png_image_block():
    assert judge._img("QUFB") == {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": "QUFB"},
    }


def test_build_messages_is_one_user_turn_with_the_whole_rubric_and_both_sheets():
    msgs = judge.build_messages(
        "Solanum lycopersicum",
        "Generate a tomato plant",
        "Leaf shape",
        "Compound, pinnate leaves",
        "QUFB",
        "QkJC",
    )
    assert msgs == [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": (
                        "You are judging two AI-generated 3D models of: Solanum lycopersicum.\n"
                        "Generation task: Generate a tomato plant\n\n"
                        "Criterion — Leaf shape: Compound, pinnate leaves\n\n"
                        "Each image is a contact sheet of one model rendered from several "
                        "angles on a neutral gray background. The FIRST image is Model A; the "
                        "SECOND is Model B. Decide which model better satisfies the criterion, "
                        "then call record_verdict. Use 'tie' only if genuinely "
                        "indistinguishable, and 'bad' only if BOTH are unusable for this "
                        "criterion."
                    ),
                },
                {"type": "text", "text": "Model A:"},
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/png", "data": "QUFB"},
                },
                {"type": "text", "text": "Model B:"},
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/png", "data": "QkJC"},
                },
            ],
        }
    ]
