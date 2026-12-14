"""scope.required_parts, pinned field by field (#195).

The existing tests put the organ keyword only in the trait's key, so which fields the keyword
scan reads (key, expected, visual), that it lower-cases the text first, and what a trait with
no class or an unreadable class returns were never observed. Every case below compares the
whole returned set with a literal, and each "nothing required" case sits beside a trait of the
same shape whose organ is found."""

from __future__ import annotations

from app import scope


def test_architecture_classes_need_the_whole_plant_whatever_the_key_says():
    # the class wins over an organ keyword in the key: habit on a "leaf_*" key is still habit
    for cls in ("habit", "phyllotaxy", "proportion"):
        assert scope.required_parts({"key": "leaf_habit", "trait_class": cls}) == {"whole_plant"}


def test_inflorescence_needs_flowers_whatever_the_key_says():
    assert scope.required_parts({"key": "fruit_cluster", "trait_class": "inflorescence"}) == {
        "flower"
    }


def test_presence_needs_nothing_even_with_an_organ_keyword():
    assert scope.required_parts({"key": "fruit_present", "trait_class": "presence"}) == set()
    # positive control: the same key under a non-presence class reads its organ
    assert scope.required_parts({"key": "fruit_present", "trait_class": "color"}) == {"fruit"}


def test_a_trait_with_no_class_falls_through_to_the_keyword_scan():
    assert scope.required_parts({"key": "bark_texture"}) == {"stem_or_trunk"}
    assert scope.required_parts({"key": "plant_height"}) == set()


def test_the_organ_is_read_from_the_expected_value():
    trait = {"key": "colour_1", "trait_class": "color", "expected": "red berry"}
    assert scope.required_parts(trait) == {"fruit"}


def test_the_organ_is_read_from_the_visual_cue():
    trait = {"key": "shape_2", "trait_class": "organ_shape", "visual": "narrow culm"}
    assert scope.required_parts(trait) == {"stem_or_trunk"}


def test_the_keyword_scan_ignores_case():
    assert scope.required_parts({"key": "LEAF_FORM", "trait_class": "organ_shape"}) == {"foliage"}
    assert scope.required_parts(
        {"key": "x", "trait_class": "color", "expected": "Petal Pigment"}
    ) == {"flower"}


def test_the_first_matching_group_wins_across_fields():
    # foliage is listed before fruit, so a fruit key with a leaf cue reads as foliage
    trait = {"key": "fruit_x", "trait_class": "color", "visual": "leaf"}
    assert scope.required_parts(trait) == {"foliage"}


def test_an_unknown_organ_fails_open_to_nothing_required():
    assert (
        scope.required_parts(
            {
                "key": "glaucousness",
                "trait_class": "color",
                "expected": "blue-grey",
                "visual": "waxy",
            }
        )
        == set()
    )
    # positive control: one organ word anywhere and the part is required
    assert scope.required_parts(
        {"key": "glaucousness", "trait_class": "color", "expected": "blue-grey", "visual": "cone"}
    ) == {"cone"}


def test_none_fields_do_not_match_a_keyword():
    trait = {"key": None, "trait_class": None, "expected": None, "visual": None}
    assert scope.required_parts(trait) == set()
    assert scope.required_parts({**trait, "visual": "stem"}) == {"stem_or_trunk"}
