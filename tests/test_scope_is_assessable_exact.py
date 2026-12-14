"""scope.is_assessable, pinned on the scope dicts a database can really hold (#195).

The existing tests always spelled out both keys of the scope, so the defaults for a scope
missing `is_plant` (a plant) or `visible_parts` (nothing visible) were never observed, nor was
the rule that the whole_plant implication adds foliage and stem without dropping whole_plant
itself. Each refusal below sits beside a scope that is assessable."""

from __future__ import annotations

from app import scope

_HABIT = {"key": "plant_habit", "trait_class": "habit"}
_LEAF = {"key": "leaf_form", "trait_class": "organ_shape"}
_FRUIT = {"key": "fruit_form", "trait_class": "organ_shape"}
_UNKNOWN = {"key": "glaucousness", "trait_class": "color"}


def test_no_scope_yet_is_assessable():
    assert scope.is_assessable(None, _FRUIT) is True


def test_a_scope_without_is_plant_is_read_as_a_plant():
    assert scope.is_assessable({"visible_parts": ["fruit"]}, _FRUIT) is True
    # an explicit non-plant on the same parts is refused
    assert scope.is_assessable({"is_plant": False, "visible_parts": ["fruit"]}, _FRUIT) is False


def test_a_non_plant_refuses_even_a_trait_that_needs_nothing():
    assert scope.is_assessable({"is_plant": False, "visible_parts": []}, _UNKNOWN) is False
    assert scope.is_assessable({"is_plant": True, "visible_parts": []}, _UNKNOWN) is True


def test_a_scope_without_visible_parts_shows_nothing():
    assert scope.is_assessable({"is_plant": True}, _FRUIT) is False
    assert scope.is_assessable({"is_plant": True, "visible_parts": None}, _FRUIT) is False
    assert scope.is_assessable({"is_plant": True, "visible_parts": ["fruit"]}, _FRUIT) is True


def test_whole_plant_keeps_itself_and_adds_foliage_and_stem():
    s = {"is_plant": True, "visible_parts": ["whole_plant"]}
    assert scope.is_assessable(s, _HABIT) is True
    assert scope.is_assessable(s, _LEAF) is True
    assert scope.is_assessable(s, {"key": "bark_color", "trait_class": "color"}) is True
    assert scope.is_assessable(s, _FRUIT) is False


def test_foliage_alone_does_not_imply_the_whole_plant():
    s = {"is_plant": True, "visible_parts": ["foliage", "stem_or_trunk"]}
    assert scope.is_assessable(s, _LEAF) is True
    assert scope.is_assessable(s, _HABIT) is False


def test_every_required_part_must_be_visible_and_extra_parts_are_fine():
    s = {"is_plant": True, "visible_parts": ["fruit", "flower", "cone"]}
    assert scope.is_assessable(s, _FRUIT) is True
    assert scope.is_assessable({"is_plant": True, "visible_parts": ["flower"]}, _FRUIT) is False
