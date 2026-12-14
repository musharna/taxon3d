"""`difficulty.species_slug_for_task`, pinned to exact values (nightly mutation survivor, #195).

test_difficulty_materialize.py matches the empty-title refusal by type alone, so its message
could name neither the task nor the title. The function reads only `.id` and `.title`, so a
plain namespace stands in for the Task row.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.difficulty import species_slug_for_task


def _task(title: str, tid: int = 7):
    return SimpleNamespace(id=tid, title=title)


@pytest.mark.parametrize(
    ("title", "slug"),
    [
        ("Rosa — single-image → 3D reconstruction", "rosa"),
        ("Zea mays — botanical plausibility", "zea_mays"),
        ("  Pinus Sylvestris   — x — y", "pinus_sylvestris"),  # first dash only; padding dropped
        ("Arabidopsis thaliana", "arabidopsis_thaliana"),  # no dash: the whole title
        ("Solanum lycopersicum var. cerasiforme — t", "solanum_lycopersicum_var._cerasiforme"),
    ],
)
def test_slug_is_the_lowercased_underscored_text_before_the_first_dash(title, slug):
    assert species_slug_for_task(_task(title)) == slug


def test_a_title_with_nothing_before_the_dash_is_refused_by_task_and_title():
    with pytest.raises(ValueError) as exc:
        species_slug_for_task(_task("  — nothing before the dash", tid=42))
    assert str(exc.value) == "task 42 title yields no species slug: '  — nothing before the dash'"
    # positive control: the same title with a binomial in front resolves
    assert species_slug_for_task(_task("Rosa — nothing before the dash", tid=42)) == "rosa"
