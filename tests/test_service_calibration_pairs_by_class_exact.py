"""Exact values for `service.calibration_pairs_by_class`, the human/VLM pairing behind the
Mode-C kappa gate and the ingest dry-run's preview.

No test compared its whole result, so which pairs are unmatched, the order of the scope and
not_assessable drops (a scope-dropped pair must not count as a VLM abstention), the arguments the
scope gate receives, the class grouping and the keys of the stats could change unseen. These
compare both returned values whole, with `is_assessable` a recorder where its answers matter.
"""

from __future__ import annotations

from app import service

LABELS = [
    (1, "leaf", "color", "present_correct"),
    (1, "habit", "habit", "absent"),
    (2, "leaf", "color", "not_assessable"),
    (3, "x", "color", "present_correct"),
    (2, "fruit", "organ_shape", "present_correct"),
]
STORED = {
    (1, "leaf"): "present_correct",
    (1, "habit"): "not_assessable",
    (2, "leaf"): "present_wrong",
    (2, "fruit"): "absent",
    (9, "leaf"): "absent",
}


def test_without_scopes_every_matched_scoreable_pair_is_kept():
    by_class, stats = service.calibration_pairs_by_class(LABELS, STORED)
    assert by_class == {
        "color": (["present_correct", "not_assessable"], ["present_correct", "present_wrong"]),
        "organ_shape": (["present_correct"], ["absent"]),
    }
    assert stats == {"unmatched": 1, "dropped_vlm_na": 1, "dropped_scope": 0}


def test_scope_gate_runs_before_the_not_assessable_drop(monkeypatch):
    calls = []

    def fake(scope, trait):
        calls.append((scope, trait))
        return trait["key"] not in ("habit", "fruit")

    monkeypatch.setattr(service, "is_assessable", fake)
    scopes = {1: {"is_plant": True, "visible_parts": ["foliage"]}}
    by_class, stats = service.calibration_pairs_by_class(LABELS, STORED, scope_by_output=scopes)
    assert by_class == {
        "color": (["present_correct", "not_assessable"], ["present_correct", "present_wrong"]),
    }
    assert stats == {"unmatched": 1, "dropped_vlm_na": 0, "dropped_scope": 2}
    assert calls == [
        ({"is_plant": True, "visible_parts": ["foliage"]}, {"key": "leaf", "trait_class": "color"}),
        (
            {"is_plant": True, "visible_parts": ["foliage"]},
            {"key": "habit", "trait_class": "habit"},
        ),
        (None, {"key": "leaf", "trait_class": "color"}),
        (None, {"key": "fruit", "trait_class": "organ_shape"}),
    ]


def test_an_empty_scope_map_still_consults_the_gate(monkeypatch):
    calls = []
    monkeypatch.setattr(service, "is_assessable", lambda s, t: calls.append((s, t)) or True)
    by_class, stats = service.calibration_pairs_by_class(LABELS[:1], STORED, scope_by_output={})
    assert by_class == {"color": (["present_correct"], ["present_correct"])}
    assert stats == {"unmatched": 0, "dropped_vlm_na": 0, "dropped_scope": 0}
    assert calls == [(None, {"key": "leaf", "trait_class": "color"})]


def test_the_real_gate_drops_a_whole_plant_trait_on_a_fruit_model():
    scopes = {1: {"is_plant": True, "visible_parts": ["fruit"]}}
    labels = [(1, "habit", "habit", "absent"), (1, "berry_color", "color", "present_correct")]
    stored = {(1, "habit"): "present_correct", (1, "berry_color"): "present_correct"}
    by_class, stats = service.calibration_pairs_by_class(labels, stored, scope_by_output=scopes)
    assert by_class == {"color": (["present_correct"], ["present_correct"])}
    assert stats == {"unmatched": 0, "dropped_vlm_na": 0, "dropped_scope": 1}


def test_no_labels():
    assert service.calibration_pairs_by_class([], STORED) == (
        {},
        {"unmatched": 0, "dropped_vlm_na": 0, "dropped_scope": 0},
    )


def test_counts_accumulate():
    labels = [
        (5, "a", "color", "absent"),
        (6, "a", "color", "absent"),
        (1, "habit", "habit", "absent"),
        (7, "habit", "habit", "absent"),
        (1, "leaf", "color", "absent"),
    ]
    stored = {
        (1, "habit"): "not_assessable",
        (7, "habit"): "not_assessable",
        (1, "leaf"): "absent",
    }
    by_class, stats = service.calibration_pairs_by_class(labels, stored)
    assert by_class == {"color": (["absent"], ["absent"])}
    assert stats == {"unmatched": 2, "dropped_vlm_na": 2, "dropped_scope": 0}
