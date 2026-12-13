"""Exact-value tests for the functions in app.config (#195 mutation sweep).

The module-level settings are read once at import; these tests cover the functions, which
read their module globals at call time, so each test sets those globals with monkeypatch.
"""

import pytest

from app import config


# --- _valid_semantic_mode -----------------------------------------------------------------


def test_valid_semantic_mode_names_the_variable_the_choices_and_the_bad_value():
    with pytest.raises(ValueError) as exc:
        config._valid_semantic_mode("Gate")
    assert str(exc.value) == (
        "BIO3D_SEMANTIC_ADMISSIBILITY_MODE must be one of off|advisory|gate, got 'Gate'"
    )
    # positive control: each valid mode comes back unchanged
    assert [config._valid_semantic_mode(m) for m in ("off", "advisory", "gate")] == [
        "off",
        "advisory",
        "gate",
    ]
