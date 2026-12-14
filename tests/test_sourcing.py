from app.sourcing import (
    VOLUMETRIC_DATASETS,
    classify_license,
    label_depiction,
    public_safe,
    source_class,
)


def test_classify_license_hosts_cc_and_public_domain():
    for lic in [
        "CC0",
        "CC-BY 4.0",
        "CC BY-SA",
        "cc-by-nc",
        "CC-BY-NC-ND",
        "CC-BY-ND",
        "Creative Commons Attribution",
        "Public Domain",
    ]:
        assert classify_license(lic) == "host", lic


def test_classify_license_hosts_sketchfab_short_codes():
    # Real values returned by objaverse.load_annotations()["license"]
    for lic in ["cc0", "by", "by-sa", "by-nc", "by-nc-sa", "by-nc-nd", "by-nd"]:
        assert classify_license(lic) == "host", lic


def test_classify_license_excludes_arr_and_unmarked():
    for lic in ["All Rights Reserved", "", None, "Standard", "Proprietary", "st", "ed"]:
        assert classify_license(lic) == "exclude", lic


def test_public_safe_only_cc0_by_sa():
    assert public_safe("CC0") and public_safe("CC-BY") and public_safe("CC-BY-SA")
    for lic in ["CC-BY-NC", "CC-BY-ND", "CC-BY-NC-SA", "All Rights Reserved", None]:
        assert not public_safe(lic), lic


def test_public_safe_sketchfab_short_codes():
    # Short codes: cc0/by/by-sa → safe; by-nc/by-nd/by-nc-sa/by-nc-nd → not safe
    assert public_safe("cc0")
    assert public_safe("by")
    assert public_safe("by-sa")
    assert not public_safe("by-nc")
    assert not public_safe("by-nd")
    assert not public_safe("by-nc-sa")
    assert not public_safe("by-nc-nd")
    assert not public_safe("st")


def test_label_depiction():
    assert label_depiction("Tomato plant in a pot") == "whole_plant"
    assert label_depiction("tomato seedling") == "whole_plant"
    assert label_depiction("Ripe red tomato") == "fruit"
    assert label_depiction("cherry tomatoes") == "fruit"
    assert label_depiction("tomato leaf closeup") == "leaf"
    assert label_depiction("tomato soup can") == "other"


def test_source_class_volumetric():
    assert source_class("mri:ipk-barley-mri") == "volumetric"
    assert source_class("ct:some-dataset") == "volumetric"
    # existing classes still resolve
    assert source_class("crops3d") == "scan"
    assert source_class("bio3d-arena") == "ai"
    assert source_class("procedural:lpy") == "procedural"


def test_volumetric_dataset_registry_barley():
    d = VOLUMETRIC_DATASETS["ipk-barley-mri"]
    assert d["license"] == "CC-BY 4.0"
    assert d["modality"] == "MRI"
    assert "10.5447/IPK/2017/10" in d["url"]


def test_is_untextured_output_raises_on_unparseable_meta_json():
    """It used to read an unparseable meta_json as "not flagged", so an output flagged as a flat
    grey blob stayed in the vote pool and in the judges' work lists, silently."""
    import types

    import pytest

    from app.sourcing import is_untextured_output

    out = types.SimpleNamespace(id=41, meta_json='{"untextured": tru')
    with pytest.raises(ValueError, match=r"output 41: meta_json is not valid JSON"):
        is_untextured_output(out)
    # Positive control: the same flag, readable, is read.
    assert is_untextured_output(types.SimpleNamespace(id=41, meta_json='{"untextured": true}'))


def test_untextured_flag_logs_an_unreadable_row_and_returns_none(caplog):
    """The many-output form: an unreadable row is that row's failure (None, logged at ERROR
    naming it), so a pass over every output is not taken down by it."""
    import types

    from app.sourcing import untextured_flag

    with caplog.at_level("ERROR", logger="app.sourcing"):
        assert untextured_flag(types.SimpleNamespace(id=42, meta_json="{")) is None
    assert any(
        r.levelname == "ERROR" and "output 42: meta_json is not valid JSON" in r.getMessage()
        for r in caplog.records
    )
    # Valid JSON that is not an object: it parsed, then `.get` raised an uncaught AttributeError.
    for i, (raw, kind) in enumerate((("null", "NoneType"), ("[]", "list"), ("5", "int"))):
        with caplog.at_level("ERROR", logger="app.sourcing"):
            assert untextured_flag(types.SimpleNamespace(id=50 + i, meta_json=raw)) is None
        assert f"output {50 + i}: meta_json is a {kind}, not an object" in caplog.text
    # Positive controls: readable rows read as before.
    assert untextured_flag(types.SimpleNamespace(id=1, meta_json='{"untextured": true}')) is True
    assert untextured_flag(types.SimpleNamespace(id=2, meta_json="{}")) is False
    assert untextured_flag(types.SimpleNamespace(id=3, meta_json=None)) is False
