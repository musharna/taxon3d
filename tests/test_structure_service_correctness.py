"""Regression tests from the 2026-12-15 correctness review of app/structure_service.py.

Each test was run against the unfixed module and seen to fail; each has a positive control that
the valid path still works. The scorer is always an injected fake (no network), and the one test
that exercises the default scorer turns scoring off, so it never reaches AgriGen either.
"""

from __future__ import annotations

import json

import pytest
from sqlalchemy import delete, select

from app import config, structure_service
from app.database import SessionLocal, init_db
from app.models import Category, Generator, ModelOutput, OrganMetric, ReconTask, Task
from app.storage import get_storage


def setup_module(_module):
    init_db()
    get_storage().save("seed/ssc.glb", b"glTF-stub-bytes")


def teardown_module(_module):
    # rescore_all scores every output in the shared test database, so clear what it wrote
    # rather than leave other modules reading these fake cards (as test_score_structure_batch).
    with SessionLocal() as db:
        db.execute(delete(OrganMetric))
        db.commit()


def _mk_output(db, key, *, source="procedural:agrigen", species_slug="zea_mays", meta=None):
    cat = Category(slug=f"ssc-{key}", name="Plants")
    db.add(cat)
    db.flush()
    task = Task(category_id=cat.id, title=f"ssc-{key}", prompt="p")
    gen = Generator(slug=f"ssc-{key}", name=f"SSC-{key}")
    db.add_all([task, gen])
    db.flush()
    if species_slug is not None:
        db.add(ReconTask(task_id=task.id, species_slug=species_slug, species_name=species_slug))
    out = ModelOutput(
        task_id=task.id,
        generator_id=gen.id,
        asset_path="seed/ssc.glb",
        asset_format="glb",
        source=source,
        meta_json=json.dumps({"variant": "maize"}) if meta is None else meta,
    )
    db.add(out)
    db.flush()
    return out


def _card(fidelity=0.8, **over):
    card = {
        "species": "zea_mays",
        "botanical_fidelity": fidelity,
        "n_attributes": 1,
        "attributes": {"leaf_axis_count": {"status": "PASS", "extracted": 18, "expected": "16-20"}},
    }
    card.update(over)
    return card


def _row(db, output_id):
    return db.execute(select(OrganMetric).where(OrganMetric.output_id == output_id)).scalar_one()


# --- an error row never carries a fidelity --------------------------------------------------


@pytest.mark.parametrize(
    "bad_card",
    [
        {"detail": "Internal Server Error"},  # neither fidelity nor note
        ["not", "a", "card"],  # not an object at all
        "Internal Server Error",
    ],
    ids=["error-body", "list", "string"],
)
def test_a_rescore_that_errors_does_not_keep_the_previous_fidelity(bad_card):
    """The error paths of the write phase set status="error" without clearing the row: an output
    scored 0.8 last run and answered with an error body this run kept 0.8 beside "error". The
    difficulty scorecard reads botanical_fidelity without looking at status, so it kept counting
    a score the service had not given."""
    db = SessionLocal()
    try:
        out = _mk_output(db, f"stale-{type(bad_card).__name__}-{len(bad_card)}")
        m = structure_service.score_and_store(db, out, scorer=lambda r: _card(0.8))
        assert m.status == "scored" and m.botanical_fidelity == 0.8  # positive control

        m = structure_service.score_and_store(db, out, scorer=lambda r: bad_card)
        assert m.status == "error"
        assert m.botanical_fidelity is None
        # Nothing from the previous answer survives on the error row.
        assert m.n_attributes == 0 and json.loads(m.attributes) == {} and m.note == ""
    finally:
        db.rollback()
        db.close()


def test_a_card_that_fails_half_way_through_mapping_stores_no_fidelity():
    """Fields were assigned one by one inside the try: botanical_fidelity was set, then
    int(n_attributes) raised, and the row was stored as status="error" WITH the fidelity."""
    db = SessionLocal()
    try:
        out = _mk_output(db, "halfway")
        m = structure_service.score_and_store(
            db, out, scorer=lambda r: _card(0.9, n_attributes="two")
        )
        assert m.status == "error"
        assert m.botanical_fidelity is None
        assert "n_attributes" in m.detail
    finally:
        db.rollback()
        db.close()


# --- a card the board cannot render is this output's error ----------------------------------


@pytest.mark.parametrize(
    "fidelity",
    ["high", "0.9", True, float("nan"), float("inf"), -0.1, 1.5, 10**400, [0.9], {"v": 0.9}],
    ids=[
        "word",
        "numeric-string",
        "bool",
        "nan",
        "inf",
        "negative",
        "above-one",
        "huge-int",
        "list",
        "dict",
    ],
)
def test_a_fidelity_that_is_not_a_number_in_0_1_is_an_error(fidelity):
    """botanical_fidelity is documented as a number in [0, 1]. A word, a list or a dict made the
    db.flush() after the mapping try raise (see the batch test below); everything else was
    stored as status="scored": "0.9" and True were coerced to floats, NaN read back as a NULL
    beside "scored", and 1.5 or -0.1 went on the board as fidelities."""
    db = SessionLocal()
    try:
        out = _mk_output(db, f"fid-{fidelity!r}")
        m = structure_service.score_and_store(db, out, scorer=lambda r: _card(fidelity))
        assert m.status == "error"
        assert m.botanical_fidelity is None
        assert "botanical_fidelity" in m.detail
    finally:
        db.rollback()
        db.close()


@pytest.mark.parametrize("fidelity", [0, 0.0, 0.5, 1, 1.0])
def test_a_fidelity_in_0_1_is_still_scored(fidelity):
    """Positive control: the bounds themselves, and ints, are valid fidelities."""
    db = SessionLocal()
    try:
        out = _mk_output(db, f"fid-ok-{fidelity!r}")
        m = structure_service.score_and_store(db, out, scorer=lambda r: _card(fidelity))
        assert m.status == "scored"
        assert m.botanical_fidelity == float(fidelity)
    finally:
        db.rollback()
        db.close()


def test_one_word_fidelity_no_longer_aborts_rescore_all():
    """The batch-level consequence of the test above: a word fidelity reached the Float
    column's bind processor in the db.flush() OUTSIDE the mapping try, so score_and_store raised
    and rescore_all stopped there: every output after it went unscored and /admin/rescore 500'd."""
    db = SessionLocal()
    try:
        bad = _mk_output(db, "batch-word", species_slug=None)
        bad.asset_path = f"seed/ssc-batch-word-{bad.id}.glb"
        get_storage().save(
            f"seed/ssc-batch-word-{bad.id}__structure.json",
            json.dumps({"species": "ssc_word_species", "leaf_axis_count": 3}).encode(),
        )
        good = _mk_output(db, "batch-word-good")
        db.commit()

        def scorer(record):
            return _card("high") if record["species"] == "ssc_word_species" else _card(0.6)

        detail = structure_service.rescore_all(db, scorer=scorer)
        db.expire_all()
        assert _row(db, bad.id).status == "error"
        assert _row(db, bad.id).botanical_fidelity is None
        assert _row(db, good.id).status == "scored"
        assert _row(db, good.id).botanical_fidelity == 0.6
        assert detail["errors"] >= 1
    finally:
        db.rollback()
        db.close()


@pytest.mark.parametrize(
    "n_attributes",
    [10**20, -1, 2.5, True, "2", [2]],
    ids=["too-big", "negative", "fraction", "bool", "string", "list"],
)
def test_an_n_attributes_that_is_not_a_count_is_this_outputs_error(n_attributes):
    """n_attributes is a count. 10**20 passed int() and then failed the db.flush() OUTSIDE the
    try ("Python int too large to convert to SQLite INTEGER"): score_and_store raised, and
    rescore_all aborted for every output after it. The rest were stored as whatever int() made
    of them (-1, 2 for 2.5, 1 for True)."""
    db = SessionLocal()
    try:
        out = _mk_output(db, f"n-{n_attributes!r}")
        m = structure_service.score_and_store(
            db, out, scorer=lambda r: _card(0.5, n_attributes=n_attributes)
        )
        assert m.status == "error"
        assert m.botanical_fidelity is None
        assert "n_attributes" in m.detail
        db.flush()  # the row itself is storable
    finally:
        db.rollback()
        db.close()


@pytest.mark.parametrize("n_attributes", [None, 0, 3, 2.0])
def test_a_count_n_attributes_is_still_stored(n_attributes):
    db = SessionLocal()
    try:
        out = _mk_output(db, f"n-ok-{n_attributes!r}")
        m = structure_service.score_and_store(
            db, out, scorer=lambda r: _card(0.5, n_attributes=n_attributes)
        )
        assert m.status == "scored"
        assert m.n_attributes == int(n_attributes or 0)
    finally:
        db.rollback()
        db.close()


# OrganMetric.n_attributes is `Integer`, which Postgres compiles to a 4-byte INTEGER, and
# species_slug is String(64). SQLite stores any int and ignores VARCHAR widths, so these tests
# read the status the module assigns, not a database refusal this backend cannot produce.
_INT4_MAX = 2**31 - 1
_SLUG_WIDTH = OrganMetric.__table__.c.species_slug.type.length


@pytest.mark.parametrize(
    "n_attributes", [_INT4_MAX + 1, 3_000_000_000, 2**63 - 1], ids=["int4+1", "3e9", "int8-max"]
)
def test_an_n_attributes_past_the_postgres_integer_column_is_this_outputs_error(n_attributes):
    """A count between 2**31 and 2**63 passed the 64-bit bound and reached the flush, where
    Postgres refuses it ("integer out of range") outside any output's error handling, so
    rescore_all stopped for every output after it."""
    db = SessionLocal()
    try:
        out = _mk_output(db, f"n-int4-{n_attributes}")
        m = structure_service.score_and_store(
            db, out, scorer=lambda r: _card(0.5, n_attributes=n_attributes)
        )
        assert m.status == "error"
        assert m.botanical_fidelity is None and m.n_attributes == 0
        assert m.detail == f"structure scorer n_attributes is not a count ({n_attributes!r})"
    finally:
        db.rollback()
        db.close()


def test_an_n_attributes_at_the_postgres_integer_maximum_is_still_stored():
    """Positive control: the column's own maximum is a count it holds."""
    db = SessionLocal()
    try:
        out = _mk_output(db, "n-int4-max")
        m = structure_service.score_and_store(
            db, out, scorer=lambda r: _card(0.5, n_attributes=_INT4_MAX)
        )
        assert m.status == "scored" and m.n_attributes == _INT4_MAX
    finally:
        db.rollback()
        db.close()


def test_an_echoed_species_wider_than_the_slug_column_is_this_outputs_error():
    """The echoed species is stored as species_slug, a VARCHAR(64): a longer one failed the
    flush on Postgres, outside any output's error handling."""
    species = "z" * (_SLUG_WIDTH + 1)
    db = SessionLocal()
    try:
        out = _mk_output(db, "echo-wide")
        m = structure_service.score_and_store(db, out, scorer=lambda r: _card(species=species))
        assert m.status == "error" and m.botanical_fidelity is None
        assert m.species_slug == "zea_mays"
        assert m.detail == (
            f"structure scorer species is longer than its column ({_SLUG_WIDTH + 1} > "
            f"{_SLUG_WIDTH})"
        )
    finally:
        db.rollback()
        db.close()


def test_an_echoed_species_as_wide_as_the_slug_column_is_still_stored():
    """Positive control: a species exactly the column's width is stored as the slug."""
    species = "z" * _SLUG_WIDTH
    db = SessionLocal()
    try:
        out = _mk_output(db, "echo-wide-ok")
        m = structure_service.score_and_store(db, out, scorer=lambda r: _card(species=species))
        assert m.status == "scored" and m.species_slug == species
    finally:
        db.rollback()
        db.close()


@pytest.mark.parametrize("attributes", [["leaf_axis_count"], "PASS", 3])
def test_attributes_that_are_not_an_object_are_this_outputs_error(attributes):
    """The /benchmark template iterates organ_attributes.items(). A list was json.dumps'd into
    the row as status="scored", and rendering the board for the task then raised UndefinedError
    (a list has no .items): one bad card 500'd the whole page."""
    db = SessionLocal()
    try:
        out = _mk_output(db, f"attrs-{attributes!r}")
        m = structure_service.score_and_store(
            db, out, scorer=lambda r: _card(0.5, attributes=attributes)
        )
        assert m.status == "error"
        assert m.botanical_fidelity is None
        assert "attributes" in m.detail
        assert json.loads(m.attributes) == {}
    finally:
        db.rollback()
        db.close()


def test_a_no_reference_card_without_attributes_is_still_no_reference():
    """Positive control: the live no-reference card carries no attributes at all."""
    db = SessionLocal()
    try:
        out = _mk_output(db, "noref-ok")
        card = {"species": "rosa_canina", "botanical_fidelity": None, "note": "no reference"}
        m = structure_service.score_and_store(db, out, scorer=lambda r: card)
        assert m.status == "no_reference" and m.botanical_fidelity is None
        assert m.note == "no reference" and json.loads(m.attributes) == {}
        assert m.species_slug == "rosa_canina"
    finally:
        db.rollback()
        db.close()


@pytest.mark.parametrize("species", [["zea_mays"], {"slug": "zea_mays"}, 7])
def test_an_echoed_species_that_is_not_a_name_is_this_outputs_error(species):
    """The card's species is stored as the row's slug: a list was stored as "['zea_mays']"."""
    db = SessionLocal()
    try:
        out = _mk_output(db, f"echo-{species!r}")
        m = structure_service.score_and_store(db, out, scorer=lambda r: _card(species=species))
        assert m.status == "error" and m.botanical_fidelity is None
        assert "species" in m.detail
    finally:
        db.rollback()
        db.close()


@pytest.mark.parametrize("species", [None, ""])
def test_a_card_without_a_species_keeps_the_resolved_slug(species):
    """Positive control: no echoed species falls back to the slug resolved from the record."""
    db = SessionLocal()
    try:
        out = _mk_output(db, f"echo-ok-{species!r}")
        m = structure_service.score_and_store(db, out, scorer=lambda r: _card(species=species))
        assert m.status == "scored" and m.species_slug == "zea_mays"
    finally:
        db.rollback()
        db.close()


# --- scoring switched off is not every output's error ---------------------------------------


def test_rescore_with_scoring_disabled_keeps_the_promoted_scores(monkeypatch):
    """The public instance runs with scoring off: its scores are promoted, never recomputed.
    /admin/rescore there called rescore_all with the default scorer, which raised
    ScoringDisabled for every output, and each one was stored as that output's error: every
    promoted organ score was overwritten with status="error" and a null fidelity."""
    db = SessionLocal()
    try:
        out = _mk_output(db, "disabled")
        structure_service.score_and_store(db, out, scorer=lambda r: _card(0.7))
        db.commit()
        monkeypatch.setattr(config, "SCORING_ENABLED", False)

        detail = structure_service.rescore_all(db)

        db.expire_all()
        m = _row(db, out.id)
        assert m.status == "scored" and m.botanical_fidelity == 0.7
        assert "scoring disabled" in detail["disabled"]
        assert detail["errors"] == 0
    finally:
        db.close()


def test_score_and_store_with_scoring_disabled_raises_and_writes_nothing(monkeypatch):
    db = SessionLocal()
    try:
        out = _mk_output(db, "disabled-one")
        monkeypatch.setattr(config, "SCORING_ENABLED", False)
        with pytest.raises(structure_service.ScoringDisabled):
            structure_service.score_and_store(db, out)
        rows = db.execute(select(OrganMetric).where(OrganMetric.output_id == out.id)).all()
        assert rows == []
    finally:
        db.rollback()
        db.close()


def test_rescore_with_scoring_enabled_has_no_disabled_key():
    """Positive control: a normal run reports the same four keys it always did."""
    db = SessionLocal()
    try:
        _mk_output(db, "enabled")
        db.commit()
        detail = structure_service.rescore_all(db, scorer=lambda r: _card(0.6))
        assert set(detail) == {"outputs", "scored", "errors", "skipped"}
        assert detail["scored"] + detail["errors"] + detail["skipped"] == detail["outputs"]
    finally:
        db.close()


# --- resolve_record failures name the output -------------------------------------------------


@pytest.mark.parametrize(
    "meta", ["[]", "null", '"maize"', "3"], ids=["list", "null", "string", "number"]
)
def test_a_meta_json_that_is_not_an_object_is_a_value_error_naming_the_output(meta):
    """resolve_record raises ValueError naming the output for a corrupt meta_json, but a
    meta_json that parsed to a non-object raised AttributeError ("'list' object has no attribute
    'get'"), which neither said what was wrong nor matched the documented exception."""
    db = SessionLocal()
    try:
        out = _mk_output(db, f"meta-{meta}", species_slug=None, meta=meta)
        with pytest.raises(
            ValueError, match=rf"output {out.id}: meta_json is a \w+, not an object"
        ):
            structure_service.resolve_record(db, out)
    finally:
        db.rollback()
        db.close()


def test_an_unhashable_variant_is_a_value_error_naming_the_output():
    db = SessionLocal()
    try:
        out = _mk_output(db, "meta-variant-list", species_slug=None, meta='{"variant": ["x"]}')
        with pytest.raises(ValueError, match=f"output {out.id}: meta_json variant"):
            structure_service.resolve_record(db, out)
    finally:
        db.rollback()
        db.close()


@pytest.mark.parametrize("variant", [5, 0, False, "oak"])
def test_a_variant_that_names_no_species_is_still_na(variant):
    """Positive control: a scalar variant that maps to no species stays N/A (no record), as it
    always was; only the unhashable ones, which raised TypeError, are rejected."""
    db = SessionLocal()
    try:
        meta = json.dumps({"variant": variant})
        out = _mk_output(db, f"meta-variant-{variant!r}", species_slug=None, meta=meta)
        assert structure_service.resolve_record(db, out) == (None, "")
        assert structure_service.score_and_store(db, out, scorer=lambda r: _card()) is None
    finally:
        db.rollback()
        db.close()


@pytest.mark.parametrize("species", [None, 7, ["zea_mays"], "", "   "])
def test_a_sidecar_whose_species_is_not_a_name_is_this_outputs_error(species):
    """A sidecar's species becomes the stored slug: {"species": null} was slugged as "none"
    and posted on, and a list became "['zea_mays']"."""
    db = SessionLocal()
    try:
        out = _mk_output(db, f"sidecar-{species!r}", species_slug=None)
        out.asset_path = f"seed/ssc-sidecar-{out.id}.glb"
        get_storage().save(
            f"seed/ssc-sidecar-{out.id}__structure.json",
            json.dumps({"species": species, "leaf_axis_count": 3}).encode(),
        )
        db.flush()
        with pytest.raises(ValueError, match=f"output {out.id}: structure sidecar species"):
            structure_service.resolve_record(db, out)
        posted = []
        m = structure_service.score_and_store(db, out, scorer=posted.append)
        assert posted == [] and m.status == "error" and m.species_slug == ""
    finally:
        db.rollback()
        db.close()


def _sidecar_output(db, key, species):
    out = _mk_output(db, key, species_slug=None)
    out.asset_path = f"seed/ssc-sidecar-{out.id}.glb"
    get_storage().save(
        f"seed/ssc-sidecar-{out.id}__structure.json",
        json.dumps({"species": species, "leaf_axis_count": 3}).encode(),
    )
    db.flush()
    return out


def test_a_sidecar_species_wider_than_the_slug_column_is_this_outputs_error():
    """The sidecar's slug is stored as species_slug, a VARCHAR(64): a longer one was posted to
    the scorer and then failed the flush on Postgres, outside any output's error handling."""
    db = SessionLocal()
    try:
        out = _sidecar_output(db, "sidecar-wide", "Z" * (_SLUG_WIDTH + 1))
        posted = []
        m = structure_service.score_and_store(db, out, scorer=posted.append)
        assert posted == [] and m.status == "error" and m.species_slug == ""
        assert m.detail == (
            f"output {out.id}: structure sidecar species is longer than the slug column "
            f"({_SLUG_WIDTH + 1} > {_SLUG_WIDTH})"
        )
    finally:
        db.rollback()
        db.close()


def test_a_sidecar_species_as_wide_as_the_slug_column_is_still_scored():
    """Positive control: a sidecar species exactly the column's width (after the strip) is
    slugged and posted."""
    db = SessionLocal()
    try:
        out = _sidecar_output(db, "sidecar-wide-ok", "  " + "Z" * _SLUG_WIDTH + " ")
        posted = []
        m = structure_service.score_and_store(
            db, out, scorer=lambda r: posted.append(r) or _card(species=None)
        )
        assert len(posted) == 1 and m.status == "scored"
        assert m.species_slug == "z" * _SLUG_WIDTH
    finally:
        db.rollback()
        db.close()


def test_a_sidecar_with_a_binomial_species_resolves_its_slug():
    """Positive control: a sidecar's binomial is slugged and the record is posted verbatim."""
    db = SessionLocal()
    try:
        out = _mk_output(db, "sidecar-ok", species_slug=None)
        out.asset_path = f"seed/ssc-sidecar-{out.id}.glb"
        sidecar = {"species": " Zea mays ", "leaf_axis_count": 3}
        get_storage().save(
            f"seed/ssc-sidecar-{out.id}__structure.json", json.dumps(sidecar).encode()
        )
        db.flush()
        record, slug = structure_service.resolve_record(db, out)
        assert record == sidecar and slug == "zea_mays"
    finally:
        db.rollback()
        db.close()


def test_the_output_prefix_is_not_matched_by_a_longer_output_id(monkeypatch):
    """The detail was left unprefixed whenever the message merely CONTAINED "output <id>", so
    for output 1 a message about "output 12" was stored as if it named output 1 already."""
    db = SessionLocal()
    try:
        out = _mk_output(db, "prefix")

        def boom(_db, o):
            raise RuntimeError(f"storage read failed for output {o.id}7")

        monkeypatch.setattr(structure_service, "resolve_record", boom)
        m = structure_service.score_and_store(db, out, scorer=lambda r: _card())
        assert m.detail == f"output {out.id}: storage read failed for output {out.id}7"
    finally:
        db.rollback()
        db.close()


def test_a_message_that_already_names_the_output_is_not_prefixed_twice():
    """Positive control for the test above: resolve_record's own message is stored as is."""
    db = SessionLocal()
    try:
        out = _mk_output(db, "prefix-ok", species_slug=None, meta="{")
        m = structure_service.score_and_store(db, out, scorer=lambda r: _card())
        assert m.detail.startswith(f"output {out.id}: meta_json is not valid JSON")
        assert m.detail.count(f"output {out.id}:") == 1
    finally:
        db.rollback()
        db.close()


# --- paths the suite did not reach (coverage) ------------------------------------------------


def test_the_default_scorer_posts_the_record_to_the_configured_scorer(monkeypatch):
    """With scoring on, the default scorer hands the record to recon_client.score_structure at
    config.RECON_SCORER_URL (mocked here: no network)."""
    calls = []

    def fake_score_structure(record, *, base_url):
        calls.append((record, base_url))
        return _card(0.4)

    monkeypatch.setattr(config, "SCORING_ENABLED", True)
    monkeypatch.setattr(config, "RECON_SCORER_URL", "http://scorer.invalid:1")
    monkeypatch.setattr(structure_service, "score_structure", fake_score_structure)
    db = SessionLocal()
    try:
        out = _mk_output(db, "default-scorer")
        m = structure_service.score_and_store(db, out)
        assert m.status == "scored" and m.botanical_fidelity == 0.4
        assert len(calls) == 1
        record, base_url = calls[0]
        assert base_url == "http://scorer.invalid:1"
        assert record["species"] == "zea_mays" and record["leaf_axis_count"] == 18
    finally:
        db.rollback()
        db.close()


def test_an_unreachable_scorer_through_the_real_client_is_this_outputs_error(monkeypatch):
    """The real recon_client.score_structure, with httpx.post mocked to refuse the connection:
    the ScorerError it raises is recorded on the row, not raised."""
    import httpx

    def refuse(*_a, **_k):
        raise httpx.ConnectError("connection refused")

    monkeypatch.setattr(config, "SCORING_ENABLED", True)
    monkeypatch.setattr(config, "RECON_SCORER_URL", "http://scorer.invalid:1")
    monkeypatch.setattr(httpx, "post", refuse)
    db = SessionLocal()
    try:
        out = _mk_output(db, "refused")
        m = structure_service.score_and_store(db, out)
        assert m.status == "error" and m.botanical_fidelity is None
        assert "connection refused" in m.detail and "scorer.invalid" in m.detail
    finally:
        db.rollback()
        db.close()


def test_a_scorer_that_raises_anything_else_is_this_outputs_error():
    db = SessionLocal()
    try:
        out = _mk_output(db, "raises")

        def boom(_record):
            raise KeyError("leaf_axis_count")

        m = structure_service.score_and_store(db, out, scorer=boom)
        assert m.status == "error" and "leaf_axis_count" in m.detail
        assert m.species_slug == "zea_mays"
    finally:
        db.rollback()
        db.close()


def test_rescore_all_skips_non_mesh_outputs_and_reads_the_format_case_blind():
    db = SessionLocal()
    try:
        pdb = _mk_output(db, "fmt-pdb")
        pdb.asset_format = "pdb"
        upper = _mk_output(db, "fmt-upper")
        upper.asset_format = "GLB"
        db.commit()
        detail = structure_service.rescore_all(db, scorer=lambda r: _card(0.3))
        assert detail["skipped"] >= 1
        rows = {
            m.output_id: m
            for m in db.execute(
                select(OrganMetric).where(OrganMetric.output_id.in_([pdb.id, upper.id]))
            ).scalars()
        }
        assert pdb.id not in rows
        assert rows[upper.id].status == "scored" and rows[upper.id].botanical_fidelity == 0.3
    finally:
        db.close()
