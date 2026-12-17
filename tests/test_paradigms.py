from __future__ import annotations

from app import paradigms


def test_vocabulary_and_validity():
    for p in ("image_recon", "capture_scan", "procedural_llm", "procedural_expert", "retrieval"):
        assert p in paradigms.PARADIGMS and p in paradigms.BACKFILL_PARADIGMS
    for p in ("text_native", "video", "texturing", "agentic", "sketch"):
        assert p in paradigms.PARADIGMS and p not in paradigms.BACKFILL_PARADIGMS
    assert paradigms.is_valid_paradigm("image_recon") is True
    assert paradigms.is_valid_paradigm("nope") is False


def test_display_names_cover_all():
    for p in paradigms.PARADIGMS:
        assert p in paradigms.DISPLAY_NAMES and paradigms.DISPLAY_NAMES[p]


def test_same_paradigm():
    assert paradigms.same_paradigm("image_recon", "image_recon") is True
    assert paradigms.same_paradigm("image_recon", "retrieval") is False
    # two empties (pre-backfill) count as same group; empty vs tagged does not
    assert paradigms.same_paradigm("", "") is True
    assert paradigms.same_paradigm("", "image_recon") is False


# --- Text→3D slugs classify as text_native on the slug alone -------------------------------
#
# `ingest.register_output` classifies every new generator from its slug (plus `source=` when the
# caller passes one). `scripts/generate_api_text.py` sets `out.source = "api:text:..."` only AFTER
# register_output returns, so the generator is created and classified from the slug alone. The
# slug-keyword rules read "hunyuan" / "tripo" / "meshy" as image_recon, so four of the seven text
# providers were filed on the Image→3D board (and the two Rodin ones left blank), and
# upsert_generator / promote both keep a non-blank paradigm, so the wrong tag stuck.


def _text_provider_slugs() -> list[str]:
    from app.image3d import TEXT_PROVIDERS

    return sorted(TEXT_PROVIDERS)


def test_text_provider_slugs_classify_as_text_native_without_a_source():
    slugs = _text_provider_slugs()
    assert len(slugs) >= 7  # the registry this test is driven by is not empty
    got = {s: paradigms.classify_paradigm(s, "model", set()) for s in slugs}
    assert got == dict.fromkeys(slugs, "text_native")


def test_image_provider_slugs_still_classify_as_image_recon():
    """Positive control: the image→3D siblings of the text slugs keep their keyword rule."""
    for slug in ("fal:hunyuan3d-v3", "fal:meshy-v6", "fal:triposr", "replicate:trellis2"):
        assert paradigms.classify_paradigm(slug, "model", set()) == "image_recon", slug


def test_a_source_prefix_still_outranks_the_text_slug_rule():
    """The text-slug rule is a SLUG rule: an explicit source prefix still wins over it."""
    assert paradigms.classify_paradigm("fal:x-text", "model", {"api:fal:x"}) == "image_recon"
    assert paradigms.classify_paradigm("fal:x-text", "model", {"found:x"}) == "retrieval"
    assert (
        paradigms.classify_paradigm("fal:x-text", "model", {"api:text:fal:x-text"}) == "text_native"
    )
    # and the LLM code-gen slug prefix stays first
    assert paradigms.classify_paradigm("openrouter-x-text", "model", set()) == "procedural_llm"


def test_only_a_whole_text_suffix_counts():
    # "-text" must be the final hyphen token, not any substring
    assert paradigms.classify_paradigm("fal:meshy-v6-texture", "model", set()) == "image_recon"
    assert paradigms.classify_paradigm("fal:meshy-v6-text-v2", "model", set()) == "image_recon"
    assert paradigms.classify_paradigm("fal:meshytext", "model", set()) == "image_recon"


def test_generate_api_text_files_its_generator_under_text_native(db_session):
    """End to end through the real caller, provider mocked (no network, no paid API)."""
    import trimesh
    from sqlalchemy import select

    from app.models import Category, Generator, Task
    from scripts.generate_api_text import generate_api_text

    db = db_session
    slug = "fal:meshy-v6-text"
    assert db.execute(select(Generator).where(Generator.slug == slug)).scalars().first() is None
    cat = Category(slug="paradigms-text-e2e", name="P")
    db.add(cat)
    db.flush()
    db.add(Task(category_id=cat.id, title="paradigms text e2e", prompt="p"))
    db.flush()

    def fake_provider(prompt, *, api_key):
        return trimesh.creation.box().export(file_type="glb")

    report = generate_api_text(
        db,
        "a tomato plant",
        providers={slug: (fake_provider, "FAL_KEY", "Meshy v6 text (fal)")},
        env={"FAL_KEY": "k"},
        task_title="paradigms text e2e",
    )
    assert report["generated"] == 1
    gen = db.execute(select(Generator).where(Generator.slug == slug)).scalars().one()
    assert gen.paradigm == "text_native"
