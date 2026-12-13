"""Exact values for every function in `app.organisms`, the per-organism pages (#195).

tests/test_organism_pages.py pins the decisions behind these pages (one page per organism, the
gallery key, no hidden generator, no rank in the description) against the suite's shared
database, so its assertions are about membership: a name is on the page, a count is above zero.
The nightly mutation run found what that leaves open: the counts, the ordering, the fallbacks and
the exact text could all change unseen. Every assertion here compares whole returned values to
literals.

The database tests get a private in-memory database. The shared one holds tasks, generators and
votes other modules commit, and `organism_index` and `generator_display_names` read the whole
table, so an exact list or name on it could not tell a right answer from a wrong one.
"""

from __future__ import annotations


from app import organisms


def test_breadcrumbs_is_the_three_step_trail_with_absolute_urls():
    org = {"binomial": "Zea mays", "slug": "zea-mays"}

    assert organisms.breadcrumbs(org, "https://example.test") == {
        "@context": "https://schema.org",
        "@type": "BreadcrumbList",
        "itemListElement": [
            {
                "@type": "ListItem",
                "position": 1,
                "name": "Home",
                "item": "https://example.test/",
            },
            {
                "@type": "ListItem",
                "position": 2,
                "name": "Organisms",
                "item": "https://example.test/organisms",
            },
            {
                "@type": "ListItem",
                "position": 3,
                "name": "Zea mays",
                "item": "https://example.test/organisms/zea-mays",
            },
        ],
    }


def _org(n_outputs, paradigms):
    return {
        "binomial": "Zea mays",
        "n_outputs": n_outputs,
        "models": [{"paradigm": p} for p in paradigms],
    }


def test_meta_description_counts_outputs_generators_and_methods_in_plural():
    text = organisms.meta_description(_org(5, ["image_recon", "image_recon", "text_native"]))

    assert text == (
        "Zea mays: 5 AI-generated 3D models from 3 generators, across 2 generation methods, "
        "compared blind against reference photographs of the real organism on Taxon3D."
    )


def test_meta_description_uses_the_singular_for_exactly_one():
    text = organisms.meta_description(_org(1, ["image_recon"]))

    assert text == (
        "Zea mays: 1 AI-generated 3D model from 1 generator, across 1 generation method, "
        "compared blind against reference photographs of the real organism on Taxon3D."
    )


def test_meta_description_leaves_out_the_methods_clause_when_no_model_has_a_paradigm():
    # Untagged generators ("" paradigm) are not a generation method.
    text = organisms.meta_description(_org(2, ["", ""]))
    assert text == (
        "Zea mays: 2 AI-generated 3D models from 2 generators, "
        "compared blind against reference photographs of the real organism on Taxon3D."
    )
    # Zero is plural too, and a page with no models has no methods clause either.
    assert organisms.meta_description(_org(0, [])) == (
        "Zea mays: 0 AI-generated 3D models from 0 generators, "
        "compared blind against reference photographs of the real organism on Taxon3D."
    )
    # One tagged model among untagged ones is one method.
    assert organisms.meta_description(_org(3, ["", "video", ""])) == (
        "Zea mays: 3 AI-generated 3D models from 3 generators, across 1 generation method, "
        "compared blind against reference photographs of the real organism on Taxon3D."
    )
