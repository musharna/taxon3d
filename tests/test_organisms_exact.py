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
