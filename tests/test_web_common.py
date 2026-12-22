"""`app.web_common`: the shared web plumbing (category/kingdom scoping, the roadmap gate, the
internal-pages dependency, the hero counts, the URL template globals).

`_asset_url` has its own file, tests/test_static_asset_url.py. Everything here runs on the
suite's temp SQLite DB through the rolled-back `db_session` fixture; nothing reaches a network.
The kingdom map is monkeypatched to slugs no other test uses, so rows another test committed to
the shared DB cannot make a kingdom live (or not) behind these tests' backs, and the hero counts
are asserted as deltas over what was already there.
"""

from __future__ import annotations

import datetime as dt
import uuid

import pytest
from fastapi import HTTPException
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from starlette.requests import Request

from app import config, kingdoms
from app.models import Category, Comparison, Criterion, Generator, ModelOutput, Task, Vote
from app.web_common import (
    _abs_url,
    _effective_category_ids,
    _hero_stats,
    _kingdom_is_live,
    _board_category_id,
    _resolve_category_id,
    _roadmap_or_none,
    require_internal_pages,
    templates,
)


def _uid() -> str:
    return uuid.uuid4().hex[:10]


@pytest.fixture
def kmap(monkeypatch):
    """Point the three kingdoms at fresh category slugs, so only this test's rows count."""
    tag = _uid()
    slugs = {k: f"{k}-{tag}" for k in kingdoms.KINGDOMS}
    monkeypatch.setattr(
        kingdoms, "CATEGORY_SLUGS_IN", {k: frozenset({s}) for k, s in slugs.items()}
    )
    return slugs


def _category(db, slug: str) -> Category:
    cat = Category(slug=slug, name=slug)
    db.add(cat)
    db.flush()
    return cat


def _task(db, cat: Category, *, active: bool = True) -> Task:
    task = Task(category_id=cat.id, title=f"t-{_uid()}", prompt="p", active=active)
    db.add(task)
    db.flush()
    return task


def _generator(db, kind: str = "model") -> Generator:
    gen = Generator(slug=f"g-{_uid()}", name="g", kind=kind)
    db.add(gen)
    db.flush()
    return gen


def _output(db, task: Task, gen: Generator, *, hidden: bool = False) -> ModelOutput:
    out = ModelOutput(
        task_id=task.id,
        generator_id=gen.id,
        asset_path=f"x/{_uid()}.glb",
        hidden_at=dt.datetime(2026, 1, 1) if hidden else None,
    )
    db.add(out)
    db.flush()
    return out


def _request(kingdom: str) -> Request:
    req = Request(
        {
            "type": "http",
            "method": "GET",
            "path": "/leaderboard",
            "raw_path": b"/leaderboard",
            "query_string": b"",
            "headers": [(b"host", b"testserver")],
            "scheme": "http",
            "server": ("testserver", 80),
            "root_path": "",
        }
    )
    req.state.kingdom = kingdom
    return req


# --- _effective_category_ids ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("k_ids", "category_id", "expected"),
    [
        (None, None, None),  # no kingdom, no selector: unrestricted
        (None, 7, {7}),  # no kingdom: the selector alone
        ({1, 2}, None, {1, 2}),  # kingdom, no selector: the whole kingdom
        ({1, 2}, 2, {2}),  # in-kingdom selector narrows
        ({1, 2}, 9, set()),  # out-of-kingdom selector: an empty pool, never the whole kingdom
        (set(), None, set()),  # a kingdom with no categories yet: empty, not unrestricted
        (set(), 3, set()),
        ({0}, 0, {0}),  # id 0 is a real id, not "no selector"
        (None, 0, {0}),
    ],
)
def test_effective_category_ids_table(k_ids, category_id, expected):
    assert _effective_category_ids(k_ids, category_id) == expected


_ids = st.integers(min_value=-(2**31), max_value=2**31)


@settings(derandomize=True, max_examples=300)
@given(k_ids=st.none() | st.sets(_ids, max_size=8), category_id=st.none() | _ids)
def test_effective_category_ids_invariants(k_ids, category_id):
    """The pool is never wider than either restriction it combines, and None (unrestricted)
    only comes back when neither restriction is set."""
    snapshot = None if k_ids is None else set(k_ids)
    got = _effective_category_ids(k_ids, category_id)
    assert k_ids == snapshot, "the caller's kingdom set was mutated"
    if k_ids is None and category_id is None:
        assert got is None
        return
    assert got is not None
    if k_ids is not None:
        assert got <= k_ids
    if category_id is not None:
        assert got <= {category_id}
        # The intersection, exactly: nothing in both restrictions is dropped.
        if k_ids is None or category_id in k_ids:
            assert got == {category_id}
    else:
        assert got == k_ids


# --- _resolve_category_id -------------------------------------------------------------------


class _NoQuery:
    def execute(self, *_a, **_k):  # pragma: no cover - reaching it is the failure
        raise AssertionError("an unset or 'all' selector must not query the DB")


@pytest.mark.parametrize("slug", [None, "", "all"])
def test_resolve_category_unset_or_all_is_no_restriction_without_a_query(slug):
    assert _resolve_category_id(_NoQuery(), slug) is None


def test_resolve_category_known_and_unknown(db_session):
    cat = _category(db_session, f"cat-{_uid()}")
    assert _resolve_category_id(db_session, cat.slug) == cat.id
    # A slug no category has does not narrow the ballot pool. The results pages refuse it instead:
    # see test_board_category_refuses_only_a_slug_no_category_has.
    assert _resolve_category_id(db_session, f"nope-{_uid()}") is None
    # Slugs are matched exactly: case and surrounding space are not folded.
    assert _resolve_category_id(db_session, cat.slug.upper()) is None
    assert _resolve_category_id(db_session, f" {cat.slug} ") is None


def test_board_category_refuses_only_a_slug_no_category_has(db_session):
    cat = _category(db_session, f"cat-{_uid()}")
    assert _board_category_id(db_session, cat.slug) == cat.id
    assert [_board_category_id(db_session, every) for every in ("all", "", None)] == [None] * 3
    with pytest.raises(HTTPException) as refused:
        _board_category_id(db_session, f"nope-{_uid()}")
    assert (refused.value.status_code, refused.value.detail) == (404, "Unknown category")


@settings(
    derandomize=True,
    max_examples=60,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(slug=st.text(min_size=1, max_size=64).filter(lambda s: s != "all"))
def test_resolve_category_never_raises_on_arbitrary_text(db_session, slug):
    """`?category=` is user input: any text resolves to an existing id or to None. (Sharing the
    function-scoped `db_session` across examples is safe: every example only reads.)"""
    got = _resolve_category_id(db_session, slug)
    assert got is None or db_session.get(Category, got).slug == slug


# --- _kingdom_is_live -----------------------------------------------------------------------


@pytest.mark.parametrize("kingdom", ["all", "", "ALL", "not-a-kingdom", "  "])
def test_all_or_unknown_kingdom_is_always_live(db_session, kmap, kingdom):
    assert _kingdom_is_live(db_session, kingdom) is True


def test_kingdom_liveness_follows_its_active_tasks(db_session, kmap):
    # No category mapped to it exists yet.
    assert _kingdom_is_live(db_session, "animals") is False
    cat = _category(db_session, kmap["animals"])
    # A placeholder category with no tasks.
    assert _kingdom_is_live(db_session, "animals") is False
    _task(db_session, cat, active=False)
    # Only an inactive task.
    assert _kingdom_is_live(db_session, "animals") is False
    _task(db_session, cat, active=True)
    assert _kingdom_is_live(db_session, "animals") is True
    # The name is normalized the same way the middleware normalizes it.
    assert _kingdom_is_live(db_session, "  Animals ") is True
    # Another kingdom's task does not make this one live.
    assert _kingdom_is_live(db_session, "fungi") is False


def test_a_task_in_an_unmapped_category_makes_no_kingdom_live(db_session, kmap):
    _task(db_session, _category(db_session, f"unmapped-{_uid()}"))
    assert not any(_kingdom_is_live(db_session, k) for k in kingdoms.KINGDOMS)


# --- _roadmap_or_none -----------------------------------------------------------------------


def test_roadmap_gate_passes_all_without_a_query():
    assert _roadmap_or_none(_request("all"), _NoQuery()) is None


def test_roadmap_gate_passes_a_live_kingdom(db_session, kmap):
    _task(db_session, _category(db_session, kmap["fungi"]))
    assert _roadmap_or_none(_request("fungi"), db_session) is None


def test_roadmap_gate_renders_the_roadmap_for_a_kingdom_not_live(db_session, kmap):
    resp = _roadmap_or_none(_request("animals"), db_session)
    assert resp is not None
    assert resp.template.name == "_kingdom_roadmap.html"
    assert resp.context["kingdom"] == "animals"
    assert resp.context["kingdom_label"] == "Animals"
    body = resp.body.decode()
    assert "Animals are next on the roadmap" in body


# --- require_internal_pages -----------------------------------------------------------------


def test_internal_pages_404_on_the_public_instance_and_pass_on_the_internal(monkeypatch):
    monkeypatch.setattr(config, "INTERNAL_PAGES_ENABLED", False)
    with pytest.raises(HTTPException) as exc:
        require_internal_pages()
    assert exc.value.status_code == 404
    # Read live: flipping the flag takes effect without a re-import.
    monkeypatch.setattr(config, "INTERNAL_PAGES_ENABLED", True)
    assert require_internal_pages() is None


# --- _hero_stats ----------------------------------------------------------------------------


def test_hero_stats_counts_what_is_on_display(db_session, kmap):
    before = _hero_stats(db_session)
    assert before["kingdoms_live"] == 0  # kmap: no task is in any kingdom yet

    plants = _category(db_session, kmap["plants"])
    live = _task(db_session, plants)
    _task(db_session, plants, active=False)
    model, model2 = _generator(db_session), _generator(db_session)
    human = _generator(db_session, kind="human")
    _generator(db_session, kind="baseline")
    _output(db_session, live, model)
    _output(db_session, live, model2)
    _output(db_session, live, human)
    _output(db_session, live, model, hidden=True)

    crit = Criterion(slug=f"c-{_uid()}", name="c")
    db_session.add(crit)
    db_session.flush()
    o1, o2 = _output(db_session, live, model), _output(db_session, live, model2)
    cmp_ = Comparison(
        task_id=live.id,
        output_a_id=o1.id,
        output_b_id=o2.id,
        criterion_id=crit.id,
        session_id="s",
    )
    db_session.add(cmp_)
    db_session.flush()
    db_session.add(Vote(comparison_id=cmp_.id, winner="a", session_id="s"))
    db_session.flush()

    after = _hero_stats(db_session)
    # Visible outputs only (the hidden one is not on display), whoever made them.
    assert after["outputs_count"] - before["outputs_count"] == 5
    # Generators of kind "model" only; humans and baselines are not models.
    assert after["models_count"] - before["models_count"] == 2
    # Active tasks only.
    assert after["tasks_count"] - before["tasks_count"] == 1
    assert after["total_votes"] - before["total_votes"] == 1
    assert after["kingdoms_live"] == 1
    assert set(after) == {
        "total_votes",
        "outputs_count",
        "models_count",
        "tasks_count",
        "kingdoms_live",
    }


# --- URL globals ----------------------------------------------------------------------------


def test_abs_url_joins_onto_the_base(monkeypatch):
    monkeypatch.setattr(config, "PUBLIC_BASE_URL", "https://example.org")
    assert _abs_url("/leaderboard") == "https://example.org/leaderboard"
    assert _abs_url("leaderboard") == "https://example.org/leaderboard"
    assert _abs_url("//leaderboard") == "https://example.org/leaderboard"
    assert _abs_url("/") == "https://example.org/"
    assert _abs_url("") == "https://example.org/"
    # A query string a caller built is kept as given.
    assert _abs_url("/og/leaderboard.png?scope=all") == (
        "https://example.org/og/leaderboard.png?scope=all"
    )


@settings(
    derandomize=True,
    max_examples=200,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(path=st.text(max_size=40))
def test_abs_url_invariants(monkeypatch, path):
    """One slash between base and path whatever the input's leading slashes, and the rest of
    the path is untouched. (Every example sets the same base, so sharing `monkeypatch` is safe.)"""
    monkeypatch.setattr(config, "PUBLIC_BASE_URL", "https://example.org")
    got = _abs_url(path)
    assert got == "https://example.org/" + path.lstrip("/")
    assert _abs_url("/" + path) == got
    assert not got[len("https://example.org/") :].startswith("/")


def test_live_template_globals_follow_config(monkeypatch):
    g = templates.env.globals
    monkeypatch.setattr(config, "INTERNAL_PAGES_ENABLED", True)
    assert g["internal_pages"]() is True
    monkeypatch.setattr(config, "INTERNAL_PAGES_ENABLED", False)
    assert g["internal_pages"]() is False
    monkeypatch.setattr(config, "GOOGLE_SITE_VERIFICATION", "gsv")
    monkeypatch.setattr(config, "BING_SITE_VERIFICATION", "bsv")
    monkeypatch.setattr(config, "CF_ANALYTICS_TOKEN", "cft")
    assert g["google_site_verification"]() == "gsv"
    assert g["bing_site_verification"]() == "bsv"
    assert g["cf_analytics_token"]() == "cft"
    monkeypatch.setattr(config, "REQUIRE_CAPTCHA", "")
    monkeypatch.setattr(config, "CAPTCHA_PROVIDER", "turnstile")
    monkeypatch.setattr(config, "CAPTCHA_SITE_KEY", "k")
    assert g["captcha"]() == {"enabled": False, "provider": "turnstile", "site_key": "k"}
    monkeypatch.setattr(config, "REQUIRE_CAPTCHA", True)
    assert g["captcha"]()["enabled"] is True
