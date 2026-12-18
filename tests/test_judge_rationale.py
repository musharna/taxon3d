"""`app.judge.parse_verdict` on a rationale that is null or not a string.

`JudgeVote.rationale` is a NOT NULL text column, and both judge drivers in scripts/judge_vlm.py
store parse_verdict's rationale there unchanged. parse_verdict returned any JSON value the tool
call carried: `"rationale": true` was stored as the text "1" (SQLite's text affinity), and
`"rationale": null` came back as `(winner, None)` against its `tuple[str, str]`, reaching the
column as "" only because the ORM fills the default for a None. Now a null is "" and any other
non-string is a ValueError, as in traits.parse_traits; each driver drops only that one vote.
The judge here is an in-process stand-in: no network, no key.
"""

from __future__ import annotations

import re
from types import SimpleNamespace as NS

import pytest

import scripts.judge_vlm as jv
from app import judge
from app.models import JudgeVote
from tests import _service_db as sdb


def _resp(tool_input):
    return NS(content=[NS(type="tool_use", name="record_verdict", input=tool_input)])


def test_parse_verdict_reads_a_null_rationale_as_none_given():
    # Positive control: a string rationale comes back as sent, an absent one as "".
    assert judge.parse_verdict(_resp({"winner": "a", "rationale": "A is whole."})) == (
        "a",
        "A is whole.",
    )
    assert judge.parse_verdict(_resp({"winner": "b"})) == ("b", "")
    assert judge.parse_verdict(_resp({"winner": "tie", "rationale": None})) == ("tie", "")


@pytest.mark.parametrize(
    ("rationale", "kind"),
    [({"why": "x"}, "dict"), (["x"], "list"), (3, "int"), (True, "bool"), (1.5, "float")],
)
def test_parse_verdict_refuses_a_rationale_that_is_not_a_string(rationale, kind):
    msg = f"record_verdict: rationale is {kind}, not a string"
    with pytest.raises(ValueError, match=f"^{re.escape(msg)}$"):
        judge.parse_verdict(_resp({"winner": "a", "rationale": rationale}))


class _Batches:
    """client.messages.batches stand-in: every request ends 'succeeded' with record_verdict
    winner 'a' and the next rationale from `rationales`, in submission order."""

    def __init__(self, rationales):
        self._rationales = list(rationales)
        self._reqs = []

    def create(self, requests):
        self._reqs = list(requests)
        return NS(id="batch_1")

    def retrieve(self, batch_id):
        return NS(id=batch_id, processing_status="ended")

    def results(self, batch_id):
        for req, rationale in zip(self._reqs, self._rationales, strict=True):
            message = _resp({"winner": "a", "rationale": rationale})
            yield NS(custom_id=req["custom_id"], result=NS(type="succeeded", message=message))


@pytest.fixture
def db():
    s = sdb.new_db()
    yield s
    sdb.close_db(s)


def _work(db, n_outputs):
    c = sdb.cat(db, "jr-cat")
    t = sdb.task(db, c)
    cr = sdb.crit(db)
    outs = [sdb.out(db, t, sdb.gen(db, f"jr-g{i}")) for i in range(n_outputs)]
    db.commit()
    items = []
    for i in range(n_outputs):
        for j in range(i + 1, n_outputs):
            a, b = outs[i].id, outs[j].id
            items.append(
                {
                    "task_id": t.id,
                    "output_a_id": a,
                    "output_b_id": b,
                    "criterion_id": cr.id,
                    "criterion_slug": cr.slug,
                    "condition": "multi4",
                    "swap_group": judge.swap_group_id(t.id, a, b, cr.id, "multi4"),
                }
            )
    return items


def test_batch_api_stores_a_null_rationale_and_drops_only_the_bad_one(db):
    work = _work(db, 3)  # three pairs, one ordered row each
    res = jv.run_batch_api(
        db,
        sheet_b64=lambda oid, cond: "QQ==",
        batches_client=_Batches(["A is whole.", None, True]),
        work=work,
        sleep_fn=lambda *_: None,
    )
    # `true` is that vote's error alone (it was stored as the rationale "1"); the null one is a
    # vote with no rationale, and the good one is untouched.
    assert res == {"written": 2, "skipped": 0, "errors": 1}
    stored = {
        (v.output_a_id, v.output_b_id): (v.winner, v.rationale) for v in db.query(JudgeVote).all()
    }
    pairs = [(w["output_a_id"], w["output_b_id"]) for w in work]
    assert stored == {pairs[0]: ("a", "A is whole."), pairs[1]: ("a", "")}


class _Client:
    """anthropic.Anthropic stand-in for judge_pair: answers each call with the next tool input."""

    def __init__(self, inputs):
        self._inputs = list(inputs)
        self.messages = self

    def create(self, **_kwargs):
        return _resp(self._inputs.pop(0))


def test_sync_run_stores_a_null_rationale_through_judge_pair(db):
    work = _work(db, 2)
    client = _Client([{"winner": "b", "rationale": None}])

    def judge_fn(species, prompt, cname, cdesc, a_b64, b_b64):
        return judge.judge_pair(
            client,
            species=species,
            prompt=prompt,
            criterion_name=cname,
            criterion_desc=cdesc,
            sheet_a_b64=a_b64,
            sheet_b_b64=b_b64,
        )

    res = jv.run_batch(db, judge_fn=judge_fn, sheet_b64=lambda oid, cond: "QQ==", work=work)
    assert res == {"written": 1, "skipped": 0, "errors": 0}
    assert [(v.winner, v.rationale) for v in db.query(JudgeVote).all()] == [("b", "")]
