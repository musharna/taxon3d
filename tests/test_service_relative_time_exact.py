"""Exact values for `service._relative_time`, the "updated 2h ago" text of the kingdom stats strip.

It reads the wall clock, and no test pinned it, so every unit's edge (59/60 s, 59/60 min, 23/24 h),
the floor division, the clamp for a future time and the naive-is-UTC reading could change unseen.
The clock here is a stand-in for `service.dt` whose `datetime.now` returns one fixed instant.
"""

from __future__ import annotations

import datetime as real_dt
import types

import pytest

from app import service

NOW = real_dt.datetime(2026, 6, 1, 12, 0, 0, tzinfo=real_dt.timezone.utc)


class _FixedDatetime(real_dt.datetime):
    calls: list = []

    @classmethod
    def now(cls, tz=None):
        cls.calls.append(tz)
        return NOW.astimezone(tz) if tz is not None else NOW.replace(tzinfo=None)


@pytest.fixture(autouse=True)
def fixed_clock(monkeypatch):
    _FixedDatetime.calls = []
    stand_in = types.SimpleNamespace(datetime=_FixedDatetime, timezone=real_dt.timezone)
    monkeypatch.setattr(service, "dt", stand_in)
    return _FixedDatetime.calls


def _ago(**kw):
    return (NOW - real_dt.timedelta(**kw)).replace(tzinfo=None)


def test_none_is_a_dash_and_reads_no_clock(fixed_clock):
    assert service._relative_time(None) == "—"
    assert fixed_clock == []


@pytest.mark.parametrize(
    "value,expected",
    [
        (_ago(seconds=0), "just now"),
        (_ago(seconds=59), "just now"),
        (_ago(seconds=59, microseconds=999999), "just now"),
        (_ago(seconds=60), "1m ago"),
        (_ago(seconds=119), "1m ago"),
        (_ago(seconds=120), "2m ago"),
        (_ago(minutes=59, seconds=59), "59m ago"),
        (_ago(minutes=60), "1h ago"),
        (_ago(hours=2, minutes=59), "2h ago"),
        (_ago(hours=23, minutes=59), "23h ago"),
        (_ago(hours=24), "1d ago"),
        (_ago(hours=47, minutes=59), "1d ago"),
        (_ago(hours=48), "2d ago"),
        (_ago(days=400), "400d ago"),
        (_ago(hours=-5), "just now"),  # in the future: clamped, not negative
    ],
)
def test_naive_values_are_read_as_utc(value, expected, fixed_clock):
    assert service._relative_time(value) == expected
    assert fixed_clock == [real_dt.timezone.utc]


def test_an_aware_value_keeps_its_own_offset():
    plus2 = real_dt.timezone(real_dt.timedelta(hours=2))
    # 12:00 at +02:00 is 10:00 UTC: two hours before NOW, not zero.
    assert service._relative_time(real_dt.datetime(2026, 6, 1, 12, 0, 0, tzinfo=plus2)) == "2h ago"
    minus3 = real_dt.timezone(real_dt.timedelta(hours=-3))
    # 06:00 at -03:00 is 09:00 UTC.
    assert service._relative_time(real_dt.datetime(2026, 6, 1, 6, 0, 0, tzinfo=minus3)) == "3h ago"
