"""`app.main._init_db_safely`: the exact outcome and log record of a schema init (#195 sweep).

The function exists so that a failing `init_db` is not fatal but is still LOUD: its docstring
promises the traceback at ERROR. The existing outage test checks only the returned flag, so the
log line itself could be emptied or reworded unseen.
"""

from __future__ import annotations

import logging

from app import main


class _Boom(RuntimeError):
    pass


def test_a_failing_init_is_logged_at_error_with_its_traceback_and_a_working_one_is_silent(caplog):
    def boom():
        raise _Boom("database unreachable")

    with caplog.at_level(logging.DEBUG, logger="app.main"):
        assert main._init_db_safely(boom) is False

    assert [(r.name, r.levelno, r.getMessage()) for r in caplog.records] == [
        (
            "app.main",
            logging.ERROR,
            "init_db failed; starting anyway with the database marked unavailable",
        )
    ]
    exc_type, exc, _tb = caplog.records[0].exc_info
    assert exc_type is _Boom and str(exc) == "database unreachable"

    # Positive control: an init that succeeds is reported as such and logs nothing.
    caplog.clear()
    calls = []
    with caplog.at_level(logging.DEBUG, logger="app.main"):
        assert main._init_db_safely(lambda: calls.append("ran")) is True
    assert calls == ["ran"]
    assert caplog.records == []
