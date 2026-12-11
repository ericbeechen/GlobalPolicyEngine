"""FRED's request retries (Dec 9, 2026): a timeout or a 5xx is tried again; a 4xx and the last failure are said."""

import pytest
import requests

from policypath.sources import fred


class Answer:
    def __init__(self, status, body=None):
        self.status_code, self.ok, self.reason = status, status < 400, "Reason"
        self._body = body or {}

    def json(self):
        return self._body


@pytest.fixture
def replies(monkeypatch):
    """Sets FRED's answers in turn; returns the calls made and the waits taken."""
    calls, waits = [], []
    monkeypatch.setenv("FRED_API_KEY", "test-key")
    monkeypatch.setattr("time.sleep", waits.append)

    def set_(*seq):
        seq = list(seq)

        def get(url, params=None, timeout=None):
            calls.append(timeout)
            a = seq.pop(0)
            if isinstance(a, Exception):
                raise a
            return a
        monkeypatch.setattr(fred.requests, "get", get)
        return calls, waits
    return set_


def test_timeout_then_answer(replies):
    calls, waits = replies(requests.ReadTimeout("https://api.stlouisfed.org/?api_key=test-key"), Answer(200, {"x": 1}))
    assert fred._request("series", {"series_id": "EFFR"}) == {"x": 1}
    assert calls == [(fred.CONNECT_WAIT, fred.READ_WAIT)] * 2 and waits == [5.0]


def test_5xx_twice_then_answer(replies):
    calls, waits = replies(Answer(500), Answer(503), Answer(200, {"x": 2}))
    assert fred._request("series", {"series_id": "EFFR"}) == {"x": 2}
    assert len(calls) == 3 and waits == [5.0, 15.0]


def test_last_5xx_is_said(replies):
    calls, waits = replies(Answer(500), Answer(500), Answer(500, {"error_message": "Internal Server Error"}))
    with pytest.raises(RuntimeError, match="FRED series EFFR: 500 Internal Server Error"):
        fred._request("series", {"series_id": "EFFR"})
    assert len(calls) == 3 and waits == [5.0, 15.0]


def test_timeouts_throughout_never_say_the_key(replies):
    url = "https://api.stlouisfed.org/fred/series?api_key=test-key"
    replies(*[requests.ReadTimeout(url)] * 2, requests.ConnectionError(url))
    with pytest.raises(RuntimeError) as e:
        fred._request("series", {"series_id": "EFFR"})
    assert str(e.value) == "FRED series EFFR: no answer (ConnectionError), 3 tries" and "test-key" not in str(e.value)


def test_4xx_is_not_retried(replies):
    calls, waits = replies(Answer(400, {"error_message": "Bad Request.  The series does not exist."}))
    with pytest.raises(RuntimeError, match="400 Bad Request"):
        fred._request("series", {"series_id": "NOPE"})
    assert len(calls) == 1 and waits == []
