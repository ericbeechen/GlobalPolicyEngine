"""FRED and ALFRED observations over the St. Louis Fed REST API.

Needs a free API key in the ``FRED_API_KEY`` environment variable (keep it in
``.env``, which is gitignored, and run with ``uv run --env-file .env ...``).

Every observation keeps two dates, like ``rates.py``: ``date`` (the day the
value belongs to) and ``published`` (when it could first have been known).
``published`` comes from a business-day lag rule; ``first_seen`` fetches
ALFRED's own ``realtime_start`` so the rule can be checked against it.
"""

import os
import time
import numpy as np
import pandas as pd
import requests
from policypath.calendars import US_BDAY
from policypath.sources.base import VINTAGE_COLUMNS, Source, require_published

BASE = "https://api.stlouisfed.org/fred/"
PAGE = 100_000
MAX_VINTAGES = 2000
# FRED's API now and then times out or answers a 5xx (a read timeout cost the 7:30 run its USD pull on Dec 8, 2026),
# so a request is tried again after a wait: TRIES in all, 10 s to connect and READ_WAIT s to answer each time.
RETRY_STATUS, TRIES, WAITS, CONNECT_WAIT, READ_WAIT = {429, 500, 502, 503, 504}, 3, (5.0, 15.0), 10, 45


def _key():
    key = os.environ.get("FRED_API_KEY")
    if not key:
        raise RuntimeError("FRED_API_KEY is not set; see the module docstring")
    return key


def _request(endpoint, params):
    """One FRED request, as JSON, tried again after a wait on a timeout, a lost connection, a 429, or a 5xx.

    Errors report FRED's own message, never the URL: it would carry the API key.
    """
    params = {"api_key": _key(), "file_type": "json", **params}
    for attempt in range(TRIES):
        last = attempt + 1 == TRIES
        try:
            r = requests.get(BASE + endpoint, params=params, timeout=(CONNECT_WAIT, READ_WAIT))
        except (requests.Timeout, requests.ConnectionError) as e:
            if last:  # the exception's text carries the URL, and so the key: only its kind is said
                raise RuntimeError(f"FRED {endpoint} {params.get('series_id')}: no answer "
                                   f"({type(e).__name__}), {TRIES} tries") from None
        else:
            if r.status_code not in RETRY_STATUS or last:
                break
        time.sleep(WAITS[min(attempt, len(WAITS) - 1)])
    if not r.ok:
        try:
            msg = r.json()["error_message"]
        except (ValueError, KeyError):
            msg = r.reason
        raise RuntimeError(f"FRED {endpoint} {params.get('series_id')}: {r.status_code} {msg}")
    return r.json()


def _get(endpoint, rows_field, limit, **params):
    """Every row of one query, following `offset` pagination."""
    rows, offset = [], 0
    while True:
        j = _request(endpoint, {**params, "limit": limit, "offset": offset})
        rows += j[rows_field]
        offset += len(j[rows_field])
        if offset >= j["count"] or not j[rows_field]:
            return rows


def _fetch(series_id, start=None, end=None, **extra):
    params = {"series_id": series_id, **extra}
    if start is not None:
        params["observation_start"] = pd.Timestamp(start).strftime("%Y-%m-%d")
    if end is not None:
        params["observation_end"] = pd.Timestamp(end).strftime("%Y-%m-%d")
    return _get("series/observations", "observations", PAGE, **params)


def _frame(rows, cols):
    df = pd.DataFrame(rows, columns=["date", "value", *cols])
    df = df[df["value"] != "."]  # FRED's marker for "no fixing that day"
    df = df.assign(date=pd.to_datetime(df["date"]), value=df["value"].astype(float))
    for c in cols:
        df[c] = pd.to_datetime(df[c])
    return df.reset_index(drop=True)


def observations(series_id, start=None, end=None, lag_bdays=1):
    """Current-vintage observations with ``published`` = ``date`` + `lag_bdays` Fed business days.

    Columns: date, value, published. Days FRED reports as "." are dropped, not NaN.
    A non-business day rolls back to the business day before, then moves `lag_bdays`
    on, and is never published before its own date: with ``lag_bdays=0`` a
    Saturday's target range is published on the Saturday, not the Friday.
    """
    df = _frame(_fetch(series_id, start, end), [])
    days = df["date"].to_numpy().astype("datetime64[D]")
    lagged = np.busday_offset(days, lag_bdays, roll="backward", busdaycal=US_BDAY.calendar)
    df["published"] = pd.to_datetime(np.maximum(lagged, days))
    return require_published(df)


def first_seen(series_id, start=None, end=None):
    """ALFRED's first-vintage value for each date and the day FRED first showed it.

    Columns: date, value, realtime_start. Later revisions are ignored. FRED caps
    one request at 2000 vintage dates, so the real-time axis is walked in chunks;
    a value already present before a chunk starts shows up in an earlier chunk too,
    so the earliest ``realtime_start`` across chunks is the true first sighting.
    """
    vintages = _get("series/vintagedates", "vintage_dates", 10_000, series_id=series_id)
    frames = []
    for i in range(0, len(vintages), MAX_VINTAGES):
        chunk = vintages[i:i + MAX_VINTAGES]
        rows = _fetch(series_id, start, end, realtime_start=chunk[0], realtime_end=chunk[-1])
        frames.append(_frame(rows, ["realtime_start"]))
    df = pd.concat(frames, ignore_index=True)
    return (df.sort_values("realtime_start").drop_duplicates("date", keep="first")
            .sort_values("date").reset_index(drop=True))


def check_publication_lag(series_id, start=None, end=None, lag_bdays=1):
    """Rows where the lag rule and ALFRED's first-seen date disagree.

    ALFRED's history starts when FRED began keeping vintages of the series, so
    dates before that show a later ``realtime_start`` and are expected to disagree.
    """
    rule = observations(series_id, start, end, lag_bdays)
    seen = first_seen(series_id, start, end)
    both = rule.merge(seen[["date", "realtime_start"]], on="date", how="inner")
    return both[both["published"] != both["realtime_start"]].reset_index(drop=True)


def effr(start=None, end=None):
    """Realized effective fed funds rate, in percent. The NY Fed publishes it the next business day."""
    return observations("EFFR", start, end, lag_bdays=1)


class Fred(Source):
    """Current-vintage FRED series, cached as observations keyed by date.

    EFFR and SOFR are published the next business day (`lag_bdays` = 1). The
    target range in force on a day is announced before it starts, and an SEP
    median is dated on its release day (`lag_bdays` = 0; ``fred_lags`` in
    config). A week is fetched again on every update: SOFR can be revised on the
    day it is published, and the refetch costs one small request per series.
    """

    name = "fred"
    refetch_days = 7

    def __init__(self, lag_bdays=1):
        self.lag_bdays = lag_bdays

    def fetch(self, series, start, end):
        return observations(series, start, end, self.lag_bdays)


# ALFRED's bounds for "every vintage there is"; an open interval ends on the last.
REALTIME_START, REALTIME_END = "1776-07-04", "9999-12-31"


def vintages(series_id, start=None):
    """Every ALFRED vintage of `series_id` from reference date `start` on.

    Columns: date, value, realtime_start, realtime_end. A "." is kept as NaN,
    since a superseded vintage may have carried one; ``realtime_end`` is NaT
    while the value is still current.
    """
    rows = _fetch(series_id, start, None, realtime_start=REALTIME_START, realtime_end=REALTIME_END)
    df = pd.DataFrame(rows, columns=VINTAGE_COLUMNS)
    value = df["value"].mask(df["value"] == ".")
    end = df["realtime_end"].mask(df["realtime_end"] == REALTIME_END)
    return pd.DataFrame({
        "date": pd.to_datetime(df["date"]),
        "value": pd.to_numeric(value).astype("float64"),
        "realtime_start": pd.to_datetime(df["realtime_start"]),
        "realtime_end": pd.to_datetime(end),
    }).astype({c: "datetime64[ns]" for c in ["date", "realtime_start", "realtime_end"]})


def vintage_dates(series_id):
    """Every day ALFRED recorded a new vintage of `series_id`, oldest first."""
    return pd.to_datetime(pd.Series(_get("series/vintagedates", "vintage_dates", 10_000, series_id=series_id)))


def series_info(series_id):
    """FRED's metadata for one series: title, frequency, units, seasonal adjustment."""
    s = _request("series", {"series_id": series_id})["seriess"][0]
    return {k: s[k] for k in ["title", "frequency_short", "units_short", "seasonal_adjustment_short"]}
