"""r*: what the committee itself says the neutral real rate is, as it stood on a date.

The FOMC's median longer-run federal funds rate from each Summary of Economic
Projections, less the 2% target. Each SEP is a dated document published with
the statement and never revised, so it is real-time by construction: step-fill
from one release to the next. The model is of the committee's reaction
function, so what it believes neutral to be is the relevant number, not an
estimate of true neutral (HLW is a robustness check).

Before the first dot (2012-01-25) there is no committee number, and Taylor
(1993)'s 2% stands in: fixed in 1993, so it carries no look-ahead. FRED rounds
the median to one decimal, as the Fed's own tables have since 2015-09 (2.875 is
2.9), so r* can be off by up to 5bp. See notes/DECISIONS.md (2026-09-27).

Any other published r* reads the same way. HLW's real-time vintages (the
robustness r*, ``rule.rstar: {source: nyfed, series: HLW_RSTAR, real: true}``)
are a log of the same shape, one value a quarter, held until the next; they are
already real rates, so ``real: true`` skips the target subtraction. Taylor's 2%
stands in before HLW's first vintage too (published 2016-03-05). See
notes/DECISIONS.md (V2).

Two more shapes read the same way, for the GBP robustness rows (V19-V21).
``schedule`` is a central bank's own published estimates, typed as a dated
schedule ``[{from: date, value: x}, ...]`` whose ``from`` is the day each was
published (`schedule_log`). ``average_real`` is the average real policy rate:
the policy rate in force, averaged over each month's days, less that month's
12-month inflation as first printed, averaged from ``from`` over the months
whose inflation is out (`average_real_log`), a real rate by construction. A
``before_first`` may itself be a published series, which stands in until the
first entry is published and never after, with its own number before its own
first (`with_stand_in`): the Bank's own estimates, the FOMC's dot before them.
"""

import numpy as np
import pandas as pd
from policypath.model.reaction import on

DAY = pd.Timedelta(days=1)


def is_real(rs):
    """Whether an r* block's values are real rates: ``real: true``, or an average real rate by construction."""
    return bool(rs.get("real", False)) or "average_real" in rs


def before_first(rs):
    """The number that stands in before anything is published: a published stand-in's own, all the way down."""
    stand_in = rs["before_first"]
    return before_first(stand_in) if isinstance(stand_in, dict) else stand_in


def rstar(sep, as_of, spec):
    """r* in percent at the end of `as_of`.

    `sep` has ``date``, ``value`` (the longer-run median, percent) and
    ``published``; `spec` is the rule block. Returns ``rstar``, the SEP it came
    from (``sep_date``, NaT before the first) and that SEP's ``longer_run`` median.

    A currency whose central bank publishes no longer-run rate gives
    ``rstar: {constant: x}`` instead, and `sep` is None. With ``real: true``
    the published value is r* itself (HLW), and ``longer_run`` is that value.
    A log with a ``real`` column (`with_stand_in`) says it row by row.
    """
    rs = spec["rstar"]
    if "constant" in rs:
        return {"rstar": rs["constant"], "sep_date": pd.NaT, "longer_run": np.nan}
    known = sep[sep["published"] < pd.Timestamp(as_of).normalize() + DAY]
    if known.empty:
        return {"rstar": before_first(rs), "sep_date": pd.NaT, "longer_run": np.nan}
    last = known.sort_values(["date", "published"]).iloc[-1]
    real = bool(last["real"]) if "real" in last.index else is_real(rs)
    value = last["value"] if real else last["value"] - on(spec["inflation_target"], as_of)
    return {"rstar": value, "sep_date": last["date"], "longer_run": last["value"]}


def schedule_log(schedule):
    """A schedule of published estimates as an r* log: one row per entry, dated and published on its ``from`` day."""
    days = pd.to_datetime([s["from"] for s in schedule])
    return pd.DataFrame({"date": days, "value": [float(s["value"]) for s in schedule], "published": days})


def average_real_log(policy, inflation, start):
    """The average real policy rate as an r* log, one row a month from `start`.

    `policy` is the policy rate's log (date, value, published; `path.policy_rate_log`),
    `inflation` the 12-month inflation series' vintages (date, value, and
    ``realtime_start`` or ``published``). A month's real rate is the mean of
    the policy rate over its days less its inflation as first printed; its row
    is the mean of every month's from `start` to it, published when the later of
    its inflation and its last policy-rate day was. A month counts only once
    its inflation is out.
    """
    pub = "realtime_start" if "realtime_start" in inflation else "published"
    first = (inflation.sort_values(["date", pub]).drop_duplicates("date", keep="first").set_index("date"))
    rate = policy.sort_values(["date", "published"]).drop_duplicates("date", keep="last").set_index("date")
    monthly = rate["value"].resample("MS").mean()
    rate_out = rate["published"].resample("MS").max()
    real = (monthly - first["value"]).dropna()
    real = real[real.index >= pd.Timestamp(start)]
    published = np.maximum(first.loc[real.index, pub].to_numpy(), rate_out.loc[real.index].to_numpy())
    return pd.DataFrame({"date": real.index, "value": real.expanding().mean().to_numpy(),
                         "published": pd.to_datetime(published)})


def with_stand_in(log, stand_in, real, stand_in_real):
    """`log` with the `stand_in` rows dated and published before `log`'s first put ahead of it, each row saying
    whether it is a real rate (`real` for `log`'s, `stand_in_real` for the stand-in's): the stand-in until the first
    entry is published, and never after it. `rstar` takes the latest row by date, so a stand-in row dated after
    `log`'s first would outlive it: such a row is left out, and the one before it stands a little longer."""
    early = stand_in[(stand_in["published"] < log["published"].min()) & (stand_in["date"] < log["date"].min())]
    return pd.concat([early[["date", "value", "published"]].assign(real=stand_in_real),
                      log[["date", "value", "published"]].assign(real=real)], ignore_index=True)
