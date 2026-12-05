"""The model path: r* from the SEP, the balanced-approach rule, the ELB floor, hold-flat.

Coefficients come from config and nothing is estimated, so most of this is
algebra checked by hand. The dated checks read the committed SEP and target
fixtures (tests/data/sep.csv, effr.csv).
"""

import numpy as np
import pandas as pd
import pytest
from policypath import config
from policypath.model.path import model_path, operating_spread, policy_rate
from policypath.model.reaction import (floor_at_elb, inertial_path, lower_bound, notional, on,
                                       per_meeting_inertia)
from policypath.model.rstar import average_real_log, rstar, schedule_log, with_stand_in

T = pd.Timestamp
RULE = config.currency("USD")["rule"]
# The Bank's own estimates as the GBP robustness rows type them (notes/DECISIONS.md, V20).
BANK = {"schedule": [{"from": "2018-08-02", "value": 0.5}, {"from": "2025-02-06", "value": 1.0}], "real": True,
        "label": "the Bank's", "before_first": 2.0, "before_first_label": "Taylor's 2%"}
SEP_STAND_IN = {"source": "fred", "series": "FEDTARMDLR", "label": "SEP", "before_first": 2.0,
                "before_first_label": "Taylor's 2%"}


def gbp_rule(rs):
    return {**config.currency("GBP")["rule"], "rstar": rs}


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise RuntimeError("the model touched the network")
    monkeypatch.setattr("socket.socket.connect", refuse)


# ---- r* ------------------------------------------------------------------------

def test_an_sep_counts_from_its_release_day_and_not_before(sep):
    # 2024-09-18: the longer-run median rose 2.8 -> 2.9, released with the statement.
    assert rstar(sep, "2024-09-17", RULE)["longer_run"] == 2.8
    on = rstar(sep, "2024-09-18", RULE)
    assert on["longer_run"] == 2.9 and on["sep_date"] == T("2024-09-18")
    assert on["rstar"] == pytest.approx(0.9)


def test_before_the_first_dot_rstar_is_taylors_two_percent(sep):
    before = rstar(sep, "2012-01-24", RULE)
    assert before["rstar"] == RULE["rstar"]["before_first"] == 2.0
    assert pd.isna(before["sep_date"])
    assert rstar(sep, "2012-01-25", RULE)["sep_date"] == T("2012-01-25")


def test_the_cancelled_march_2020_sep_leaves_december_2019_in_force(sep):
    for day in ["2020-03-18", "2020-06-09"]:
        assert rstar(sep, day, RULE)["sep_date"] == T("2019-12-11")
    assert rstar(sep, "2020-06-10", RULE)["sep_date"] == T("2020-06-10")


def test_a_later_sep_does_not_reach_back(sep):
    poisoned = sep.assign(value=sep["value"].mask(sep["published"] > T("2023-06-13"), 99.0))
    assert rstar(poisoned, "2023-06-13", RULE) == rstar(sep, "2023-06-13", RULE)


# ---- r*: the shapes only the robustness rows read (V19-V21) -------------------------

def test_a_schedule_counts_each_estimate_from_the_day_it_was_published():
    log, spec = schedule_log(BANK["schedule"]), gbp_rule(BANK)
    before = rstar(log, "2018-08-01", spec)
    assert before["rstar"] == 2.0 and pd.isna(before["sep_date"])
    assert rstar(log, "2018-08-02", spec)["rstar"] == rstar(log, "2025-02-05", spec)["rstar"] == 0.5
    on = rstar(log, "2025-02-06", spec)
    assert on["rstar"] == 1.0 and on["sep_date"] == T("2025-02-06")
    nominal = gbp_rule({**BANK, "real": False})                     # a schedule of nominal rates loses the target
    assert rstar(log, "2025-02-06", nominal)["rstar"] == pytest.approx(1.0 - 2.0)


def test_a_published_stand_in_reads_until_the_first_estimate_and_never_after(sep):
    """The FOMC's dot, nominal so less the target, before the Bank's first estimate; Taylor's 2% before the first
    dot; and no SEP after 2018-08-02 brings it back."""
    rs = {**BANK, "before_first": SEP_STAND_IN, "before_first_label": "SEP"}
    log, spec = with_stand_in(schedule_log(rs["schedule"]), sep, True, False), gbp_rule(rs)
    assert rstar(log, "2012-01-24", spec)["rstar"] == 2.0
    for day in ["2012-01-25", "2016-03-17", "2018-08-01"]:
        assert rstar(log, day, spec)["rstar"] == pytest.approx(rstar(sep, day, RULE)["rstar"])
    assert rstar(log, "2018-08-01", spec)["sep_date"] == rstar(sep, "2018-08-01", RULE)["sep_date"]
    for day in ["2018-08-02", "2019-12-12", "2024-09-18"]:
        assert rstar(log, day, spec)["rstar"] == 0.5
    assert rstar(log, "2026-09-21", spec)["rstar"] == 1.0


def test_a_stand_in_row_dated_after_the_first_entry_is_left_out():
    """`rstar` takes the latest row by date: a stand-in dated after an entry that is published later than it is
    dated would outlive the entry."""
    log = pd.DataFrame({"date": [T("2020-01-01")], "value": [0.7], "published": [T("2020-02-15")]})
    stand_in = pd.DataFrame({"date": [T("2019-06-01"), T("2020-01-10")], "value": [3.0, 3.5],
                             "published": [T("2019-06-01"), T("2020-01-10")]})
    both = with_stand_in(log, stand_in, True, True)
    assert both["value"].tolist() == [3.0, 0.7]
    spec = gbp_rule({**BANK, "before_first": SEP_STAND_IN})
    assert rstar(both, "2020-02-14", spec)["rstar"] == 3.0 and rstar(both, "2020-02-15", spec)["rstar"] == 0.7


def average_inputs():
    """Bank Rate 1% in January and February 2020 and 0.5% in March; CPI 3%, 2% (later revised to 9.9) and 1.5%."""
    days = pd.bdate_range("2020-01-01", "2020-03-31")
    policy = pd.DataFrame({"date": days, "value": np.where(days < T("2020-03-01"), 1.0, 0.5), "published": days})
    inflation = pd.DataFrame({"date": pd.to_datetime(["2020-01-01", "2020-02-01", "2020-02-01", "2020-03-01"]),
                              "value": [3.0, 2.0, 9.9, 1.5],
                              "realtime_start": pd.to_datetime(["2020-02-19", "2020-03-25", "2020-06-01",
                                                                "2020-04-22"])})
    return policy, inflation


def test_the_average_real_rate_counts_each_month_from_its_inflation_print_as_first_printed():
    log = average_real_log(*average_inputs(), "2020-01-01")
    assert log["date"].tolist() == [T("2020-01-01"), T("2020-02-01"), T("2020-03-01")]
    assert log["value"].tolist() == pytest.approx([-2.0, (-2.0 - 1.0) / 2, (-2.0 - 1.0 - 1.0) / 3])
    assert log["published"].tolist() == [T("2020-02-19"), T("2020-03-25"), T("2020-04-22")]
    assert average_real_log(*average_inputs(), "2020-02-01")["value"].tolist() == pytest.approx([-1.0, -1.0])
    spec = gbp_rule({"average_real": {"inflation": {"source": "ons", "series": "D7G7"}, "from": "2020-01-01"},
                     "label": "x", "before_first": 2.0, "before_first_label": "x"})
    assert rstar(log, "2020-02-18", spec)["rstar"] == 2.0
    assert rstar(log, "2020-03-24", spec)["rstar"] == pytest.approx(-2.0)      # a real rate: no target taken off


def test_the_average_real_rate_does_not_reach_forward():
    policy, inflation = average_inputs()
    cut = T("2020-03-25")
    poisoned = average_real_log(policy.assign(value=policy["value"].mask(policy["date"] > T("2020-02-29"), 99.0)),
                                inflation.assign(value=inflation["value"].mask(inflation["realtime_start"] > cut, 99.0)),
                                "2020-01-01")
    log = average_real_log(policy, inflation, "2020-01-01")
    known = log["published"] <= cut
    assert known.sum() == 2 and poisoned[known].equals(log[known])


# ---- the rule ------------------------------------------------------------------

def test_the_balanced_approach_rule_by_hand():
    # r* 0.5, core PCE 3%, u 0.5pp above u*: 0.5 + 3 + 0.5 x 1 + 2 x (-0.5) = 3.0
    assert notional(3.0, 0.5, 0.5, RULE) == pytest.approx(3.0)
    # a tight labour market adds: u 1pp below u* is +2pp
    assert notional(2.0, -1.0, 0.5, RULE) == pytest.approx(4.5)


def test_coefficients_come_from_config():
    taylor93 = {**RULE, "coefficients": {**RULE["coefficients"], "unemployment_gap": 1.0}}
    assert notional(3.0, 0.5, 0.5, taylor93) == pytest.approx(3.5)
    assert notional(3.0, 0.5, 0.5, taylor93) != notional(3.0, 0.5, 0.5, RULE)


def test_inertia_closes_fifteen_percent_of_the_distance_each_quarter():
    rho = per_meeting_inertia(RULE)
    assert rho == pytest.approx(0.85 ** 0.5)
    path = inertial_path(0.125, 3.0, 8, RULE)
    gap_left = 3.0 - path
    # two meetings to the quarter: after each pair, 0.85 of the distance remains
    assert gap_left[1::2] == pytest.approx(2.875 * 0.85 ** np.arange(1, 5))
    assert np.all(np.diff(path) > 0) and path[-1] < 3.0


def test_the_floor_is_the_elb_and_only_binds_below_it():
    elb = lower_bound(RULE, "2021-01-04")
    assert floor_at_elb(-4.2, elb) == elb == 0.125
    assert floor_at_elb(0.3, elb) == 0.3


def test_a_dated_schedule_gives_the_value_in_force_on_the_day():
    # the Bank of England's floor: 0.5% until the August 2016 cut, then close to zero
    schedule = [{"from": "2009-03-05", "value": 0.5}, {"from": "2016-08-04", "value": 0.1}]
    spec = {**RULE, "elb": schedule, "meetings_per_quarter": [{"from": "2009-01-01", "value": 3},
                                                                {"from": "2016-01-01", "value": 2}]}
    assert lower_bound(spec, "2016-08-03") == 0.5 and lower_bound(spec, "2016-08-04") == 0.1
    assert on(schedule, "2026-01-01") == 0.1 and on(7, "2026-01-01") == 7
    with pytest.raises(ValueError, match="no entry in force"):
        lower_bound(spec, "2008-12-31")
    # monthly meetings move a third of a quarter's adjustment each, eight a year half
    assert per_meeting_inertia(spec, "2015-06-01") == pytest.approx(0.85 ** (1 / 3))
    assert per_meeting_inertia(spec, "2016-06-01") == pytest.approx(0.85 ** 0.5)


def test_a_constant_rstar_needs_no_sep():
    spec = {**RULE, "rstar": {"constant": -0.5}}
    r = rstar(None, "2024-01-02", spec)
    assert r["rstar"] == -0.5 and pd.isna(r["sep_date"])


# ---- the path on a date ----------------------------------------------------------

def macro(day, infl, gap):
    return {"as_of": T(day), "published": T(day), RULE["inflation"]: infl, RULE["gap"]: gap}


MEETINGS = pd.to_datetime(["2021-11-04", "2021-12-16", "2022-01-27", "2022-03-17",
                           "2022-05-05", "2022-06-16", "2022-07-28", "2022-09-22"])


def test_the_range_in_force_is_known_on_the_day_it_applies(target):
    # The September 2024 cut was announced on the 18th, in force from the 19th.
    assert policy_rate(target, "2024-09-18")[0] == 5.375
    assert policy_rate(target, "2024-09-19")[0] == 4.875


def test_the_operating_spread_uses_only_fixings_published_by_the_session(fixings, target):
    day = T("2024-09-20")
    s = operating_spread(fixings, target, day, 20)
    seen = fixings[fixings["published"] <= day].tail(20).set_index("date")["value"]
    mid = target.set_index("date")["value"].reindex(seen.index)
    assert s == pytest.approx(float((seen - mid).median()))
    assert fixings[fixings["published"] <= day]["date"].max() == T("2024-09-19")


def test_at_the_lower_bound_the_model_sits_on_the_floor_while_the_rule_says_negative(sep, target, fixings):
    # Autumn 2021 inflation with 2020's slack: the rule says well below zero.
    day = "2021-01-04"
    summary, path = model_path(day, MEETINGS, macro(day, 1.4, 3.0), sep, target, fixings, RULE)
    assert summary["notional"] < -2 and summary["at_elb"]
    assert summary["goal"] == RULE["elb"]
    assert path["model_mid"].to_numpy() == pytest.approx(np.full(8, RULE["elb"]))
    assert path["model"].to_numpy() == pytest.approx(RULE["elb"] + summary["spread_bp"] / 100)


def test_hold_flat_the_same_macro_picture_gives_the_same_goal_at_every_meeting(sep, target, fixings):
    day = "2021-11-01"
    summary, path = model_path(day, MEETINGS, macro(day, 4.1, 0.2), sep, target, fixings, RULE)
    assert summary["goal"] == pytest.approx(notional(4.1, 0.2, summary["rstar"], RULE))
    want = inertial_path(summary["r0"], summary["goal"], 8, RULE) + summary["spread_bp"] / 100
    assert path["model"].to_numpy() == pytest.approx(want)
    assert path["effective_date"].tolist() == list(MEETINGS)


def test_a_nowcast_from_after_the_session_is_refused(sep, target, fixings):
    with pytest.raises(ValueError, match="after the session"):
        model_path("2021-11-01", MEETINGS, macro("2021-11-02", 4.1, 0.2), sep, target, fixings, RULE)
