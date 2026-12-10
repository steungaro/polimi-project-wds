"""The chance of being in the house counts only the days before the vote, over the window."""

import pandas as pd
import pytest

from parliament.twin.attendance import PRIOR, WEIGHT, Attendance, running

VOTES = pd.DataFrame({
    "house": ["chamber"] * 5,
    "member_id": ["a"] * 5,
    "day": pd.to_datetime(["2020-01-10", "2020-01-10", "2020-06-01", "2021-03-01", "2021-03-01"]),
    "rollcall_id": ["1", "2", "3", "4", "5"],
    "voted": [True, False, True, False, False],
})


def test_running_counts_up_to_each_day():
    r = running(VOTES)
    assert r[["n", "voted"]].values.tolist() == [[2, 1], [3, 2], [5, 2]]


def test_counts_leave_out_the_day_itself():
    a = Attendance(running(VOTES))
    assert a.counts("chamber", "a", pd.Timestamp("2020-01-10")) == (0, 0)
    assert a.counts("chamber", "a", pd.Timestamp("2021-03-01")) == (3, 2)
    assert a.counts("chamber", "a", pd.Timestamp("2021-03-02")) == (5, 2)
    assert a.counts("senate", "a", pd.Timestamp("2021-03-02")) == (0, 0)  # another house


def test_chance_over_the_window():
    a = Attendance(running(VOTES))
    # all earlier days: 2 of 5
    assert a.chance("chamber", "a", "2021-03-02", window=None) == pytest.approx((2 + PRIOR * WEIGHT) / (5 + WEIGHT))
    # the last 365 days before 2021-03-02: 2020-06-01 and 2021-03-01, not 2020-01-10
    assert a.chance("chamber", "a", "2021-03-02") == pytest.approx((1 + PRIOR * WEIGHT) / (3 + WEIGHT))
    # no record at all: the prior
    assert a.chance("chamber", "b", "2021-03-02") == pytest.approx(PRIOR)
