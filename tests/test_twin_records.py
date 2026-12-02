"""The running counts of parliament.twin.records never look at the day of the vote or after it."""

import numpy as np
import pandas as pd

from parliament.twin.records import Cumulative, share

DATES = np.array(["2021-01-10", "2021-02-10", "2021-03-10", "2021-03-10"], dtype="datetime64[ns]")


def test_counts_stop_before_the_day():
    cum = Cumulative(DATES, np.array([True, False, True, True]), np.array([True, True, True, True]))
    assert cum.before(np.datetime64("2021-01-10")) == (0, 0)  # nothing before the first day
    assert cum.before(np.datetime64("2021-03-10")) == (1, 2)  # the same day is left out
    assert cum.before(np.datetime64("2021-03-11")) == (3, 4)


def test_share_over_a_window():
    cum = Cumulative(DATES, np.array([True, False, True, True]), np.array([True, True, True, True]))
    assert share(cum, pd.Timestamp("2021-03-11")) == (0.75, 4)
    assert share(cum, pd.Timestamp("2021-03-11"), since=pd.Timestamp("2021-02-01")) == (2 / 3, 3)
    value, n = share(None, pd.Timestamp("2021-03-11"))
    assert np.isnan(value) and n == 0
