"""How likely each member is to be in the house for a motion vote, from earlier days only.

Usage (after parliament.twin.data):
    python -m parliament.twin.attendance

The simulator predicts the vote of each party family. A member who votes on a motion as a whole
votes like their family 97.5% of the times (99% on the motions Decision 1 was run on), and a
model of each member's dissent did worse than copying the family: so each member's predicted vote
is their family's, and what is left to predict is whether they will be there. About 3 in 10 of
the possible votes on motions are not cast (absent, on leave, present but not voting).

For every member it keeps the running counts of the roll calls on motions recorded for them and of
those they voted in (yes, no or abstain). The chance of being there on a day is the share over the
WINDOW before that day, pulled towards PRIOR when the member has few votes. Writes
data/twin/attendance.parquet; Attendance answers for a list of members and a date, and main()
prints how well it predicts the votes from FIRST_YEAR on: 77.7% right against 69.8% for
"always there", and 91% right on the third of the votes where it is at least 90% sure either way
(the last 365 days did better than all earlier days, 77.1%, or the last 90, 76.7%).
"""

import logging

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from parliament.analysis.issues import CLEAN
from parliament.twin.combined import FIRST_YEAR
from parliament.twin.data import OUT

log = logging.getLogger("twin.attendance")

ATTENDANCE = OUT / "attendance.parquet"
VOTED = ["yes", "no", "abstain"]
WINDOW = pd.Timedelta(days=365)
PRIOR, WEIGHT = 0.7, 10  # a member with no votes in the window: 70%; ten votes weigh as much as the prior


def member_votes() -> pd.DataFrame:
    """Every member's record on the roll calls on motions (whole, parts, premises): one row each."""
    links = pd.read_parquet(CLEAN / "rollcall_motions.parquet").astype({"house": str})
    keys = links[["house", "rollcall_id"]].drop_duplicates()
    table = ds.dataset(CLEAN / "votes", partitioning="hive").to_table(
        filter=ds.field("rollcall_id").isin(keys["rollcall_id"].unique().tolist()),
        columns=["house", "rollcall_id", "date", "member_id", "choice"])
    v = table.to_pandas()
    for c in ["house", "rollcall_id", "member_id", "choice"]:
        v[c] = v[c].astype(str)
    v = v.merge(keys, on=["house", "rollcall_id"])  # the same id may exist in the other house
    v["day"] = pd.to_datetime(v["date"]).dt.normalize()
    v["voted"] = v["choice"].isin(VOTED)
    return v[["house", "member_id", "day", "rollcall_id", "voted"]]


def running(v: pd.DataFrame) -> pd.DataFrame:
    """Per member and day, the counts up to and including that day."""
    d = (v.groupby(["house", "member_id", "day"])["voted"].agg(n="size", voted="sum").reset_index()
         .sort_values(["house", "member_id", "day"]))
    g = d.groupby(["house", "member_id"])
    d["n"] = g["n"].cumsum()
    d["voted"] = g["voted"].cumsum()
    return d.reset_index(drop=True)


class Attendance:
    def __init__(self, counts: pd.DataFrame | None = None):
        c = pd.read_parquet(ATTENDANCE) if counts is None else counts
        self.by = {k: (g["day"].to_numpy("datetime64[ns]"), g["n"].to_numpy(), g["voted"].to_numpy())
                   for k, g in c.groupby(["house", "member_id"], sort=False)}

    def counts(self, house: str, member_id: str, day: pd.Timestamp) -> tuple[int, int]:
        """Roll calls recorded and voted in, on the days before `day` (the day itself left out)."""
        rec = self.by.get((house, member_id))
        if rec is None:
            return 0, 0
        days, n, voted = rec
        i = np.searchsorted(days, np.datetime64(day.normalize(), "ns"), side="left")
        return (int(n[i - 1]), int(voted[i - 1])) if i else (0, 0)

    def chance(self, house: str, member_id: str, date, window: pd.Timedelta | None = WINDOW) -> float:
        day = pd.Timestamp(date).normalize()
        n, voted = self.counts(house, member_id, day)
        if window is not None:
            n0, v0 = self.counts(house, member_id, day - window + pd.Timedelta(days=1))
            n, voted = n - n0, voted - v0
        return (voted + PRIOR * WEIGHT) / (n + WEIGHT)

    def frame(self, members: pd.DataFrame, house: str, date) -> pd.Series:
        """The chance of each member (a frame with member_id) being there on `date`."""
        return members["member_id"].astype(str).map(lambda m: self.chance(house, m, date))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    v = member_votes()
    counts = running(v)
    counts.to_parquet(ATTENDANCE, index=False)
    log.info("%d member votes, %d member-days: %s", len(v), len(counts), ATTENDANCE)

    # how well it predicts: one vote in 20 from FIRST_YEAR on, each from the days before only
    a = Attendance(counts)
    test = v[v["day"].dt.year >= FIRST_YEAR].sample(frac=0.05, random_state=0)
    print(f"{len(test):,} member votes from {FIRST_YEAR} on; voted {test['voted'].mean():.3f}")
    print(f"always 'there': accuracy {max(test['voted'].mean(), 1 - test['voted'].mean()):.3f}")
    for name, window in [("all earlier days", None), ("last 365 days", WINDOW),
                         ("last 90 days", pd.Timedelta(days=90))]:
        p = np.array([a.chance(r.house, r.member_id, r.day, window) for r in test.itertuples()])
        y = test["voted"].to_numpy()
        sure = (p >= 0.9) | (p <= 0.1)
        print(f"{name}: accuracy {((p > 0.5) == y).mean():.3f}, Brier {((p - y) ** 2).mean():.3f}, "
              f"sure (>=90% either way) {sure.mean():.0%} of votes, right {((p > 0.5) == y)[sure].mean():.3f}")


if __name__ == "__main__":
    main()
