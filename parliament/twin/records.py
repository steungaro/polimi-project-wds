"""What the analyses say about each family on the day of each motion vote, from earlier days only.

Usage (after parliament.analysis.agreement, parliament.analysis.cohesion and parliament.twin.baselines):
    python -m parliament.twin.records

For every vote of data/twin/baselines.parquet (a family on a motion) it computes, in the same
house and under the same government, on the roll calls of the days before the vote:
- agree_sponsor: how often the family voted like the motion's sponsor family on contested roll
  calls (and agree_sponsor_recent, the last 180 days; n_sponsor, on how many). Needs the sponsor;
- with_line: how often the family voted like the majority's line (the position of most majority
  voters, docs/analysis.md section 6) on government bills;
- the majority's thermometer in the month before (docs/analysis.md section 6): partners split,
  votes against the own group, votes lost, members who left, signals in alarm;
- drift: how often the family sided with the opposition when majority and opposition split;
- left_90: members of the family who left it for another group in the 90 days before;
- government_days: days since the government took office.
Writes data/twin/records.parquet, one row per vote; parliament.twin.stack learns from it.
"""

import logging

import numpy as np
import pandas as pd

from parliament.analysis.issues import CLEAN
from parliament.twin.baselines import PREDICTIONS
from parliament.twin.data import OUT

log = logging.getLogger("twin.records")

ANALYSIS = CLEAN.parent / "analysis"
RECORDS = OUT / "records.parquet"
RECENT = pd.Timedelta(days=180)
THERMOMETER = ["split", "dissent", "defeats", "departures", "n_alarms"]


class Cumulative:
    """Running counts on a sorted series of dates: how many of something up to a day."""

    def __init__(self, dates: np.ndarray, hits: np.ndarray, counted: np.ndarray):
        self.dates = dates.astype("datetime64[ns]")
        self.hits, self.counted = np.cumsum(hits), np.cumsum(counted)

    def before(self, day: np.datetime64) -> tuple[int, int]:
        i = np.searchsorted(self.dates, day, side="left")
        return (int(self.hits[i - 1]), int(self.counted[i - 1])) if i else (0, 0)


def share(cum: Cumulative | None, day: pd.Timestamp, since: pd.Timestamp | None = None) -> tuple[float, int]:
    if cum is None:
        return np.nan, 0
    hits, n = cum.before(np.datetime64(day))
    if since is not None:
        h0, n0 = cum.before(np.datetime64(since))
        hits, n = hits - h0, n - n0
    return (hits / n if n else np.nan), n


def pair_agreement(fp: pd.DataFrame) -> dict:
    """(house, government, family, other family) -> running agreement on contested roll calls."""
    out = {}
    for (house, gov), g in fp[fp["contested"]].groupby(["house", "government"]):
        wide = g.pivot_table(index=["date", "rollcall_id"], columns="family", values="position",
                             aggfunc="first").sort_index()
        dates = wide.index.get_level_values("date").to_numpy()
        for a in wide.columns:
            for b in wide.columns:
                if a != b:
                    both = (wide[a].notna() & wide[b].notna()).to_numpy()
                    out[(house, gov, a, b)] = Cumulative(dates, both & (wide[a] == wide[b]).to_numpy(), both)
    return out


def line_agreement(fp: pd.DataFrame, lines: pd.DataFrame) -> dict:
    """(house, government, family) -> running share of votes with the majority's line."""
    d = fp.merge(lines, on=["house", "rollcall_id"]).sort_values("date")
    return {k: Cumulative(g["date"].to_numpy(), (g["position"] == g["line"]).to_numpy(), np.ones(len(g), bool))
            for k, g in d.groupby(["house", "government", "family"])}


def records(df: pd.DataFrame) -> pd.DataFrame:
    fp = pd.read_parquet(ANALYSIS / "family_positions.parquet")
    fp["date"] = pd.to_datetime(fp["date"]).dt.normalize()
    mr = pd.read_parquet(ANALYSIS / "majority_rollcalls.parquet")
    lines = mr[mr["agenda"].astype(bool) & mr["line"].notna()][["house", "rollcall_id", "line"]]
    govs = pd.read_parquet(CLEAN / "governments.parquet")
    gid = govs.set_index("name")["government_id"]
    start = pd.to_datetime(govs.set_index("name")["start"])
    monthly = pd.read_parquet(ANALYSIS / "majority_monthly.parquet")
    monthly["month"] = pd.to_datetime(monthly["month"])
    drift = pd.read_parquet(ANALYSIS / "majority_drift.parquet")
    drift["month"] = pd.to_datetime(drift["month"])
    left = pd.read_parquet(ANALYSIS / "majority_departures.parquet")
    left["date"] = pd.to_datetime(left["date"])

    log.info("running agreements")
    pairs, with_line = pair_agreement(fp), line_agreement(fp, lines)
    month_of = monthly.set_index(["house", "government_id", "month"])[THERMOMETER]
    drift_by = {k: g.sort_values("month") for k, g in drift.groupby(["house", "government_id", "family"])}
    rows = []
    for r in df.itertuples():
        day = pd.Timestamp(r.date).normalize()
        g = gid.get(r.government)
        row = {"motion_id": r.motion_id, "family": r.family}
        sponsor = r.sponsor_family if isinstance(r.sponsor_family, str) else None
        cum = pairs.get((r.house, r.government, r.family, sponsor)) if sponsor and sponsor != r.family else None
        row["agree_sponsor"], row["n_sponsor"] = share(cum, day)
        row["agree_sponsor_recent"], _ = share(cum, day, day - RECENT)
        if sponsor == r.family:
            row["agree_sponsor"] = row["agree_sponsor_recent"] = 1.0
        row["with_line"], row["n_line"] = share(with_line.get((r.house, r.government, r.family)), day)
        prev = (day.to_period("M") - 1).to_timestamp()
        m = month_of.loc[(r.house, g, prev)] if (r.house, g, prev) in month_of.index else None
        for k in THERMOMETER:
            row[f"month_{k}"] = float(m[k]) if m is not None and pd.notna(m[k]) else np.nan
        dr = drift_by.get((r.house, g, r.family))
        if dr is not None:
            earlier = dr[dr["month"] < day.to_period("M").to_timestamp()]
            divided = earlier["divided"].sum()
            row["drift"] = earlier["with_opposition"].sum() / divided if divided else np.nan
        else:
            row["drift"] = np.nan
        row["left_90"] = int(((left["house"] == r.house) & (left["family"] == r.family)
                              & (left["date"] < day) & (left["date"] >= day - pd.Timedelta(days=90))).sum())
        row["government_days"] = (day - start.get(r.government, day)).days
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    df = pd.read_parquet(PREDICTIONS)
    out = records(df)
    out.to_parquet(RECORDS, index=False)
    log.info("%d votes: %s", len(out), RECORDS)
    print(out.describe().T[["count", "mean"]].round(3).to_string())


if __name__ == "__main__":
    main()
