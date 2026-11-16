"""Which topics are voted when.

Usage:
    python -m parliament.analysis.topics

Reads data/clean/, writes data/analysis/:
    rollcall_topics.parquet  one row per roll call and topic (topic of the committee in charge of
                             the bill voted; several rows for bills sent to joint committees)
    topic_months.parquet     per house, month and topic: roll calls and distinct bills voted
    topic_seasons.parquet    per house, topic and calendar month: share of the topic's roll calls
                             in that month, and lift = that share / the share of all roll calls

Roll calls not linked to a bill (motions, resolutions, procedural votes) have no topic.
Counting roll calls favours bills with many amendments (the budget law above all), so the
number of distinct bills is given too.
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CLEAN = ROOT / "data" / "clean"
OUT = ROOT / "data" / "analysis"


def link_orders_of_the_day(rollcalls: pd.DataFrame, links: pd.DataFrame, bills: pd.DataFrame) -> pd.DataFrame:
    """Chamber orders of the day (ordini del giorno) are voted during the examination of a bill
    but carry no link to it. Their number names the bill: "9/1334-B/128" is order 128 on bill
    C.1334-B. Use that bill, or the same bill without the reading suffix (-A, -B); failing both,
    the bill of the last roll call before them in the same sitting."""
    rc = rollcalls[rollcalls["house"] == "chamber"].sort_values(["sitting_id", "rollcall_id"])
    first_bill = links[links["house"] == "chamber"].drop_duplicates("rollcall_id").set_index("rollcall_id")["bill_id"]
    rc = rc.assign(bill_id=rc["rollcall_id"].map(first_bill))
    rc["previous_bill"] = rc.groupby("sitting_id")["bill_id"].ffill()
    odg = rc[(rc["subject_type"] == "Ordine del Giorno") & rc["bill_id"].isna()].copy()

    known = set(bills.loc[bills["house"] == "chamber", "bill_id"])
    number = odg["title"].str.extract(r"9/(\d+(?:-[A-Za-z]+)?)/", expand=False)
    exact = "ac" + odg["leg"].astype(str) + "_" + number
    base = "ac" + odg["leg"].astype(str) + "_" + number.str.split("-").str[0]
    odg["bill_id"] = exact.where(exact.isin(known)).fillna(base.where(base.isin(known))).fillna(odg["previous_bill"])
    odg = odg[odg["bill_id"].notna()]
    return odg[["house", "rollcall_id", "bill_id"]]


def rollcall_topics(rollcalls: pd.DataFrame, links: pd.DataFrame, committees: pd.DataFrame,
                    bills: pd.DataFrame) -> pd.DataFrame:
    rc = rollcalls.loc[rollcalls["has_votes"], ["house", "leg", "rollcall_id", "date", "is_final"]]
    links = links.loc[links["bill_known"], ["house", "rollcall_id", "bill_id"]]
    links = pd.concat([links, link_orders_of_the_day(rollcalls, links, bills)], ignore_index=True)
    topics = committees[["house", "bill_id", "topic"]].drop_duplicates()
    out = rc.merge(links, on=["house", "rollcall_id"]).merge(topics, on=["house", "bill_id"])
    # a roll call on two bills of the same topic counts once for that topic
    return out.drop_duplicates(["house", "rollcall_id", "topic"]).sort_values(["house", "date"], ignore_index=True)


def topic_months(rt: pd.DataFrame) -> pd.DataFrame:
    rt = rt.assign(month=rt["date"].dt.to_period("M").dt.to_timestamp())
    return (rt.groupby(["house", "month", "topic"])
            .agg(rollcalls=("rollcall_id", "nunique"), bills=("bill_id", "nunique")).reset_index())


def topic_seasons(rt: pd.DataFrame) -> pd.DataFrame:
    rt = rt.assign(calendar_month=rt["date"].dt.month)
    n = rt.groupby(["house", "topic", "calendar_month"]).size().rename("rollcalls").reset_index()
    n["share"] = n["rollcalls"] / n.groupby(["house", "topic"])["rollcalls"].transform("sum")
    overall = rt.drop_duplicates(["house", "rollcall_id"]).groupby(["house", "calendar_month"]).size()
    overall = (overall / overall.groupby("house").transform("sum")).rename("overall_share").reset_index()
    n = n.merge(overall, on=["house", "calendar_month"])
    n["lift"] = n["share"] / n["overall_share"]
    return n


def main() -> None:
    rollcalls = pd.read_parquet(CLEAN / "rollcalls.parquet")
    links = pd.read_parquet(CLEAN / "rollcall_bills.parquet")
    committees = pd.read_parquet(CLEAN / "bill_committees.parquet")
    bills = pd.read_parquet(CLEAN / "bills.parquet")

    rt = rollcall_topics(rollcalls, links, committees, bills)
    with_votes = rollcalls[rollcalls["has_votes"]].groupby("house").size()
    covered = rt.drop_duplicates(["house", "rollcall_id"]).groupby("house").size()
    for house in with_votes.index:
        print(f"{house}: {covered.get(house, 0):,} of {with_votes[house]:,} roll calls have a topic "
              f"({covered.get(house, 0) / with_votes[house]:.0%})")

    OUT.mkdir(parents=True, exist_ok=True)
    for name, df in {"rollcall_topics": rt, "topic_months": topic_months(rt),
                     "topic_seasons": topic_seasons(rt)}.items():
        df.to_parquet(OUT / f"{name}.parquet", index=False)
        print(f"{name}: {len(df):,} rows -> data/analysis/{name}.parquet")


if __name__ == "__main__":
    main()
