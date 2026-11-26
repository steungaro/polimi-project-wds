"""Majority cohesion: monthly signals that the governing coalition is dividing.

Usage:
    python -m parliament.analysis.cohesion

Run it after parliament.analysis.agreement. Reads data/clean/, data/analysis/family_positions.parquet,
reference/government_ends.csv. Writes to data/analysis/:
    majority_support.parquet     each party family on each confidence vote, on all its members
    majority_rollcalls.parquet   one row per roll call: majority line, split, dissent, defeat, margin
    majority_monthly.parquet     per house, government and month: the six signals, their scores
                                 and how many are in alarm
    majority_departures.parquet  one row per member who left a majority family, and how they voted
                                 at the next confidence vote
    majority_rebels.parquet      per member who left: votes against the own group in the months before,
                                 compared with the members who stayed
    majority_seats.parquet       seats of the majority and yes votes at each confidence vote
    majority_pressure.parquet    per government and month: signals in alarm in the two houses together
    majority_drift.parquet       per majority family and month: votes on which its partners and the
                                 opposition disagreed, and how often it sided with the opposition
    majority_robustness.parquet  share of months with an alarm, under other choices of the rules

Method (see docs/analysis.md, section 6):
- Majority on a date: the families that supported the government at its latest confidence vote.
  A family withdraws its support when its no and abstentions are at least as many as its yes, or
  when less than SUPPORT_SHARE of its members vote yes (it deserts the vote).
- Six signals per month, higher = weaker majority: partners split, rebels, defeats, thin margin,
  confidence defections (all from the votes), members leaving the majority families.
- Each signal is compared with the same government's previous months. The scale of the comparison
  uses all months of the house, so the scores describe the past: they are not a forecast.
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CLEAN = ROOT / "data" / "clean"
OUT = ROOT / "data" / "analysis"
REFERENCE = ROOT / "reference"

SUPPORT_SHARE = 0.25  # fewer yes than this share of the members: the family deserts the vote
MIN_ROLLCALLS = 10  # fewer roll calls than this in a month: no value for that signal
SETTLING_MONTHS = 3  # first months of a government: nothing to compare with, no score
ALARM_SCORE = 2.0  # a signal is in alarm when its score reaches this
LAST_YEAR = 12  # months before the end of a government
TOGETHER = 5  # this many members leaving a group on the same day leave together
REBEL_DAYS = 180  # window before a departure in which the leaver's votes are compared with the group's
REBEL_MIN_VOTES = 30  # fewer votes than this in the window: the member is not compared
REBEL_MIN_STAYERS = 10  # fewer members who stayed than this: no comparison for that departure
VOTE_SIGNALS = ["split", "dissent", "defeats", "thin_margin", "conf_defections"]
SIGNALS = VOTE_SIGNALS + ["departures"]
CHOICES = ["yes", "no", "abstain"]
# how a bill's `initiative` names the government, a minister or the President of the Council
GOVERNMENT_INITIATIVE = r"^Governo|Gov\.|Ministro|Pres\. Consiglio|Vicepres"


def load_ends() -> pd.DataFrame:
    """How each government ended (hand-made table)."""
    return pd.read_csv(REFERENCE / "government_ends.csv", parse_dates=["end_date"], dtype={"trigger": str},
                       keep_default_na=False, na_values={"end_date": [""]})


def is_government_initiative(initiative: pd.Series) -> pd.Series:
    """True when a bill was presented by the government (the government itself, a minister or
    the President of the Council), as written in the bill's `initiative` field."""
    return initiative.fillna("").str.contains(GOVERNMENT_INITIATIVE, regex=True)


def agenda_flags(rollcall_bills: pd.DataFrame, bills: pd.DataFrame) -> pd.Series:
    """Whether each linked roll call is on the government's agenda (on at least one government
    bill), indexed by (house, rollcall_id)."""
    gov = bills[["house", "bill_id"]].assign(gov=is_government_initiative(bills["initiative"]))
    links = rollcall_bills[["house", "rollcall_id", "bill_id"]].merge(gov, on=["house", "bill_id"], how="left")
    return links["gov"].eq(True).groupby([links["house"], links["rollcall_id"]]).any()


def government_ids(dates: pd.Series, governments: pd.DataFrame) -> pd.Series:
    """Government in office on each date (the latest one sworn in on or before it)."""
    g = governments.sort_values("start").reset_index(drop=True)
    idx = g["start"].searchsorted(dates, side="right") - 1
    return pd.Series(g["government_id"].to_numpy()[idx], index=dates.index)


def members_in_office(memberships: pd.DataFrame, groups: pd.DataFrame, house: str, date: pd.Timestamp) -> pd.Series:
    """Number of members of each party family (Mixed group excluded) in office on a date."""
    family = groups.drop_duplicates(["house", "group_id"]).set_index(["house", "group_id"])["family"]
    m = memberships[(memberships["house"] == house) & (memberships["start"] <= date)
                    & (memberships["end"].isna() | (memberships["end"] >= date))]
    fam = pd.MultiIndex.from_arrays([m["house"], m["group_id"]]).map(family)
    counts = m.assign(family=fam).groupby("family")["member_id"].nunique()
    return counts.drop("mixed", errors="ignore")


def supports(votes: pd.DataFrame, share: float = SUPPORT_SHARE) -> pd.Series:
    """Whether each family supports the government: more yes than no and abstentions, from at least
    `share` of its members. Parties often withdraw by leaving the chamber (Draghi, 20 July 2022), but
    confidence votes are also routinely missed by many members of loyal parties."""
    return (votes["yes"] > votes["no"] + votes["abstain"]) & (votes["yes"] >= share * votes["members"])


def support_table(confidence: pd.DataFrame, memberships: pd.DataFrame, groups: pd.DataFrame) -> pd.DataFrame:
    """How each party family voted on each confidence vote, counted on all its members in office.
    Families whose members all stayed away get a row with yes = 0."""
    rows = []
    votes = confidence.drop_duplicates(["house", "rollcall_id"])[["house", "rollcall_id", "date", "government_id"]]
    for v in votes.itertuples(index=False):
        size = members_in_office(memberships, groups, v.house, pd.Timestamp(v.date)).rename("members")
        cast = confidence[(confidence["house"] == v.house) & (confidence["rollcall_id"] == v.rollcall_id)]
        cast = cast.set_index("family")[["yes", "no", "abstain"]]
        t = size.to_frame().join(cast, how="left").fillna({"yes": 0, "no": 0, "abstain": 0})
        t = t.reset_index().rename(columns={"index": "family"})
        rows.append(t.assign(house=v.house, rollcall_id=v.rollcall_id, date=v.date, government_id=v.government_id))
    out = pd.concat(rows, ignore_index=True)
    for col in ("yes", "no", "abstain", "members"):
        out[col] = out[col].astype(int)
    out["supports"] = supports(out)
    return out[["house", "rollcall_id", "date", "government_id", "family", "yes", "no", "abstain", "members",
                "supports"]]


def majority_flags(positions: pd.DataFrame, support: pd.DataFrame) -> pd.Series:
    """Whether each row's family was in the majority on its date: it supported the government
    at that government's latest confidence vote on or before the date. Before a government's
    first confidence vote no family is in its majority."""
    left = positions[["house", "date", "family", "government_id"]].reset_index()
    left["date"] = left["date"].astype("datetime64[ns]")
    right = support[["house", "date", "family", "supports", "government_id"]].rename(
        columns={"government_id": "conf_government"})
    right["date"] = right["date"].astype("datetime64[ns]")
    merged = pd.merge_asof(left.sort_values("date"), right.sort_values("date"), on="date",
                           by=["house", "family"], direction="backward")
    flag = merged["supports"].eq(True) & (merged["conf_government"] == merged["government_id"])
    return pd.Series(flag.to_numpy(), index=merged["index"]).reindex(positions.index)


def rollcall_measures(positions: pd.DataFrame, rollcalls: pd.DataFrame, agenda: pd.Series) -> pd.DataFrame:
    """One row per roll call with at least one majority family.

    positions: family positions with columns house, leg, rollcall_id, date, government_id, family,
    position, voters, cohesion, in_majority. rollcalls: house, rollcall_id, yes, no, abstain,
    approved. agenda: government-agenda flag indexed by (house, rollcall_id).
    """
    keys = ["house", "rollcall_id"]
    maj = positions[positions["in_majority"]].copy()
    maj["with_position"] = maj["voters"] * maj["cohesion"]
    maj["dissent"] = maj["voters"] - maj["with_position"]

    # Majority line: the position held by most majority members who voted.
    by_position = maj.groupby(keys + ["position"])["with_position"].sum().reset_index()
    line = by_position.sort_values("with_position").drop_duplicates(keys, keep="last")
    line = line.set_index(keys)["position"].rename("line")

    out = maj.groupby(keys).agg(leg=("leg", "first"), date=("date", "first"),
                                government_id=("government_id", "first"),
                                n_majority=("family", "size"), n_positions=("position", "nunique"),
                                dissent_votes=("dissent", "sum"), majority_voters=("voters", "sum"))
    out = out.join(line).reset_index()
    out["split"] = (out["n_majority"] >= 2) & (out["n_positions"] > 1)
    idx = pd.MultiIndex.from_frame(out[keys])
    out["agenda"] = agenda.astype(bool).reindex(idx, fill_value=False).to_numpy()

    # Opposed: at least one party outside the majority took a position other than the majority line.
    others = positions[~positions["in_majority"]][keys + ["position"]].merge(out[keys + ["line"]], on=keys)
    opposed = others[others["position"] != others["line"]].drop_duplicates(keys).set_index(keys).index
    out["opposed"] = pd.MultiIndex.from_frame(out[keys]).isin(opposed)

    rc = out[keys + ["line"]].merge(rollcalls[keys + ["yes", "no", "abstain", "approved"]], on=keys, how="left")
    approved = rc["approved"].fillna(False).astype(bool)
    line_yes, line_no = rc["line"] == "yes", rc["line"] == "no"
    # An abstaining majority lets the text pass on purpose: only a lost yes or no is a defeat.
    # (In the Senate up to the 17th legislature abstentions are already recorded as "no".)
    out["defeated"] = ((line_yes & ~approved) | (line_no & approved)).to_numpy()
    # A missing total of abstentions (a few Senate roll calls) means none were recorded.
    yes, no, abstain = (rc[col].astype(float).fillna(0) for col in ("yes", "no", "abstain"))
    with_line = yes.where(line_yes, no)
    against = (no + abstain).where(line_yes, yes)
    cast = yes + no + abstain
    # The margin is measured only when the majority is opposed: when the opposition votes with it,
    # a large margin says nothing about the majority's strength.
    out["margin"] = ((with_line - against) / cast.where(cast > 0)).where(out["opposed"].to_numpy()).to_numpy()
    return out[["house", "leg", "rollcall_id", "date", "government_id", "agenda", "n_majority", "line",
                "split", "dissent_votes", "majority_voters", "defeated", "opposed", "margin"]]


def month_start(dates: pd.Series) -> pd.Series:
    return dates.dt.to_period("M").dt.to_timestamp()


def with_previous_vote(support: pd.DataFrame) -> pd.DataFrame:
    """Each family's row on each confidence vote, with whether the family supported the
    government at the previous confidence vote of the same government and house
    (`was_supporting`; missing on a government's first confidence vote)."""
    conf = support.copy()
    conf["date"] = pd.to_datetime(conf["date"])
    votes = conf[["house", "government_id", "rollcall_id", "date"]].drop_duplicates(["house", "rollcall_id"])
    votes = votes.sort_values(["date", "rollcall_id"])
    votes["previous"] = votes.groupby(["house", "government_id"])["rollcall_id"].shift(1)
    conf = conf.merge(votes[["house", "rollcall_id", "previous"]], on=["house", "rollcall_id"])
    before = conf[["house", "rollcall_id", "family", "supports"]].rename(
        columns={"rollcall_id": "previous", "supports": "was_supporting"})
    conf = conf.merge(before, on=["house", "previous", "family"], how="left")
    conf["was_supporting"] = conf["was_supporting"].astype("boolean").fillna(False)
    conf.loc[conf["previous"].isna(), "was_supporting"] = pd.NA
    return conf


def monthly_signals(measures: pd.DataFrame, support: pd.DataFrame, defeats_on_agenda: bool = False) -> pd.DataFrame:
    """The signals from the votes, for each house, government and month (higher = weaker majority). A signal
    computed on fewer than MIN_ROLLCALLS roll calls is left empty.

    split, dissent and thin_margin use the votes on government bills. defeats uses all the roll
    calls (only those on government bills with `defeats_on_agenda`). conf_defections uses the
    confidence votes: the members of the families that supported the government at the vote before
    who now voted no or abstained, plus all who did not vote yes in a family that withdrew."""
    keys = ["house", "government_id", "month"]
    m = measures.assign(month=month_start(pd.to_datetime(measures["date"])))
    agenda = m["agenda"].astype(bool)
    counted = agenda if defeats_on_agenda else pd.Series(True, index=m.index)
    m["split_agenda"] = m["split"].astype(float).where(agenda)
    m["dissent_agenda"] = m["dissent_votes"].where(agenda)
    m["voters_agenda"] = m["majority_voters"].where(agenda)
    m["margin_agenda"] = m["margin"].where(agenda)
    m["defeated"] = m["defeated"].astype(float).where(counted)
    out = m.groupby(keys).agg(
        n_agenda=("agenda", "sum"), n_all=("defeated", "count"), n_defeats=("defeated", "sum"),
        split=("split_agenda", "mean"), dissent_votes=("dissent_agenda", "sum"), voters=("voters_agenda", "sum"),
        median_margin=("margin_agenda", "median"), n_opposed=("margin_agenda", "count"),
        defeats=("defeated", "mean")).reset_index()
    out["dissent"] = out["dissent_votes"] / out["voters"].where(out["voters"] > 0)
    out["thin_margin"] = 1 - out["median_margin"]
    out.loc[out["n_agenda"] < MIN_ROLLCALLS, ["split", "dissent"]] = float("nan")
    out.loc[out["n_opposed"] < MIN_ROLLCALLS, "thin_margin"] = float("nan")
    out.loc[out["n_all"] < MIN_ROLLCALLS, "defeats"] = float("nan")

    conf = with_previous_vote(support)
    conf = conf[conf["was_supporting"].fillna(False).astype(bool)].copy()
    conf["month"] = month_start(conf["date"])
    conf["defectors"] = (conf["no"] + conf["abstain"]).where(conf["supports"], conf["members"] - conf["yes"])
    d = conf.groupby(keys)[["defectors", "members"]].sum()
    out = out.merge((d["defectors"] / d["members"]).rename("conf_defections").reset_index(), on=keys, how="left")
    out[["n_agenda", "n_defeats"]] = out[["n_agenda", "n_defeats"]].astype(int)
    return out[keys + ["n_agenda", "n_all", "n_defeats"] + VOTE_SIGNALS]


def departures(memberships: pd.DataFrame, groups: pd.DataFrame, governments: pd.DataFrame,
               support: pd.DataFrame) -> pd.DataFrame:
    """Members who left a family of the majority for another family or the Mixed group, during a
    legislature. A group whose members all leave on the same day was dissolved, and is left out;
    members who leave Parliament are not counted. `together`: at least TOGETHER members left the
    group on that day. `to_majority`: the new family was in the majority the day before."""
    keys = ["house", "leg", "member_id"]
    m = memberships.sort_values(keys + ["start"]).reset_index(drop=True)
    by_member = m.groupby(keys)
    m["to_group"], m["date"] = by_member["group_id"].shift(-1), pd.to_datetime(by_member["start"].shift(-1))
    moves = m.dropna(subset=["to_group"]).reset_index(drop=True)
    family = groups.drop_duplicates(["house", "group_id"]).set_index(["house", "group_id"])["family"]
    moves["family"] = pd.MultiIndex.from_frame(moves[["house", "group_id"]]).map(family)
    moves["to_family"] = pd.MultiIndex.from_frame(moves[["house", "to_group"]]).map(family)
    moves["government_id"] = government_ids(moves["date"], governments)

    day_before = moves[["house", "government_id"]].assign(date=moves["date"] - pd.Timedelta(days=1))
    in_majority = majority_flags(day_before.assign(family=moves["family"]), support)
    moves["to_majority"] = majority_flags(day_before.assign(family=moves["to_family"]), support) & (
        moves["to_family"] != "mixed")
    same_day = ["house", "group_id", "date"]
    moves["left"] = moves.groupby(same_day)["member_id"].transform("nunique")
    size = {k: m.loc[(m["house"] == k[0]) & (m["group_id"] == k[1]) & (m["start"] < k[2])
                     & (m["end"].isna() | (pd.to_datetime(m["end"]) >= k[2] - pd.Timedelta(days=1))), "member_id"].nunique()
            for k in moves[same_day].drop_duplicates().itertuples(index=False, name=None)}
    moves["members"] = [size[k] for k in moves[same_day].itertuples(index=False, name=None)]
    moves["together"] = moves["left"] >= TOGETHER
    out = moves[in_majority & (moves["family"] != "mixed") & (moves["family"] != moves["to_family"])
                & (moves["left"] < moves["members"])]
    return out[["house", "leg", "government_id", "date", "member_id", "group_id", "family", "to_group", "to_family",
                "to_majority", "left", "members", "together"]].reset_index(drop=True)


def majority_seats(support: pd.DataFrame, confidence: pd.DataFrame, memberships: pd.DataFrame) -> pd.DataFrame:
    """At each confidence vote: the members of the families that support the government (`seats`),
    the yes votes actually cast, Mixed group included (`yes`), and all the members in office with
    a group (`total`)."""
    keys = ["house", "government_id", "rollcall_id", "date"]
    seats = support.assign(seats=support["members"].where(support["supports"], 0)).groupby(keys)["seats"].sum().reset_index()
    yes = confidence.groupby(["house", "rollcall_id"])["yes"].sum()
    seats["yes"] = pd.MultiIndex.from_frame(seats[["house", "rollcall_id"]]).map(yes).astype(int)
    seats["total"] = [memberships.loc[(memberships["house"] == h) & (memberships["start"] <= d)
                                      & (memberships["end"].isna() | (memberships["end"] >= d)), "member_id"].nunique()
                      for h, d in zip(seats["house"], seats["date"])]
    return seats.sort_values(["house", "date", "rollcall_id"], ignore_index=True)


def add_departures(monthly: pd.DataFrame, left: pd.DataFrame, seats: pd.DataFrame) -> pd.DataFrame:
    """Add the signal `departures`: members who left the majority families in the month, as a share
    of the seats of the majority at the latest confidence vote."""
    keys = ["house", "government_id", "month"]
    n = left.assign(month=month_start(pd.to_datetime(left["date"]))).groupby(keys).size()
    out = monthly.copy()
    out["n_departures"] = pd.MultiIndex.from_frame(out[keys]).map(n).fillna(0).astype(int)
    votes = seats[["house", "government_id", "date", "seats"]].assign(date=seats["date"].astype("datetime64[ns]"))
    ends = out[["house", "government_id"]].assign(
        date=(out["month"] + pd.offsets.MonthEnd(0)).astype("datetime64[ns]")).reset_index()
    size = pd.merge_asof(ends.sort_values("date"), votes.sort_values("date"), on="date", by=["house", "government_id"])
    size = size.set_index("index")["seats"].reindex(out.index)
    out["departures"] = out["n_departures"] / size.where(size > 0)
    return out


def after_leaving(left: pd.DataFrame, votes: pd.DataFrame, confidence: pd.DataFrame) -> pd.Series:
    """How each member who left voted at the next confidence vote of the same government: "yes",
    "no or abstain", "did not vote", or "no later confidence vote" (also when the individual votes of
    that roll call are missing). votes: individual yes, no and abstain (house, rollcall_id,
    member_id, choice)."""
    as_ns = {"date": "datetime64[ns]"}
    calls = (confidence.drop_duplicates(["house", "rollcall_id"])[["house", "government_id", "rollcall_id", "date"]]
             .astype(as_ns).rename(columns={"date": "vote_date"}))
    recorded = pd.MultiIndex.from_frame(votes[["house", "rollcall_id"]].drop_duplicates())
    calls = calls[pd.MultiIndex.from_frame(calls[["house", "rollcall_id"]]).isin(recorded)].sort_values("vote_date")
    d = left[["house", "government_id", "date", "member_id"]].astype(as_ns).reset_index().sort_values("date")
    d = pd.merge_asof(d, calls, left_on="date", right_on="vote_date", by=["house", "government_id"],
                      direction="forward", allow_exact_matches=False).set_index("index").reindex(left.index)
    choice = votes.set_index(["house", "rollcall_id", "member_id"])["choice"]
    choice = choice[~choice.index.duplicated()]
    found = pd.MultiIndex.from_frame(d[["house", "rollcall_id", "member_id"]].astype(str)).map(choice)
    out = pd.Series(found, index=left.index).map({"yes": "yes", "no": "no or abstain", "abstain": "no or abstain"})
    out = out.fillna("did not vote")
    return out.where(d["rollcall_id"].notna(), "no later confidence vote")


def group_lines(votes: pd.DataFrame) -> pd.Series:
    """The line of each group on each roll call: the choice of most of its members who voted yes,
    no or abstain. Indexed by house, rollcall_id, group_id."""
    keys = ["house", "rollcall_id", "group_id"]
    n = votes.groupby(keys + ["choice"], observed=True).size().rename("n").reset_index()
    return n.sort_values("n").drop_duplicates(keys, keep="last").set_index(keys)["choice"]


def rebels_before_leaving(left: pd.DataFrame, votes: pd.DataFrame, days: int = REBEL_DAYS,
                          min_votes: int = REBEL_MIN_VOTES) -> pd.DataFrame:
    """For each member who left: the share of their votes against their group's line in the `days`
    before leaving, compared with the members of the same group who did not leave on that day.
    `outlier`: above the 90th percentile of those who stayed. Members with fewer than `min_votes`
    votes in the window, and groups with fewer than REBEL_MIN_STAYERS such members who stayed, are
    not compared. votes: individual yes, no and abstain (house, rollcall_id, date, member_id, group_id,
    choice)."""
    groups = pd.MultiIndex.from_frame(left[["house", "group_id"]].drop_duplicates())
    v = votes[pd.MultiIndex.from_frame(votes[["house", "group_id"]]).isin(groups)].copy()
    line = group_lines(v)
    lines = pd.MultiIndex.from_frame(v[["house", "rollcall_id", "group_id"]]).map(line)
    v["against"] = v["choice"].to_numpy() != lines.to_numpy()
    by_group = {k: d for k, d in v.groupby(["house", "group_id"], observed=True)}
    rows = []
    for (house, group, date), leavers in left.groupby(["house", "group_id", "date"]):
        w = by_group[(house, group)]
        w = w[(w["date"] < date) & (w["date"] >= date - pd.Timedelta(days=days))]
        rate = w.groupby("member_id")["against"].agg(["mean", "size"])
        rate = rate[rate["size"] >= min_votes]
        stayed = rate.loc[~rate.index.isin(set(leavers["member_id"])), "mean"]
        if len(stayed) < REBEL_MIN_STAYERS:
            continue
        for r in leavers[leavers["member_id"].isin(rate.index)].itertuples():
            rows.append({"house": house, "government_id": r.government_id, "date": date, "member_id": r.member_id,
                         "group_id": group, "family": r.family, "together": r.together,
                         "votes": int(rate.loc[r.member_id, "size"]), "against": rate.loc[r.member_id, "mean"],
                         "group_median": stayed.median(), "group_q90": stayed.quantile(0.9)})
    columns = ["house", "government_id", "date", "member_id", "group_id", "family", "together", "votes", "against",
               "group_median", "group_q90"]
    out = pd.DataFrame(rows, columns=columns)
    out["outlier"] = out["against"] > out["group_q90"]
    return out


def add_scores(monthly: pd.DataFrame, past_scale: bool = False, signals: list[str] = SIGNALS) -> pd.DataFrame:
    """Score each signal against the same government's previous months:
    (value - mean of the previous months) / scale, and count the signals in alarm.

    The scale is the larger of the std of the government's previous months and the std of the
    signal over all months of the house (over the months before, with `past_scale`), so that a
    government with almost no variation does not turn a tiny change into a large score. The first
    SETTLING_MONTHS months of a government have no score."""
    out = monthly.sort_values(["house", "month", "government_id"]).reset_index(drop=True)
    government = [out["house"], out["government_id"]]
    settling = out.groupby(["house", "government_id"]).cumcount() < SETTLING_MONTHS
    scores = []
    for signal in signals:
        x = out[signal].astype(float)
        mean = x.groupby(government).transform(lambda v: v.expanding().mean().shift(1))
        own = x.groupby(government).transform(lambda v: v.expanding(min_periods=2).std().shift(1))
        by_house = x.groupby(out["house"])
        house = (by_house.transform(lambda v: v.expanding(min_periods=2).std().shift(1)) if past_scale
                 else by_house.transform("std"))
        scale = pd.concat([own.fillna(0), house.fillna(0)], axis=1).max(axis=1)
        score = (x - mean) / scale.where(scale > 0)
        never_varies = (scale == 0) & (x == mean)
        out[f"score_{signal}"] = score.mask(never_varies, 0.0).mask(settling)
        scores.append(f"score_{signal}")
    out["n_alarms"] = (out[scores] >= ALARM_SCORE).sum(axis=1).where(out[scores].notna().any(axis=1))
    return out


def combined_pressure(monthly: pd.DataFrame, signals: list[str] = SIGNALS) -> pd.DataFrame:
    """One row per government and month for both houses together: `pressure`, the number of
    signals in alarm (score >= ALARM_SCORE) in the Chamber plus those in the Senate (0 = calm), and
    the house and signal with the highest score, to say what drives the month. Months with no
    score in either house (a government's first months) have no value."""
    score_cols = [f"score_{x}" for x in signals]
    long = monthly.melt(id_vars=["house", "government_id", "month"], value_vars=score_cols,
                        var_name="signal", value_name="score").dropna(subset=["score"])
    long["signal"] = long["signal"].str.removeprefix("score_")
    count = (long["score"] >= ALARM_SCORE).groupby([long["government_id"], long["month"]]).sum().rename("pressure")
    top = long.sort_values("score").drop_duplicates(["government_id", "month"], keep="last")
    top = top.rename(columns={"house": "worst_house", "signal": "worst_signal", "score": "worst_score"})
    top = top.set_index(["government_id", "month"]).join(count).reset_index()
    months = monthly[["government_id", "month"]].drop_duplicates()
    out = months.merge(top[["government_id", "month", "pressure", "worst_house", "worst_signal", "worst_score"]],
                       on=["government_id", "month"], how="left")
    return out.sort_values(["month", "government_id"], ignore_index=True)


def partner_drift(positions: pd.DataFrame) -> pd.DataFrame:
    """For each majority party and month: on how many roll calls its partners and the opposition
    took different positions (`divided`), and on how many of those it sided with the opposition
    (`with_opposition`). A party drifting towards the other camp shows a rising share.

    positions: family positions with house, rollcall_id, date, government_id, family, position,
    voters, cohesion, in_majority. The partners' and the opposition's positions are those held by
    most of their voting members."""
    keys = ["house", "rollcall_id"]
    p = positions.assign(w=positions["voters"] * positions["cohesion"])

    def weights(df: pd.DataFrame) -> pd.DataFrame:
        return df.pivot_table(index=keys, columns="position", values="w", aggfunc="sum", fill_value=0.0
                              ).reindex(columns=CHOICES, fill_value=0.0)

    opposition = weights(p[~p["in_majority"]])
    opposition_line = opposition.idxmax(axis=1).where(opposition.sum(axis=1) > 0).rename("opposition")
    maj = p[p["in_majority"]].reset_index(drop=True)
    totals = weights(maj).reindex(pd.MultiIndex.from_frame(maj[keys])).to_numpy()
    own = pd.get_dummies(maj["position"]).reindex(columns=CHOICES, fill_value=False).to_numpy() * maj[["w"]].to_numpy()
    others = pd.DataFrame(totals - own, columns=CHOICES)
    maj["partners"] = others.idxmax(axis=1).where(others.sum(axis=1) > 0)
    maj = maj.join(opposition_line, on=keys).dropna(subset=["partners", "opposition"])
    maj = maj[maj["partners"] != maj["opposition"]]
    maj = maj.assign(month=month_start(pd.to_datetime(maj["date"])),
                     with_opposition=(maj["position"] == maj["opposition"]).astype(int))
    return (maj.groupby(["house", "government_id", "family", "month"])
            .agg(divided=("rollcall_id", "size"), with_opposition=("with_opposition", "sum")).reset_index())


def alarm_shares(pressure: pd.DataFrame, ends: pd.DataFrame) -> pd.DataFrame:
    """Months with at least one signal in alarm, in the last year of the governments by how they
    ended, and in all the other months. Months after a government resigned are left out."""
    p = pressure.dropna(subset=["pressure"]).merge(ends[["government_id", "end_date", "how"]], on="government_id")
    end_month = month_start(p["end_date"])
    last_year = p["month"] > end_month - pd.DateOffset(months=LAST_YEAR)
    p["period"] = p["how"].where(last_year, "other")
    p = p[p["end_date"].isna() | (p["month"] <= end_month)]
    return (p.assign(alarm=p["pressure"] >= 1).groupby("period")
            .agg(months=("alarm", "size"), alarms=("alarm", "sum")).reset_index())


def robustness(positions: pd.DataFrame, rollcalls: pd.DataFrame, agenda: pd.Series, support: pd.DataFrame,
               ends: pd.DataFrame, confidence: pd.DataFrame, memberships: pd.DataFrame, groups: pd.DataFrame,
               governments: pd.DataFrame) -> pd.DataFrame:
    """alarm_shares under other choices of the rules."""
    variants = {"main": {}, "only the signals from the votes": {"signals": VOTE_SIGNALS},
                "support: half of the members": {"share": 0.5}, "support: a third": {"share": 1 / 3},
                "support: a tenth": {"share": 0.1}, "defeats on government bills only": {"defeats_on_agenda": True},
                "scale from the past only": {"past_scale": True}}
    rows = []
    for name, v in variants.items():
        s = support.assign(supports=supports(support, v.get("share", SUPPORT_SHARE)))
        signals = v.get("signals", SIGNALS)
        measures = rollcall_measures(positions.assign(in_majority=majority_flags(positions, s)), rollcalls, agenda)
        monthly = add_departures(monthly_signals(measures, s, v.get("defeats_on_agenda", False)),
                                 departures(memberships, groups, governments, s),
                                 majority_seats(s, confidence, memberships))
        scored = add_scores(monthly, v.get("past_scale", False), signals)
        rows.append(alarm_shares(combined_pressure(scored, signals), ends).assign(variant=name))
    return pd.concat(rows, ignore_index=True)[["variant", "period", "months", "alarms"]]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rollcalls = pd.read_parquet(CLEAN / "rollcalls.parquet").astype({"house": str})
    governments = pd.read_parquet(CLEAN / "governments.parquet")
    confidence = pd.read_parquet(CLEAN / "confidence_support.parquet").astype({"house": str})
    bills = pd.read_parquet(CLEAN / "bills.parquet").astype({"house": str})
    links = pd.read_parquet(CLEAN / "rollcall_bills.parquet").astype({"house": str})
    memberships = pd.read_parquet(CLEAN / "group_memberships.parquet").astype({"house": str})
    groups = pd.read_parquet(CLEAN / "groups.parquet").astype({"house": str})
    positions = pd.read_parquet(OUT / "family_positions.parquet").astype({"house": str})
    ends = load_ends()
    votes = pd.read_parquet(CLEAN / "votes", columns=["house", "rollcall_id", "date", "member_id", "group_id", "choice"],
                            filters=[("choice", "in", CHOICES)])
    votes = votes.astype({c: str for c in ["house", "rollcall_id", "member_id", "group_id", "choice"]})

    positions["government_id"] = government_ids(positions["date"], governments)
    support = support_table(confidence, memberships, groups)
    positions["in_majority"] = majority_flags(positions, support)
    agenda = agenda_flags(links, bills)
    measures = rollcall_measures(positions, rollcalls, agenda)
    left = departures(memberships, groups, governments, support)
    calls = pd.MultiIndex.from_frame(confidence[["house", "rollcall_id"]].drop_duplicates())
    left["next_confidence"] = after_leaving(
        left, votes[pd.MultiIndex.from_frame(votes[["house", "rollcall_id"]]).isin(calls)], confidence)
    rebels = rebels_before_leaving(left, votes)
    del votes
    seats = majority_seats(support, confidence, memberships)
    monthly = add_scores(add_departures(monthly_signals(measures, support), left, seats))
    pressure = combined_pressure(monthly)
    on_agenda = pd.MultiIndex.from_frame(measures.loc[measures["agenda"], ["house", "rollcall_id"]])
    drift = partner_drift(positions[pd.MultiIndex.from_frame(positions[["house", "rollcall_id"]]).isin(on_agenda)])
    checks = robustness(positions, rollcalls, agenda, support, ends, confidence, memberships, groups, governments)

    support.to_parquet(OUT / "majority_support.parquet", index=False)
    measures.to_parquet(OUT / "majority_rollcalls.parquet", index=False)
    monthly.to_parquet(OUT / "majority_monthly.parquet", index=False)
    left.to_parquet(OUT / "majority_departures.parquet", index=False)
    seats.to_parquet(OUT / "majority_seats.parquet", index=False)
    rebels.to_parquet(OUT / "majority_rebels.parquet", index=False)
    pressure.to_parquet(OUT / "majority_pressure.parquet", index=False)
    drift.to_parquet(OUT / "majority_drift.parquet", index=False)
    checks.to_parquet(OUT / "majority_robustness.parquet", index=False)

    print(f"majority_rollcalls: {len(measures):,} roll calls ({measures['agenda'].mean():.0%} on government bills, "
          f"{measures['opposed'].mean():.0%} opposed)")
    print(f"majority_pressure: {pressure['pressure'].notna().sum()} months read, "
          f"{(pressure['pressure'] >= 1).sum()} with an alarm, {(pressure['pressure'] >= 2).sum()} with two or more")
    print(f"majority_departures: {len(left):,} members left a majority family, {left['together'].sum()} of them together")
    print("next confidence vote after leaving:", left.groupby("together")["next_confidence"].value_counts().to_dict())
    print(f"majority_rebels: {len(rebels)} leavers compared, {rebels['outlier'].mean():.0%} above the 90th percentile "
          f"of their group ({rebels.loc[~rebels['together'], 'outlier'].mean():.0%} of those who left alone)")
    checks["share"] = checks["alarms"] / checks["months"]
    print(checks.pivot(index="variant", columns="period", values="share").round(2).to_string())


if __name__ == "__main__":
    main()
