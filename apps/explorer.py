"""Data explorer for the clean parliament data.

Run from the project folder:
    .venv/bin/streamlit run apps/explorer.py

Reads data/clean/ (rebuild it with `python -m parliament.clean`).
"""

import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from apps.checks import need  # noqa: E402

CLEAN = Path(__file__).resolve().parent.parent / "data" / "clean"
ANALYSIS = CLEAN.parent / "analysis"
# left to right, roughly; used to order the agreement heatmap
FAMILY_ORDER = ["left", "pd", "democratic_centre", "liberal_centre", "centre_left_centrists", "m5s", "m5s_splinters",
                "autonomies", "moderate_centre_right", "fi", "lega", "fdi"]
MIN_PAIR_ROLLCALLS = 50  # fewer shared roll calls than this: too few to show
HOUSES = {"chamber": "Chamber", "senate": "Senate"}
CAST = ["yes", "no", "abstain"]  # choices that express a position
CHOICE_COLORS = alt.Scale(
    domain=["yes", "no", "abstain", "not_voting", "present_not_voting", "on_leave", "absent",
            "voted_secret", "requester_not_voting"],
    range=["#2e7d32", "#c62828", "#f9a825", "#bdbdbd", "#9e9e9e", "#90a4ae", "#e0e0e0",
           "#7e57c2", "#8d6e63"])

MONTH_AXIS = alt.X("month:T", title=None, axis=alt.Axis(format="%b %Y"))

st.set_page_config(page_title="Static exploration", layout="wide")
need([CLEAN / "rollcalls.parquet", CLEAN / "votes", ANALYSIS], "python -m parliament.clean")


def choice_color(present) -> alt.Color:
    """Vote colours, with a legend listing only the choices that appear in the chart."""
    values = [c for c in CHOICE_COLORS.domain if c in set(present)]
    return alt.Color("choice:N", scale=CHOICE_COLORS, title="Vote", legend=alt.Legend(values=values))


# ---------------------------------------------------------------- data loading (cached)

TABLES = ["bill_committees", "bills", "bill_topics", "governments", "group_memberships", "groups", "members",
          "rollcall_bills", "rollcalls"]  # the speeches (most of the memory) are not shown here


@st.cache_data
def load():
    t = {name: pd.read_parquet(CLEAN / f"{name}.parquet") for name in TABLES}
    # one display name per group and legislature (Senate groups get renamed: the latest name)
    g = t["groups"].sort_values("start").drop_duplicates(["house", "leg", "group_id"], keep="last")
    t["group_names"] = g.set_index(["house", "leg", "group_id"])["acronym"]
    m = t["members"]
    m["name"] = m["first_name"] + " " + m["last_name"]
    return t


@st.cache_data
def votes_of(house: str, leg: int) -> pd.DataFrame:
    v = pd.read_parquet(CLEAN / "votes" / f"house={house}" / f"leg={leg}" / "votes.parquet")
    names = T["group_names"].xs((house, leg), level=["house", "leg"])
    v["group"] = v["group_id"].astype(str).map(names).fillna("(no group)")
    return v


@st.cache_data
def group_lines(house: str, leg: int) -> pd.DataFrame:
    """For each roll call and group: the line (most common of yes/no/abstain among members who
    cast a vote) and the share of those members who followed it (cohesion)."""
    v = votes_of(house, leg)
    cast = v[v["choice"].isin(CAST)]
    counts = cast.groupby(["rollcall_id", "group", "choice"], observed=True).size().rename("n").reset_index()
    counts = counts.sort_values("n", ascending=False)
    line = counts.drop_duplicates(["rollcall_id", "group"]).rename(columns={"choice": "line", "n": "with_line"})
    total = counts.groupby(["rollcall_id", "group"], observed=True)["n"].sum().rename("cast")
    line = line.merge(total.reset_index(), on=["rollcall_id", "group"])
    line["cohesion"] = line["with_line"] / line["cast"]
    return line


T = load()
rollcalls, members, bills = T["rollcalls"], T["members"], T["bills"]


def pick_house_leg(key: str, default_house: str = "chamber"):
    c1, c2 = st.columns(2)
    house = c1.selectbox("House", list(HOUSES), format_func=HOUSES.get, key=f"{key}_house",
                         index=list(HOUSES).index(default_house))
    legs = sorted(rollcalls.loc[rollcalls.house == house, "leg"].unique(), reverse=True)
    leg = c2.selectbox("Legislature", legs, key=f"{key}_leg")
    return house, int(leg)


# ---------------------------------------------------------------- pages

def page_overview():
    st.header("What is in the data")
    rc = rollcalls.groupby(["house", "leg"], observed=True)
    summary = pd.DataFrame({
        "roll calls": rc.size(),
        "with individual votes": rc["has_votes"].sum(),
        "from": rc["date"].min().dt.date,
        "to": rc["date"].max().dt.date,
        "members": members.groupby(["house", "leg"], observed=True).size(),
        "bills": bills.groupby(["house", "leg"], observed=True).size(),
    }).reset_index()
    summary["house"] = summary["house"].map(HOUSES)
    st.dataframe(summary, hide_index=True)
    st.caption("Senate 13th–16th legislatures are not downloaded yet.")

    st.subheader("Roll calls per month")
    per_month = (rollcalls.assign(month=rollcalls["date"].dt.to_period("M").dt.to_timestamp(),
                                  house=rollcalls["house"].map(HOUSES))
                 .groupby(["month", "house"], observed=True).size().rename("roll calls").reset_index())
    st.altair_chart(alt.Chart(per_month).mark_bar().encode(
        x=MONTH_AXIS, y="roll calls:Q", color=alt.Color("house:N", title="House"),
        tooltip=["month:T", "house:N", "roll calls:Q"]).properties(height=300), width="stretch")


def page_rollcalls():
    st.header("Roll calls")
    house, leg = pick_house_leg("rc")
    rc = rollcalls[(rollcalls.house == house) & (rollcalls.leg == leg)]

    c1, c2, c3 = st.columns([2, 1, 1])
    text = c1.text_input("Search in title and description", placeholder="e.g. fiducia, immigrazione, bilancio")
    kind = c2.selectbox("Type", ["all", "final votes", "confidence", "no-confidence", "secret"])
    dates = c3.date_input("Period", (rc["date"].min(), rc["date"].max()),
                          min_value=rc["date"].min(), max_value=rc["date"].max())
    if text:
        hay = rc["title"].fillna("") + " " + rc["description"].fillna("")
        rc = rc[hay.str.contains(text, case=False, regex=False)]
    flag = {"final votes": "is_final", "confidence": "is_confidence",
            "no-confidence": "is_no_confidence", "secret": "is_secret"}.get(kind)
    if flag:
        rc = rc[rc[flag]]
    if len(dates) == 2:
        rc = rc[(rc["date"].dt.date >= dates[0]) & (rc["date"].dt.date <= dates[1])]

    st.write(f"**{len(rc):,} roll calls.** Click a row to see how everyone voted.")
    shown = rc[["date", "title", "description", "yes", "no", "abstain", "approved", "rollcall_id"]].sort_values(
        "date", ascending=False)
    sel = st.dataframe(shown, hide_index=True, on_select="rerun", selection_mode="single-row",
                       column_config={"date": st.column_config.DateColumn(format="YYYY-MM-DD")},
                       height=320)
    if not sel.selection.rows:
        return
    show_rollcall(house, leg, shown.iloc[sel.selection.rows[0]]["rollcall_id"])


def show_rollcall(house, leg, rollcall_id):
    r = rollcalls[(rollcalls.house == house) & (rollcalls.rollcall_id == rollcall_id)].iloc[0]
    st.divider()
    st.subheader(r["title"] or rollcall_id)
    if isinstance(r["description"], str):
        st.write(r["description"])
    outcome = {True: "approved", False: "rejected"}.get(r["approved"], "no outcome")
    st.write(f"{r['date']:%d %B %Y} · **{outcome}** · {r['yes']} yes, {r['no']} no, {r['abstain']} abstain")

    links = T["rollcall_bills"]
    linked = links[(links.house == house) & (links.rollcall_id == rollcall_id)].merge(
        bills, on=["house", "bill_id"])
    for _, b in linked.iterrows():
        st.write(f"📄 **{b['number']}** ({b['kind']}): {b['title']}")

    if not r["has_votes"]:
        st.info("No individual votes for this roll call (secret ballot or not published).")
        return
    v = votes_of(house, leg)
    v = v[v["rollcall_id"] == rollcall_id].merge(
        members.loc[(members.house == house) & (members.leg == leg), ["member_id", "name"]], on="member_id", how="left")

    st.markdown("**How each group voted**")
    by_group = v.groupby(["group", "choice"], observed=True).size().rename("members").reset_index()
    st.altair_chart(alt.Chart(by_group).mark_bar().encode(
        y=alt.Y("group:N", title=None, sort="-x"), x=alt.X("members:Q"),
        color=choice_color(by_group["choice"]),
        tooltip=["group", "choice", "members"]).properties(height=30 * by_group["group"].nunique() + 40),
        width="stretch")

    lines = group_lines(house, leg)
    lines = lines[lines["rollcall_id"] == rollcall_id].set_index("group")["line"]
    v["group line"] = v["group"].map(lines)
    rebels = v[v["choice"].isin(CAST) & (v["choice"] != v["group line"])
               & ~v["group"].str.lower().isin(["misto", "(no group)"])]
    st.markdown(f"**Voted against their group's line: {len(rebels)}** (Mixed group excluded: it has no common line)")
    if len(rebels):
        st.dataframe(rebels[["name", "group", "choice", "group line"]], hide_index=True)
    with st.expander("All individual votes"):
        st.dataframe(v[["name", "group", "choice"]].sort_values(["group", "name"]), hide_index=True)


def page_members():
    st.header("Members of parliament")
    query = st.text_input("Search by name", placeholder="e.g. Salvini, Schlein, Meloni")
    if not query:
        st.write("Or look at who changed group most often:")
        gm = T["group_memberships"]
        switches = (gm.groupby(["house", "leg", "member_id"], observed=True)["group_id"].nunique()
                    .rename("groups").reset_index().query("groups > 1")
                    .merge(members[["house", "leg", "member_id", "name"]], on=["house", "leg", "member_id"])
                    .sort_values("groups", ascending=False))
        switches["house"] = switches["house"].map(HOUSES)
        st.dataframe(switches[["name", "house", "leg", "groups"]], hide_index=True)
        return
    found = members[members["name"].str.contains(query, case=False, regex=False)]
    if found.empty:
        st.warning("Nobody found.")
        return
    options = {f"{r['name']} — {HOUSES[r['house']]} {r['leg']}": i for i, r in found.iterrows()}
    m = found.loc[options[st.selectbox("Member", list(options))]]
    house, leg, mid = m["house"], int(m["leg"]), m["member_id"]

    st.subheader(m["name"])
    end = "in office" if pd.isna(m["term_end"]) else f"{m['term_end']:%d/%m/%Y}"
    st.write(f"{HOUSES[house]}, legislature {leg} · from {m['term_start']:%d/%m/%Y} to {end}")

    gm = T["group_memberships"]
    hist = gm[(gm.house == house) & (gm.leg == leg) & (gm.member_id == mid)].copy()
    hist["group"] = [T["group_names"].get((house, leg, g), g) for g in hist["group_id"]]
    st.markdown("**Groups**")
    st.dataframe(hist[["group", "start", "end"]], hide_index=True,
                 column_config={"start": st.column_config.DateColumn(format="YYYY-MM-DD"),
                                "end": st.column_config.DateColumn(format="YYYY-MM-DD")})

    v = votes_of(house, leg)
    mv = v[v["member_id"] == mid]
    if mv.empty:
        st.info("No individual votes.")
        return
    c1, c2, c3 = st.columns(3)
    cast = mv[mv["choice"].isin(CAST)]
    c1.metric("Roll calls", f"{len(mv):,}")
    c2.metric("Cast a vote", f"{len(cast) / len(mv):.0%}")
    lines = group_lines(house, leg)
    cast = cast.merge(lines[["rollcall_id", "group", "line"]], on=["rollcall_id", "group"], how="left")
    loyal = (cast["choice"] == cast["line"]).mean() if len(cast) else float("nan")
    c3.metric("Voted with own group", f"{loyal:.0%}")

    st.markdown("**Votes by month**")
    by_month = (mv.assign(month=mv["date"].dt.to_period("M").dt.to_timestamp())
                .groupby(["month", "choice"], observed=True).size().rename("votes").reset_index())
    st.altair_chart(alt.Chart(by_month).mark_bar().encode(
        x=MONTH_AXIS, y="votes:Q", color=choice_color(by_month["choice"]),
        tooltip=["month:T", "choice", "votes"]).properties(height=250), width="stretch")

    against = cast[cast["choice"] != cast["line"]].merge(
        rollcalls.loc[rollcalls.house == house, ["rollcall_id", "title", "description"]], on="rollcall_id")
    st.markdown(f"**Votes against the group's line: {len(against):,}**")
    st.dataframe(against[["date", "group", "choice", "line", "title", "description"]].sort_values("date", ascending=False),
                 hide_index=True, column_config={"date": st.column_config.DateColumn(format="YYYY-MM-DD")})


def page_groups():
    st.header("Parliamentary groups")
    house, leg = pick_house_leg("gr")
    gm = T["group_memberships"]
    gm = gm[(gm.house == house) & (gm.leg == leg)]
    names = T["group_names"].xs((house, leg), level=["house", "leg"])
    last = rollcalls.loc[(rollcalls.house == house) & (rollcalls.leg == leg), "date"].max()
    months = pd.date_range(gm["start"].min().to_period("M").to_timestamp(), last, freq="MS")
    size = pd.concat([
        gm[(gm.start <= d) & (gm.end.isna() | (gm.end >= d))]["group_id"].map(names).value_counts().rename("members")
        .rename_axis("group").reset_index().assign(month=d) for d in months])
    all_groups = sorted(size["group"].unique())
    chosen = st.multiselect("Groups to show", all_groups, default=all_groups)
    size = size[size["group"].isin(chosen)]

    st.subheader("Members per group, month by month")
    st.altair_chart(alt.Chart(size).mark_line(point=False).encode(
        x=MONTH_AXIS, y="members:Q", color=alt.Color("group:N", title="Group"),
        tooltip=["month:T", "group", "members"]).properties(height=350), width="stretch")

    st.subheader("Cohesion: share of members following the group line")
    st.caption("Monthly average over all roll calls with individual votes; 100% = everyone voted the same way.")
    lines = group_lines(house, leg).merge(
        rollcalls.loc[rollcalls.house == house, ["rollcall_id", "date"]], on="rollcall_id")
    lines = lines[~lines["group"].str.lower().isin(["misto", "(no group)"]) & lines["group"].isin(chosen)]
    coh = (lines.assign(month=lines["date"].dt.to_period("M").dt.to_timestamp())
           .groupby(["month", "group"], observed=True)["cohesion"].mean().reset_index())
    st.altair_chart(alt.Chart(coh).mark_line().encode(
        x=MONTH_AXIS, y=alt.Y("cohesion:Q", axis=alt.Axis(format="%"), scale=alt.Scale(zero=False)),
        color=alt.Color("group:N", title="Group"),
        tooltip=["month:T", "group", alt.Tooltip("cohesion:Q", format=".1%")]).properties(height=350), width="stretch")


def page_topics():
    st.header("Topics of Senate bills (TESEO)")
    st.caption("Official classification of Senate bills. 'General' topics describe the bill as a whole.")
    topics = T["bill_topics"]
    general = topics[topics["level"] == "general"]
    ranking = general["topic"].value_counts()
    topic = st.selectbox("Topic", ranking.index, format_func=lambda t: f"{t} ({ranking[t]} bills)")

    bill_ids = general.loc[general["topic"] == topic, "bill_id"]
    links = T["rollcall_bills"]
    rc_ids = links.loc[(links.house == "senate") & links.bill_id.isin(bill_ids), "rollcall_id"]
    rc = rollcalls[(rollcalls.house == "senate") & rollcalls.rollcall_id.isin(rc_ids)]
    st.write(f"**{len(rc):,} roll calls** on bills about {topic}")
    per_month = rc.assign(month=rc["date"].dt.to_period("M").dt.to_timestamp()).groupby("month").size().rename(
        "roll calls").reset_index()
    st.altair_chart(alt.Chart(per_month).mark_bar().encode(
        x=MONTH_AXIS, y="roll calls:Q", tooltip=["month:T", "roll calls"]).properties(height=250),
        width="stretch")
    b = bills[(bills.house == "senate") & bills.bill_id.isin(bill_ids)]
    st.dataframe(b[["leg", "number", "kind", "title", "status"]], hide_index=True)


def page_agreement():
    st.header("Who votes with whom")
    path = ANALYSIS / "family_agreement.parquet"
    if not path.exists():
        st.warning("Run `python -m parliament.analysis.agreement` first.")
        return
    agreement = pd.read_parquet(path)
    st.caption("Share of roll calls on which two party families took the same position (the most common "
               "choice among their members). 'Contested' keeps only roll calls on which the families did not "
               "all agree, which removes the many unanimous votes. Mixed group excluded; secret ballots and "
               "quorum checks excluded.")
    c1, c2 = st.columns(2)
    house = c1.selectbox("House", list(HOUSES), format_func=HOUSES.get, key="ag_house")
    measure = c2.radio("Roll calls", ["contested", "all"], horizontal=True, key="ag_measure")
    value, count = ("agree_contested", "n_contested") if measure == "contested" else ("agree", "n_rollcalls")
    a = agreement[(agreement.house == house) & (agreement[count] >= MIN_PAIR_ROLLCALLS)]

    by_gov = a[a.period_type == "government"]
    starts = T["governments"].set_index("name")["start"]
    govs = sorted(by_gov["period"].unique(), key=lambda g: starts[g], reverse=True)
    gov = st.selectbox("Government", govs, key="ag_gov")
    g = by_gov[by_gov.period == gov]
    both = pd.concat([g, g.rename(columns={"family_a": "family_b", "family_b": "family_a"})])
    order = [f for f in FAMILY_ORDER if f in set(both["family_a"])]
    base = alt.Chart(both).encode(
        x=alt.X("family_a:N", sort=order, title=None), y=alt.Y("family_b:N", sort=order, title=None))
    heat = base.mark_rect().encode(
        color=alt.Color(f"{value}:Q", title="Agreement", scale=alt.Scale(domain=[0, 1], scheme="redyellowgreen"),
                        legend=alt.Legend(format="%")),
        tooltip=["family_a", "family_b", alt.Tooltip(f"{value}:Q", format=".0%", title="agreement"),
                 alt.Tooltip(f"{count}:Q", title="roll calls")])
    text = base.mark_text(fontSize=11).encode(text=alt.Text(f"{value}:Q", format=".0%"))
    st.altair_chart((heat + text).properties(height=450), width="stretch")
    st.caption(f"Pairs sharing fewer than {MIN_PAIR_ROLLCALLS} roll calls are hidden. The Senate has no roll calls "
               "between November 2016 and October 2017 (gap in the source), so its Gentiloni period covers "
               "only the last months of 2017.")

    st.subheader("One pair over time")
    families = [f for f in FAMILY_ORDER if f in set(a["family_a"]) | set(a["family_b"])]
    c1, c2 = st.columns(2)
    fa = c1.selectbox("Family", families, index=families.index("pd") if "pd" in families else 0, key="ag_fa")
    fb = c2.selectbox("with", [f for f in families if f != fa], key="ag_fb")
    pair = agreement[(agreement.period_type == "year") & (agreement[count] >= MIN_PAIR_ROLLCALLS)
                     & (agreement.family_a == min(fa, fb)) & (agreement.family_b == max(fa, fb))]
    pair = pair.assign(year=pd.to_datetime(pair["period"]), house=pair["house"].map(HOUSES))
    st.altair_chart(alt.Chart(pair).mark_line(point=True).encode(
        x=alt.X("year:T", title=None, axis=alt.Axis(format="%Y")),
        y=alt.Y(f"{value}:Q", title="Agreement", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("house:N", title="House"),
        tooltip=[alt.Tooltip("year:T", format="%Y"), "house", alt.Tooltip(f"{value}:Q", format=".0%"),
                 alt.Tooltip(f"{count}:Q", title="roll calls")]).properties(height=300), width="stretch")
    st.caption("Government changes: Letta 04/2013, Renzi 02/2014, Gentiloni 12/2016, Conte I 06/2018, "
               "Conte II 09/2019, Draghi 02/2021, Meloni 10/2022.")


TOPIC_NAMES = {
    "constitutional_affairs": "Constitutional affairs, interior", "justice": "Justice",
    "foreign_affairs_defence": "Foreign affairs, defence", "eu_affairs": "EU affairs", "budget": "Budget",
    "finance": "Finance, taxes", "culture_education": "Culture, education",
    "environment_infrastructure": "Environment, infrastructure, transport",
    "economy_agriculture": "Industry, trade, agriculture", "labour_health": "Labour, health, welfare",
    "other": "Other (special committees)"}
MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def page_topics_by_month():
    st.header("Topics by month")
    if not (ANALYSIS / "topic_months.parquet").exists():
        st.warning("Run `python -m parliament.analysis.topics` first.")
        return
    st.caption("Topic = area of the committee in charge of the bill being voted (same areas for both houses). "
               "Motions and resolutions are not on bills and have no topic.")
    months = pd.read_parquet(ANALYSIS / "topic_months.parquet")
    seasons = pd.read_parquet(ANALYSIS / "topic_seasons.parquet")
    c1, c2 = st.columns(2)
    house = c1.selectbox("House", list(HOUSES), format_func=HOUSES.get, key="tm_house")
    unit = c2.radio("Count", ["bills", "rollcalls"], horizontal=True, key="tm_unit",
                    format_func={"bills": "distinct bills voted", "rollcalls": "roll calls"}.get)
    m = months[months.house == house].assign(topic=lambda d: d["topic"].map(TOPIC_NAMES))
    order = m.groupby("topic")[unit].sum().sort_values(ascending=False).index.tolist()

    st.subheader("Month by month")
    st.altair_chart(alt.Chart(m).mark_rect().encode(
        x=alt.X("month:T", title=None, timeUnit="yearmonth", axis=alt.Axis(format="%Y", tickCount="year")),
        y=alt.Y("topic:N", sort=order, title=None),
        color=alt.Color(f"{unit}:Q", title=unit, scale=alt.Scale(scheme="blues")),
        tooltip=[alt.Tooltip("month:T", format="%b %Y"), "topic", "bills", "rollcalls"]).properties(height=330),
        width="stretch")

    st.subheader("Which calendar months each topic concentrates in")
    st.caption("Lift = share of the topic's roll calls in that month / share of all roll calls in that month. "
               "Above 1: the topic is voted more than usual in that month (e.g. 3 = three times as much).")
    s = seasons[seasons.house == house].assign(topic=lambda d: d["topic"].map(TOPIC_NAMES),
                                              month=lambda d: d["calendar_month"].map(lambda i: MONTH_NAMES[i - 1]))
    base = alt.Chart(s).encode(x=alt.X("month:N", sort=MONTH_NAMES, title=None),
                               y=alt.Y("topic:N", sort=order, title=None))
    st.altair_chart((base.mark_rect().encode(
        color=alt.Color("lift:Q", scale=alt.Scale(type="log", domain=[0.25, 4], scheme="purpleorange", domainMid=1,
                                                  clamp=True)),
        tooltip=["topic", "month", alt.Tooltip("lift:Q", format=".1f"), "rollcalls"])
        + base.mark_text(fontSize=10).encode(text=alt.Text("lift:Q", format=".1f"))).properties(height=330),
        width="stretch")

    st.subheader("Bills of one topic")
    topic = st.selectbox("Topic", order, key="tm_topic")
    key = {v: k for k, v in TOPIC_NAMES.items()}[topic]
    committees = T["bill_committees"]
    ids = committees.loc[(committees.house == house) & (committees.topic == key), "bill_id"]
    b = bills[(bills.house == house) & bills.bill_id.isin(ids)]
    st.dataframe(b[["leg", "number", "kind", "title"]].sort_values("leg", ascending=False), hide_index=True)


@st.cache_data
def load_issues(version: float):
    # `version` is the file's modification time, so a rebuilt table is read again
    issues = pd.read_csv(CLEAN.parent.parent / "reference" / "issues.csv", dtype=str, keep_default_na=False)
    return (issues, pd.read_parquet(ANALYSIS / "rollcall_issues.parquet"),
            pd.read_parquet(ANALYSIS / "issue_positions.parquet"))


def page_issues():
    st.header("Positions on concrete issues")
    if not (ANALYSIS / "issue_positions.parquet").exists():
        st.warning("Run `python -m parliament.motions` and `python -m parliament.analysis.issues` first.")
        return
    codebook, rc_issues, positions = load_issues((ANALYSIS / "issue_positions.parquet").stat().st_mtime)
    st.caption("Bills and motions labelled with the issue codebook (reference/issues.csv). A vote counts when it "
               "carries the document's direction: the final vote on a bill, or the vote on a motion (whole text or "
               "some of its commitments). Pro side = yes on a document that pushes towards 'pro', or no on one "
               "that pushes towards 'contra'. Each document counts once per family, however many roll calls it had. "
               "By default only the main issue of motions and bills counts (every issue of a resolution counts).")
    with_axis = codebook[codebook["pro"] != ""].sort_values(["flagship", "name"], ascending=[False, True])
    names = with_axis.set_index("issue_id")["name"].to_dict()
    c1, c2, c3 = st.columns([2, 1, 1])
    issue = c1.selectbox("Issue", list(names), format_func=names.get, key="is_issue",
                         index=list(names).index("israel_palestine"))
    house = c2.selectbox("House", ["both"] + list(HOUSES), format_func=lambda h: HOUSES.get(h, "Both"), key="is_house")
    side = c3.selectbox("Documents", ["all", "own", "other"], key="is_side", format_func={
        "all": "all", "own": "of the family's own camp", "other": "of the other camp"}.get)
    axis = with_axis.set_index("issue_id").loc[issue]
    st.markdown(f"**Pro** = {axis['pro']} · **Contra** = {axis['contra']}")
    st.caption(axis["definition"])

    secondary = st.toggle("Also count the second and third issues of motions and bills (sensitivity check)",
                          key="is_secondary")
    contested = st.toggle("Only contested documents (hide those every family voted the same way)", key="is_contested")
    p = positions[positions.issue == issue]
    if not secondary:
        p = p[p.headline]
    if contested:
        p = p[p.contested]
    if house != "both":
        p = p[p.house == house]
    if side != "all":
        p = p[p.sponsor_side == side]
    if p.empty:
        st.info("No votes carrying a direction for this selection.")
        return
    docs = p.drop_duplicates(["house", "doc_id"])
    st.markdown(f"{docs['doc_id'].nunique()} documents ({(docs.source == 'motion').sum()} motions, "
                f"{(docs.source == 'bill').sum()} bills), {p['rollcall_id'].nunique()} roll calls.")
    if side == "all":
        st.caption("The majority usually rejects opposition motions whatever they say: compare 'own camp' and "
                   "'other camp' before reading a share as a position. Camps = majority vs opposition at the last "
                   "confidence vote; bills have no sponsor here.")

    st.subheader("Share of each family's documents on the pro side, by year")
    by = p.assign(year=p["date"].dt.year, w_pro=p["pro_side"] * p["weight"]).groupby(["family", "year"]).agg(
        w_pro=("w_pro", "sum"), n=("weight", "sum")).reset_index()
    by["pro"] = by["w_pro"] / by["n"]
    by = by[by.n >= 2]
    order = [f for f in FAMILY_ORDER if f in set(by.family)]
    base = alt.Chart(by).encode(x=alt.X("year:O", title=None), y=alt.Y("family:N", sort=order, title=None))
    st.altair_chart((base.mark_rect().encode(
        color=alt.Color("pro:Q", title="Pro side", scale=alt.Scale(domain=[0, 1], scheme="redblue"),
                        legend=alt.Legend(format="%")),
        tooltip=["family", "year", alt.Tooltip("pro:Q", format=".0%", title="pro side"),
                 alt.Tooltip("n:Q", format=".1f", title="documents")])
        + base.mark_text(fontSize=11).encode(text=alt.Text("pro:Q", format=".0%")))
        .properties(height=36 * len(order) + 40), width="stretch")
    st.caption("Cells with fewer than 2 documents are hidden. A document voted in parts counts once, with the "
               "share of its parts the family voted on the pro side. Blue = pro side, red = contra side.")

    st.subheader("The documents")
    lines = p.pivot_table(index=["house", "rollcall_id"], columns="family", values="position", aggfunc="first")
    lines = lines.reindex(columns=[f for f in FAMILY_ORDER if f in lines.columns])
    votes = lines.apply(lambda r: ", ".join(f"{f} {v}" for f, v in r.dropna().items()), axis=1).rename("families")
    rc = (rc_issues[(rc_issues.issue == issue) & rc_issues.carries_direction
                    & (rc_issues.headline | secondary)]
          .merge(votes.reset_index(), on=["house", "rollcall_id"])
          .merge(rollcalls[["house", "rollcall_id", "title", "approved"]], on=["house", "rollcall_id"]))
    rc = rc.merge(p[["house", "rollcall_id"]].drop_duplicates(), on=["house", "rollcall_id"])
    rc = rc.sort_values("date", ascending=False)
    rc["house"] = rc["house"].map(HOUSES)
    st.dataframe(rc[["date", "house", "kind", "rank", "direction", "sponsor_family", "approved", "summary", "families",
                     "title", "doc_id"]], hide_index=True, width="stretch",
                 column_config={"date": st.column_config.DateColumn(format="YYYY-MM-DD"),
                                "summary": st.column_config.TextColumn(width="large"),
                                "families": st.column_config.TextColumn("how families voted", width="large")})


PAGES = {"Overview": page_overview, "Roll calls": page_rollcalls, "Members": page_members,
         "Groups": page_groups, "Agreement": page_agreement, "Issues": page_issues,
         "Topics by month": page_topics_by_month, "Senate TESEO topics": page_topics}
st.title("Static exploration")
st.caption("The clean roll calls, members, groups and bills, and the analyses built on them.")
page = st.segmented_control("Page", list(PAGES), default=list(PAGES)[0], label_visibility="collapsed",
                            key="explorer_page") or list(PAGES)[0]
st.divider()
PAGES[page]()
