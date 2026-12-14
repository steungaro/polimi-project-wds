"""Charts of the majority cohesion analysis.

Run from the project folder:
    .venv/bin/streamlit run apps/cohesion.py

Reads data/clean/, data/analysis/ (rebuild it with `python -m parliament.analysis.cohesion`) and
reference/government_*.csv. Method: docs/analysis.md, section 6.
"""

import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from apps.checks import need  # noqa: E402
from parliament.analysis import cohesion as c  # noqa: E402
from parliament.rag import hemicycle  # noqa: E402
from parliament.rag.votes import Votes  # noqa: E402

ANALYSIS = ROOT / "data" / "analysis"
CLEAN = ROOT / "data" / "clean"
REFERENCE = ROOT / "reference"
HOUSES = {"chamber": "Chamber", "senate": "Senate"}
HOUSES_MEMBERS = {"Chamber": "deputies", "Senate": "senators"}
SIGNAL_NAMES = {
    "split": "Partners split",
    "dissent": "Rebels",
    "defeats": "Government defeated",
    "thin_margin": "Margin of victory",
    "conf_defections": "Confidence defections",
    "departures": "Departures",
}
SIGNAL_HELP = {
    "split": "Share of votes on the government's bills on which the majority parties voted differently.",
    "dissent": "Share of majority MPs' votes, on the government's bills, cast against their own party.",
    "defeats": "Share of all votes (not only those on government bills) lost by the majority.",
    "thin_margin": "How far ahead the majority finishes on the government's bills when a party outside it votes "
                   "differently: (votes with the majority - votes against) / votes cast. 404 to 44 with 6 abstentions is 79%. It "
                   "depends mostly on the size of the coalition.",
    "conf_defections": "On confidence votes, members of the parties that supported the government at the vote "
                       "before who voted no or abstained, plus all who did not vote yes in a party that withdrew.",
    "departures": "Members who left the parties of the majority for another party or the Mixed group, as a share of "
                  "the seats of the majority. Groups dissolved as a whole and members who leave Parliament are not "
                  "counted.",
}
# the analysis stores 1 - margin, so that every signal is higher when the majority is weaker; the
# charts and tables show the margin itself
SIGNAL_DIRECTION = {x: "Higher = weaker majority" for x in c.SIGNALS} | {"thin_margin": "Lower = weaker majority"}
FAMILY_NAMES = {
    "pd": "PD", "m5s": "M5S", "fi": "Forza Italia", "lega": "Lega", "fdi": "Fratelli d'Italia",
    "left": "Left (SEL, MDP, LeU, AVS)", "liberal_centre": "Liberal centre (SC, IV, Azione)",
    "centre_left_centrists": "Centrists with the centre-left (NCD, ALA)",
    "democratic_centre": "Democratic centre (CD, Di Maio)",
    "moderate_centre_right": "Moderate centre-right (GAL, CI, Noi Moderati)",
    "autonomies": "Autonomies", "m5s_splinters": "M5S splinters",
}
HOW_LABELS = {"partner_withdrawal": "a partner withdrew", "party_decision": "decision of the largest party",
              "referendum": "referendum", "election": "end of the legislature", "in_office": "in office"}
DRIFT_MONTHS = 3  # each point pools the divided votes of the last three months
DRIFT_MIN_VOTES = 10  # fewer divided votes than this in the window: no point
DRIFT_NOTABLE = 0.15  # share of divided votes with the opposition worth naming in the summary

# Colour of the timeline: signals in alarm in the month, Chamber and Senate together.
# 0 green, 1 orange, 2 or more red, shaded between months; no reading = white.
PRESSURE_SCALE = alt.Scale(domain=[0, 1, 2], range=["#43a047", "#fb8c00", "#e53935"], clamp=True)
NO_READING = "#f5f5f5"
END_COLOR = "#4a148c"  # dark purple: end of a government
STEP = pd.Timedelta(days=2)  # width of one shaded slice of the bar
MAX_FILLED_GAP = pd.Timedelta(days=95)  # months without a reading are filled from their neighbours up to this
EDGE_DAYS = 5  # days at each end of a month over which its colour blends into the next month's
YEAR_AXIS = alt.Axis(format="%Y", tickCount="year", title=None, grid=False, labelFontSize=12)

st.set_page_config(page_title="Majority cohesion", layout="wide")
need([ANALYSIS / "majority_monthly.parquet", CLEAN / "rollcalls.parquet"], "python -m parliament.analysis.cohesion")


# ---------------------------------------------------------------- data loading (cached)

def data_version() -> float:
    """Changes whenever the analysis is rebuilt, so that the cached data are read again."""
    return max(f.stat().st_mtime for f in ANALYSIS.glob("majority_*.parquet"))


@st.cache_data
def load(version: float):
    t = {n: pd.read_parquet(ANALYSIS / f"majority_{n}.parquet")
         for n in ("monthly", "pressure", "rollcalls", "support", "drift", "departures", "seats", "robustness",
                   "rebels")}
    groups = pd.read_parquet(CLEAN / "groups.parquet").astype({"house": str}).drop_duplicates(["house", "group_id"])
    t["group_names"] = groups.set_index(["house", "group_id"])["acronym"]
    events = pd.read_csv(REFERENCE / "government_events.csv", parse_dates=["date"])
    governments = pd.read_parquet(CLEAN / "governments.parquet").drop(columns="name").merge(
        c.load_ends(), on="government_id").sort_values("start")
    first, last = t["monthly"]["month"].min(), t["monthly"]["month"].max() + pd.offsets.MonthBegin(1)
    governments["span_start"] = governments["start"].clip(lower=first)
    governments["span_end"] = governments["end_date"].fillna(last).clip(upper=last)
    governments["how_label"] = governments["how"].map(HOW_LABELS)
    return t, events, governments


@st.cache_data
def load_details():
    positions = pd.read_parquet(ANALYSIS / "family_positions.parquet",
                                columns=["house", "rollcall_id", "date", "family", "position", "voters", "cohesion"]
                                ).astype({"house": str})
    titles = pd.read_parquet(CLEAN / "rollcalls.parquet", columns=["house", "rollcall_id", "title", "approved"])
    issues = pd.read_parquet(ANALYSIS / "rollcall_issues.parquet", columns=["house", "rollcall_id", "issue", "rank"])
    issue_names = pd.read_csv(REFERENCE / "issues.csv", dtype=str).set_index("issue_id")["name"]
    return positions, titles.astype({"house": str}), issues.astype({"house": str}), issue_names


@st.cache_resource
def votes_db() -> Votes:
    """SQL access to the clean tables, used by the hemicycle chart (parliament/rag/hemicycle.py)."""
    return Votes()


@st.cache_data
def hemicycle_page(rollcall_id: str, house: str) -> str:
    """The hemicycle of one roll call: one dot per member, coloured by vote, groups from left to right."""
    rc, members = hemicycle.load(votes_db(), rollcall_id, house)
    return hemicycle.page(rc, members)


T, EVENTS, GOVERNMENTS = load(data_version())
MONTHLY, PRESSURE, ROLLCALLS, SUPPORT, DRIFT = (T[n] for n in ("monthly", "pressure", "rollcalls", "support", "drift"))
LEFT, SEATS, REBELS = T["departures"], T["seats"], T["rebels"]
LEFT = LEFT.assign(to_name=pd.MultiIndex.from_frame(LEFT[["house", "to_group"]]).map(T["group_names"]))
NEXT_VOTE = ["yes", "no or abstain", "did not vote", "no later confidence vote"]
NEXT_COLOURS = ["#43a047", "#e53935", "#b0bec5", "#eceff1"]


# ---------------------------------------------------------------- the timeline

def sliced_pressure(governments: pd.DataFrame) -> pd.DataFrame:
    """The monthly number of signals in alarm spread over two-day slices, so that the timeline
    shades continuously from one month to the next. One stretch per government, from its start
    to its end. Holes without a reading longer than MAX_FILLED_GAP, and the first months, stay
    empty."""
    parts = []
    for _, g in governments.iterrows():
        slices = pd.date_range(g["span_start"], g["span_end"], freq=STEP)
        p = PRESSURE[PRESSURE["government_id"] == g["government_id"]]
        known = p.dropna(subset=["pressure"])
        values = pd.Series(float("nan"), index=slices)
        if len(known):
            # each month keeps its own colour from its 5th day to 5 days before its end, so that a crisis
            # month shows in full even when the government falls mid-month; only the days around the turn
            # of the month are shaded between two months. The first and last months reach their edges.
            month_ends = known["month"] + pd.offsets.MonthEnd(0)
            points = pd.concat([
                pd.Series(known["pressure"].to_numpy(), index=known["month"] + pd.Timedelta(days=EDGE_DAYS)),
                pd.Series(known["pressure"].to_numpy(), index=month_ends - pd.Timedelta(days=EDGE_DAYS))])
            points[known["month"].iloc[0]] = known["pressure"].iloc[0]
            points[month_ends.iloc[-1]] = known["pressure"].iloc[-1]
            points = points.sort_index()
            grid = points.reindex(points.index.union(slices)).interpolate(method="time", limit_area="inside")
            marks = points.index.to_series()
            for a, b in zip(marks.iloc[:-1], marks.iloc[1:]):
                if b - a > MAX_FILLED_GAP:
                    grid[(grid.index > a) & (grid.index < b)] = float("nan")
            values = grid.reindex(slices)
        months = p.set_index("month")
        w = pd.DataFrame({"day": slices, "pressure": values.to_numpy()})
        # slices overlap by half a day so that no thin gap shows between them
        w["day_end"] = (w["day"] + STEP + pd.Timedelta(hours=12)).clip(upper=g["span_end"])
        w["month"] = w["day"].dt.to_period("M").dt.to_timestamp()
        w["reading"] = w["month"].map(lambda m: describe(months, m))
        w["government"] = g["name"]
        parts.append(w)
    return pd.concat(parts, ignore_index=True)


def describe(months: pd.DataFrame, month: pd.Timestamp) -> str:
    if month not in months.index or pd.isna(months.loc[month, "pressure"]):
        return "no reading (first months of the government, or too few votes)"
    r = months.loc[month]
    if r["pressure"] == 0:
        return "no signal in alarm"
    n = int(r["pressure"])
    return (f"{n} signal{'s' if n > 1 else ''} in alarm; the strongest: {SIGNAL_NAMES[r['worst_signal']]} "
            f"({HOUSES[r['worst_house']]})")


def timeline(governments: pd.DataFrame, height: int = 54, names: bool = True,
             axis: alt.Axis = YEAR_AXIS) -> alt.TopLevelMixin:
    """One continuous shaded bar: green when the majority votes as usual, orange when one signal
    of fracture is far above that government's normal level, red when two or more are; dark
    purple marks at the end of each government. With `names`, the governments are written above."""
    w = sliced_pressure(governments).assign(lo=0, hi=1)
    x = alt.X("day:T", axis=axis, title=None)
    tooltip = [alt.Tooltip("government:N", title="Government"),
               alt.Tooltip("month:T", format="%B %Y", title="Month"),
               alt.Tooltip("reading:N", title="Reading")]
    # the bar fills the whole height of the plot, whatever size the page gives it
    full = dict(y=alt.Y("lo:Q", axis=None, scale=alt.Scale(domain=[0, 1])), y2="hi:Q")
    shaded = alt.Chart(w.dropna(subset=["pressure"])).mark_rect().encode(
        x=x, x2="day_end:T", color=alt.Color("pressure:Q", scale=PRESSURE_SCALE, legend=None), tooltip=tooltip,
        **full)
    empty = alt.Chart(w[w["pressure"].isna()]).mark_rect(color=NO_READING).encode(
        x=x, x2="day_end:T", tooltip=tooltip, **full)
    ended = governments.dropna(subset=["end_date"])
    ends = alt.Chart(ended).mark_rule(color=END_COLOR, strokeWidth=4).encode(
        x="end_date:T", tooltip=[alt.Tooltip("name:N", title="Government"),
                                 alt.Tooltip("end_date:T", format="%d %B %Y", title="Ended"),
                                 alt.Tooltip("description:N", title="How")])
    bar = alt.layer(empty, shaded, ends).properties(height=height)
    if not names:
        return alt.vconcat(bar)  # a concatenated chart keeps its height when the page stretches it
    g = governments.assign(mid=governments["span_start"] + (governments["span_end"] - governments["span_start"]) / 2)
    labels = alt.Chart(g).mark_text(fontSize=13, fontWeight="bold", color="#78909c").encode(
        x=alt.X("mid:T", axis=None, title=None), text="name:N").properties(height=16)
    return alt.vconcat(labels, bar, spacing=2).resolve_scale(x="shared")


def drift_lines(gov_id: str, house: str) -> pd.DataFrame:
    """For each majority party of a government: the share of the votes on which its partners and
    the opposition disagreed where it sided with the opposition, month by month, each month
    pooling the last DRIFT_MONTHS months."""
    d = DRIFT[(DRIFT["government_id"] == gov_id) & (DRIFT["house"] == house)]
    if d.empty:
        return d
    months = pd.date_range(d["month"].min(), d["month"].max(), freq="MS")
    parts = []
    for family, g in d.groupby("family"):
        g = g.set_index("month")[["divided", "with_opposition"]].reindex(months, fill_value=0)
        pooled = g.rolling(DRIFT_MONTHS, min_periods=1).sum()
        pooled = pooled[pooled["divided"] >= DRIFT_MIN_VOTES]
        parts.append(pd.DataFrame({"month": pooled.index, "party": FAMILY_NAMES.get(family, family),
                                   "share": pooled["with_opposition"] / pooled["divided"],
                                   "votes": pooled["divided"].astype(int)}))
    return pd.concat(parts, ignore_index=True) if parts else d.iloc[0:0]


def colour_key() -> None:
    st.markdown(
        "<div style='display:flex;gap:18px;flex-wrap:wrap;font-size:0.9rem;margin:-6px 0 10px 0'>"
        "<span><span style='display:inline-block;width:14px;height:12px;background:#43a047;vertical-align:middle'>"
        "</span>&nbsp; no signal in alarm</span>"
        "<span><span style='display:inline-block;width:14px;height:12px;background:#fb8c00;vertical-align:middle'>"
        "</span>&nbsp; one signal in alarm</span>"
        "<span><span style='display:inline-block;width:14px;height:12px;background:#e53935;vertical-align:middle'>"
        "</span>&nbsp; two or more</span>"
        f"<span><span style='display:inline-block;width:4px;height:14px;background:{END_COLOR};"
        "vertical-align:middle'></span>&nbsp; end of a government</span>"
        f"<span><span style='display:inline-block;width:22px;height:12px;background:{NO_READING};"
        "border:1px solid #ccc;vertical-align:middle'></span>&nbsp; no reading yet</span></div>",
        unsafe_allow_html=True)


def shares(variant: str = "main") -> pd.DataFrame:
    """Months with an alarm in the last year of the governments, by how they ended, and in the
    other months, under one choice of the rules."""
    r = T["robustness"]
    r = r[r["variant"] == variant].set_index("period")
    return r.assign(share=r["alarms"] / r["months"])


# ---------------------------------------------------------------- pages

def page_thermometer():
    st.header("Is the majority holding together?")
    st.markdown(
        "One bar from 2013 to today, Chamber and Senate together. Every month six signals are checked, all with the "
        "same weight: partners voting differently, rebels, lost votes, thin margins, defections on confidence votes, members leaving. "
        "**Green**: none is far above that government's own previous months. **Orange**: one is. **Red**: two or "
        "more. The **dark purple** marks are the end of each government.")
    st.altair_chart(timeline(GOVERNMENTS), width="stretch")
    colour_key()

    t = shares()
    w, o = t.loc["partner_withdrawal"], t.loc["other"]
    st.markdown(
        f"In the last year of the governments that fell because a partner withdrew (Conte I, Conte II, Draghi), "
        f"{w.alarms:.0f} of {w.months:.0f} months have a signal in alarm ({w.share:.0%}); outside the last year of "
        f"any government, {o.alarms:.0f} of {o.months:.0f} ({o.share:.0%}).")
    st.caption("This describes three governments and is not a forecast: the rules were settled on these same data, "
               "and the difference changes with them (see 'Data and method').")

    st.subheader("Government by government")
    rows = []
    for g in GOVERNMENTS.itertuples():
        alarms = alarm_rows(g.government_id)
        n, k, _ = months_read(g.government_id)
        top = alarms.sort_values("score").iloc[-1] if len(alarms) else None
        rows.append({"government": g.name, "how it ended": g.description, "months with an alarm": f"{k} of {n}",
                     "strongest alarm": "none" if top is None else
                     f"{top['month']:%b %Y}, {top['house']}: {top['what happened']}"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                 column_config={"how it ended": st.column_config.TextColumn(width="medium"),
                                "strongest alarm": st.column_config.TextColumn(width="large")})


def shown(signal: str, values):
    """A signal as the page shows it: the margin of victory instead of 1 - margin."""
    return 1 - values if signal == "thin_margin" else values


def signal_chart(signal: str, m: pd.DataFrame) -> alt.TopLevelMixin:
    """One signal over time: a dot per month (red when in alarm), the usual level of each
    government as a dashed line, the governments' names and ends."""
    d = m[["month", "government_id", f"score_{signal}"]].rename(columns={f"score_{signal}": "score"})
    d["value"] = shown(signal, m[signal])
    d["alarm"] = (d["score"] >= c.ALARM_SCORE).map({True: "in alarm", False: "not in alarm"})
    g = GOVERNMENTS.merge(d.groupby("government_id")["value"].median().rename("usual"), on="government_id")
    g["mid"] = g["span_start"] + (g["span_end"] - g["span_start"]) / 2
    x = alt.X("month:T", axis=YEAR_AXIS, scale=alt.Scale(domain=[g["span_start"].min(), g["span_end"].max()]))
    y = alt.Y("value:Q", axis=alt.Axis(format="%", title=None, minExtent=45, tickCount=4),
              scale=alt.Scale(domain=[0, 1.2 * float(d["value"].max())]))  # room above for the names
    names = d.merge(g[["government_id", "name"]], on="government_id").dropna(subset=["value"])
    line = alt.Chart(names).mark_line(color="#78909c", strokeWidth=1).encode(x=x, y=y, detail="government_id:N")
    points = alt.Chart(names).mark_circle(opacity=1).encode(
        x=x, y=y, size=alt.Size("alarm:N", legend=None, scale=alt.Scale(domain=["not in alarm", "in alarm"], range=[25, 110])),
        color=alt.Color("alarm:N", legend=None, scale=alt.Scale(domain=["not in alarm", "in alarm"],
                                                              range=["#90a4ae", "#e53935"])),
        tooltip=[alt.Tooltip("name:N", title="Government"), alt.Tooltip("month:T", format="%B %Y", title="Month"),
                 alt.Tooltip("value:Q", format=".1%", title=SIGNAL_NAMES[signal]),
                 alt.Tooltip("score:Q", format=".1f", title="Score (alarm from 2)")])
    usual = alt.Chart(g).mark_rule(color="#fb8c00", strokeDash=[5, 4], strokeWidth=1.5).encode(
        x="span_start:T", x2="span_end:T", y="usual:Q",
        tooltip=[alt.Tooltip("name:N", title="Government"), alt.Tooltip("usual:Q", format=".1%", title="Usual level")])
    ends = alt.Chart(g.dropna(subset=["end_date"])).mark_rule(color=END_COLOR, strokeWidth=2).encode(x="end_date:T")
    labels = alt.Chart(g).mark_text(fontSize=11, fontWeight="bold", color="#78909c", baseline="top").encode(
        x="mid:T", y=alt.value(2), text="name:N")
    return alt.layer(ends, line, usual, points, labels).properties(height=230)


def page_signals():
    st.header("The six signals")
    house = st.radio("House", list(HOUSES), format_func=HOUSES.get, horizontal=True)
    ends = MONTHLY["government_id"].map(GOVERNMENTS.set_index("government_id")["span_end"])
    m = MONTHLY[(MONTHLY["house"] == house) & (MONTHLY["month"] <= ends)]  # not after a resignation
    st.markdown("One dot per month. **Red dots**: months in alarm, far from that government's previous months. "
                "**Dashed orange line**: the usual level of that government (its median). **Purple lines**: the end "
                "of a government. Months with too few votes have no dot; the first "
                f"{c.SETTLING_MONTHS} months of a government are never in alarm, as there is nothing to compare them with.")
    for signal in c.SIGNALS:
        n = int((m[f"score_{signal}"] >= c.ALARM_SCORE).sum())
        st.subheader(SIGNAL_NAMES[signal])
        st.markdown(f"{SIGNAL_HELP[signal]} **{SIGNAL_DIRECTION[signal]}.** Months in alarm: {n}.")
        st.altair_chart(signal_chart(signal, m), width="stretch")


def score_colour(score) -> str:
    """Background of a table cell from the signal's score: green normal, yellow high, red alarm."""
    if pd.isna(score):
        return "background-color: #eeeeee; color: #9e9e9e"
    if score >= c.ALARM_SCORE:
        return "background-color: #ef9a9a; color: black"
    if score >= 1:
        return "background-color: #fff59d; color: black"
    return "background-color: #c8e6c9; color: black"


def next_vote_of_leavers(row) -> str:
    """How the members who left in a month voted at the next confidence vote, e.g. 'at the next
    confidence vote 38 voted yes, 15 did not vote'."""
    d = LEFT[(LEFT["house"] == row.house) & (LEFT["government_id"] == row.government_id)
             & (LEFT["date"].dt.to_period("M").dt.to_timestamp() == row.month)]
    k = d["next_confidence"].value_counts()
    words = {"yes": "voted yes", "no or abstain": "voted no or abstained", "did not vote": "did not vote",
             "no later confidence vote": "had no later confidence vote"}
    return "at the next confidence vote " + ", ".join(f"{k[x]} {words[x]}" for x in NEXT_VOTE if x in k)


def explain(signal: str, value: float, usual: float, row) -> str:
    """One sentence on a signal in alarm, with this government's usual level."""
    if signal == "split":
        return f"the partners voted differently on {value:.0%} of the votes on government bills (usually {usual:.0%})"
    if signal == "dissent":
        return f"{value:.1%} of the majority MPs' votes went against their own party (usually {usual:.1%})"
    if signal == "defeats":
        return f"the majority lost {row.n_defeats} of {row.n_all} votes (usually {usual:.1%})"
    if signal == "thin_margin":
        return (f"the majority won its contested votes by a margin of {1 - value:.0%} of the votes cast "
                f"(usually {1 - usual:.0%})")
    if signal == "departures":
        return (f"{row.n_departures} members left the parties of the majority, {value:.1%} of its seats "
                f"(usually {usual:.1%}); {next_vote_of_leavers(row)}")
    return (f"defections of {value:.0%} of the majority's members on confidence votes "
            f"(usually {usual:.0%})")


def alarm_rows(gov_id: str) -> pd.DataFrame:
    """One row per month, house and signal in alarm up to the end of a government, explained in words."""
    ev = EVENTS[EVENTS["government_id"] == gov_id]
    ev = ev.assign(month=ev["date"].dt.to_period("M").dt.to_timestamp())
    rows = []
    end = GOVERNMENTS.set_index("government_id").loc[gov_id, "span_end"]
    for house, m in MONTHLY[(MONTHLY["government_id"] == gov_id) & (MONTHLY["month"] <= end)].groupby("house"):
        usual = m[c.SIGNALS].median()
        for r in m.itertuples():
            for signal in c.SIGNALS:
                score = getattr(r, f"score_{signal}")
                if score >= c.ALARM_SCORE:
                    same = ev[(ev["month"] == r.month) & ev["house"].isin([house, "both"])]["label"]
                    rows.append({"month": r.month, "house": HOUSES[house], "signal": SIGNAL_NAMES[signal],
                                 "what happened": explain(signal, getattr(r, signal), usual[signal], r),
                                 "that month": "; ".join(dict.fromkeys(same)), "score": score})
    out = pd.DataFrame(rows, columns=["month", "house", "signal", "what happened", "that month", "score"])
    return out.sort_values(["month", "score"], ascending=[True, False])


def months_read(gov_id: str) -> tuple[int, int, int]:
    """Months with a reading up to the end of a government, those with an alarm and those with two or more."""
    end = GOVERNMENTS.set_index("government_id").loc[gov_id, "span_end"]
    p = PRESSURE[(PRESSURE["government_id"] == gov_id) & (PRESSURE["month"] <= end)]["pressure"].dropna()
    return len(p), int((p >= 1).sum()), int((p >= 2).sum())


def strongest_drift(gov_id: str) -> pd.Series | None:
    """The highest point of any majority party's drift towards the opposition, in either house."""
    parts = [drift_lines(gov_id, h).assign(house=HOUSES[h]) for h in HOUSES]
    d = pd.concat([x for x in parts if len(x)], ignore_index=True) if any(len(x) for x in parts) else None
    return None if d is None else d.loc[d["share"].idxmax()]


def who_left(gov_id: str) -> pd.DataFrame:
    """Members who left the parties of the majority, up to the end of a government."""
    end = GOVERNMENTS.set_index("government_id").loc[gov_id, "span_end"]
    d = LEFT[(LEFT["government_id"] == gov_id) & (LEFT["date"] <= end)]
    return d.assign(month=d["date"].dt.to_period("M").dt.to_timestamp(), house_name=d["house"].map(HOUSES),
                    kind=d["together"].map({True: f"{c.TOGETHER} or more on the same day", False: "fewer"}))


def exits(d: pd.DataFrame) -> pd.DataFrame:
    """The departures of several members of a group on the same day, largest first, with how they
    voted at the next confidence vote."""
    keys = ["government_id", "house_name", "date", "family", "to_family", "to_name"]
    t = d[d["together"]]
    out = t.groupby(keys).agg(left=("member_id", "size"), members=("members", "first"))
    votes = t.groupby(keys)["next_confidence"].value_counts().unstack(fill_value=0).reindex(columns=NEXT_VOTE, fill_value=0)
    return out.join(votes).reset_index().sort_values("left", ascending=False)


def next_vote_text(r) -> str:
    """'25 yes, 4 did not vote' for a row with one column per answer of NEXT_VOTE."""
    parts = [f"{getattr(r, x.replace(' ', '_'), 0)} {x}" for x in NEXT_VOTE[:3] if getattr(r, x.replace(' ', '_'), 0)]
    return ", ".join(parts) if parts else "no later confidence vote"


def exit_lines(d: pd.DataFrame) -> list[str]:
    e = exits(d).sort_values("date").rename(columns=lambda x: x.replace(" ", "_"))
    return [f"**{r.date:%d %B %Y}, {r.house_name}**: {r.left} of {r.members} from {party(r.family)} to {r.to_name}. "
            f"At the next confidence vote: {next_vote_text(r)}." for r in e.itertuples()]


def party(family: str) -> str:
    return "the Mixed group" if family == "mixed" else FAMILY_NAMES.get(family, family)


def summary(gov_id: str, g: pd.Series, alarms: pd.DataFrame) -> list[str]:
    n, k, red = months_read(gov_id)
    lines = [f"**How it ended:** {g['description']}.",
             f"**Months with a signal in alarm:** {k} of {n} read" + (f", {red} with two or more." if red else ".")]
    if len(alarms):
        top = alarms.sort_values("score").iloc[-1]
        lines.append(f"**Strongest alarm:** {top['month']:%B %Y} ({top['house']}): {top['what happened']}.")
    left = who_left(gov_id)
    line = f"**Members who left the parties of the majority:** {len(left)}"
    for e in exits(left).head(1).itertuples():
        line += (f"; the largest exit, {e.left} of {e.members} {HOUSES_MEMBERS[e.house_name]} from {party(e.family)} "
                 f"to {party(e.to_family)} ({e.date:%d %B %Y})")
    lines.append(line + ".")
    d = strongest_drift(gov_id)
    if d is not None and d["share"] >= DRIFT_NOTABLE:
        lines.append(f"**Drift towards the opposition:** {d['party']} sided with the opposition on up to "
                     f"{d['share']:.0%} of the divided votes ({d['house']}, three months to {d['month']:%B %Y}).")
    else:
        lines.append(f"**Drift towards the opposition:** no partner above {DRIFT_NOTABLE:.0%} of the divided votes.")
    key = EVENTS[EVENTS["government_id"] == gov_id].sort_values("date")
    if len(key):
        lines.append("**Key moments:** " + "; ".join(f"{e.date:%d %b %Y}, {e.label}" for e in key.itertuples()) + ".")
    return lines


def page_government():
    st.header("One government")
    govs = GOVERNMENTS.set_index("government_id")
    gov_id = st.selectbox("Government", list(govs.index), index=len(govs) - 1, format_func=lambda x: govs.loc[x, "name"])
    g = govs.loc[gov_id]
    end = "today" if pd.isna(g["end_date"]) else format(g["end_date"], "%B %Y")
    st.markdown(f"### {g['name']}, {g['start']:%B %Y} - {end}")

    alarms = alarm_rows(gov_id)
    with st.container(border=True):
        st.markdown("**In short**\n\n" + "\n".join(f"- {line}" for line in summary(gov_id, g, alarms)))

    st.subheader("1. When did the majority divide?")
    st.caption("Each month of the government, Chamber and Senate together: green when the majority votes as usual, "
               "orange when one of the six signals is far above this government's normal level, red when "
               "two or more are.")
    st.altair_chart(timeline(GOVERNMENTS[GOVERNMENTS["government_id"] == gov_id], height=60, names=False,
                             axis=alt.Axis(format="%b %Y", title=None, grid=False, labelFontSize=12, tickCount=8)),
                    width="stretch")
    colour_key()

    st.subheader("2. On what signals?")
    if len(alarms):
        st.caption("Only the months with a signal in alarm, in words. 'Usually' is this government's typical month.")
        st.markdown("\n".join(
            f"- **{r['month']:%B %Y}, {r['house']}, {r['signal'].lower()}**: {r['what happened']}."
            + (f" *That month: {r['that month']}.*" if r["that month"] else "") for _, r in alarms.iterrows()))
    else:
        st.markdown("No signal was ever in alarm.")
    with st.expander("All months and all six signals"):
        house = st.radio("House", list(HOUSES), format_func=HOUSES.get, horizontal=True, key=f"table_{gov_id}")
        m = MONTHLY[(MONTHLY["house"] == house) & (MONTHLY["government_id"] == gov_id)].sort_values("month", ascending=False)
        votes_col = "Votes on government bills"
        values = m[c.SIGNALS].astype(float).apply(lambda v: shown(v.name, v)).rename(columns=SIGNAL_NAMES)
        values.insert(0, votes_col, m["n_agenda"].to_numpy())
        values.index = m["month"].dt.strftime("%b %Y")
        colours = m[[f"score_{x}" for x in c.SIGNALS]].map(score_colour)
        colours.insert(0, votes_col, "")
        colours.columns, colours.index = values.columns, values.index
        st.dataframe(values.style.apply(lambda _: colours, axis=None)
                     .format("{:.1%}", na_rep="-", subset=[SIGNAL_NAMES[x] for x in c.SIGNALS])
                     .format("{:,.0f}", subset=[votes_col]), width="stretch")
        st.caption("Cells coloured by how far the signal is from this government's normal level: green normal, "
                   "yellow high, red alarm; grey: too few votes. A month with few votes on government bills can "
                   "swing a lot.")

    st.subheader("3. Who left the parties of the majority?")
    left = who_left(gov_id)
    if len(left):
        st.caption("Members who moved from a party of the majority to another party or to the Mixed group, by month. "
                   "Not all of them left the majority: a split may keep supporting the government. Groups dissolved "
                   "as a whole are not counted.")
        n = left.groupby(["month", "house_name", "kind"]).size().rename("members").reset_index()
        bars = alt.Chart(n).mark_bar(size=8).encode(
            x=alt.X("month:T", title=None, axis=alt.Axis(format="%b %Y"),
                    scale=alt.Scale(domain=[g["span_start"], g["span_end"]])),
            y=alt.Y("sum(members):Q", title="members"),
            color=alt.Color("kind:N", title="left", legend=alt.Legend(orient="bottom"),
                            scale=alt.Scale(domain=[f"{c.TOGETHER} or more on the same day", "fewer"],
                                            range=["#e53935", "#90a4ae"])),
            tooltip=[alt.Tooltip("month:T", format="%B %Y"), "house_name", "kind", "sum(members):Q"])
        layers = [bars]
        if pd.notna(g["end_date"]):
            layers.append(alt.Chart(pd.DataFrame({"end": [g["end_date"]]})).mark_rule(
                color=END_COLOR, strokeWidth=3).encode(x="end:T"))
        st.altair_chart(alt.layer(*layers).properties(height=230), width="stretch")
        st.markdown("**Groups that left together**" if left["together"].any() else "Nobody left in a group.")
        st.markdown("\n".join(f"- {line}" for line in exit_lines(left)))
        alone = left[~left["together"]]
        if len(alone):
            k = alone["next_confidence"].value_counts()
            st.markdown(f"**Members who left alone or in small groups**: {len(alone)}. At the next confidence vote: "
                        + ", ".join(f"{k[x]} {x}" for x in NEXT_VOTE if x in k) + ".")
        r = REBELS[REBELS["government_id"] == gov_id]
        if len(r):
            st.markdown(f"**Were they rebels before leaving?** {int(r['outlier'].sum())} of the {len(r)} members we "
                        f"could compare voted against their own group more often than 9 in 10 of the members who "
                        f"stayed, in the {c.REBEL_DAYS // 30} months before leaving (about 1 in 10 would if leavers were "
                        f"like everybody else). See the page 'Leaving the majority'.")
    else:
        st.markdown("Nobody.")

    st.subheader("4. Was a partner drifting towards the opposition?")
    st.caption("On the votes on government bills where the other majority parties and the opposition voted "
               "differently: how often each "
               f"majority party sided with the opposition (last {DRIFT_MONTHS} months, at least {DRIFT_MIN_VOTES} "
               "such votes).")
    d = strongest_drift(gov_id)
    if d is not None and d["share"] >= DRIFT_NOTABLE:
        st.markdown(f"**{d['party']}** sided with the opposition on up to **{d['share']:.0%}** of the divided votes "
                    f"({d['house']}, three months to {d['month']:%B %Y}).")
    else:
        st.markdown(f"No partner sided with the opposition on {DRIFT_NOTABLE:.0%} of the divided votes or more.")
    for house in HOUSES:
        lines = drift_lines(gov_id, house)
        st.markdown(f"**{HOUSES[house]}**")
        if not len(lines):
            st.caption("Too few votes on which partners and opposition disagreed.")
            continue
        chart = alt.Chart(lines).mark_line(point=True).encode(
            x=alt.X("month:T", axis=alt.Axis(format="%b %Y", title=None)),
            y=alt.Y("share:Q", axis=alt.Axis(format="%", title="with the opposition"),
                    scale=alt.Scale(domain=[0, max(0.3, float(lines["share"].max()))])),
            color=alt.Color("party:N", title=None, legend=alt.Legend(orient="right", labelLimit=320)),
            tooltip=["party", alt.Tooltip("month:T", format="%B %Y"), alt.Tooltip("share:Q", format=".0%"),
                     alt.Tooltip("votes:Q", title="divided votes (3 months)")])
        layers = [chart]
        if pd.notna(g["end_date"]):
            layers.append(alt.Chart(pd.DataFrame({"end": [g["end_date"]]})).mark_rule(
                color=END_COLOR, strokeWidth=3).encode(x="end:T"))
        st.altair_chart(alt.layer(*layers).properties(height=300), width="stretch")

    st.subheader("5. How large was the majority?")
    st.caption("At each confidence vote, as a share of the members in office: the seats of the parties that support the "
               "government (line) and the yes votes actually cast, Mixed group included (dots). Many members of loyal "
               "parties miss these votes. The dashed line is half of the members.")
    seats = SEATS[SEATS["government_id"] == gov_id]
    sizes = pd.concat([seats.assign(what="seats", share=seats["seats"] / seats["total"]),
                       seats.assign(what="yes votes", share=seats["yes"] / seats["total"])])
    sizes["house_name"] = sizes["house"].map(HOUSES)
    base = alt.Chart(sizes).encode(
        x=alt.X("date:T", title=None, axis=alt.Axis(format="%b %Y")),
        y=alt.Y("share:Q", title=None, axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("house_name:N", title=None, legend=alt.Legend(orient="bottom")),
        tooltip=["house_name", "what", alt.Tooltip("date:T", format="%d %B %Y"), alt.Tooltip("share:Q", format=".0%"),
                 "seats", "yes", "total"])
    half = alt.Chart(pd.DataFrame({"half": [0.5]})).mark_rule(strokeDash=[5, 4], color="#90a4ae").encode(y="half:Q")
    st.altair_chart(alt.layer(half, base.transform_filter("datum.what == 'seats'").mark_line(interpolate="step-after"),
                              base.transform_filter("datum.what == 'yes votes'").mark_circle(size=35)
                              ).properties(height=230), width="stretch")

    st.subheader("6. The vote that shows it best")
    positions, titles, issues, issue_names = load_details()
    split = ROLLCALLS[(ROLLCALLS["government_id"] == gov_id) & ROLLCALLS["split"] & ROLLCALLS["agenda"]]
    if not len(split):
        st.markdown("The partners never split on a vote on the government's bills.")
        return
    pos = positions.merge(split[["house", "rollcall_id"]], on=["house", "rollcall_id"]).assign(government_id=gov_id)
    pos = pos[c.majority_flags(pos, SUPPORT)]
    line = split.set_index(["house", "rollcall_id"])["line"]
    pos_line = pd.MultiIndex.from_frame(pos[["house", "rollcall_id"]]).map(line)
    against = pos[pos["position"].to_numpy() != pos_line.to_numpy()]
    against = (against["voters"] * against["cohesion"]).groupby([against["house"], against["rollcall_id"]]).sum()
    in_alarm = MONTHLY[(MONTHLY["government_id"] == gov_id) & (MONTHLY["n_alarms"] >= 1)]
    alarm_months = set(zip(in_alarm["house"], in_alarm["month"]))
    pick = split.merge(titles, on=["house", "rollcall_id"])
    pick["against"] = pd.MultiIndex.from_frame(pick[["house", "rollcall_id"]]).map(against).fillna(0).astype(int)
    pick["in_alarm"] = [(h, d.to_period("M").to_timestamp()) in alarm_months for h, d in zip(pick["house"], pick["date"])]
    pick = pick.sort_values(["in_alarm", "against"], ascending=False).reset_index(drop=True)
    st.caption("Proposed first: the vote on a government bill with the most majority members against the majority "
               "line, in a month with a signal in alarm. One dot per member, coloured by vote (green yes, orange no, "
               "blue abstain, empty ring did not vote); groups from left to right.")
    labels = {i: f"{r.date:%d %b %Y} · {HOUSES[r.house]} · {str(r.title)[:80]} · {r.against} majority MPs against the line"
              for i, r in pick.iterrows()}
    i = st.selectbox("Vote", list(labels), format_func=labels.get, key=f"hemicycle_{gov_id}")
    components.html(hemicycle_page(pick.loc[i, "rollcall_id"], pick.loc[i, "house"]), height=900, scrolling=True)

    with st.expander(f"All {len(split)} votes on government bills where the partners split, and their issues"):
        how = (pos.assign(text=pos["family"].map(lambda f: FAMILY_NAMES.get(f, f)) + ": " + pos["position"])
               .groupby(["house", "rollcall_id"])["text"].agg(" · ".join))
        table = pick.assign(how=pd.MultiIndex.from_frame(pick[["house", "rollcall_id"]]).map(how),
                            house=pick["house"].map(HOUSES)).sort_values("date", ascending=False)
        table["date"] = table["date"].dt.strftime("%d %b %Y")
        st.dataframe(table[["date", "house", "title", "how", "approved"]].rename(
            columns={"how": "how the majority parties voted"}), hide_index=True, width="stretch", height=300,
            column_config={"title": st.column_config.TextColumn(width="large"),
                           "how the majority parties voted": st.column_config.TextColumn(width="large")})
        iss = issues[issues["rank"] == 1].merge(split[["house", "rollcall_id"]], on=["house", "rollcall_id"])
        if len(iss):
            share = iss["issue"].value_counts(normalize=True).rename("share").reset_index().head(8)
            share["issue"] = share["issue"].map(issue_names).fillna(share["issue"])
            st.markdown("**What they split on** (main issue of each vote)")
            st.altair_chart(alt.Chart(share).mark_bar(color="#e57373").encode(
                y=alt.Y("issue:N", sort="-x", title=None),
                x=alt.X("share:Q", axis=alt.Axis(format="%"), title="share of the votes where the partners split"),
                tooltip=["issue", alt.Tooltip("share:Q", format=".0%")]).properties(height=28 * len(share)),
                width="stretch")


def page_leaving():
    st.header("Leaving the majority")
    st.markdown(
        "Members of Parliament can change group at any time. Here we look at those who left a party of the "
        "majority (540 between 2013 and today), and ask two questions: **where did they go**, and **did they "
        "already vote differently from their party before leaving?**")

    st.subheader("1. Where did the groups go?")
    st.markdown(
        f"A group that leaves together ({c.TOGETHER} or more members of the same party on the same day) forms a new group "
        "or moves to the Mixed group. To see whether it went to the opposition, we look at how its members voted at the "
        "**next confidence vote** of the same government.")
    e = exits(LEFT.assign(house_name=LEFT["house"].map(HOUSES)))
    e = e.merge(GOVERNMENTS[["government_id", "name"]], on="government_id")
    e["who"] = e["date"].dt.strftime("%b %Y") + ", " + e["house_name"] + ": " + e["family"].map(party) + " → " + e["to_name"]
    e = e.sort_values("date")
    long = e.melt(id_vars=["who", "date", "name"], value_vars=NEXT_VOTE, var_name="vote", value_name="count")
    chart = alt.Chart(long).mark_bar().encode(
        y=alt.Y("who:N", sort=list(e["who"]), title=None,
                axis=alt.Axis(labelLimit=420, labelOverlap=False, labelFontSize=12)),
        x=alt.X("count:Q", title="members who left, by their vote at the next confidence vote"),
        color=alt.Color("vote:N", title=None, sort=NEXT_VOTE, legend=alt.Legend(orient="bottom"),
                        scale=alt.Scale(domain=NEXT_VOTE, range=NEXT_COLOURS)),
        order=alt.Order("order:Q"),
        tooltip=["who", alt.Tooltip("name:N", title="government"), "vote", alt.Tooltip("count:Q", title="members")]
    ).transform_calculate(order=f"indexof({NEXT_VOTE}, datum.vote)").properties(height=30 * len(e))
    st.altair_chart(chart, width="stretch")
    yes = int(e["yes"].sum())
    st.markdown(
        f"Of the {int(e['left'].sum())} members who left in a group, **{yes} voted yes** at the next confidence vote: "
        "a split is usually a new party that stays in the majority (NCD with Letta, MDP with Gentiloni, Italia Viva "
        "with Conte II, Di Maio's group with Draghi). The exception is February 2021: the M5S members who voted against "
        "the Draghi government were expelled, and most of them kept voting no or did not vote. Italia Viva and MDP left the majority months "
        "later, with a decision of the new party, not with a new split.")

    st.subheader("2. Were they rebels before leaving?")
    st.markdown(
        f"For each member who left, we take the {c.REBEL_DAYS // 30} months before and count how often they voted "
        "against the line of their own group (the choice of most of its members). We compare this with the members "
        f"of the same group who stayed. A leaver is an **outlier** when they voted against the group more often than "
        f"9 in 10 of those who stayed. If leavers voted like everybody else, about 10% of them would be outliers. "
        f"Members with fewer than {c.REBEL_MIN_VOTES} votes in those months are left out.")
    r = REBELS.assign(kind=REBELS["together"].map({True: "left in a group", False: "left alone or in a small group"}))
    share = r.groupby("kind").agg(compared=("outlier", "size"), outliers=("outlier", "sum")).reset_index()
    share["share"] = share["outliers"] / share["compared"]
    order = ["left alone or in a small group", "left in a group"]
    y = alt.Y("kind:N", title=None, sort=order, scale=alt.Scale(paddingInner=0.45),
              axis=alt.Axis(labelLimit=300, labelFontSize=13))
    bars = alt.Chart(share).mark_bar(color="#e53935").encode(
        y=y, x=alt.X("share:Q", title="share of the leavers who were outliers", scale=alt.Scale(domain=[0, 0.4]),
                     axis=alt.Axis(format="%", values=[0, 0.1, 0.2, 0.3, 0.4], labelFontSize=12)),
        tooltip=["kind", "compared", "outliers", alt.Tooltip("share:Q", format=".0%")])
    text = alt.Chart(share).mark_text(align="left", dx=6, fontSize=13, color="#90a4ae").encode(
        y=y, x="share:Q", text="label:N").transform_calculate(
        label="format(datum.share, '.0%') + ' (' + datum.outliers + ' of ' + datum.compared + ')'")
    ref = alt.Chart(pd.DataFrame({"x": [0.1]})).mark_rule(strokeDash=[5, 4], color="#90a4ae", strokeWidth=2).encode(x="x:Q")
    ref_text = alt.Chart(pd.DataFrame({"x": [0.1], "t": ["10%: what we would expect if leavers voted like everybody else"]})
                         ).mark_text(align="left", dx=6, dy=-10, color="#90a4ae", fontSize=12).encode(
        x="x:Q", y=alt.value(0), text="t:N")
    st.altair_chart(alt.layer(bars, ref, text, ref_text).properties(height=150), width="stretch")
    a, g = share.set_index("kind").loc["left alone or in a small group"], share.set_index("kind").loc["left in a group"]
    st.markdown(
        f"- **Members who leave alone** often were rebels already: {a['share']:.0%} of them are outliers, almost "
        f"three times the 10% expected. Their typical share of votes against the group is "
        f"{r.loc[~r['together'], 'against'].median():.1%}, against {r.loc[~r['together'], 'group_median'].median():.1%} "
        "for those who stayed.\n"
        f"- **Groups that leave together** mostly were not ({g['share']:.0%}): the 29 deputies and 25 senators who "
        "left Forza Italia for NCD in 2013, or the 50 deputies who left the M5S with Di Maio in 2022, voted like the rest "
        "of their party until the day they left. These splits are decided by the leaders, and the votes do not "
        "announce them.")
    with st.expander("Group by group"):
        t = (r[r["together"]].assign(house=r["house"].map(HOUSES))
             .groupby(["house", "date", "family"]).agg(compared=("outlier", "size"), outliers=("outlier", "sum"),
                                                       leavers=("against", "median"), stayed=("group_median", "median"))
             .reset_index().sort_values("date"))
        t["family"], t["date"] = t["family"].map(party), t["date"].dt.strftime("%d %b %Y")
        st.dataframe(t.rename(columns={"family": "left", "leavers": "against the group: leavers (median)",
                                       "stayed": "against the group: who stayed (median)"}),
                     hide_index=True, width="stretch",
                     column_config={c_: st.column_config.NumberColumn(format="percent") for c_ in
                                    ["against the group: leavers (median)", "against the group: who stayed (median)"]})
        st.caption("The members who left the M5S in February 2021 are outliers because of the votes on the Draghi "
                   "government itself, which they opposed before being expelled.")


def page_method():
    st.header("Data and method")
    st.markdown(f"""
**Majority.** The parties that supported the government at its latest confidence vote. A party withdraws when its no
and abstentions are at least as many as its yes, or when fewer than {c.SUPPORT_SHARE:.0%} of its members vote yes. The
Mixed group is left out: its members follow no common line.

**Six signals**, per month and house: five from the votes, one from the members who change party. A month with fewer than
{c.MIN_ROLLCALLS} votes has no value for a signal from the votes.

| Signal | What it measures |
|---|---|
""" + "\n".join(f"| {SIGNAL_NAMES[x]} | {SIGNAL_HELP[x]} |" for x in c.SIGNALS) + f"""

**Score.** How far the month is above the average of the same government's previous months. The unit is the larger of
the spread of those months and the spread of the signal over all the months of the house: since this includes later
months, the scores describe the past and are not a forecast. The first {c.SETTLING_MONTHS} months of a government have
no score. A signal is **in alarm** from a score of {c.ALARM_SCORE:g}; the colour counts the signals in alarm in the two
houses together.

**Other choices of the rules.** Share of months with an alarm, in the last year of the governments by how they ended
and in all the other months:
""")
    r = T["robustness"]
    table = r.assign(value=r["alarms"].astype(str) + " of " + r["months"].astype(str)
                     + (r["alarms"] / r["months"]).map(" ({:.0%})".format)).pivot(
        index="variant", columns="period", values="value").loc[r["variant"].unique()]
    table = table[["partner_withdrawal", "party_decision", "referendum", "election", "other"]]
    st.dataframe(table.rename(columns={**HOW_LABELS, "other": "other months"}), width="stretch")
    st.markdown(f"""
**Where the leavers went.** For each member who left a party of the majority: their vote at the next confidence vote of
the same government (yes; no or abstain; did not vote).

**Rebels before leaving.** Line of a group on a vote: the choice of most of its members who voted. For each member who
left: share of their votes against that line in the {c.REBEL_DAYS} days before, against the members of the same group
who stayed. Outlier: above the 90th percentile of those who stayed. At least {c.REBEL_MIN_VOTES} votes per member and
{c.REBEL_MIN_STAYERS} members who stayed.
""")
    st.caption("Full method and limits: docs/analysis.md, section 6.")


PAGES = {"Thermometer": page_thermometer, "The six signals": page_signals, "One government": page_government,
         "Leaving the majority": page_leaving, "Data and method": page_method}
st.title("Majority cohesion")
page = st.segmented_control("Page", list(PAGES), default=list(PAGES)[0], label_visibility="collapsed",
                            key="cohesion_page") or list(PAGES)[0]
st.divider()
PAGES[page]()
