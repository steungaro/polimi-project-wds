"""Build clean, harmonised tables for both houses from the raw downloads.

Usage:
    python -m parliament.clean

Input:  data/raw/{chamber,senate}/leg<N>/*.parquet  (whatever legislatures are on disk)
Output in data/clean/:
    rollcalls       one row per roll call, same columns for both houses
    bills           one row per bill (Chamber and Senate)
    rollcall_bills  which bill(s) each roll call is about (Senate roll calls can cover several)
    bill_topics     official TESEO topics of Senate bills
    members         one row per member of parliament and legislature
    groups          parliamentary groups (Senate: one row per name period, groups get renamed)
    group_memberships  who was in which group, from when to when
    votes/          individual votes, one row per member and roll call, with the group at the
                    time of the vote (one file per house and legislature)

The raw data is never modified: re-running this script rebuilds data/clean from scratch,
so it can simply be re-run when new legislatures finish downloading.
"""

import html
import re
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
CLEAN = ROOT / "data" / "clean"

# Final column order of the rollcalls table
ROLLCALL_COLUMNS = [
    "house", "leg", "rollcall_id", "date", "sitting_id",
    "title", "description",
    "subject_type",  # Chamber only: what is voted (amendment, article, motion, final vote, ...)
    "method",        # Senate only: how it is voted (electronic, secret, roll-call by name, ...)
    "approved",
    "present", "voting", "yes", "no", "abstain", "majority",
    "is_final", "is_confidence", "is_no_confidence", "is_secret",
    "confidence_on_rejection",  # confidence asked on rejecting the text voted: the government side votes no
]
COUNT_COLUMNS = ["present", "voting", "yes", "no", "abstain", "majority"]


def clean_text(s: pd.Series) -> pd.Series:
    """Decode HTML entities (twice: some are double-encoded, e.g. &amp;#39;), drop HTML tags
    and the RDF datatype suffix (^^http://...#string), collapse whitespace."""
    def fix(text):
        if not isinstance(text, str):
            return text
        text = html.unescape(html.unescape(text))
        text = re.sub(r"\^\^http\S+$", "", text)
        text = re.sub(r"<[^>]+>", "", text)
        return re.sub(r"\s+", " ", text).strip() or None
    return s.map(fix)


def legislatures(house: str) -> list[tuple[int, Path]]:
    """Legislature folders on disk that have a rollcalls table."""
    dirs = [d for d in RAW.joinpath(house).glob("leg*") if (d / "rollcalls.parquet").exists()]
    return sorted((int(d.name.removeprefix("leg")), d) for d in dirs)


def chamber_rollcalls(leg: int, folder: Path) -> pd.DataFrame:
    df = pd.read_parquet(folder / "rollcalls.parquet")

    # Duplicates: in the source some roll calls carry two values for title, description or
    # type, and the query returns every combination (up to 8 rows for one roll call).
    # Keep the most informative row: a specific type rather than "Altre", then the longest text.
    df["_generic"] = df["type"].eq("Altre")
    df["_length"] = df["title"].str.len().fillna(0) + df["description"].str.len().fillna(0)
    df = (df.sort_values(["rollcall_id", "_generic", "_length"], ascending=[True, True, False])
            .drop_duplicates("rollcall_id"))

    # The source confidence flag also covers motions of no confidence against the government
    # or a minister (art. 115(3) of the Chamber rules), where the opposition asks to remove
    # them: the opposite meaning. Confidence motions say "fiducia" (whole word); no-confidence
    # ones say "sfiducia" or only cite art. 115.
    description = clean_text(df["description"])
    # A few roll calls of spring 2020 carry the flag without being confidence votes: two final
    # votes on decrees and the two budget-deviation resolutions, also voted by the opposition.
    # They are final votes or resolutions whose text never mentions "fiducia".
    mentions = (df["title"].fillna("") + " " + description.fillna("")).str.contains("fiducia", case=False)
    wrong_flag = df["type"].isin(["Finale atto Camera", "Risoluzione"]) & ~mentions
    flagged = df["is_confidence"].eq("1") & ~wrong_flag
    # (the type is not reliable: one no-confidence motion is typed "Articolo")
    no_confidence = flagged & (
        description.str.contains(r"sfiducia|articolo 115, comma 3", case=False, na=False)
        | (df["type"].eq("Mozione") & ~description.str.contains(r"\bfiducia\b", case=False, na=False))
    )

    out = pd.DataFrame({
        "rollcall_id": df["rollcall_id"],
        "date": pd.to_datetime(df["date"], format="%Y%m%d"),
        # sitting numbers are zero-padded in some legislatures only: s17_10 -> s17_010
        "sitting_id": df["sitting_id"].str.replace(r"_(\d+)$", lambda m: f"_{int(m[1]):03d}", regex=True),
        "title": clean_text(df["title"]),
        "description": description,
        "subject_type": df["type"],
        "method": None,
        "approved": df["approved"].map({"1": True, "0": False}),
        "is_final": df["is_final"].eq("1"),
        "is_confidence": flagged & ~no_confidence,
        "is_no_confidence": no_confidence,
        "is_secret": df["is_secret"].eq("1"),
        "confidence_on_rejection": False,
    })
    for c in COUNT_COLUMNS:
        out[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64")
    return out.assign(house="chamber", leg=leg)


def senate_rollcalls(leg: int, folder: Path) -> pd.DataFrame:
    df = pd.read_parquet(folder / "rollcalls.parquet")

    # One raw row per (roll call, bill): bills discussed jointly repeat the roll call.
    # Here we keep one row per roll call; the roll call -> bill links go to their own table.
    df = df.drop(columns=["bill_id", "item_id"]).drop_duplicates("rollcall_id")

    # The date lives on the sitting, not on the roll call
    sittings = pd.read_parquet(folder / "sittings.parquet").drop_duplicates("sitting_id")
    df = df.merge(sittings[["sitting_id", "date"]], on="sitting_id", how="left", validate="m:1")

    # Roll calls by name missing from the open data (confidence votes before 2021), recovered
    # from the stenographic reports by parliament.senate_appello; they carry their own date
    appello = folder / "appello" / "rollcalls.parquet"
    if appello.exists():
        df = pd.concat([df, pd.read_parquet(appello)], ignore_index=True)

    title = clean_text(df["title"])
    recovered = df["number"].fillna("").str.startswith("A")
    confidence = ((title.str.contains(r"\bfiducia\b", case=False, na=False)
                   | (df["type"].eq("nominale con appello") & ~recovered))
                  & ~title.str.contains("sfiducia", case=False, na=False))
    out = pd.DataFrame({
        "rollcall_id": df["rollcall_id"],
        "date": pd.to_datetime(df["date"], format="%Y-%m-%d"),
        "sitting_id": df["sitting_id"],
        "title": title,
        "description": None,
        "subject_type": None,
        "method": df["type"],
        # empty outcome = quorum checks, which approve or reject nothing
        "approved": df["outcome"].map({"approvato": True, "respinto": False}),
        "is_final": title.eq("Votazione finale"),
        # No flag in the source. Confidence votes are taken by roll call by name ("nominale con
        # appello") and their title says "fiducia" (whole word, so not "sfiducia"); either is enough
        # in the open data, since some titles are truncated (e.g. "Em. 1.9000, il Governo"). The roll
        # calls recovered from the reports have the full subject, and other votes by name are among
        # them (e.g. the budget-deviation resolution of March 2020, which needs an absolute
        # majority): there the title must say "fiducia".
        "is_confidence": confidence,
        "is_no_confidence": title.str.contains("sfiducia", case=False, na=False),
        "is_secret": df["type"].eq("segreta"),
        # "dell'emendamento 24.0.100, sulla reiezione del quale il Governo ha posto la questione di
        # fiducia" (Sept 2014): the amendment is voted, and the government side votes no
        "confidence_on_rejection": confidence & title.str.contains("reiezione", case=False, na=False),
    })
    for c in COUNT_COLUMNS:
        out[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64")
    return out.assign(house="senate", leg=leg)


BILL_COLUMNS = [
    "house", "leg", "bill_id", "number", "senate_number", "title", "short_title",
    "kind", "nature", "initiative", "presented_on", "status", "law_number", "law_date",
]


def bill_kind(nature: pd.Series, title: pd.Series) -> pd.Series:
    """Harmonised bill kind: constitutional, decree_conversion, budget or ordinary.

    The Senate records conversions of decree-laws and budget laws in `nature`; the Chamber
    does not, so for the Chamber we recognise them from the title.
    """
    nature, title = nature.fillna(""), title.fillna("")
    kind = pd.Series("ordinary", index=nature.index)
    kind[title.str.contains(r"bilancio di previsione|approvazione di bilancio", case=False)
         | nature.str.contains("bilancio")] = "budget"
    kind[title.str.contains(r"^\W*conversione in legge", case=False)
         | nature.str.contains("conversione")] = "decree_conversion"
    kind[nature.str.contains("costituzional")] = "constitutional"
    return kind


def chamber_bills(leg: int, folder: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    bills = pd.read_parquet(folder / "bills.parquet").drop_duplicates("bill_id")
    title = clean_text(bills["title"])
    out = pd.DataFrame({
        "bill_id": bills["bill_id"],
        "number": "C." + bills["bill_id"].str.split("_", n=1).str[1],  # ac19_1406 -> C.1406
        # bills that come from the Senate start with their Senate number, e.g. "S. 571. - ..."
        "senate_number": "S." + title.str.extract(r"^S\.\s*(\d+)", expand=False),
        "title": title,
        "short_title": None,
        "kind": bill_kind(bills["nature"], title),
        "nature": bills["nature"],
        "initiative": bills["initiative"],
        "presented_on": pd.to_datetime(bills["date"], format="%Y%m%d", errors="coerce"),
        "status": None,
        "law_number": None,
        "law_date": pd.NaT,
    }).assign(house="chamber", leg=leg)
    links = pd.read_parquet(folder / "rollcall_bills.parquet")[["rollcall_id", "bill_id"]]
    return out, links.drop_duplicates()


def senate_bills(leg: int, folder: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    bills = pd.read_parquet(folder / "bills.parquet")
    # A few bills carry two law numbers or a placeholder law date (2100-01-01), and the query
    # returns every combination: drop the placeholder and keep the smallest law number.
    bills["law_date"] = pd.to_datetime(bills["law_date"], errors="coerce").where(lambda d: d.dt.year < 2100)
    bills["law_number"] = pd.to_numeric(bills["law_number"], errors="coerce")
    bills = (bills.sort_values(["bill_id", "law_date", "law_number"], na_position="last")
                  .drop_duplicates("bill_id"))
    title = clean_text(bills["title"])
    out = pd.DataFrame({
        "bill_id": bills["bill_id"],
        "number": bills["stage"],  # e.g. S.1924
        "senate_number": bills["stage"],
        "title": title,
        "short_title": clean_text(bills["short_title"]),
        "kind": bill_kind(bills["nature"], title),
        "nature": bills["nature"],
        "initiative": bills["initiative"],
        "presented_on": pd.to_datetime(bills["presented_on"], errors="coerce"),
        "status": bills["status"],
        "law_number": bills["law_number"].astype("Int64").astype("string"),
        "law_date": bills["law_date"],
    }).assign(house="senate", leg=leg)
    links = pd.read_parquet(folder / "rollcalls.parquet")[["rollcall_id", "bill_id"]]
    return out, links.dropna().drop_duplicates()


def senate_topics(leg: int, folder: Path) -> pd.DataFrame:
    """TESEO topics of Senate bills. 'general' topics describe the bill as a whole (about 3
    per bill), 'article' topics describe single articles (many, and much more specific)."""
    t = pd.read_parquet(folder / "bill_topics.parquet").drop_duplicates()
    t["level"] = t["level"].map({"Generale": "general", "Articoli": "article"})
    return t.assign(house="senate", leg=leg)[["house", "leg", "bill_id", "level", "topic_id", "topic"]]


def build_bills() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (bills, rollcall_bills, bill_topics)."""
    parts = [(chamber_bills(leg, d), "chamber") for leg, d in legislatures("chamber")]
    parts += [(senate_bills(leg, d), "senate") for leg, d in legislatures("senate")]
    bills = pd.concat([b for (b, _), _ in parts], ignore_index=True)[BILL_COLUMNS]
    links = pd.concat([l.assign(house=h) for (_, l), h in parts], ignore_index=True)

    # A bill voted in two legislatures appears in both tables: keep it once (the latest).
    bills = bills.sort_values("leg").drop_duplicates(["house", "bill_id"], keep="last")

    # Some Senate roll calls point to items that are not bills (e.g. documents discussed
    # together with them): they have no row in bills, so we mark the links.
    links = links.drop_duplicates(["house", "rollcall_id", "bill_id"])
    links = links.merge(bills[["house", "bill_id"]].assign(bill_known=True),
                        on=["house", "bill_id"], how="left")
    links["bill_known"] = links["bill_known"].fillna(False).astype(bool)

    topics = pd.concat([senate_topics(leg, d) for leg, d in legislatures("senate")
                        if (d / "bill_topics.parquet").exists()], ignore_index=True)
    topics = topics.drop_duplicates(["house", "bill_id", "level", "topic_id"])

    for df, cols in [(bills, ["house", "kind"]), (links, ["house"]), (topics, ["house", "level"])]:
        for c in cols:
            df[c] = df[c].astype("category")
    assert not bills.duplicated(["house", "bill_id"]).any()
    return (bills.sort_values(["house", "leg", "bill_id"], ignore_index=True),
            links[["house", "rollcall_id", "bill_id", "bill_known"]].sort_values(
                ["house", "rollcall_id", "bill_id"], ignore_index=True),
            topics.sort_values(["bill_id", "level", "topic"], ignore_index=True))


# Committee in charge -> topic. The committees differ between houses and the Senate merged
# several of them in 2022, so the topics are the areas common to all of them.
# First matching rule wins (applied to the lower-case committee name).
TOPIC_RULES = [
    ("constitutional_affairs", r"costituzional"),
    ("justice", r"giustizia"),
    ("eu_affairs", r"unione europea"),
    ("foreign_affairs_defence", r"esteri|difesa"),
    ("budget", r"bilancio"),
    ("finance", r"finanze"),
    ("culture_education", r"cultura|istruzione"),
    ("environment_infrastructure", r"ambiente|lavori pubblici|trasporti|comunicazioni"),
    ("economy_agriculture", r"attivit.{1,3}produttive|industria|agricoltura"),
    ("labour_health", r"lavoro|sanit|affari sociali|previdenza"),
]


def committee_topic(committee: pd.Series) -> pd.Series:
    name = committee.fillna("").str.lower()
    topic = pd.Series("other", index=committee.index)
    for label, pattern in reversed(TOPIC_RULES):  # reversed: earlier rules overwrite later ones
        topic[name.str.contains(pattern, regex=True)] = label
    return topic


def build_bill_committees(bills: pd.DataFrame) -> pd.DataFrame:
    """Committee in charge of each bill and its topic (several rows for joint committees)."""
    parts = []
    for house in ["chamber", "senate"]:
        for leg, d in legislatures(house):
            path = d / "bill_committees.parquet"
            if path.exists():
                parts.append(pd.read_parquet(path).assign(house=house, leg=leg))
    df = pd.concat(parts, ignore_index=True)
    df["committee"] = clean_text(df["committee"])
    # Senate joint committees are one label, "Commissioni riunite 2ª (Giustizia) 13ª (...)":
    # split it into its committees so that the bill gets the topic of each
    parts = df["committee"].fillna("").str.findall(r"\d+ª \([^)]*\)")
    df["committee"] = [p if len(p) > 1 else [c] for p, c in zip(parts, df["committee"])]
    df = df.explode("committee", ignore_index=True)
    df["topic"] = committee_topic(df["committee"])
    df = df.drop_duplicates(["house", "bill_id", "committee"])
    df = df.merge(bills[["house", "bill_id"]], on=["house", "bill_id"])  # only bills we keep
    return df[["house", "leg", "bill_id", "committee_id", "committee", "topic"]].sort_values(
        ["house", "bill_id"], ignore_index=True)


MEMBER_COLUMNS = ["house", "leg", "member_id", "person_id", "first_name", "last_name", "gender",
                  "birth_date", "term_start", "term_end", "term_type"]
GROUP_COLUMNS = ["house", "leg", "group_id", "acronym", "name", "start", "end"]
FAMILIES_FILE = ROOT / "reference" / "party_families.csv"
MEMBERSHIP_COLUMNS = ["house", "leg", "member_id", "group_id", "start", "end"]


def merge_intervals(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Merge overlapping or touching [start, end] periods with the same keys.

    The Senate splits one stay in a group into several rows when the senator's role changes
    (member, then vice-president, ...): they overlap, or the next starts the day after the
    previous one ends. We only care about the group.
    An open end (NaT, still in the group) is treated as a far-future date.
    """
    open_end = pd.Timestamp("2200-01-01")
    df = df.sort_values(keys + ["start"]).copy()
    df["_end"] = df["end"].fillna(open_end)
    # running maximum of the end within each key: a row starts a new period only if it
    # begins more than one day after every previous period of the same key has ended
    running_end = df.groupby(keys)["_end"].cummax()
    previous_end = running_end.groupby([df[k] for k in keys]).shift()
    df["_period"] = (previous_end.isna() | (df["start"] > previous_end + pd.Timedelta(days=1))).cumsum()
    out = df.groupby(keys + ["_period"], as_index=False).agg(start=("start", "min"), end=("_end", "max"))
    out["end"] = out["end"].where(out["end"] != open_end)
    return out.drop(columns="_period")


def chamber_members(leg: int, folder: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    m = pd.read_parquet(folder / "members.parquet").drop_duplicates("member_id")
    members = pd.DataFrame({
        "member_id": m["member_id"],
        "person_id": "C" + m["member_id"].str.extract(r"^d(\d+)_", expand=False),  # same across legislatures
        "first_name": m["first_name"].str.title(),
        "last_name": m["last_name"].str.title(),
        "gender": m["gender"].map({"male": "M", "female": "F"}),
        "birth_date": pd.NaT,
        "term_start": pd.to_datetime(m["term_start"], format="%Y%m%d"),
        "term_end": pd.to_datetime(m["term_end"], format="%Y%m%d"),
        "term_type": "elected",
    }).assign(house="chamber", leg=leg)

    g = pd.read_parquet(folder / "groups.parquet").drop_duplicates("group_id")
    # names end with "(ACRONYM) (19.03.2013" or "(ACRONYM) (19.03.2013-10.07.2017)":
    # drop the dates, then the acronym (which can itself contain parentheses)
    name = g["name"].str.replace(r"\s*\(\d{2}\.\d{2}\.\d{4}.*$", "", regex=True).str.strip()
    name = [n.removesuffix(f"({a})").strip() for n, a in zip(name, g["acronym"])]
    groups = pd.DataFrame({
        "group_id": g["group_id"],
        "acronym": g["acronym"],
        "name": name,
        "start": pd.to_datetime(g["start"], format="%Y%m%d"),
        "end": pd.to_datetime(g["end"], format="%Y%m%d"),
    }).assign(house="chamber", leg=leg)

    gm = pd.read_parquet(folder / "group_memberships.parquet")
    memberships = pd.DataFrame({
        "member_id": gm["member_id"],
        "group_id": gm["group_id"],
        "start": pd.to_datetime(gm["start"], format="%Y%m%d"),
        "end": pd.to_datetime(gm["end"], format="%Y%m%d"),
    }).assign(house="chamber", leg=leg)
    return members, groups, memberships


def senate_members(leg: int, folder: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    m = pd.read_parquet(folder / "members.parquet")
    m["term_start"] = pd.to_datetime(m["term_start"])
    m["term_end"] = pd.to_datetime(m["term_end"])
    # A senator can have two terms in the same legislature (e.g. elected again after
    # opting for another seat): keep one row, from the first start to the last end.
    m = m.sort_values(["member_id", "term_start"]).groupby("member_id", as_index=False).agg(
        first_name=("first_name", "first"), last_name=("last_name", "first"),
        gender=("gender", "first"), birth_date=("birth_date", "first"),
        term_start=("term_start", "min"),
        term_end=("term_end", lambda s: pd.NaT if s.isna().any() else s.max()),
        term_type=("term_type", "first"))
    members = pd.DataFrame({
        "member_id": m["member_id"],
        "person_id": "S" + m["member_id"],
        "first_name": m["first_name"],
        "last_name": m["last_name"],
        "gender": m["gender"],
        "birth_date": pd.to_datetime(m["birth_date"], errors="coerce"),
        "term_start": m["term_start"],
        "term_end": m["term_end"],
        "term_type": m["term_type"].map(lambda t: "elected" if t == "elettivo" else "for_life"),
    }).assign(house="senate", leg=leg)

    gm = pd.read_parquet(folder / "group_memberships.parquet")
    gm["start"] = pd.to_datetime(gm["start"])
    gm["end"] = pd.to_datetime(gm["end"])
    memberships = merge_intervals(gm, ["member_id", "group_id"]).assign(house="senate", leg=leg)

    # Groups keep their id across legislatures and renames (e.g. 56 = PdL, then FI-BP, ...):
    # keep the names in use during this legislature, one row per name period.
    g = pd.read_parquet(folder / "groups.parquet").drop_duplicates()
    g["start"] = pd.to_datetime(g["start"])
    g["end"] = pd.to_datetime(g["end"])
    first, last = memberships["start"].min(), memberships["end"].max()
    if memberships["end"].isna().any():
        last = pd.Timestamp.max
    g = g[(g["start"] <= last) & (g["end"].isna() | (g["end"] >= first))]
    groups = g.assign(house="senate", leg=leg)
    return members, groups, memberships


def build_members() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (members, groups, group_memberships)."""
    parts = [chamber_members(leg, d) for leg, d in legislatures("chamber")]
    parts += [senate_members(leg, d) for leg, d in legislatures("senate")]
    members = pd.concat([p[0] for p in parts], ignore_index=True)[MEMBER_COLUMNS]
    groups = pd.concat([p[1] for p in parts], ignore_index=True)[GROUP_COLUMNS]
    memberships = pd.concat([p[2] for p in parts], ignore_index=True)[MEMBERSHIP_COLUMNS]

    # Party families: groups that are "the same party" across legislatures and houses.
    # A hand-made table (reference/party_families.csv): interpretive choices, documented there.
    families = pd.read_csv(FAMILIES_FILE, dtype=str)[["house", "group_id", "family"]]
    groups = groups.merge(families, on=["house", "group_id"], how="left", validate="m:1")
    unmapped = groups.loc[groups["family"].isna(), ["house", "leg", "group_id", "acronym"]].drop_duplicates(
        ["house", "group_id"])
    if len(unmapped):
        print(f"WARNING: {len(unmapped)} groups have no party family, add them to {FAMILIES_FILE.name}:")
        print(unmapped.to_string(index=False))

    for df in (members, groups, memberships):
        df["house"] = df["house"].astype("category")
    members["gender"] = members["gender"].astype("category")
    members["term_type"] = members["term_type"].astype("category")

    assert not members.duplicated(["house", "leg", "member_id"]).any(), "duplicate members"
    assert memberships.set_index(["house", "leg", "member_id"]).index.isin(
        members.set_index(["house", "leg", "member_id"]).index).all(), "membership of unknown member"
    assert memberships.set_index(["house", "group_id"]).index.isin(
        groups.set_index(["house", "group_id"]).index).all(), "membership of unknown group"
    return (members.sort_values(["house", "leg", "last_name", "first_name"], ignore_index=True),
            groups.sort_values(["house", "leg", "group_id", "start"], ignore_index=True),
            memberships.sort_values(["house", "leg", "member_id", "start"], ignore_index=True))


def build_rollcalls() -> pd.DataFrame:
    parts = [chamber_rollcalls(leg, d) for leg, d in legislatures("chamber")]
    parts += [senate_rollcalls(leg, d) for leg, d in legislatures("senate")]
    df = pd.concat(parts, ignore_index=True)[ROLLCALL_COLUMNS]

    df["approved"] = df["approved"].astype("boolean")  # True / False / <NA>
    for c in ["house", "subject_type", "method"]:
        df[c] = df[c].astype("category")

    # sanity checks: these must hold, otherwise something upstream changed
    assert not df.duplicated(["house", "rollcall_id"]).any(), "duplicate roll calls left"
    assert df["date"].notna().all(), "roll calls without a date"
    return df.sort_values(["house", "date", "rollcall_id"], ignore_index=True)


CHOICES = ["yes", "no", "abstain",                       # both houses
           "not_voting", "voted_secret",                  # Chamber only
           "present_not_voting", "requester_not_voting",  # Senate only
           "on_leave", "absent"]                          # Senate only ("absent" added by us)


def group_on_date(votes: pd.DataFrame, memberships: pd.DataFrame) -> pd.Series:
    """Group of each (member_id, date) row, from the group memberships.

    The Senate does not store the group on the vote. The Chamber does, but often with ids of
    old group names that are missing from the groups table, no id for the Mixed group, or
    placeholders (gr0, gr9999): checked against the memberships, the unknown ids map 100% to
    one group, so we use the memberships for both houses.
    Computed on the distinct (member, date) pairs, a few thousand, not on millions of votes.
    """
    pairs = votes[["member_id", "date"]].drop_duplicates()
    x = pairs.merge(memberships[["member_id", "group_id", "start", "end"]], on="member_id")
    current = x[(x["start"] <= x["date"]) & (x["end"].isna() | (x["end"] >= x["date"]))]
    # on the day of a switch both groups match: take the one that starts that day
    current = current.sort_values("start").drop_duplicates(["member_id", "date"], keep="last")
    # New members often vote on their first day or two, before their group membership starts:
    # use the group they join within the following week.
    soon = x[(x["start"] > x["date"]) & (x["start"] <= x["date"] + pd.Timedelta(days=7))]
    soon = soon.sort_values("start").drop_duplicates(["member_id", "date"], keep="first")
    found = pd.concat([current, soon]).drop_duplicates(["member_id", "date"], keep="first")
    key = pd.MultiIndex.from_frame(votes[["member_id", "date"]])
    return pd.Series(found.set_index(["member_id", "date"])["group_id"].reindex(key).values, index=votes.index)


def keep_if_closer_to_totals(identified: pd.DataFrame, unidentified: pd.DataFrame,
                             rollcalls: pd.DataFrame) -> pd.DataFrame:
    """Keep the unidentified-deputy rows of a roll call only if they bring our yes/no/abstain
    counts closer to the official totals.

    Their meaning changes over time: in 2020-22 they are real votes missing from the named
    ones (without them 904 of 1,015 roll calls disagree with the totals, with them 113);
    in 2013-14 and 2024 they duplicate named votes (with them 1,371 of 3,966 disagree,
    without them 3). The official totals decide, roll call by roll call.
    """
    def counts(df):
        c = df.groupby("rollcall_id")["choice"].value_counts().unstack(fill_value=0)
        return c.reindex(columns=["yes", "no", "abstain"], fill_value=0)

    official = rollcalls.set_index("rollcall_id")[["yes", "no", "abstain"]].astype(float)
    ids = unidentified["rollcall_id"].unique()
    named = counts(identified[identified["rollcall_id"].isin(ids)]).reindex(ids, fill_value=0)
    extra = counts(unidentified).reindex(ids, fill_value=0)
    target = official.reindex(ids)
    error_without = (named - target).abs().sum(axis=1)
    error_with = (named + extra - target).abs().sum(axis=1)
    keep = error_with[error_with < error_without].index
    return unidentified[unidentified["rollcall_id"].isin(keep)]


def clean_votes(house: str, leg: int, folder: Path, rollcalls: pd.DataFrame,
                members: pd.DataFrame, memberships: pd.DataFrame) -> pd.DataFrame:
    files = sorted((folder / "votes").glob("*.parquet")) + sorted((folder / "appello").glob("votes.parquet"))
    columns = ["rollcall_id", "member_id", "choice"] + (["group_id"] if house == "chamber" else [])
    v = pd.concat([pd.read_parquet(f, columns=columns) for f in files], ignore_index=True)
    v["choice"] = v["choice"].astype(str)
    rc = rollcalls[(rollcalls["house"] == house) & (rollcalls["leg"] == leg)]
    unidentified = pd.DataFrame()

    if house == "chamber":
        # "d0_<leg>" stands for unidentified deputies: real votes, counted in the official
        # totals (dropping them makes 9% of the 18th-legislature roll calls disagree with the
        # totals instead of 1%), but with no person behind them and sometimes two rows for the
        # same roll call. We keep them, set apart, with the group recorded on the vote.
        is_d0 = v["member_id"].str.startswith("d0_")
        unidentified = v[is_d0].drop_duplicates(["rollcall_id", "group_id", "choice"])
        v = v[~is_d0].drop(columns="group_id")
    else:
        # The Senate lists only senators who were present or on leave. Add an explicit
        # "absent" row for every other senator in office on that day, so that both houses
        # have one row per member and roll call (the Chamber's not_voting includes absences).
        # Only for roll calls whose votes we have.
        voted = rc[rc["rollcall_id"].isin(v["rollcall_id"])][["rollcall_id", "date"]]
        m = members[(members["house"] == house) & (members["leg"] == leg)]
        in_office = voted.merge(m[["member_id", "term_start", "term_end"]], how="cross")
        in_office = in_office[(in_office["term_start"] <= in_office["date"])
                              & (in_office["term_end"].isna() | (in_office["term_end"] >= in_office["date"]))]
        listed = pd.MultiIndex.from_frame(v[["rollcall_id", "member_id"]])
        missing = ~pd.MultiIndex.from_frame(in_office[["rollcall_id", "member_id"]]).isin(listed)
        absent = in_office.loc[missing, ["rollcall_id", "member_id"]].assign(choice="absent")
        v = pd.concat([v, absent], ignore_index=True)

    assert not v.duplicated(["rollcall_id", "member_id"]).any(), f"{house} {leg}: member voting twice"
    v = v.merge(rc[["rollcall_id", "date"]], on="rollcall_id", how="inner", validate="m:1")
    ms = memberships[(memberships["house"] == house) & (memberships["leg"] == leg)]
    v["group_id"] = group_on_date(v, ms)
    if len(unidentified):
        unidentified = keep_if_closer_to_totals(v, unidentified, rc)
        known_groups = set(ms["group_id"])
        unidentified = unidentified.merge(rc[["rollcall_id", "date"]], on="rollcall_id")
        unidentified["group_id"] = unidentified["group_id"].where(unidentified["group_id"].isin(known_groups))
        v = pd.concat([v, unidentified], ignore_index=True)
    v["choice"] = pd.Categorical(v["choice"], categories=CHOICES)
    assert v["choice"].notna().all(), "unknown vote label"
    for c in ["rollcall_id", "member_id", "group_id"]:
        v[c] = v[c].astype("category")
    return v[["rollcall_id", "date", "member_id", "group_id", "choice"]].sort_values(
        ["date", "rollcall_id", "member_id"], ignore_index=True)


def add_vote_checks(rollcalls: pd.DataFrame, counts: pd.DataFrame) -> pd.DataFrame:
    """Add to each roll call whether we have individual votes and whether they add up to the
    official totals (yes and no). Secret ballots have no individual choices: left empty."""
    df = rollcalls.merge(counts, on=["house", "rollcall_id"], how="left")
    df["has_votes"] = df["yes_counted"].notna()
    match = (df["yes"] == df["yes_counted"]) & (df["no"] == df["no_counted"])
    df["totals_match"] = match.where(df["has_votes"] & ~df["is_secret"]).astype("boolean")
    return df.drop(columns=["yes_counted", "no_counted"])


def build_votes(rollcalls, members, memberships) -> pd.DataFrame:
    """Write data/clean/votes/house=<house>/leg=<leg>/votes.parquet and return per-roll-call
    counts of yes and no. One file per house and legislature keeps memory low; pandas reads
    the whole folder back as one table, with house and leg as columns."""
    out = CLEAN / "votes"
    if out.exists():
        shutil.rmtree(out)
    counts = []
    for house in ["chamber", "senate"]:
        for leg, folder in legislatures(house):
            if not (folder / "votes").exists():
                continue
            v = clean_votes(house, leg, folder, rollcalls, members, memberships)
            path = out / f"house={house}" / f"leg={leg}" / "votes.parquet"
            path.parent.mkdir(parents=True)
            v.to_parquet(path, index=False)
            no_group = v["group_id"].isna() & (v["choice"] != "absent")
            print(f"votes {house} {leg}: {len(v):,} rows, {no_group.sum():,} without group -> {path.relative_to(ROOT)}")
            c = v.groupby("rollcall_id", observed=True)["choice"].agg(
                yes_counted=lambda s: (s == "yes").sum(), no_counted=lambda s: (s == "no").sum())
            counts.append(c.reset_index().assign(house=house))
    return pd.concat(counts, ignore_index=True)


def build_governments() -> pd.DataFrame:
    """Governments since 1996 (start of the Senate data) with start and end dates."""
    g = pd.read_parquet(RAW / "chamber" / "governments.parquet").drop_duplicates("government_id")
    out = pd.DataFrame({
        "government_id": g["government_id"],
        # "II Governo Conte (04.09.2019 - 12.02.2021)" -> "II Governo Conte"
        "name": g["title"].str.replace(r"\s*\(.*\)\s*$", "", regex=True).str.strip(),
        "start": pd.to_datetime(g["start"], format="%Y%m%d", errors="coerce"),
        "end": pd.to_datetime(g["end"], format="%Y%m%d", errors="coerce"),
    })
    out = out[out["start"] >= "1996-01-01"].sort_values("start", ignore_index=True)
    assert out["start"].is_monotonic_increasing and out["end"].iloc[:-1].notna().all()
    return out


def government_on(dates: pd.Series, governments: pd.DataFrame) -> pd.Series:
    """Government in office on each date (the one that started most recently)."""
    idx = governments["start"].searchsorted(dates, side="right") - 1
    ids = governments["government_id"].to_numpy()
    return pd.Series([ids[i] if i >= 0 else None for i in idx], index=dates.index)


def build_confidence_support(rollcalls: pd.DataFrame, governments: pd.DataFrame) -> pd.DataFrame:
    """How each party family voted on each confidence vote: the basis for telling majority
    from opposition, measured from the votes instead of written by hand.

    One row per (house, confidence roll call, family) with the counts of yes / no / abstain
    among members who cast a vote, and `supports` = more than half of them voted yes.
    """
    families = pd.read_csv(FAMILIES_FILE, dtype=str)[["house", "group_id", "family"]]
    conf = rollcalls[rollcalls["is_confidence"] & rollcalls["has_votes"]][["house", "leg", "rollcall_id", "date"]]
    rejection = set(rollcalls.loc[rollcalls["confidence_on_rejection"], "rollcall_id"])
    v = pd.read_parquet(CLEAN / "votes", columns=["house", "rollcall_id", "group_id", "choice"],
                        filters=[("rollcall_id", "in", conf["rollcall_id"].tolist())])
    v = v[v["choice"].isin(["yes", "no", "abstain"])].astype({"house": str, "rollcall_id": str, "group_id": str})
    v = v.merge(families, on=["house", "group_id"], how="left")
    # confidence on rejecting a text: a no is a vote for the government, so swap yes and no
    flip = v["rollcall_id"].isin(rejection)
    v.loc[flip, "choice"] = v.loc[flip, "choice"].map({"yes": "no", "no": "yes", "abstain": "abstain"})
    counts = (v.groupby(["house", "rollcall_id", "family", "choice"], observed=True).size()
               .unstack(fill_value=0).reindex(columns=["yes", "no", "abstain"], fill_value=0).reset_index())
    counts["supports"] = counts["yes"] > (counts["no"] + counts["abstain"])
    out = conf.astype({"house": str}).merge(counts, on=["house", "rollcall_id"])
    out["government_id"] = government_on(out["date"], governments)
    return out.sort_values(["date", "house", "family"], ignore_index=True)


def main() -> None:
    CLEAN.mkdir(parents=True, exist_ok=True)
    rollcalls = build_rollcalls()
    bills, rollcall_bills, bill_topics = build_bills()
    bill_committees = build_bill_committees(bills)
    # every link must point to a roll call we have
    known = rollcalls.set_index(["house", "rollcall_id"]).index
    assert rollcall_bills.set_index(["house", "rollcall_id"]).index.isin(known).all()

    members, groups, group_memberships = build_members()
    counts = build_votes(rollcalls, members, group_memberships)
    rollcalls = add_vote_checks(rollcalls, counts)
    governments = build_governments()
    confidence_support = build_confidence_support(rollcalls, governments)

    tables = {"rollcalls": rollcalls, "bills": bills,
              "rollcall_bills": rollcall_bills, "bill_topics": bill_topics, "bill_committees": bill_committees,
              "members": members, "groups": groups, "group_memberships": group_memberships,
              "governments": governments, "confidence_support": confidence_support}
    for name, df in tables.items():
        df.to_parquet(CLEAN / f"{name}.parquet", index=False)
        print(f"{name}: {len(df):,} rows -> data/clean/{name}.parquet")


if __name__ == "__main__":
    main()
