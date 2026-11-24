"""Concrete issues of every roll call, from bills and motions together, and party positions on them.

Usage (after parliament.clean, parliament.motions and parliament.analysis.agreement):
    python -m parliament.analysis.issues

Reads reference/bill_issues.csv, reference/motion_issues.csv, data/clean/ and
data/analysis/family_positions.parquet. Writes to data/analysis/:

    rollcall_issues.parquet   one row per roll call and issue
        house, leg, rollcall_id, date, source (bill / motion), doc_id, kind, issue, rank,
        direction, carries_direction, headline, sponsor_family, sponsor_majority, summary
    issue_positions.parquet   one row per roll call, issue and family, only where the direction
                              counts: the family's position and whether it is on the pro side
        ... family, position, family_majority, pro_side, sponsor_side (own / other / unknown),
        weight, contested

`rank` is the place of the issue in the label (1 = main issue). `headline` marks the directions
used for the main results: the main issue of every document, plus every issue of a resolution.
Resolutions close a debate on government communications (European Councils, DEF, missions) and
cover several subjects by nature: each issue labelled there is an explicit commitment (e.g. a
ceasefire in Gaza in a European Council resolution). In motions and bills a second or third issue
is often a side detail (school fees as taxation, gambling as local autonomy) while the vote is
about the main one, so those directions are kept only for a sensitivity check (`headline` False).

`weight` makes each document count once per family and issue: 1 / the number of roll calls on
that document where the family voted yes or no. Without it a motion voted in ten parts would
weigh ten times a motion voted once. Shares of the pro side are weighted means. When several bills
share one final vote (bills absorbed into one law), that vote is counted once, under the first bill.

`contested` marks the documents that split the families: on a document and issue, at least one
family is mostly on the pro side (weighted share >= 0.5) and another mostly on the other side.
A document every family voted the same way (e.g. a new offence everyone approved) says nothing
about where the parties differ, and it can flatten an issue's shares; the explorer can hide them.

Which roll calls carry the direction of their document:
- motions and resolutions: the vote on the whole document or on some of its commitments (not
  the premise alone, not amendments);
- bills: the final vote only. Articles, amendments and orders of the day on a bill get its
  issues but not its direction, since they can go either way;
- motion directions with basis = knowledge are never used: for many Senate resolutions they were
  inferred from the group that tabled them, so using them to measure that group would be circular.
  Bill directions with basis = knowledge are kept: there the knowledge is about what the law does
  (checked against the official pages, see docs/analysis.md).

Camps: "own" means the sponsor sits on the same side of the majority line as the voting family
(two opposition parties are in the same camp), "other" the opposite side. Bills have no sponsor
here (`unknown`).

Majority and opposition: a family is in the majority on a date if most of its members voted for
the government at the last confidence vote in that house (data/clean/confidence_support).
The sponsor of a motion is the group of its first signer on the day of the vote: from the PDF in
the Chamber, from the roll-call title in the Senate (surname only, kept when unambiguous).
`sponsor_side` tells whether a family is voting on a document of its own camp (same side of the
majority line as the sponsor) or of the other camp. The majority tends to reject opposition
motions whatever they say, so positions are best read on each camp's documents separately.
"""

import re
import unicodedata
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CLEAN = ROOT / "data" / "clean"
OUT = ROOT / "data" / "analysis"
REFERENCE = ROOT / "reference"
DIRECTIONS = {"pro", "contra"}


def split_labels(labels: pd.DataFrame, drop_knowledge_directions: bool) -> pd.DataFrame:
    """One row per document and issue. With `drop_knowledge_directions`, a pro/contra resting on
    basis = knowledge becomes `unclear`."""
    out = labels.assign(issue=labels["issues"].str.split(";"), direction=labels["directions"].str.split(";"))
    out = out.explode(["issue", "direction"])
    out["rank"] = out.groupby(level=0).cumcount() + 1
    out = out.reset_index(drop=True)
    if drop_knowledge_directions:
        guessed = (out["basis"] == "knowledge") & out["direction"].isin(DIRECTIONS)
        out.loc[guessed, "direction"] = "unclear"
    return out.drop(columns=["issues", "directions"])


def bill_rollcalls(rollcalls: pd.DataFrame) -> pd.DataFrame:
    labels = split_labels(pd.read_csv(REFERENCE / "bill_issues.csv", dtype=str, keep_default_na=False), False)
    links = pd.read_parquet(CLEAN / "rollcall_bills.parquet").astype({"house": str})
    links = links.drop_duplicates(["house", "rollcall_id", "bill_id"])
    rc = rollcalls[["house", "leg", "rollcall_id", "date", "is_final"]]
    df = links.merge(rc, on=["house", "rollcall_id"]).merge(labels, on=["house", "bill_id"])
    df["carries_direction"] = df["is_final"] & df["direction"].isin(DIRECTIONS)
    df["summary"] = df["note"]
    return df.assign(source="bill", kind="bill").rename(columns={"bill_id": "doc_id"})


def normalise(name: str) -> str:
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().upper()
    return re.sub(r"[^A-Z ]", "", name.replace("'", "")).strip()


def group_on(members: pd.DataFrame, memberships: pd.DataFrame, families: pd.Series) -> pd.DataFrame:
    """Group and family of each (house, member_id, date) row of `members`, from the memberships."""
    m = members.merge(memberships, on=["house", "member_id"], how="left")
    m = m[(m["start"] <= m["date"]) & (m["end"].isna() | (m["date"] < m["end"]))]
    m["family"] = m.set_index(["house", "group_id"]).index.map(families)
    return m.drop_duplicates(["house", "doc_id"])[["house", "doc_id", "member_id", "group_id", "family"]]


def motion_sponsors(motions: pd.DataFrame) -> pd.DataFrame:
    members = pd.read_parquet(CLEAN / "members.parquet").astype({"house": str})
    memberships = pd.read_parquet(CLEAN / "group_memberships.parquet").astype({"house": str})
    groups = pd.read_parquet(CLEAN / "groups.parquet").astype({"house": str})
    families = groups.drop_duplicates(["house", "group_id"]).set_index(["house", "group_id"])["family"]
    members["full"] = (members["last_name"] + " " + members["first_name"]).map(normalise)
    members["last"] = members["last_name"].map(normalise)

    # Chamber: "LAST FIRST" of the first signer, from the PDF
    ch = motions[motions["house"] == "chamber"].dropna(subset=["signer"])
    ch = ch.assign(full=ch["signer"].map(normalise)).merge(
        members.loc[members["house"] == "chamber", ["leg", "full", "member_id"]], on=["leg", "full"])
    # Senate: surname before "e altri" / "ed altri" / "," in the title
    se = motions[motions["house"] == "senate"].copy()
    surname = se["title"].str.extract(
        r"(?:n\.?\s*\d+|\d-\d{5}|G\d+)[^,]*,\s*([A-Z][\w'’ ]+?)\s*(?:,|\be\b|\bed\b|\(|$)")[0]
    # where the text was saved, the first signer of the page ("ROMANI Paolo": surname in capitals)
    from_text = se["signer"].str.extract(r"^((?:[A-Z'’]+\s?)+)(?:\s[A-Z][a-z]|$)")[0].str.strip()
    se["last"] = from_text.fillna(surname).fillna("").map(normalise)
    sen = members[members["house"] == "senate"]
    unique = sen.groupby(["leg", "last"])["member_id"].nunique().loc[lambda s: s == 1].index
    sen = sen.set_index(["leg", "last"]).loc[lambda d: d.index.isin(unique)].reset_index()
    se = se.merge(sen[["leg", "last", "member_id"]].drop_duplicates(), on=["leg", "last"])

    signers = pd.concat([ch, se])[["house", "motion_id", "member_id", "date"]].rename(columns={"motion_id": "doc_id"})
    return group_on(signers, memberships, families).rename(columns={"family": "sponsor_family"})


def motion_rollcalls(rollcalls: pd.DataFrame) -> pd.DataFrame:
    labels = split_labels(pd.read_csv(REFERENCE / "motion_issues.csv", dtype=str, keep_default_na=False), True)
    motions = pd.read_parquet(CLEAN / "motions.parquet").astype({"house": str})
    links = pd.read_parquet(CLEAN / "rollcall_motions.parquet").astype({"house": str})
    rc = rollcalls[["house", "leg", "rollcall_id", "date"]]
    df = (links.merge(rc, on=["house", "rollcall_id"])
          .merge(labels.drop(columns="leg"), on=["house", "motion_id"])
          .merge(motions[["house", "motion_id", "kind"]], on=["house", "motion_id"]))
    df["carries_direction"] = df["part"].isin(["whole", "part"]) & df["direction"].isin(DIRECTIONS)
    sponsors = motion_sponsors(motions)
    df = df.rename(columns={"motion_id": "doc_id"}).merge(sponsors, on=["house", "doc_id"], how="left")
    return df.assign(source="motion")


def majority_on(df: pd.DataFrame, family_col: str, support: pd.DataFrame) -> pd.Series:
    """Whether `family_col` was in the majority on each row's date (last confidence vote before)."""
    s = support[["house", "date", "family", "supports"]].sort_values("date")
    left = df[["house", "date", family_col]].reset_index().rename(columns={family_col: "family"})
    left = left.dropna(subset=["family"]).sort_values("date")
    merged = pd.merge_asof(left, s, on="date", by=["house", "family"], direction="backward")
    return merged.set_index("index")["supports"].reindex(df.index)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rollcalls = pd.read_parquet(CLEAN / "rollcalls.parquet").astype({"house": str})
    support = pd.read_parquet(CLEAN / "confidence_support.parquet").astype({"house": str})
    cols = ["house", "leg", "rollcall_id", "date", "source", "doc_id", "kind", "issue", "rank", "direction",
            "carries_direction", "headline", "basis", "sponsor_family", "summary"]
    issues = pd.concat([bill_rollcalls(rollcalls), motion_rollcalls(rollcalls)], ignore_index=True)
    issues["headline"] = (issues["rank"] == 1) | (issues["kind"] == "resolution")
    issues = issues.reindex(columns=cols)
    issues["sponsor_majority"] = majority_on(issues, "sponsor_family", support)
    issues.to_parquet(OUT / "rollcall_issues.parquet", index=False)

    positions = pd.read_parquet(OUT / "family_positions.parquet").astype({"house": str})
    # several bills absorbed into one law share its final vote: count that vote once per issue
    counted = issues[issues["carries_direction"]].drop_duplicates(["house", "rollcall_id", "issue"])
    pos = counted.merge(positions[["house", "rollcall_id", "family", "position", "government"]],
                        on=["house", "rollcall_id"])
    pos = pos[pos["position"].isin(["yes", "no"])].reset_index(drop=True)
    pos["pro_side"] = (pos["position"] == "yes") == (pos["direction"] == "pro")
    pos["family_majority"] = majority_on(pos, "family", support)
    known = pos["sponsor_majority"].notna() & pos["family_majority"].notna()
    pos["sponsor_side"] = "unknown"
    pos.loc[known, "sponsor_side"] = (pos.loc[known, "sponsor_majority"] == pos.loc[known, "family_majority"]).map(
        {True: "own", False: "other"})
    rows = pos.groupby(["house", "doc_id", "issue", "family"])["rollcall_id"].transform("size")
    pos["weight"] = 1 / rows
    share = (pos.assign(w=pos["pro_side"] * pos["weight"])
             .groupby(["house", "doc_id", "issue", "family"])["w"].sum())
    split = share.groupby(["house", "doc_id", "issue"]).agg(lambda s: (s >= 0.5).any() and (s < 0.5).any())
    pos["contested"] = pos.set_index(["house", "doc_id", "issue"]).index.map(split).astype(bool)
    pos.to_parquet(OUT / "issue_positions.parquet", index=False)

    print(f"rollcall_issues: {len(issues):,} rows ({issues['rollcall_id'].nunique():,} roll calls), "
          f"{issues['carries_direction'].sum():,} carrying a direction")
    print(f"issue_positions: {len(pos):,} rows, {pos['headline'].sum():,} headline, "
          f"{pos['contested'].mean():.0%} on contested documents; sponsor side: {pos['sponsor_side'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
