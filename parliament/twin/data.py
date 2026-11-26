"""The motion votes the digital Parliament must predict: one row per motion and party family.

Usage (after parliament.clean, parliament.motions and parliament.analysis.agreement / issues):
    python -m parliament.twin.data

Writes data/twin/motion_votes.parquet:
    house, leg, date, government, rollcall_id, motion_id, kind (motion / resolution), title,
    approved, issue, direction (main issue of reference/motion_issues.csv, direction or none),
    sponsor_family (first signer's family on the day; "mixed" for the mixed group),
    sponsor_majority (whether that family supported the government then),
    family, family_majority, position (yes / no / abstain), cohesion, voters

Only votes on a whole motion or resolution, not secret, where the family cast at least one vote.
A motion voted whole more than once (rare) keeps its first such vote. The tiny group of M5S
splinters is left out. Families come from data/analysis/family_positions.parquet: the position
is the one most of the family's voters took.

Majority and opposition come from the confidence votes: a family is in the majority on a date
when it supported the last confidence vote before it, in that house (as in the issue analysis).
"""

import logging

import pandas as pd

from parliament.analysis.issues import CLEAN, OUT as ANALYSIS, REFERENCE, majority_on, motion_sponsors

log = logging.getLogger("twin.data")

OUT = CLEAN.parent / "twin"
VOTES = OUT / "motion_votes.parquet"


def build() -> pd.DataFrame:
    rollcalls = pd.read_parquet(CLEAN / "rollcalls.parquet").astype({"house": str})
    links = pd.read_parquet(CLEAN / "rollcall_motions.parquet").astype({"house": str})
    motions = pd.read_parquet(CLEAN / "motions.parquet").astype({"house": str})
    positions = pd.read_parquet(ANALYSIS / "family_positions.parquet").astype({"house": str})
    support = pd.read_parquet(CLEAN / "confidence_support.parquet").astype({"house": str})

    rc = rollcalls.loc[~rollcalls["is_secret"].fillna(False).astype(bool),
                       ["house", "rollcall_id", "date", "approved"]]
    whole = (links[links["part"] == "whole"].merge(rc, on=["house", "rollcall_id"])
             .merge(motions[["house", "leg", "motion_id", "kind", "title"]], on=["house", "motion_id"])
             .sort_values(["date", "rollcall_id"]).drop_duplicates(["house", "motion_id"]))

    labels = pd.read_csv(REFERENCE / "motion_issues.csv", dtype=str, keep_default_na=False)
    labels = labels.assign(issue=labels["issues"].str.split(";").str[0],
                           direction=labels["directions"].str.split(";").str[0])
    whole = whole.merge(labels[["house", "motion_id", "issue", "direction"]], on=["house", "motion_id"], how="left")

    sponsors = motion_sponsors(motions).rename(columns={"doc_id": "motion_id"})
    whole = whole.merge(sponsors[["house", "motion_id", "sponsor_family"]], on=["house", "motion_id"], how="left")
    whole["sponsor_majority"] = majority_on(whole, "sponsor_family", support)

    df = whole.merge(positions[["house", "rollcall_id", "family", "position", "cohesion", "voters", "government"]],
                     on=["house", "rollcall_id"])
    df = df[(df["family"] != "m5s_splinters") & df["position"].isin(["yes", "no", "abstain"])]
    df["family_majority"] = majority_on(df, "family", support)
    cols = ["house", "leg", "date", "government", "rollcall_id", "motion_id", "kind", "title", "approved",
            "issue", "direction", "sponsor_family", "sponsor_majority", "family", "family_majority",
            "position", "cohesion", "voters"]
    return df[cols].sort_values(["date", "rollcall_id", "family"]).reset_index(drop=True)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    OUT.mkdir(parents=True, exist_ok=True)
    df = build()
    df.to_parquet(VOTES, index=False)
    m = df.drop_duplicates(["house", "motion_id"])
    log.info("%d votes of %d families on %d motions (%s); sponsor family known for %.0f%%, majority known for %.0f%%",
             len(df), df["family"].nunique(), len(m), m["house"].value_counts().to_dict(),
             100 * m["sponsor_family"].notna().mean(), 100 * df["family_majority"].notna().mean())
    log.info("positions: %s", df["position"].value_counts().to_dict())


if __name__ == "__main__":
    main()
