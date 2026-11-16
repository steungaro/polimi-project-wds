"""How often party families vote the same way, by government and by year.

Usage:
    python -m parliament.analysis.agreement

Reads data/clean/, writes data/analysis/:
    family_positions.parquet  one row per roll call and family: the family's position
    family_agreement.parquet  one row per period and pair of families: share of roll calls
                              on which both took the same position

Method (see docs/analysis.md):
- Roll calls with individual votes, excluding secret ballots and quorum checks.
- A family's position on a roll call is the most common choice (yes / no / abstain) among its
  members who cast one; no position if fewer than MIN_VOTERS members voted or if there is a tie.
- In the Senate up to the 17th legislature an abstention counted as a vote against, so it is
  recorded as "no" there.
- The Mixed group has no common line and is left out.
- A roll call is contested when the families that took a position did not all take the same one.
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CLEAN = ROOT / "data" / "clean"
OUT = ROOT / "data" / "analysis"

MIN_VOTERS = 3  # fewer voting members than this: the family has no position
CAST = ["yes", "no", "abstain"]
EXCLUDED_FAMILIES = {"mixed"}
EXCLUDED_METHODS = {"verifica numero legale"}  # quorum checks express no position
SENATE_ABSTAIN_IS_NO_UNTIL = 17  # last Senate legislature with the old rule


def eligible_rollcalls(rollcalls: pd.DataFrame) -> pd.DataFrame:
    keep = rollcalls["has_votes"] & ~rollcalls["is_secret"] & ~rollcalls["method"].isin(EXCLUDED_METHODS)
    return rollcalls.loc[keep, ["house", "leg", "rollcall_id", "date"]]


def family_positions(house: str, leg: int, rollcall_ids: pd.Index, families: pd.Series) -> pd.DataFrame:
    """Position of each family on each roll call of one legislature."""
    v = pd.read_parquet(CLEAN / "votes" / f"house={house}" / f"leg={leg}" / "votes.parquet",
                        columns=["rollcall_id", "group_id", "choice"])
    v = v[v["rollcall_id"].isin(rollcall_ids) & v["choice"].isin(CAST)]
    v = v.assign(family=v["group_id"].astype(str).map(families), choice=v["choice"].astype(str))
    v = v[v["family"].notna() & ~v["family"].isin(EXCLUDED_FAMILIES)]
    if house == "senate" and leg <= SENATE_ABSTAIN_IS_NO_UNTIL:
        v.loc[v["choice"] == "abstain", "choice"] = "no"

    counts = (v.groupby(["rollcall_id", "family", "choice"], observed=True).size().rename("n")
              .reset_index().sort_values("n", ascending=False))
    total = counts.groupby(["rollcall_id", "family"], observed=True)["n"].transform("sum")
    counts["voters"] = total
    top = counts.drop_duplicates(["rollcall_id", "family"])
    second = counts[counts.duplicated(["rollcall_id", "family"])].drop_duplicates(["rollcall_id", "family"])
    tie = top.merge(second[["rollcall_id", "family", "n"]], on=["rollcall_id", "family"], how="left",
                    suffixes=("", "_second"))
    tie = tie["n"].eq(tie["n_second"]).to_numpy()
    pos = top[(top["voters"] >= MIN_VOTERS).to_numpy() & ~tie]
    pos = pos.rename(columns={"choice": "position", "n": "with_position"})
    pos["cohesion"] = pos["with_position"] / pos["voters"]
    return pos.assign(house=house, leg=leg)[
        ["house", "leg", "rollcall_id", "family", "position", "voters", "cohesion"]]


def government_names(dates: pd.Series, governments: pd.DataFrame) -> pd.Series:
    g = governments.sort_values("start").reset_index(drop=True)
    idx = g["start"].searchsorted(dates, side="right") - 1
    return pd.Series(g["name"].to_numpy()[idx], index=dates.index)


def pair_agreement(positions: pd.DataFrame, period: str) -> pd.DataFrame:
    """Agreement of every pair of families within each value of `period`."""
    keys = ["house", "rollcall_id"]
    p = positions[keys + [period, "family", "position", "contested"]]
    pairs = p.merge(p[keys + ["family", "position"]], on=keys, suffixes=("_a", "_b"))
    pairs = pairs[pairs["family_a"] < pairs["family_b"]]
    pairs["agree"] = pairs["position_a"] == pairs["position_b"]
    group = ["house", period, "family_a", "family_b"]
    out = pairs.groupby(group, observed=True).agg(n_rollcalls=("agree", "size"), agree=("agree", "mean"))
    contested = pairs[pairs["contested"]].groupby(group, observed=True).agg(
        n_contested=("agree", "size"), agree_contested=("agree", "mean"))
    out = out.join(contested).reset_index().rename(columns={period: "period"})
    return out.assign(period_type=period)


def main() -> None:
    rollcalls = pd.read_parquet(CLEAN / "rollcalls.parquet")
    groups = pd.read_parquet(CLEAN / "groups.parquet")
    governments = pd.read_parquet(CLEAN / "governments.parquet")

    eligible = eligible_rollcalls(rollcalls)
    parts = []
    for (house, leg), rc in eligible.groupby(["house", "leg"], observed=True):
        families = groups[groups["house"] == house].drop_duplicates("group_id").set_index("group_id")["family"]
        part = family_positions(house, leg, pd.Index(rc["rollcall_id"]), families)
        print(f"{house} {leg}: {len(rc):,} roll calls, {part['rollcall_id'].nunique():,} with family positions")
        parts.append(part)
    positions = pd.concat(parts, ignore_index=True)
    positions = positions.merge(eligible[["house", "rollcall_id", "date"]], on=["house", "rollcall_id"])
    positions["government"] = government_names(positions["date"], governments)
    positions["year"] = positions["date"].dt.year.astype(str)
    n_positions = positions.groupby(["house", "rollcall_id"])["position"].transform("nunique")
    positions["contested"] = n_positions > 1

    OUT.mkdir(parents=True, exist_ok=True)
    positions.to_parquet(OUT / "family_positions.parquet", index=False)
    agreement = pd.concat([pair_agreement(positions, "government"), pair_agreement(positions, "year")],
                          ignore_index=True)
    agreement.to_parquet(OUT / "family_agreement.parquet", index=False)
    contested_share = positions.drop_duplicates(["house", "rollcall_id"])["contested"].mean()
    print(f"family_positions: {len(positions):,} rows ({contested_share:.0%} of roll calls contested)")
    print(f"family_agreement: {len(agreement):,} rows -> {OUT / 'family_agreement.parquet'}")


if __name__ == "__main__":
    main()
