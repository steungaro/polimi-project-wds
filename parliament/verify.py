"""Check that the downloaded data is complete and consistent.

Usage:
    python -m parliament.verify

For each chamber and legislature it prints: number of roll calls, how many have individual
votes, vote rows, duplicates, and how often the official yes/no totals differ from the
individual votes we counted.
"""

from pathlib import Path

import pandas as pd

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"


def read_votes(folder: Path) -> pd.DataFrame:
    files = sorted(folder.glob("*.parquet"))
    if not files:
        return pd.DataFrame(columns=["rollcall_id", "member_id", "choice"])
    return pd.concat((pd.read_parquet(f) for f in files), ignore_index=True)


def check(house: str, leg_dir: Path) -> dict:
    rollcalls = pd.read_parquet(leg_dir / "rollcalls.parquet").drop_duplicates("rollcall_id")
    votes = read_votes(leg_dir / "votes")
    counts = votes.pivot_table(index="rollcall_id", columns="choice", aggfunc="size", fill_value=0, observed=True)

    # compare with official totals, only on roll calls that have individual votes;
    # secret ballots are excluded: official totals exist but individual choices do not
    if "voted_secret" in counts:
        counts = counts[counts["voted_secret"] == 0]
    totals = rollcalls.set_index("rollcall_id")[["yes", "no"]].apply(pd.to_numeric, errors="coerce")
    counts = counts.rename(columns={"yes": "yes_counted", "no": "no_counted"})
    totals = totals.join(counts[["yes_counted", "no_counted"]], how="inner")
    yes_diff = (totals["yes"] != totals["yes_counted"]).mean() if len(totals) else float("nan")
    no_diff = (totals["no"] != totals["no_counted"]).mean() if len(totals) else float("nan")

    return {
        "house": house,
        "leg": leg_dir.name.removeprefix("leg"),
        "rollcalls": len(rollcalls),
        "with_votes": votes["rollcall_id"].nunique(),
        "vote_files": len(list((leg_dir / "votes").glob("*.parquet"))),
        "vote_rows": len(votes),
        "dup_rows": int(votes.duplicated().sum()),
        # same member twice in the same roll call (e.g. contradictory choices)
        "dup_member": int(votes.duplicated(subset=["rollcall_id", "member_id"]).sum()),
        "% yes differ": round(100 * yes_diff, 2),
        "% no differ": round(100 * no_diff, 2),
    }


def main() -> None:
    rows = []
    for house in ["chamber", "senate"]:
        for leg_dir in sorted((RAW / house).glob("leg*")):
            if (leg_dir / "rollcalls.parquet").exists():
                rows.append(check(house, leg_dir))
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
