"""Compare the issue labels (reference/bill_issues.csv) with the blind manual check.

Usage:
    python -m parliament.analysis.validate_issues

The manual answers come from apps/validate.py (reference/validation/user_labels.csv).
The sample has two strata of 60 bills each: bills whose labels carry a pro/contra direction, and
all the others. Agreement is measured on the 47 issues and on their 10 broad areas.
Results are given per stratum and for the whole population, weighting each
stratum by its size.
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
LABELS = ROOT / "reference" / "bill_issues.csv"
ISSUES = ROOT / "reference" / "issues.csv"
ANSWERS = ROOT / "reference" / "validation" / "user_labels.csv"


def compare(labels: pd.DataFrame, answers: pd.DataFrame, areas: dict[str, str]) -> pd.DataFrame:
    df = answers.merge(labels, on=["house", "bill_id"])
    ours = df["issues"].str.split(";")
    df["area_covered"] = [areas[u] in {areas[o] for o in os} for os, u in zip(ours, df["issue"])]
    ours_dir = [dict(zip(i, d.split(";"))) for i, d in zip(ours, df["directions"])]
    df["main_match"] = [o[0] == u for o, u in zip(ours, df["issue"])]
    df["issue_covered"] = [u in o for o, u in zip(ours, df["issue"])]
    df["our_direction"] = [d.get(u) for d, u in zip(ours_dir, df["issue"])]
    df["direction_match"] = df["our_direction"] == df["direction"]
    df["stratum"] = df["directions"].str.contains("pro|contra").map({True: "with_direction", False: "other"})
    return df


def main() -> None:
    labels = pd.read_csv(LABELS, dtype=str, keep_default_na=False)
    answers = pd.read_csv(ANSWERS, dtype=str, keep_default_na=False)
    areas = pd.read_csv(ISSUES, dtype=str).set_index("issue_id")["area"].to_dict()
    df = compare(labels, answers, areas)
    population = labels[~labels["note"].str.contains("copied from the Senate reading")]
    weights = population["directions"].str.contains("pro|contra").map(
        {True: "with_direction", False: "other"}).value_counts(normalize=True)

    metrics = {"main issue identical": "main_match", "your issue among ours": "issue_covered",
               "your area among ours (10 areas)": "area_covered"}
    rows = []
    for name, col in metrics.items():
        by = df.groupby("stratum")[col].mean()
        rows.append((name, *[by.get(s) for s in ["with_direction", "other"]], (by * weights).sum()))
    covered = df[df["issue_covered"]]
    by = covered.groupby("stratum")["direction_match"].mean()
    rows.append(("same direction (when the issue matches)", by.get("with_direction"), by.get("other"),
                 (by * weights).sum()))
    out = pd.DataFrame(rows, columns=["metric", "with_direction", "other", "population (weighted)"])
    print(f"{len(df)} bills checked ({df['stratum'].value_counts().to_dict()})\n")
    print(out.to_string(index=False, float_format=lambda x: f"{x:.0%}"))

    wrong = df[~df["issue_covered"] | (df["issue_covered"] & ~df["direction_match"])]
    print(f"\nDisagreements ({len(wrong)}):")
    for r in wrong.itertuples():
        print(f"- {r.house} {r.bill_id}: you {r.issue}/{r.direction}, labels {r.issues}/{r.directions}"
              + (f"  [{r.comment}]" if r.comment else ""))


if __name__ == "__main__":
    main()
