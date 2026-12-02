"""A statistical predictor that learns, from earlier votes only, how to weigh the simple ones.

Usage (after parliament.twin.baselines):
    python -m parliament.twin.combined

Features of each vote: the family, its role (majority or opposition), the house, the kind of
text (motion, resolution, order of the day), and the shares behind the simple predictors (the
family's past positions on the same issue, on the closest motions in meaning). The variant
"with sponsor" adds the sponsor's relation to the family and the family's past positions towards
sponsors in that relation.

It is trained year by year: the votes of each year from 2014 on are predicted by a model trained
on all the votes before 1 January of that year (gradient-boosted trees). So it never sees the
future, like the simple predictors. Writes data/twin/combined.parquet (the votes of 2014 on, with
the simple and combined predictions) and prints the accuracy on those votes.
"""

import logging

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from parliament.twin.baselines import POSITIONS, PREDICTIONS
from parliament.twin.data import OUT

log = logging.getLogger("twin.combined")

COMBINED = OUT / "combined.parquet"
SHARES = [f"{n}_{p}" for n in ("issue", "similar") for p in POSITIONS]
SPONSOR_SHARES = [f"{n}_{p}" for n in ("similar_side", "role") for p in POSITIONS]
FIRST_YEAR = 2014


def features(df: pd.DataFrame, sponsor: bool) -> pd.DataFrame:
    x = pd.DataFrame(index=df.index)
    x["majority"] = df["family_majority"].astype(float)
    x["senate"] = (df["house"] == "senate").astype(float)
    for k in ("motion", "resolution", "order_of_the_day"):
        x[f"kind_{k}"] = (df["kind"] == k).astype(float)
    for f in sorted(df["family"].unique()):
        x[f"family_{f}"] = (df["family"] == f).astype(float)
    x[SHARES] = df[SHARES]
    if sponsor:
        for r in ("own", "same side", "other side", "unknown"):
            x[f"rel_{r}"] = (df["relation"] == r).astype(float)
        x[SPONSOR_SHARES] = df[SPONSOR_SHARES]
    return x


def predict(df: pd.DataFrame, sponsor: bool) -> tuple[pd.Series, pd.DataFrame]:
    """Year by year, trained on the years before: the predicted position and its probabilities."""
    x = features(df, sponsor)
    year = df["date"].dt.year
    pred = pd.Series(index=df.index, dtype=object)
    proba = pd.DataFrame(index=df.index, columns=POSITIONS, dtype=float)
    for y in range(FIRST_YEAR, int(year.max()) + 1):
        train, test = year < y, year == y
        if not test.any():
            continue
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0)
        m.fit(x[train], df.loc[train, "position"])
        p = pd.DataFrame(m.predict_proba(x[test]), index=x.index[test], columns=m.classes_)
        proba.loc[test] = p.reindex(columns=POSITIONS, fill_value=0.0).to_numpy()
        pred[test] = p.idxmax(axis=1)
    return pred, proba


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    df = pd.read_parquet(PREDICTIONS)
    for name, sponsor in (("combined", False), ("combined_sponsor", True)):
        pred, proba = predict(df, sponsor)
        df[name] = pred
        for p in POSITIONS:
            df[f"{name}_{p}"] = proba[p]
    df = df[df["date"].dt.year >= FIRST_YEAR].reset_index(drop=True)
    df.to_parquet(COMBINED, index=False)
    names = ["always_yes", "side", "issue", "similar", "similar_side", "combined", "combined_sponsor"]
    rows = []
    for label, sub in [("all", df)] + [(f"relation: {k}", g) for k, g in df.groupby("relation")] + \
                      [(f"legislature {k}", g) for k, g in df.groupby("leg")]:
        rows.append({"subset": label, "votes": len(sub),
                     **{n: round(float((sub[n] == sub["position"]).mean()), 3) for n in names}})
    pd.set_option("display.width", 220)
    print(f"votes from {FIRST_YEAR} on, each year predicted from the years before")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
