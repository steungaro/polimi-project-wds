"""The simulator's final prediction: Decision 1's answers weighed with the statistics, from the past only.

Usage (after parliament.twin.records, and parliament.twin.evaluate on a sample):
    python -m parliament.twin.stack

Two stages, both trained year by year on the years before (they never see the year they predict):
1. "records": the statistical predictor of parliament.twin.combined (gradient-boosted trees on all
   the 18,701 votes) with the families' records on the day of the vote (parliament.twin.records):
   agreement with the sponsor, votes with the majority's line, the majority's thermometer...;
2. "stacked": on the motions Decision 1 was run on, a logistic regression on Decision 1's
   probabilities and those of stage 1. It learns where Decision 1 errs (it abstains too often and
   misses the opposition's abstentions) and where the records know better.

Three scenarios, by what is known about the motion:
- blind: its text only (no sponsor, no government opinion): an invented text;
- future: its text and its sponsor, as for a motion not yet voted;
- debate: also the government's opinion given in the house before the vote.
Writes data/twin/stack.parquet (the predictions) and data/twin/eval/stack_report.csv.
"""

import json
import logging

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from parliament.twin.baselines import POSITIONS, PREDICTIONS
from parliament.twin.combined import FIRST_YEAR, features
from parliament.twin.data import OUT
from parliament.twin.evaluate import EVAL, RECENT
from parliament.twin.opinion import OPINIONS
from parliament.twin.records import RECORDS

log = logging.getLogger("twin.stack")

STACK = OUT / "stack.parquet"
RECORD_COLS = ["with_line", "month_split", "month_dissent", "month_defeats", "month_departures",
               "month_n_alarms", "drift", "left_90", "government_days"]
SPONSOR_RECORD_COLS = ["agree_sponsor", "agree_sponsor_recent"]
# scenario: (Decision 1 variants, records with the sponsor, the government's opinion)
SCENARIOS = {"blind": (["decision_no_sponsor", "decision_context"], False, False),
             "future": (["decision_sponsor", "decision_context_sponsor"], True, False),
             "debate": (["decision_opinion", "decision_context_opinion"], False, True)}
OPINION_KINDS = ["favourable", "reworded", "against", "mixed", "house", "none"]
SURE = [0.6, 0.8, 0.9]  # the report gives how right the predictions at least this sure are


def records_predictor(df: pd.DataFrame, sponsor: bool) -> pd.DataFrame:
    """Stage 1: probabilities of each position, year by year."""
    x = features(df, sponsor).join(df[RECORD_COLS + (SPONSOR_RECORD_COLS if sponsor else [])])
    year = df["date"].dt.year
    proba = pd.DataFrame(index=df.index, columns=POSITIONS, dtype=float)
    for y in range(FIRST_YEAR, int(year.max()) + 1):
        train, test = year < y, year == y
        if test.any():
            m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0)
            m.fit(x[train], df.loc[train, "position"])
            p = pd.DataFrame(m.predict_proba(x[test]), index=x.index[test], columns=m.classes_)
            proba.loc[test] = p.reindex(columns=POSITIONS, fill_value=0.0).to_numpy()
    return proba


def decision_answers(variant: str) -> pd.DataFrame:
    """Decision 1's probabilities for one variant, one row per vote."""
    rows = []
    for f in EVAL.glob(f"*.{variant}.json"):
        r = json.loads(f.read_text())
        if r["error"]:
            continue
        for fam, v in r["votes"].items():
            rows.append({"motion_id": r["motion_id"], "family": fam,
                         **{f"{variant}_{p}": v["probabilities"].get(p, 0.0) for p in POSITIONS}})
    return pd.DataFrame(rows)


def stacked(df: pd.DataFrame, variants: list[str], sponsor: bool, opinion: bool) -> tuple[pd.Series, pd.Series]:
    """Stage 2 on the votes with every variant's answer: year by year, trained on earlier years.
    The predicted position and its probability (how sure the prediction is)."""
    stage1 = "records_sponsor" if sponsor else "records"
    cols = [f"{v}_{p}" for v in variants for p in POSITIONS] + [f"{stage1}_{p}" for p in POSITIONS]
    x = df[cols].copy()
    x["majority"] = df["family_majority"].astype(float)
    if opinion:
        for k in OPINION_KINDS:
            x[f"opinion_{k}"] = (df["opinion"] == k).astype(float)
    year = df["date"].dt.year
    pred = pd.Series(index=df.index, dtype=object)
    sure = pd.Series(index=df.index, dtype=float)
    for y in sorted(year.unique()):
        train, test = year < y, year == y
        if train.sum() < 200 or df.loc[train, "position"].nunique() < 3:
            continue
        m = LogisticRegression(max_iter=4000).fit(x[train], df.loc[train, "position"])
        p = pd.DataFrame(m.predict_proba(x[test]), index=x.index[test], columns=m.classes_)
        pred[test], sure[test] = p.idxmax(axis=1), p.max(axis=1)
    return pred, sure


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    base = pd.read_parquet(PREDICTIONS).merge(pd.read_parquet(RECORDS), on=["motion_id", "family"])
    for name, sponsor in (("records", False), ("records_sponsor", True)):
        log.info("stage 1: %s", name)
        proba = records_predictor(base, sponsor)
        for p in POSITIONS:
            base[f"{name}_{p}"] = proba[p]
        base[name] = proba.dropna().idxmax(axis=1).reindex(base.index)  # the first year is not predicted
    base = base[base["date"].dt.year >= FIRST_YEAR]
    combined = pd.read_parquet(OUT / "combined.parquet")[["motion_id", "family", "combined", "combined_sponsor"]]
    base = base.merge(combined, on=["motion_id", "family"])
    if OPINIONS.exists():
        base["opinion"] = base["motion_id"].map(pd.read_parquet(OPINIONS).set_index("motion_id")["opinion"])

    rows = []
    stage1 = {"all votes": base}
    for label, sub in stage1.items():
        rows.append({"stage": "1, all votes", "scenario": "blind", "votes": len(sub),
                     "before": (sub["combined"] == sub["position"]).mean(),
                     "after": (sub["records"] == sub["position"]).mean()})
        rows.append({"stage": "1, all votes", "scenario": "future", "votes": len(sub),
                     "before": (sub["combined_sponsor"] == sub["position"]).mean(),
                     "after": (sub["records_sponsor"] == sub["position"]).mean()})
    out = base[["motion_id", "family", "records", "records_sponsor"]].copy()
    for scenario, (variants, sponsor, opinion) in SCENARIOS.items():
        df = base
        for v in variants:
            answers = decision_answers(v)
            if answers.empty:
                log.warning("%s: no answers of %s yet", scenario, v)
                break
            df = df.merge(answers, on=["motion_id", "family"])
        else:
            df = df.reset_index(drop=True)
            pred, sure = stacked(df, variants, sponsor, opinion)
            ok = pred.notna()
            first = variants[0]
            alone = df[[f"{first}_{p}" for p in POSITIONS]].idxmax(axis=1).str.removeprefix(f"{first}_")
            majority = df["family_majority"].fillna(False).astype(bool)
            subsets = [("all", ok), (f"{RECENT} on", ok & (df["date"].dt.year >= RECENT)),
                       ("majority families", ok & majority), ("opposition families", ok & ~majority)]
            subsets += [(f"sure at least {t:.0%}", ok & (sure >= t)) for t in SURE]
            for label, sub in subsets:
                rows.append({"stage": f"2, sample ({label})", "scenario": scenario, "votes": int(sub.sum()),
                             "share of votes": round(sub.sum() / ok.sum(), 3),
                             "before": (alone[sub] == df.loc[sub, "position"]).mean(),
                             "after": (pred[sub] == df.loc[sub, "position"]).mean()})
            out = out.merge(df[["motion_id", "family"]].assign(**{f"stacked_{scenario}": pred.to_numpy(),
                                                                   f"sure_{scenario}": sure.to_numpy()}),
                            on=["motion_id", "family"], how="left")
    out.to_parquet(STACK, index=False)
    rep = pd.DataFrame(rows).round(3)
    rep.to_csv(EVAL / "stack_report.csv", index=False)
    pd.set_option("display.width", 200)
    print("before: stage 1 = the combined predictor, stage 2 = Decision 1 alone (first variant); after: this module")
    print(rep.to_string(index=False))


if __name__ == "__main__":
    main()
