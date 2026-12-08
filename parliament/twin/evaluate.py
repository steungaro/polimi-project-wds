"""The digital Parliament on real motions with their votes hidden, against the simple predictors.

Usage (after parliament.twin.combined; needs GEMINI_API_KEY in .env; one call per motion, engine
and variant, about 2,500 tokens each):
    python -m parliament.twin.evaluate --n 60 --engines decision      # pick the sample, predict, report
    python -m parliament.twin.evaluate --n 60 --engines gemma decision
    python -m parliament.twin.evaluate --n 300 --variants opinion     # with the government's opinion
    python -m parliament.twin.evaluate --n 60 --dry-run               # only pick the sample and show it
    python -m parliament.twin.evaluate --report

The sample: motions voted whole, from the second year of each legislature on (so that every
family has precedents in its present role), the same number per legislature, drawn at random
with a fixed seed (from 2014 on, the years the combined predictor covers). Each motion is
predicted by each engine without the sponsor (as for an invented text) and with it, and on
request (--variants opinion) without the sponsor but with the government's opinion.
Predictions go to data/twin/eval/<motion_id>.<engine>_<variant>.json, so a run can stop and
resume. The report compares, on the same votes, the engines with the predictors of
parliament.twin.baselines and parliament.twin.combined, and writes data/twin/eval/report.csv.
For Decision the prediction is each family's own most likely answer; it also gives "block", the
vote with the majority families following its answer on the majority as a block.
"""

import argparse
import json
import logging
import re
import time

import pandas as pd

from parliament.twin.combined import COMBINED as PREDICTIONS
from parliament.twin.data import OUT
from parliament.twin.opinion import OPINIONS
from parliament.twin.twin import Twin

log = logging.getLogger("twin.evaluate")

EVAL = OUT / "eval"
# variant: (with the sponsor, with the government's opinion of parliament.twin.opinion, with the
# families' records and the day's other motions: Twin.build(context=True))
VARIANTS = {"no_sponsor": (False, False, False), "sponsor": (True, False, False), "opinion": (False, True, False),
            "context": (False, False, True), "context_opinion": (False, True, True),
            "context_sponsor": (True, False, True), "no_precedents": (False, False, False)}
WITHOUT_PRECEDENTS = {"no_precedents"}  # the text only, no earlier motions: what the retrieval adds
ENGINES = ["gemma", "decision"]
RECENT = 2025  # from this year on, motions probably after the models' training data
OVERLOADED = re.compile(r"\b(503|429|500|502|504)\b|high demand|overloaded|RESOURCE_EXHAUSTED", re.I)


def sample(n: int, seed: int = 0) -> list[str]:
    df = pd.read_parquet(PREDICTIONS)
    m = df.drop_duplicates("motion_id")
    start = m.groupby("leg")["date"].transform("min") + pd.Timedelta(days=365)
    m = m[m["date"] >= start]
    per_leg = max(1, n // m["leg"].nunique())
    picked = m.groupby("leg", group_keys=False).apply(lambda g: g.sample(min(per_leg, len(g)), random_state=seed))
    return picked.sort_values("date")["motion_id"].tolist()


def path(motion_id: str, variant: str):
    return EVAL / f"{re.sub(r'[^\w.-]', '_', motion_id)}.{variant}.json"


def run(ids: list[str], engines: list[str], variants: list[str]) -> None:
    twin = Twin()
    EVAL.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for i, mid in enumerate(ids, 1):
        for engine in engines:
            for variant in variants:
                with_sponsor, with_opinion, context = VARIANTS[variant]
                variant = f"{engine}_{variant}"
                f = path(mid, variant)
                if f.exists() and not json.loads(f.read_text())["error"]:
                    continue
                try:
                    for attempt in range(3):
                        p = twin.predict_motion(mid, with_sponsor, engine=engine, with_opinion=with_opinion,
                                                context=context,
                                                with_precedents=variant.split("_", 1)[1] not in WITHOUT_PRECEDENTS)
                        if not (p.error and OVERLOADED.search(p.error)):
                            break
                        log.warning("%s: model overloaded, asking again in 2 minutes", mid)
                        time.sleep(120)
                except Exception as e:  # e.g. no stored vector and no embedding model: the next run tries again
                    log.error("%d/%d %s %s: skipped, %s: %s", i, len(ids), mid, variant, type(e).__name__, e)
                    continue
                f.write_text(json.dumps({"motion_id": mid, "variant": variant, "date": p.date, "house": p.house,
                                         "government": p.government, "families": p.families, "votes": p.votes,
                                         "majority_accepts": p.majority_accepts,
                                         "precedents": p.precedents["motion_id"].tolist() if len(p.precedents) else [],
                                         "model": p.model, "seconds": p.seconds, "error": p.error},
                                        ensure_ascii=False, indent=1))
                log.info("%d/%d %s %s: %s (%.0f min so far)", i, len(ids), mid, variant,
                         "ERROR " + p.error[:80] if p.error else "ok", (time.time() - t0) / 60)


def report() -> pd.DataFrame:
    base = pd.read_parquet(PREDICTIONS)
    rows = []
    for f in sorted(EVAL.glob("*.json")):
        r = json.loads(f.read_text())
        if r["error"]:
            continue
        for fam, v in r["votes"].items():
            if "direct" in v:  # files written before the family's own answer became the prediction
                v = {**v, "position": v["direct"], "block": v["position"]}
            row = {"motion_id": r["motion_id"], "family": fam, r["variant"]: v["position"]}
            if "block" in v:
                row[r["variant"] + "_block"] = v["block"]
            rows.append(row)
    if not rows:
        return pd.DataFrame()
    g = pd.DataFrame(rows).groupby(["motion_id", "family"]).first().reset_index()
    engines = [c for c in g.columns if c not in ("motion_id", "family")]
    df = base.merge(g, on=["motion_id", "family"]).dropna(subset=engines)  # the same votes for every variant
    names = ["always_yes", "side", "issue", "similar_side", "combined", "combined_sponsor"]
    if OPINIONS.exists():  # the majority families follow the government's opinion; the others as combined
        df["opinion"] = df["motion_id"].map(pd.read_parquet(OPINIONS).set_index("motion_id")["opinion"])
        follow = df["opinion"].map({"favourable": "yes", "reworded": "yes", "against": "no"})
        df["opinion_rule"] = follow.where(df["family_majority"].fillna(False).astype(bool) & follow.notna(),
                                          df["combined"])
        names.append("opinion_rule")
    names += [c for c in g.columns if c not in ("motion_id", "family")]
    out = []
    # motions of 2025 on are probably after the models' training data: if the engines did much better
    # on the older ones, they might be remembering the votes rather than predicting them
    period = df["date"].dt.year.ge(RECENT).map({True: f"{RECENT} on", False: f"before {RECENT}"})
    subsets = [("all", df)] + [(f"relation: {k}", s) for k, s in df.groupby("relation")]
    subsets += [(f"period: {k}", s) for k, s in df.groupby(period)]
    subsets += [(f"period: {k}, other side", s) for k, s in df[df["relation"] == "other side"].groupby(period)]
    if "opinion" in df:
        subsets += [(f"opinion: {k}", s) for k, s in df.groupby(df["opinion"].fillna("not read"))]
    for label, sub in subsets:
        row = {"subset": label, "votes": len(sub), "motions": sub["motion_id"].nunique()}
        for n in names:
            ok = sub[n].notna()
            row[n] = round(float((sub.loc[ok, n] == sub.loc[ok, "position"]).mean()), 3) if ok.any() else None
        out.append(row)
    rep = pd.DataFrame(out)
    rep.to_csv(EVAL / "report.csv", index=False)
    return rep


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--n", type=int, default=60)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--report", action="store_true")
    p.add_argument("--engines", nargs="+", default=["decision"], choices=ENGINES)
    p.add_argument("--variants", nargs="+", default=["no_sponsor", "sponsor"], choices=list(VARIANTS))
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    for noisy in ("sentence_transformers", "transformers", "httpx", "huggingface_hub", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    if not a.report:
        ids = sample(a.n)
        if a.dry_run:
            m = pd.read_parquet(PREDICTIONS).drop_duplicates("motion_id").set_index("motion_id").loc[ids]
            print(m[["house", "leg", "date", "sponsor_family", "approved", "title"]].assign(
                title=m["title"].str[:70]).to_string())
            return
        run(ids, a.engines, a.variants)
    pd.set_option("display.width", 200)
    print(report().to_string(index=False))


if __name__ == "__main__":
    main()
