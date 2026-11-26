"""Simple predictors of how each family votes on a motion, measured with the votes hidden.

Usage (after parliament.twin.data; needs the retrieval vectors of data/rag/embeddings/):
    python -m parliament.twin.baselines

Every predictor sees only what was known before the motion's day: the votes of earlier days, the
government in office and which families supported it, and (for some) who signed the motion. It
predicts yes, no or abstain for each family that voted on the motion.

Predictors:
- always_yes: the most frequent position (59% of the votes).
- side: yes on the family's own motions and on motions of its side (majority or opposition), no
  on the other side's. Needs the sponsor; unknown sponsor: yes.
- issue: the family's most frequent position, in its present role (majority or opposition), on
  earlier motions with the same main issue and direction; else the same issue; else all its
  earlier motions in that role. Does not use the sponsor.
- similar: the family's positions on the 15 earlier motions closest in meaning (cosine of the
  mean bge-m3 vector of their text), among those it voted on in the same role, weighted by
  similarity. Does not use the sponsor.
- similar_side: as similar, but only among earlier motions whose sponsor stood in the same
  relation to the family (its own, its side's, the other side's). Uses the sponsor.

Next to each prediction it keeps the shares behind it (issue_yes, similar_no...), and role_yes /
role_no / role_abstain: the family's positions in its role towards sponsors in the same relation.
parliament.twin.combined learns from them.

Writes data/twin/baselines.parquet (one row per vote, with each prediction) and prints the
accuracy overall, by relation to the sponsor and by legislature; docs/twin.md reads them.
"""

import logging

import numpy as np
import pandas as pd

from parliament.rag.embed import DEFAULT_MODEL, RAG, model_dir
from parliament.twin.data import OUT, VOTES

log = logging.getLogger("twin.baselines")

PREDICTIONS = OUT / "baselines.parquet"
POSITIONS = ["yes", "no", "abstain"]
K_SIMILAR = 15


def relation(df: pd.DataFrame) -> pd.Series:
    """The motion's sponsor seen from the family: own, same side, other side, unknown."""
    rel = pd.Series("unknown", index=df.index)
    known = df["sponsor_majority"].notna() & df["family_majority"].notna()
    rel[known & (df["sponsor_majority"] == df["family_majority"])] = "same side"
    rel[known & (df["sponsor_majority"] != df["family_majority"])] = "other side"
    rel[df["sponsor_family"] == df["family"]] = "own"
    return rel


def motion_vectors(motion_ids: pd.Index) -> pd.DataFrame:
    """Mean of the normalised bge-m3 vectors of each motion's chunks, normalised again."""
    meta = pd.read_parquet(RAG / "chunks.parquet", columns=["source", "doc_id"])
    pos = meta.index[(meta["source"] == "motion") & meta["doc_id"].isin(motion_ids)]
    vectors = np.load(model_dir(DEFAULT_MODEL) / "vectors.npy", mmap_mode="r")
    v = pd.DataFrame(np.asarray(vectors[pos], dtype=np.float32), index=meta.loc[pos, "doc_id"].to_numpy())
    v = v.groupby(level=0).mean()
    return v.div(np.linalg.norm(v.to_numpy(), axis=1), axis=0)


def shares(positions: pd.Series, weights: pd.Series | None = None) -> dict | None:
    """Share of each position (weighted), or None when there is nothing to count."""
    if positions.empty:
        return None
    w = weights if weights is not None else pd.Series(1.0, index=positions.index)
    s = w.groupby(positions).sum()
    if s.sum() <= 0:
        return None
    s = s / s.sum()
    return {p: float(s.get(p, 0.0)) for p in POSITIONS}


def top(sh: dict | None) -> str | None:
    return max(sh, key=sh.get) if sh else None


def predict(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["relation"] = relation(df)
    df["always_yes"] = "yes"
    df["side"] = np.where(df["relation"] == "other side", "no", "yes")
    vec = motion_vectors(pd.Index(df["motion_id"].unique()))
    has_vec = df["motion_id"].isin(vec.index)
    log.info("text vectors for %d of %d motions", len(vec), df["motion_id"].nunique())

    out = {c: {} for c in ("issue", "similar", "similar_side")}
    share = {c: {} for c in ("issue", "similar", "similar_side", "role")}
    days = sorted(df["date"].dt.normalize().unique())
    day_of = df["date"].dt.normalize()
    for i, day in enumerate(days):
        past = df[day_of < day]
        now = df[day_of == day]
        if i % 200 == 0:
            log.info("day %d of %d (%s)", i, len(days), pd.Timestamp(day).date())
        for (motion, house), rows in now.groupby(["motion_id", "house"]):
            # what earlier motions of this house look like next to this one
            sims = None
            if motion in vec.index and len(past):
                pm = past.loc[has_vec.loc[past.index], "motion_id"].unique()
                if len(pm):
                    sims = pd.Series(vec.loc[pm].to_numpy() @ vec.loc[motion].to_numpy(), index=pm)
            for r in rows.itertuples():
                mine = past[(past["family"] == r.family) & (past["family_majority"] == r.family_majority)]
                # issue: same issue and direction, else same issue, else all
                sh = None
                for cond in (((mine["issue"] == r.issue) & (mine["direction"] == r.direction)),
                             (mine["issue"] == r.issue), pd.Series(True, index=mine.index)):
                    sh = shares(mine.loc[cond, "position"])
                    if sh:
                        break
                share["issue"][r.Index] = sh
                out["issue"][r.Index] = top(sh) or "yes"
                # the family's positions in this role, towards sponsors in the same relation
                share["role"][r.Index] = shares(mine.loc[relation(mine) == r.relation, "position"])
                # similar: the closest earlier motions the family voted on in the same role
                for name, pool in (("similar", mine),
                                   ("similar_side", mine[relation(mine) == r.relation])):
                    sh = None
                    if sims is not None and len(pool):
                        s = sims.reindex(pool["motion_id"].unique()).dropna().nlargest(K_SIMILAR)
                        if len(s):
                            near = (pool[pool["motion_id"].isin(s.index)].drop_duplicates("motion_id")
                                    .set_index("motion_id"))
                            sh = shares(near["position"], s.reindex(near.index).clip(lower=0))
                    share[name][r.Index] = sh
                    out[name][r.Index] = top(sh) or (r.side if name == "similar_side" else "yes")
    for name, d in out.items():
        df[name] = pd.Series(d)
    # the shares behind them, for parliament.twin.combined (empty: no precedent)
    for name, d in share.items():
        for pos in POSITIONS:
            df[f"{name}_{pos}"] = pd.Series({i: v[pos] for i, v in d.items() if v}, dtype=float).reindex(df.index)
    return df


def report(df: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    rows = []
    for label, sub in [("all", df)] + [(f"relation: {k}", g) for k, g in df.groupby("relation")] + \
                      [(f"legislature {k}", g) for k, g in df.groupby("leg")]:
        row = {"subset": label, "votes": len(sub)}
        for n in names:
            row[n] = round(float((sub[n] == sub["position"]).mean()), 3)
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    df = pd.read_parquet(VOTES)
    df = predict(df)
    df.to_parquet(PREDICTIONS, index=False)
    names = ["always_yes", "side", "issue", "similar", "similar_side"]
    pd.set_option("display.width", 200)
    print(report(df, names).to_string(index=False))


if __name__ == "__main__":
    main()
