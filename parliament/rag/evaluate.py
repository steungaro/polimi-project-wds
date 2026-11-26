"""Measure retrieval on the test questions of reference/rag_questions.csv (set "test"), without an LLM.

Usage (after parliament.rag.index; the reranker variants take tens of minutes on a laptop CPU):
    python -m parliament.rag.evaluate                       # every variant
    python -m parliament.rag.evaluate --variants lexical dense hybrid
    python -m parliament.rag.evaluate --ids t01 t05 --variants hybrid

Only the questions answered from texts are searched (kinds texts, motions and both); vote
questions are answered by SQL (parliament.rag.votes) and questions outside the data have no
sources, so both are left to the evaluation of the full system.

A returned chunk counts as relevant when it meets the question's criteria: house, date range,
party families, speaker, source, and the pattern found in its heading (agenda item and title) or
text. The criteria were checked to match sources for every question. They are an approximation:
a relevant passage that never uses the words of the pattern counts as not relevant, which favours
the search by words a little.

Variants:
- filtered: the search gets the question's house, dates, families, speaker and source as filters,
  as the LLM will pass them after reading the question; unfiltered: the question alone;
- lexical (words, BM25), dense (meaning, bge-m3), hybrid (both, fused by rank);
- rerank: the fused candidates reordered by the cross-encoder (bge-reranker-v2-m3), either full
  precision on 40 candidates or 8-bit on 20 (faster on a CPU).

Per question: hit@5 and hit@10 (at least one relevant chunk in the first 5 / 10), precision@10
(share of relevant chunks among those returned) and reciprocal rank (1 / rank of the first
relevant chunk). Writes data/rag/eval/results.csv (one row per question and variant, appended
across runs) and prints the means by variant, for the Italian and the English questions.
"""

import argparse
import logging
import re
import time

import pandas as pd

from parliament.rag.search import RAG, Filters, Searcher

log = logging.getLogger("evaluate")

QUESTIONS = RAG.parent.parent / "reference" / "rag_questions.csv"
OUT = RAG / "eval"
K = 10
# name: (filtered, mode, rerank, rerank_pool, quantized reranker)
VARIANTS = {
    "lexical": (True, "lexical", False, 0, False),
    "dense": (True, "dense", False, 0, False),
    "hybrid": (True, "hybrid", False, 0, False),
    "hybrid+rerank40": (True, "hybrid", True, 40, False),
    "hybrid+rerank20_int8": (True, "hybrid", True, 20, True),
    "unfiltered_lexical": (False, "lexical", False, 0, False),
    "unfiltered_dense": (False, "dense", False, 0, False),
    "unfiltered_hybrid": (False, "hybrid", False, 0, False),
    "unfiltered_hybrid+rerank20_int8": (False, "hybrid", True, 20, True),
}


def filters(q: pd.Series) -> Filters:
    return Filters(house=q["house"] or None, date_from=q["date_from"] or None, date_to=q["date_to"] or None,
                   families=q["families"].split() or None, speaker=q["speaker"] or None, source=q["source"] or None)


def relevant(df: pd.DataFrame, q: pd.Series) -> pd.Series:
    """Whether each returned chunk meets the question's criteria."""
    ok = pd.Series(True, index=df.index)
    if q["house"]:
        ok &= df["house"] == q["house"]
    if q["date_from"]:
        ok &= df["date"] >= pd.Timestamp(q["date_from"])
    if q["date_to"]:
        ok &= df["date"] < pd.Timestamp(q["date_to"]) + pd.Timedelta(days=1)
    if q["families"]:
        ok &= df["family"].isin(q["families"].split())
    if q["speaker"]:
        ok &= df["speaker"].fillna("").str.upper().str.contains(q["speaker"].upper(), regex=False)
    if q["source"]:
        ok &= df["source"] == q["source"]
    heading = df[["item", "subitem", "title"]].fillna("").agg(" ".join, axis=1)
    pattern = re.compile(q["pattern"], re.I)
    ok &= pd.Series([bool(pattern.search(h + " " + t)) for h, t in zip(heading, df["text"].fillna(""))],
                    index=df.index)
    return ok


def run(searcher: Searcher, qs: pd.DataFrame, name: str) -> pd.DataFrame:
    filtered, mode, rerank, pool, _ = VARIANTS[name]
    # one search first, not timed: it loads the models
    searcher.search("prova", None, k=1, mode=mode, rerank=rerank, rerank_pool=max(pool, 1))
    rows = []
    for _, q in qs.iterrows():
        t = time.perf_counter()
        df = searcher.search(q["question"], filters(q) if filtered else None, k=K, mode=mode, rerank=rerank,
                             rerank_pool=max(pool, 1))
        seconds = time.perf_counter() - t
        rel = relevant(df, q).tolist() if len(df) else []
        first = next((i + 1 for i, r in enumerate(rel) if r), None)
        rows.append({"variant": name, "id": q["id"], "kind": q["kind"], "lang": q["lang"], "returned": len(rel),
                     "relevant": sum(rel), "hit@5": any(rel[:5]), "hit@10": any(rel[:10]),
                     "precision@10": sum(rel[:10]) / len(rel[:10]) if rel else 0.0,
                     "rr": 1 / first if first else 0.0, "seconds": round(seconds, 2),
                     "top": df["label"].iloc[0] if len(df) else ""})
        log.info("%s %s: %d/%d relevant, first at %s, %.1f s", name, q["id"], sum(rel), len(rel), first, seconds)
    return pd.DataFrame(rows)


def summary(results: pd.DataFrame) -> pd.DataFrame:
    metrics = ["hit@5", "hit@10", "precision@10", "rr", "seconds"]
    out = results.groupby(["variant", "lang"])[metrics].mean().round(3)
    out["questions"] = results.groupby(["variant", "lang"]).size()
    order = {v: i for i, v in enumerate(VARIANTS)}
    return out.sort_index(key=lambda s: s.map(order) if s.name == "variant" else s)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--variants", nargs="+", choices=list(VARIANTS), default=list(VARIANTS))
    p.add_argument("--ids", nargs="+", help="only these questions")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    for noisy in ("sentence_transformers", "transformers", "httpx", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    qs = pd.read_csv(QUESTIONS, dtype=str, keep_default_na=False)
    # the test set only: the holdout and the analysis questions are for the whole system (evaluate_answers)
    qs = qs[(qs["set"] == "test") & qs["kind"].isin(["texts", "motions", "both"])]
    if a.ids:
        qs = qs[qs["id"].isin(a.ids)]
    OUT.mkdir(parents=True, exist_ok=True)
    searchers = {}
    results = []
    for name in a.variants:
        quantized = VARIANTS[name][4]
        if quantized not in searchers:  # the two rerankers in turn, sharing the rest
            searchers[quantized] = Searcher(quantize_reranker=quantized)
            if not quantized and True in searchers:
                searchers[quantized]._model = searchers[True]._model
            if quantized and False in searchers:
                searchers[quantized]._model = searchers[False]._model
                searchers[False]._reranker = None  # free the full-precision reranker
        r = run(searchers[quantized], qs, name)
        r.insert(0, "run", pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"))
        r.to_csv(OUT / "results.csv", mode="a", header=not (OUT / "results.csv").exists(), index=False)
        results.append(r)
    pd.set_option("display.width", 200)
    print(summary(pd.concat(results)).to_string())


if __name__ == "__main__":
    main()
