# Retrieval: how well it finds the sources

`python -m parliament.rag.evaluate` runs the questions of `reference/rag_questions.csv` that are
answered from texts (39 in Italian, 4 in English; vote questions are answered by SQL and are left to
the evaluation of the full system) and writes `data/rag/eval/results.csv`.

## What counts as a right source

Each question states which chunks are relevant: house, date range, party families, speaker, source,
and a pattern that must appear in the agenda item, title or text. The criteria were checked to
match sources for every question (from 9 to over 800 documents).

This is an automatic, lenient test. A chunk counts as relevant when it is by the right party, in the
right period, on the right subject; it does not check that the passage actually answers the
question. A passage that answers without the pattern's words counts as wrong, which favours the
search by words a little.

## Results (24 November 2026, i7-11370H laptop, CPU only)

"Filtered": the search gets the question's house, dates, families, speaker and source, as the LLM
will pass them after reading the question. "Unfiltered": the question alone. Means over the 39
Italian questions; seconds per search after the models are loaded.

| Variant | Hit@5 | Hit@10 | Precision@10 | Reciprocal rank | Seconds |
|---|---|---|---|---|---|
| Filtered, words (BM25) | 0.97 | 0.97 | 0.90 | 0.97 | 0.6 |
| Filtered, meaning (bge-m3) | 1.00 | 1.00 | 0.89 | 0.99 | 0.4 |
| Filtered, hybrid | 0.97 | 0.97 | 0.91 | 0.96 | 1.1 |
| Filtered, hybrid + reranker (40, full) | 0.97 | 1.00 | 0.89 | 0.92 | 34.5 |
| Filtered, hybrid + reranker (20, 8-bit) | 0.97 | 1.00 | 0.90 | 0.95 | 13.6 |
| Unfiltered, words | 0.31 | 0.44 | 0.12 | 0.22 | 0.9 |
| Unfiltered, meaning | 0.51 | 0.64 | 0.18 | 0.35 | 2.7 |
| Unfiltered, hybrid | 0.46 | 0.62 | 0.18 | 0.32 | 3.7 |
| Unfiltered, hybrid + reranker (20, 8-bit) | 0.51 | 0.62 | 0.18 | 0.31 | 13.0 |

English questions (4, same sources as Italian ones): with filters the search by words finds a right
source in 3 of 4, by meaning in 4 of 4; unfiltered, the reranker raises the reciprocal rank from
0.28 to 0.53.

## Reading

- **The filters matter far more than the method.** With the question's party, house and period,
  every method finds a right source in the first 10 for 97-100% of the questions; without them,
  44-64%. Reading those filters from the question is the most useful job of the LLM.
- **By meaning beats by words** without filters (0.64 against 0.44 hit@10), and the hybrid does not
  add to it on this test.
- **The reranker shows no gain on this test**, at 13-35 seconds per search on this laptop. Per
  question it helps about as often as it hurts. The test cannot see what it is for: putting first
  the passages that answer the question rather than those that are merely on the subject. With
  filters the test is near its ceiling. Judging that needs a stricter evaluation: the first 5
  passages of each variant graded by hand (or by an LLM), without knowing the variant.
- English questions need translation for the search by words; the search by meaning copes.
