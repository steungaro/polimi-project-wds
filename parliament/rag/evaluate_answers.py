"""Run the whole question-answering system (Gemma) on the test questions and keep every answer.

Usage (needs GEMINI_API_KEY in .env; about two LLM calls per question, so with Gemma's free tier
the 61 questions take one or two hours):
    python -m parliament.rag.evaluate_answers            # all questions, skipping those already done
    python -m parliament.rag.evaluate_answers --ids b01 v04
    python -m parliament.rag.evaluate_answers --redo     # ask again even the questions already done
    python -m parliament.rag.evaluate_answers --report   # only rebuild the summary and the report
    python -m parliament.rag.evaluate_answers --questions reference/rag_holdout_questions.csv --out data/rag/eval/holdout

For every question of reference/rag_questions.csv it writes data/rag/eval/answers/<id>.json: the
plan, the answer, the passages and roll calls used, the citation check and these measures:
- passages: how many of the passages given to the model meet the question's criteria (house,
  dates, families, speaker, source, pattern: see parliament.rag.evaluate), and whether any does;
- rollcall_found: whether the roll calls listed for the question are among those found;
- numbers_found: for vote questions, whether the yes and no counts expected appear in the answer;
- scope_ok: the questions outside the data are recognised as such, the others are not;
- citations: citations to sources that do not exist, quotes not found in the passages, sentences
  without a citation.
Next to each JSON it keeps the whole answer (<id>.pkl), from which --report recomputes the
measures. The answers also go to the page's saved answers (data/rag/answer_cache/): the page lists
them among the questions already asked, and answers them at once.

Then it writes data/rag/eval/answers_summary.csv (one row per question) and
data/rag/eval/answers_report.md (every question with its answer, sources and measures).
"""

import argparse
import json
import logging
import re
import time
from pathlib import Path

import pandas as pd
import requests

from parliament.rag import answer as rag_answer
from parliament.rag.evaluate import QUESTIONS, relevant
from parliament.rag.search import RAG

log = logging.getLogger("evaluate_answers")

OUT = RAG / "eval"
ANSWERS = OUT / "answers"


NETWORK = re.compile(r"Connection|Max retries|Name or service|Temporary failure|timed out|NewConnectionError|"
                     r"RemoteDisconnected|Network is unreachable", re.I)


OVERLOADED = re.compile(r"\b(503|429|500|502|504)\b|high demand|overloaded|RESOURCE_EXHAUSTED", re.I)


def online() -> bool:
    try:
        requests.head("https://generativelanguage.googleapis.com", timeout=10)
        return True
    except requests.RequestException:
        return False


def wait_online() -> None:
    """Without internet every question would fail at once: wait for the connection instead."""
    if online():
        return
    log.warning("no internet connection: waiting for it to come back")
    t0 = time.time()
    while not online():
        time.sleep(60)
    log.info("connection back after %.0f min", (time.time() - t0) / 60)


def numbers(text: str) -> list[int]:
    return [int(x) for x in re.findall(r"\b\d{1,3}\b", text)]


def measure(q: pd.Series, a: rag_answer.Answer) -> dict:
    m = {"error": bool(a.error)}
    out_of_scope = q["kind"] == "none"
    said_out = a.plan.get("in_scope") is False or (not len(a.passages) and not len(a.rollcalls))
    m["scope_ok"] = said_out if out_of_scope else not (a.plan.get("in_scope") is False)
    if len(a.passages) and q["kind"] in ("texts", "motions", "both"):
        rel = relevant(a.passages, q)
        m["passages"] = int(len(rel))
        m["relevant_passages"] = int(rel.sum())
        m["any_relevant"] = bool(rel.any())
    elif q["kind"] in ("texts", "motions", "both"):
        m.update(passages=0, relevant_passages=0, any_relevant=False)
    expected = q["rollcall_ids"].split()
    if expected and q["kind"] in ("votes", "both"):
        found = set(a.rollcalls["rollcall_id"]) if len(a.rollcalls) else set()
        m["rollcall_found"] = bool(found & set(expected))
    if q["kind"] == "votes" and expected:
        exp = numbers(q["expected"])[:2]  # "262 yes, 40 no, ..."
        got = set(numbers(a.text))
        m["numbers_found"] = bool(exp) and all(n in got for n in exp)
    c = a.check or {}
    m["cited"] = len(c.get("cited", []))
    m["invalid_citations"] = len(c.get("invalid", []))
    m["quotes"] = int(c.get("quotes", 0))
    m["unverified_quotes"] = len(c.get("unverified_quotes", []))
    m["uncited_sentences"] = len(c.get("uncited_sentences", []))
    m["seconds"] = round(sum(a.seconds.values()), 1)
    return m


def record(q: pd.Series, a: rag_answer.Answer) -> dict:
    p = a.passages
    return {
        "id": q["id"], "kind": q["kind"], "lang": q["lang"], "question": q["question"], "expected": q["expected"],
        "time": pd.Timestamp.now().isoformat(timespec="seconds"), "models": a.models, "error": a.error,
        "plan": a.plan, "answer": a.text, "check": a.check, "seconds": a.seconds, "measures": measure(q, a),
        "passages": [{"n": i, "label": r.label, "chunk_id": r.chunk_id, "family": r.family if isinstance(r.family, str) else None}
                     for i, r in enumerate(p.itertuples(), 1)] if len(p) else [],
        "rollcalls": [{"n": f"V{i}", "rollcall_id": r.rollcall_id, "house": r.house, "date": f"{r.date:%Y-%m-%d}",
                       "title": r.title, "yes": int(r.yes), "no": int(r.no)}
                      for i, r in enumerate(a.rollcalls.itertuples(), 1)] if len(a.rollcalls) else [],
    }


def report(qs: pd.DataFrame) -> None:
    recs = []
    for _, q in qs.iterrows():
        path = ANSWERS / f"{q['id']}.json"
        if path.exists():
            r = json.loads(path.read_text(encoding="utf-8"))
            a = None if r["error"] else rag_answer.cached_file(ANSWERS / f"{q['id']}.pkl")
            if a is not None:  # the checks and measures with the current code
                a.check = rag_answer.Assistant.check(a)
                r["check"], r["measures"] = a.check, measure(q, a)
                path.write_text(json.dumps(r, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
            recs.append(r)
    if not recs:
        return
    summary = pd.DataFrame([{"id": r["id"], "kind": r["kind"], "lang": r["lang"], **r["measures"]} for r in recs])
    summary.to_csv(OUT / "answers_summary.csv", index=False)
    ok = summary[~summary["error"]]
    it, en = ok[ok["lang"] == "it"], ok[ok["lang"] == "en"]
    lines = ["# Answers to the test questions", "",
             f"{len(recs)} questions, {int(summary['error'].sum())} without an answer (the model did not respond).", ""]
    lines += ["| Measure | Value |", "|---|---|"]

    def share(col, sub=ok):
        s = sub[col].dropna() if col in sub else pd.Series(dtype=float)
        return f"{int(s.sum())} / {len(s)}" if len(s) else "-"

    lines += [f"| Right scope (out-of-data recognised, others answered) | {share('scope_ok')} |",
              f"| At least one relevant passage among those given | {share('any_relevant')} |",
              f"| Expected roll call found | {share('rollcall_found')} |",
              f"| Expected yes/no counts in the answer | {share('numbers_found')} |",
              f"| Answers with a citation to a source that does not exist | {int((ok['invalid_citations'] > 0).sum())} / {len(ok)} |",
              f"| Quotes not found in the passages, Italian answers | {int(it['unverified_quotes'].sum())} of {int(it['quotes'].sum())} |",
              f"| Quotes not found in the passages, English answers (mostly translations) | {int(en['unverified_quotes'].sum())} of {int(en['quotes'].sum())} |",
              f"| Answers without any citation | {int((ok['cited'] == 0).sum())} / {len(ok)} |",
              f"| Median seconds per answer | {ok['seconds'].median():.0f} |", ""]
    for r in recs:
        m = r["measures"]
        flags = ", ".join(f"{k}: {v}" for k, v in m.items() if k not in ("seconds",))
        lines += [f"## {r['id']} · {r['question']}", "", f"*Expected:* {r['expected']}", "",
                  f"*Measures:* {flags} · {m.get('seconds')} s · {', '.join(r['models'])}", ""]
        if r["error"]:
            lines += [f"**No answer:** {r['error'][:300]}", ""]
            continue
        lines += [r["answer"], ""]
        for p in r["passages"]:
            lines.append(f"- [{p['n']}] {p['label']}")
        for v in r["rollcalls"]:
            lines.append(f"- [{v['n']}] {v['house']} {v['date']} {v['title']} ({v['rollcall_id']}): {v['yes']} yes, {v['no']} no")
        lines.append("")
    (OUT / "answers_report.md").write_text("\n".join(lines), encoding="utf-8")
    log.info("report: %s, %s", OUT / "answers_report.md", OUT / "answers_summary.csv")


def main() -> None:
    global OUT, ANSWERS
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--ids", nargs="+")
    p.add_argument("--redo", action="store_true")
    p.add_argument("--report", action="store_true", help="only rebuild the summary and the report")
    p.add_argument("--questions", default=str(QUESTIONS), help="question file (default: the test questions)")
    p.add_argument("--out", default=str(OUT), help="output folder (default: data/rag/eval)")
    a = p.parse_args()
    OUT = Path(a.out)
    ANSWERS = OUT / "answers"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    for noisy in ("sentence_transformers", "transformers", "httpx", "huggingface_hub", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    qs = pd.read_csv(a.questions, dtype=str, keep_default_na=False)
    if a.ids:
        qs = qs[qs["id"].isin(a.ids)]
    ANSWERS.mkdir(parents=True, exist_ok=True)
    if not a.report:
        assistant = rag_answer.Assistant()
        t0 = time.time()
        for n, (_, q) in enumerate(qs.iterrows(), 1):
            path = ANSWERS / f"{q['id']}.json"
            if path.exists() and not a.redo:
                done = json.loads(path.read_text(encoding="utf-8"))
                # done, unless the model did not answer or its text went round in circles
                if not done["error"] and rag_answer.degenerate_at(done["answer"] or "") is None:
                    continue
            wait_online()
            ans = assistant.ask(q["question"])
            tries = 1
            while ans.error and (NETWORK.search(ans.error) or (OVERLOADED.search(ans.error) and tries < 3)):
                if NETWORK.search(ans.error):  # lost the connection meanwhile: once it is back, again
                    wait_online()
                else:  # Gemma overloaded on every try: wait two minutes, then ask again (three times at most)
                    log.warning("%s: model overloaded, asking again in 2 minutes", q["id"])
                    time.sleep(120)
                    tries += 1
                ans = assistant.ask(q["question"])
            rag_answer.save(ans, ANSWERS / f"{q['id']}.pkl")
            rag_answer.save(ans)
            rec = record(q, ans)
            path.write_text(json.dumps(rec, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
            log.info("%d/%d %s: %s in %.0f s (%.0f min so far)", n, len(qs), q["id"],
                     "ERROR" if ans.error else "ok", rec["measures"]["seconds"], (time.time() - t0) / 60)
    report(qs)


if __name__ == "__main__":
    main()
