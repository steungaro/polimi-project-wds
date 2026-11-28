"""Run the whole question-answering system on the evaluation questions and keep every answer.

Usage (needs GEMINI_API_KEY in .env; two LLM calls per question: with Gemini 3.5 Flash Lite the 100
questions take about five minutes in two processes, with Gemma 4 31B a night):
    python -m parliament.rag.evaluate_answers            # all questions, skipping those already done
    python -m parliament.rag.evaluate_answers --set holdout
    python -m parliament.rag.evaluate_answers --ids b01 v04
    python -m parliament.rag.evaluate_answers --redo     # ask again even the questions already done
    python -m parliament.rag.evaluate_answers --report   # only rebuild the summary and the report
    python -m parliament.rag.evaluate_answers --ids t05 v03 --out /tmp/trial --no-page   # a trial

reference/rag_questions.csv holds every question, with its set: "test" (61, written while the
system was built), "holdout" (22, written after it), "analysis" (17, for the analyses of votes
over time). For each it writes data/rag/eval/answers/<id>.json: the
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

Then it writes data/rag/eval/answers_summary.csv (one row per question, with the grade given by
hand in reference/rag_manual_grades.csv) and data/rag/eval/answers_report.md (the measures per set,
then every question with its answer, sources, grade and measures).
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
    if q.get("tool"):  # analysis questions: the plan asked for the expected analysis, and it was computed
        keys = q["tool"].split()
        m["tool_ok"] = any(isinstance(a.plan.get(k), dict) for k in keys)
        m["analysis_found"] = any(x.get("kind") in keys for x in getattr(a, "analysis", []))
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
        "passages": [{"n": i, "label": r.label, "chunk_id": r.chunk_id,
                      "family": r.family if isinstance(r.family, str) else None}
                     for i, r in enumerate(p.itertuples(), 1)] if len(p) else [],
        "analysis": [{"key": x["key"], "kind": x["kind"], "title": x["title"], "source": x["source"]}
                     for x in getattr(a, "analysis", [])],
        "rollcalls": [{"n": f"V{i}", "rollcall_id": r.rollcall_id, "house": r.house, "date": f"{r.date:%Y-%m-%d}",
                       "title": r.title, "yes": int(r.yes), "no": int(r.no)}
                      for i, r in enumerate(a.rollcalls.itertuples(), 1)] if len(a.rollcalls) else [],
    }


GRADES = QUESTIONS.parent / "rag_manual_grades.csv"
SETS = {"test": "Test set", "holdout": "Holdout", "analysis": "Analysis"}


def report(qs: pd.DataFrame) -> None:
    """One summary and one report for all the questions, with a column per set and the grades given
    by hand (reference/rag_manual_grades.csv)."""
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
            r["set"] = q.get("set", "test")
            recs.append(r)
    if not recs:
        return
    grades = (pd.read_csv(GRADES, dtype=str, keep_default_na=False).set_index("id") if GRADES.exists()
              else pd.DataFrame())
    summary = pd.DataFrame([{"id": r["id"], "set": r["set"], "kind": r["kind"], "lang": r["lang"], **r["measures"]}
                            for r in recs])
    if len(grades):
        summary["grade"] = summary["id"].map(grades["grade"])
    summary.to_csv(OUT / "answers_summary.csv", index=False)
    sets = [k for k in SETS if k in set(summary["set"])]
    counts = ", ".join(f"{SETS[k].lower()} {int((summary['set'] == k).sum())}" for k in sets)
    lines = ["# Answers to the evaluation questions", "",
             f"{len(recs)} questions ({counts}), "
             f"{int(summary['error'].sum())} without an answer. Written by parliament.rag.evaluate_answers; "
             f"the reading of these figures is in docs/answers.md.", ""]
    lines += ["| Measure | " + " | ".join(SETS[k] for k in sets) + " |", "|---|" + "---|" * len(sets)]

    def row(label, fn):
        cells = []
        for k in sets:
            sub = summary[(summary["set"] == k) & ~summary["error"]]
            cells.append(fn(sub))
        return f"| {label} | " + " | ".join(cells) + " |"

    def share(col):
        def f(sub):
            v = sub[col].dropna() if col in sub else pd.Series(dtype=float)
            return f"{int(v.sum())} / {len(v)}" if len(v) else "-"
        return f

    def quotes(lang):
        def f(sub):
            sub = sub[sub["lang"] == lang]
            return f"{int(sub['unverified_quotes'].sum())} of {int(sub['quotes'].sum())}" if len(sub) else "-"
        return f

    lines += [row("Right scope (out-of-data recognised, others answered)", share("scope_ok")),
              row("At least one relevant passage among those given", share("any_relevant")),
              row("Expected roll call found", share("rollcall_found")),
              row("Expected yes/no counts in the answer", share("numbers_found")),
              row("Analysis asked for in the plan", share("tool_ok")),
              row("Analysis computed", share("analysis_found")),
              row("Answers citing a source that does not exist",
                  lambda d: f"{int((d['invalid_citations'] > 0).sum())} / {len(d)}"),
              row("Quotes not found in the sources, Italian answers", quotes("it")),
              row("Quotes not found in the sources, English answers", quotes("en")),
              row("Sentences without a citation", lambda d: str(int(d["uncited_sentences"].sum()))),
              row("Median seconds per answer", lambda d: f"{d['seconds'].median():.0f}" if len(d) else "-")]
    if "grade" in summary:
        for g in ("correct", "partial", "wrong"):
            lines.append(row(f"Graded {g} by hand", lambda d, g=g: str(int((d["grade"] == g).sum()))))
    lines.append("")
    for r in recs:
        m = r["measures"]
        flags = ", ".join(f"{k}: {v}" for k, v in m.items() if k not in ("seconds",))
        g = grades.loc[r["id"]] if len(grades) and r["id"] in grades.index else None
        lines += [f"## {r['id']} ({SETS.get(r['set'], r['set']).lower()}) · {r['question']}", "",
                  f"*Expected:* {r['expected']}", ""]
        if g is not None:
            lines += [f"*Graded by hand:* {g['grade']}" + (f" ({g['note']})" if g["note"] else ""), ""]
        lines += [f"*Measures:* {flags} · {m.get('seconds')} s · {', '.join(r['models'])}", ""]
        if r["error"]:
            lines += [f"**No answer:** {r['error'][:300]}", ""]
            continue
        lines += [r["answer"], ""]
        for p in r["passages"]:
            lines.append(f"- [{p['n']}] {p['label']}")
        for v in r["rollcalls"]:
            lines.append(f"- [{v['n']}] {v['house']} {v['date']} {v['title']} ({v['rollcall_id']}): "
                         f"{v['yes']} yes, {v['no']} no")
        for x in r.get("analysis", []):
            lines.append(f"- [{x['key']}] {x['title']}")
        c = r.get("check") or {}
        for qt in c.get("unverified_quotes", []):
            lines.append(f"- quote not found in the sources: «{qt}»")
        for st_ in c.get("uncited_sentences", []):
            lines.append(f"- sentence without a citation: {st_}")
        lines.append("")
    (OUT / "answers_report.md").write_text("\n".join(lines), encoding="utf-8")
    log.info("report: %s, %s", OUT / "answers_report.md", OUT / "answers_summary.csv")


def main() -> None:
    global OUT, ANSWERS
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--ids", nargs="+")
    p.add_argument("--redo", action="store_true")
    p.add_argument("--report", action="store_true", help="only rebuild the summary and the report")
    p.add_argument("--questions", default=str(QUESTIONS), help="question file (default: reference/rag_questions.csv)")
    p.add_argument("--set", choices=list(SETS), help="only the questions of this set")
    p.add_argument("--out", default=str(OUT), help="output folder (default: data/rag/eval)")
    p.add_argument("--no-page", action="store_true", help="do not save the answers for the page (a trial run)")
    a = p.parse_args()
    OUT = Path(a.out)
    ANSWERS = OUT / "answers"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    for noisy in ("sentence_transformers", "transformers", "httpx", "huggingface_hub", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    qs = all_qs = pd.read_csv(a.questions, dtype=str, keep_default_na=False)
    if a.set:
        qs = qs[qs["set"] == a.set]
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
                else:  # model overloaded on every try: wait two minutes, then ask again (three times at most)
                    log.warning("%s: model overloaded, asking again in 2 minutes", q["id"])
                    time.sleep(120)
                    tries += 1
                ans = assistant.ask(q["question"])
            rag_answer.save(ans, ANSWERS / f"{q['id']}.pkl")
            if not a.no_page:
                rag_answer.save(ans)
            rec = record(q, ans)
            path.write_text(json.dumps(rec, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
            log.info("%d/%d %s: %s in %.0f s (%.0f min so far)", n, len(qs), q["id"],
                     "ERROR" if ans.error else "ok", rec["measures"]["seconds"], (time.time() - t0) / 60)
    report(all_qs)  # always the whole report, whatever was asked again


if __name__ == "__main__":
    main()
