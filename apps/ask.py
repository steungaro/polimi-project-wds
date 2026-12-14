"""Question answering (parliament.rag.answer): the page, in English and Italian.

Run from the project folder (needs data/rag/ built and GEMINI_API_KEY in .env):
    .venv/bin/streamlit run apps/ask.py

The page is in Italian or English; answers follow the language of the question. Each answer shows
the passages and roll calls it rests on, the check of its citations, the parties' votes (bar
chart and hemicycle) and how the search was planned, and can be downloaded as Markdown.

Answers are computed in a background thread, so clicking around while the model writes does not lose
the question, and saved (data/rag/answer_cache/): the same question is answered at once next time,
also after a restart. Every answer is logged to data/rag/answers.jsonl.
"""

import html
import json
import re
import sys
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from apps.checks import ROOT, missing, need, warn_no_key  # noqa: E402
from parliament.rag import answer as rag_answer, hemicycle, llm  # noqa: E402
from parliament.rag.answer import Answer, Assistant  # noqa: E402
from parliament.rag.search import RAG  # noqa: E402

LOG = RAG / "answers.jsonl"
MONTHS = {"it": ["gennaio", "febbraio", "marzo", "aprile", "maggio", "giugno", "luglio", "agosto", "settembre",
                 "ottobre", "novembre", "dicembre"],
          "en": ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
                 "November", "December"]}
MODEL_NAMES = {"gemini-3.5-flash-lite": "Gemini 3.5 Flash Lite", "gemma-4-31b-it": "Gemma 4 31B",
               "gemma-4-26b-a4b-it": "Gemma 4 26B"}
COLORS = ["#009E73", "#D55E00", "#5B6CC9", "#c4c4bf"]

T = {
    "it": {
        "title": "Chiedi al Parlamento",
        "intro": "Domande su Camera e Senato dal 2013 a oggi. Le risposte si basano sui discorsi in aula, sulle "
                 "mozioni e sui voti, e indicano da dove viene ogni informazione.",
        "field": "La tua domanda", "placeholder": "Per esempio: come ha votato la Lega sulla fiducia a Draghi?",
        "ask": "Chiedi", "examples": "Esempi",
        "examples_list": rag_answer.EXAMPLES["it"],
        "stage": {"queued": "In coda…", "plan": "Leggo la domanda e preparo la ricerca…",
                  "tools": "Cerco nei discorsi e nelle votazioni…", "write": "Scrivo la risposta…"},
        "elapsed": "{s} s",
        "wait_note": "Di solito servono pochi secondi. Puoi continuare a usare la pagina.",
        "err": "Il modello non ha risposto: il servizio gratuito di Google può essere sovraccarico.",
        "retry": "Riprova", "remove": "Rimuovi",
        "no_sources": "Non ho trovato fonti per rispondere a questa domanda.",
        "meta": "{m} · {s} secondi", "saved": "risposta salvata",
        "ok": "Ogni citazione rimanda a una fonte trovata",
        "quotes_ok": "le frasi tra virgolette ({n}) compaiono nei testi",
        "bad_cites": "La risposta cita fonti che non esistono ({c}): quelle affermazioni non sono verificate.",
        "bad_quotes": "Queste frasi tra virgolette non compaiono parola per parola nei testi trovati "
                      "(possono essere parafrasi o traduzioni): {q}",
        "no_cites": "La risposta non cita nessuna fonte: va presa con cautela.",
        "truncated": "Il modello ha prodotto un testo ripetitivo: la risposta è stata interrotta dove ha cominciato.",
        "uncited": "{n} frasi senza citazione",
        "tab_sources": "Fonti · {n}", "tab_votes": "Votazioni · {n}", "tab_how": "Come ho cercato",
        "no_passages": "Questa domanda riguarda solo i voti: nessun brano cercato.",
        "no_votes": "Nessuna votazione cercata o trovata.",
        "cited": "citata", "full_text": "Testo completo", "vote_statement": "dichiarazione di voto",
        "motion": "mozione o risoluzione, primo firmatario", "chamber": "Camera", "senate": "Senato",
        "approved": "approvata", "rejected": "respinta", "yes": "sì", "no": "no", "abstain": "astenuti",
        "secret": "Voto segreto: si conoscono i totali, non come hanno votato i singoli partiti.",
        "rejection": "Fiducia posta sulla reiezione di un testo: votare no significava sostenere il governo.",
        "chart_x": "Parlamentari", "show_hemi": "Emiciclo",
        "hemi_err": "Emiciclo non disponibile per questa votazione.",
        "cats": ["Sì", "No", "Astenuti", "Non votanti o assenti"], "no_group": "Senza gruppo",
        "agreement": "Quanto spesso hanno votato allo stesso modo (votazioni contese)",
        "confidence": "Voti di fiducia per partito", "no_data": "Non servono altri dati per questa domanda.",
        "analysis_text": "Il testo dato al modello",
        "tab_data_n": "Dati · {n}",
        "col": {"house": "Camera", "period": "Periodo", "party": "Partito", "agree": "Votato allo stesso modo",
                "rollcalls": "Votazioni", "government": "Governo", "supported": "Fiducie sostenute",
                "role": "Ruolo", "pro": "Dal lato «{pro}»", "documents": "Documenti",
                "with_line": "Come la maggioranza",
                "month": "Mese", "split": "Partner divisi", "dissent": "Voti contro il gruppo",
                "lost": "Votazioni perse",
                "alarms": "Segnali d'allarme", "date": "Data", "title": "Votazione", "choice": "Voto",
                "group": "Gruppo", "group_vote": "Voto del gruppo", "from": "Dal", "to": "Al", "leg": "Legislatura"},
        "majority": "maggioranza", "opposition": "opposizione", "of": "su",
        "how_trend": "Posizione su un tema nel tempo", "how_role": "Maggioranza e opposizione",
        "how_cohesion": "Coesione della maggioranza", "how_record": "Scheda del parlamentare",
        "how_intro": "Prima di cercare, il modello ha trasformato la domanda in questa ricerca:",
        "how_texts": "Brani", "how_votes": "Votazioni", "how_agree": "Accordo tra partiti",
        "how_conf": "Voti di fiducia",
        "both_houses": "Camera e Senato", "all_parties": "tutti i partiti", "from": "dal", "to": "al",
        "only_vs": "solo dichiarazioni di voto", "only_motions": "solo mozioni",
        "final": "voti finali", "conf_votes": "voti di fiducia", "words": "parole del titolo",
        "debate_days": "votazioni principali dei giorni del dibattito", "raw": "Piano completo (JSON)",
        "models": "Modelli: {m} · secondi: {s}", "download": "Scarica risposta e fonti",
        "md_sources": "Fonti", "md_votes": "Votazioni",
        "archive": "Domande già fatte ({n})", "archive_pick": "Cerca tra le domande già fatte",
        "about": "Cosa c'è nei dati e come funziona", "side_data": "Cosa c'è nei dati",
        "side_text": "- Discorsi in aula di Camera e Senato dal marzo 2013 (legislature XVII, XVIII e XIX)\n"
                     "- Mozioni e risoluzioni\n- Ogni voto nominale, parlamentare per parlamentare\n\n"
                     "Mancano la Camera prima del 2013, le regioni, i comuni e il Parlamento europeo.",
        "side_how": "Come funziona",
        "side_how_text": "1. Gemini 3.5 Flash Lite, un modello di Google, legge la domanda e decide cosa cercare.\n"
                         "2. Il sistema trova i brani più vicini per significato e le votazioni collegate.\n"
                         "3. Il modello scrive la risposta usando solo quelle fonti.\n"
                         "4. Un controllo automatico verifica le citazioni e le frasi tra virgolette.",
        "side_warn": "Le risposte possono contenere errori. Controlla sempre le fonti.",
        "mode": {"ask": "Fai una domanda", "eval": "Le 100 domande di valutazione"},
        "eval_intro": "Le 100 domande con cui il sistema è stato valutato ({test} di test, {holdout} di controllo, "
                      "{analysis} sulle analisi), con la risposta data da Gemini 3.5 Flash Lite e il giudizio dato "
                      "a mano: **{correct} corrette, {partial} in parte**. Le risposte sono salvate: si leggono "
                      "senza chiave.",
        "eval_set": "Gruppo", "eval_grade": "Giudizio", "eval_all": "Tutti", "eval_pick": "Domanda",
        "sets": {"test": "test", "holdout": "controllo", "analysis": "analisi"},
        "grades": {"correct": "corretta", "partial": "in parte", "wrong": "sbagliata"},
        "eval_head": "{id} · {set} · giudizio: **{grade}**",
        "eval_expected": "Cosa deve contenere una risposta giusta",
        "eval_note": "Nota del giudizio",
        "eval_missing": "Le risposte di valutazione non ci sono: manca data/rag/eval/answers/.",
        "no_index": "L'indice di ricerca non c'è (data/rag/search.sqlite, i vettori o i passaggi): si possono "
                    "leggere le risposte salvate e le 100 domande di valutazione, ma non farne di nuove.",
    },
    "en": {
        "title": "Question answering",
        "intro": "Questions on the Chamber and the Senate since 2013. Answers rest on floor speeches, motions and "
                 "votes, and show where each piece of information comes from.",
        "field": "Your question",
        "placeholder": "For example: how did the League vote on the confidence vote for Draghi?",
        "ask": "Ask", "examples": "Examples",
        "examples_list": rag_answer.EXAMPLES["en"],
        "stage": {"queued": "Queued…", "plan": "Reading the question and planning the search…",
                  "tools": "Searching speeches and votes…", "write": "Writing the answer…"},
        "elapsed": "{s} s", "wait_note": "This usually takes 30 seconds to 2 minutes. You can keep using the page.",
        "err": "The model did not answer: Google's free service can be overloaded.",
        "retry": "Try again", "remove": "Remove",
        "no_sources": "I found no sources to answer this question.",
        "meta": "{m} · {s} seconds", "saved": "saved answer",
        "ok": "Every citation points to a source that was found",
        "quotes_ok": "the quoted phrases ({n}) appear in the texts",
        "bad_cites": "The answer cites sources that do not exist ({c}): those statements are not verified.",
        "bad_quotes": "These quoted phrases are not word for word in the (Italian) texts found; "
                      "they may be paraphrases or translations: {q}",
        "no_cites": "The answer cites no source: treat it with caution.",
        "truncated": "The model produced repetitive text: the answer was cut where that began.",
        "uncited": "{n} sentences without a citation",
        "tab_sources": "Sources · {n}", "tab_votes": "Roll calls · {n}", "tab_how": "How I searched",
        "no_passages": "This question is about votes only: no passages were searched.",
        "no_votes": "No roll call searched for or found.",
        "cited": "cited", "full_text": "Full text", "vote_statement": "explanation of vote",
        "motion": "motion or resolution, first signer", "chamber": "Chamber", "senate": "Senate",
        "approved": "passed", "rejected": "rejected", "yes": "yes", "no": "no", "abstain": "abstentions",
        "secret": "Secret ballot: the totals are known, not how each party voted.",
        "rejection": "Confidence asked on rejecting a text: voting no meant supporting the government.",
        "chart_x": "Members", "show_hemi": "Hemicycle", "hemi_err": "No hemicycle for this roll call.",
        "cats": ["Yes", "No", "Abstained", "Did not vote or absent"], "no_group": "No group",
        "agreement": "How often they voted alike (contested roll calls)",
        "confidence": "Confidence votes by party", "no_data": "No other data needed for this question.",
        "analysis_text": "The text given to the model",
        "tab_data_n": "Data · {n}",
        "col": {"house": "House", "period": "Period", "party": "Party", "agree": "Voted alike",
                "rollcalls": "Roll calls", "government": "Government", "supported": "Confidence votes supported",
                "role": "Role", "pro": "On the «{pro}» side", "documents": "Documents",
                "with_line": "With the majority",
                "month": "Month", "split": "Partners split", "dissent": "Votes against own group", "lost": "Votes lost",
                "alarms": "Alarm signals", "date": "Date", "title": "Roll call", "choice": "Vote",
                "group": "Group", "group_vote": "Group's vote", "from": "From", "to": "To", "leg": "Legislature"},
        "majority": "majority", "opposition": "opposition", "of": "of",
        "how_trend": "Position on an issue over time", "how_role": "Majority and opposition",
        "how_cohesion": "Majority cohesion", "how_record": "Member's record",
        "how_intro": "Before searching, the model turned the question into this search:",
        "how_texts": "Passages", "how_votes": "Roll calls", "how_agree": "Agreement between parties",
        "how_conf": "Confidence votes", "both_houses": "Chamber and Senate", "all_parties": "all parties",
        "from": "from", "to": "to", "only_vs": "explanations of vote only", "only_motions": "motions only",
        "final": "final votes", "conf_votes": "confidence votes", "words": "title words",
        "debate_days": "main votes of the debate days", "raw": "Full plan (JSON)",
        "models": "Models: {m} · seconds: {s}", "download": "Download answer and sources",
        "md_sources": "Sources", "md_votes": "Roll calls",
        "archive": "Questions already asked ({n})", "archive_pick": "Search the questions already asked",
        "about": "What the data cover and how it works", "side_data": "What the data cover",
        "side_text": "- Floor speeches of the Chamber and the Senate since March 2013 "
                     "(17th, 18th and 19th legislatures)\n"
                     "- Motions and resolutions\n- Every recorded vote, member by member\n\n"
                     "Not covered: the Chamber before 2013, regions, cities and the European Parliament.",
        "side_how": "How it works",
        "side_how_text": "1. Gemini 3.5 Flash Lite, a model by Google, reads the question and decides what "
                         "to look up.\n"
                         "2. The system finds the closest passages by meaning and the related roll calls.\n"
                         "3. The model writes the answer from those sources only.\n"
                         "4. An automatic check verifies the citations and the quoted phrases.",
        "side_warn": "Answers can contain mistakes. Always check the sources.",
        "mode": {"ask": "Ask a question", "eval": "The 100 evaluation questions"},
        "eval_intro": "The 100 questions the system was evaluated on ({test} test, {holdout} holdout, {analysis} on "
                      "the analyses), with the answer given by Gemini 3.5 Flash Lite and the grade given by hand: "
                      "**{correct} correct, {partial} partial**. The answers are saved: they can be read without a "
                      "key. Most questions are in Italian, as the sources are.",
        "eval_set": "Set", "eval_grade": "Grade", "eval_all": "All", "eval_pick": "Question",
        "sets": {"test": "test", "holdout": "holdout", "analysis": "analysis"},
        "grades": {"correct": "correct", "partial": "partial", "wrong": "wrong"},
        "eval_head": "{id} · {set} · grade: **{grade}**",
        "eval_expected": "What a right answer must contain",
        "eval_note": "Note on the grade",
        "eval_missing": "The evaluation answers are missing: data/rag/eval/answers/ is not there.",
        "no_index": "The search index is missing (data/rag/search.sqlite, the vectors or the passages): the saved "
                    "answers and the 100 evaluation questions can be read, but no new question can be asked.",
    },
}
FAMILY_NAMES = {
    "it": {"left": "Sinistra", "pd": "PD", "democratic_centre": "Centro democratico",
           "liberal_centre": "Italia Viva, Azione, Scelta Civica",
           "centre_left_centrists": "Centristi del centrosinistra",
           "m5s": "Movimento 5 Stelle", "m5s_splinters": "Ex M5S", "autonomies": "Autonomie",
           "moderate_centre_right": "Centristi del centrodestra", "fi": "Forza Italia", "lega": "Lega",
           "fdi": "Fratelli d'Italia", "mixed": "Gruppo misto"},
    "en": {"left": "Left", "pd": "Democratic Party", "democratic_centre": "Democratic centre",
           "liberal_centre": "Italia Viva, Azione, Civic Choice", "centre_left_centrists": "Centre-left centrists",
           "m5s": "Five Star Movement", "m5s_splinters": "Former M5S", "autonomies": "Autonomies",
           "moderate_centre_right": "Centre-right centrists", "fi": "Forza Italia", "lega": "League",
           "fdi": "Brothers of Italy", "mixed": "Mixed group"},
}
CSS = """
<style>
.block-container {max-width: 880px;}
.answer {font-size: 1.05rem; line-height: 1.65;}
.cite {display: inline-block; min-width: 1.25em; text-align: center; font-size: .7rem; font-weight: 600;
       color: #2f5d8a; background: rgba(47,93,138,.10); border-radius: 4px; padding: 0 4px; margin: 0 1px 0 3px;
       vertical-align: 2px; line-height: 1.5;}
.meta {color: #6b6b68; font-size: .84rem; margin: .2rem 0 .6rem;}
.meta.warn {color: #9a5b00;}
.src-head {font-weight: 600; line-height: 1.4;} .src-sub {color: #6b6b68; font-size: .84rem; margin-bottom: .35rem;}
.tag {display: inline-block; font-size: .7rem; font-weight: 500; color: #1f6e4a; background: rgba(0,158,115,.12);
      border-radius: 4px; padding: 0 6px; margin-left: 6px; vertical-align: 1px;}
.pending {color: #6b6b68;}
@media (max-width: 640px) { .block-container {padding-left: 1rem; padding-right: 1rem;} }
</style>
"""

st.set_page_config(page_title="Question answering", page_icon=":material/account_balance:", layout="centered",
                   initial_sidebar_state="collapsed")
st.markdown(CSS, unsafe_allow_html=True)


# ------------------------------------------------------------ shared state: index, worker, jobs

@st.cache_resource(show_spinner="Carico l'indice e i voti… / Loading the index and the votes…")
def assistant() -> Assistant:
    return Assistant()


@st.cache_resource
def worker() -> ThreadPoolExecutor:
    """One question at a time: the model's limits are per minute, and the index is not shared safely."""
    return ThreadPoolExecutor(max_workers=1)


@st.cache_resource
def jobs() -> dict:
    """Questions being answered or answered in this server's life: id -> job."""
    return {}


def log(a: Answer) -> None:
    rec = {"time": pd.Timestamp.now().isoformat(timespec="seconds"), "question": a.question, "plan": a.plan,
           "answer": a.text, "check": a.check, "models": a.models, "seconds": a.seconds, "error": a.error,
           "passages": a.passages["chunk_id"].tolist() if len(a.passages) else [],
           "rollcalls": a.rollcalls["rollcall_id"].tolist() if len(a.rollcalls) else []}
    try:
        with LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except OSError:
        pass


def answer_question(job: dict) -> Answer:
    """Runs in the worker thread: the steps of Assistant.ask, with the stage kept up to date."""
    a = Answer(job["question"])
    try:
        s = assistant()
        job["stage"] = "plan"
        t0 = time.perf_counter()
        a.plan, model = s.plan(a.question)
        a.models.append(model)
        a.seconds["plan"] = round(time.perf_counter() - t0, 1)
        if a.plan.get("in_scope") is False:
            a.text = rag_answer.scope_text(a.plan)
        else:
            job["stage"] = "tools"
            t0 = time.perf_counter()
            s.tools(a.plan, a.question, a)
            a.seconds["tools"] = round(time.perf_counter() - t0, 1)
            job["stage"] = "write"
            t0 = time.perf_counter()
            a.text = s.write(a) or T[job["lang"]]["no_sources"]
            a.seconds["answer"] = round(time.perf_counter() - t0, 1)
            a.check = s.check(a)
        rag_answer.save(a)
    except (llm.LLMError, json.JSONDecodeError, KeyError, ValueError) as e:
        a.error = str(e)
    except Exception as e:  # noqa: BLE001 - the page must not die with the thread
        a.error = f"{type(e).__name__}: {e}"
    log(a)
    return a


@st.cache_data(show_spinner=False)
def _archive(stamp: tuple) -> list[tuple[str, float]]:
    """(question, time saved) of every saved answer, newest first; stamp makes it reload on change."""
    out = []
    for path in rag_answer.CACHE.glob("*.pkl"):
        a = rag_answer.cached_file(path)
        if a is not None:
            out.append((a.question, path.stat().st_mtime))
    return sorted(out, key=lambda x: -x[1])


def archive() -> list[str]:
    files = list(rag_answer.CACHE.glob("*.pkl")) if rag_answer.CACHE.exists() else []
    stamp = (len(files), max((f.stat().st_mtime for f in files), default=0))
    return [q for q, _ in _archive(stamp)]


def submit(question: str, lang: str) -> None:
    question = question.strip()
    if not question:
        return
    for jid in st.session_state.history:  # already asked and still running: do not ask twice
        j = jobs().get(jid)
        if j and j["question"] == question and not j["future"].done():
            return
    jid = uuid.uuid4().hex[:10]
    job = {"question": question, "lang": lang, "stage": "queued", "start": time.time()}
    saved = rag_answer.cached(question)
    if saved is not None and rag_answer.degenerate_at(saved.text) is not None:
        saved = None  # a broken answer saved by older code: ask again
    if saved is not None:  # answered before: ready at once, not queued behind a running question
        if not saved.error:  # the citation check of the current code, not the one saved with the answer
            saved.check = rag_answer.Assistant.check(saved)
        job["future"], job["saved"] = Future(), True
        job["future"].set_result(saved)
    else:
        job["future"], job["saved"] = worker().submit(answer_question, job), False
    jobs()[jid] = job
    st.session_state.history.insert(0, jid)


# ------------------------------------------------------------ helpers

def day(d, lang: str) -> str:
    d = pd.Timestamp(d)
    return f"{d.day} {MONTHS[lang][d.month - 1]} {d.year}"


def house_name(h: str, t: dict) -> str:
    return t["chamber"] if h == "chamber" else t["senate"]


@st.cache_data(show_spinner=False)
def issue_names() -> dict:
    i = pd.read_csv(Path(__file__).resolve().parent.parent / "reference" / "issues.csv", dtype=str,
                    keep_default_na=False)
    return {"it": dict(zip(i["issue_id"], i["name_it"])), "en": dict(zip(i["issue_id"], i["name"]))}


def issue_name(issue: str, lang: str) -> str:
    """The name of an issue of the codebook in the page's language (the plan has its id)."""
    return issue_names()[lang].get(issue, issue)


def answer_html(text: str) -> str:
    """The answer as Markdown, with citations as small labels (the model's text is escaped first).
    A run of citations ("[1], [3], [V2]" or "[1, 3]") becomes labels side by side, attached to the
    word before it; the punctuation right after it goes before the labels, as with footnote marks."""
    text = html.escape(text, quote=False)
    cite = r"\[[VAFTRCM]?\d+(?:\s*,\s*[VAFTRCM]?\d+)*\]"
    return re.sub(rf"[ \t]*({cite}(?:\s*,?\s*{cite})*)([.,;:]?)",
                  lambda m: m.group(2) + "".join(f'<span class="cite">{c}</span>'
                                                 for c in re.findall(r"[VAFTRCM]?\d+", m.group(1))),
                  text)


def as_markdown(a: Answer, t: dict, lang: str) -> str:
    out = [f"# {a.question}", "", a.text, ""]
    if len(a.passages):
        out += [f"## {t['md_sources']}", ""]
        for i, r in enumerate(a.passages.itertuples(), 1):
            out += [f"**[{i}] {r.label}**", "", r.text, ""]
    if len(a.rollcalls):
        out += [f"## {t['md_votes']}", ""]
        for i, r in enumerate(a.rollcalls.itertuples(), 1):
            abst = 0 if pd.isna(r.abstain) else int(r.abstain)
            out += [f"**[V{i}]** {house_name(r.house, t)}, {day(r.date, lang)}: {r.title} — "
                    f"{t['approved'] if r.approved else t['rejected']}, {r.yes} {t['yes']}, {r.no} {t['no']}, "
                    f"{abst} {t['abstain']} ({r.rollcall_id})", ""]
    for x in getattr(a, "analysis", []):
        out += [f"## {x['key']} · {x.get('titles', {}).get(lang, x['title'])}", "", x["source"], ""]
    return "\n".join(out)


# ------------------------------------------------------------ showing an answer

def show_check(a: Answer, t: dict) -> None:
    c = a.check
    if not c:
        return
    if c["invalid"]:
        st.warning(t["bad_cites"].format(c=", ".join(c["invalid"])), icon=":material/error:")
    if c.get("unverified_quotes"):
        quotes = "; ".join(f"«{q}»" for q in c["unverified_quotes"])
        st.warning(t["bad_quotes"].format(q=quotes), icon=":material/error:")
    if not c["cited"]:
        st.warning(t["no_cites"], icon=":material/error:")
    if c.get("degenerate"):
        st.warning(t["truncated"], icon=":material/error:")
    if c["uncited_sentences"]:
        with st.expander(t["uncited"].format(n=len(c["uncited_sentences"]))):
            for s in c["uncited_sentences"]:
                st.markdown(f"- {s}")


def show_passages(a: Answer, t: dict, lang: str) -> None:
    cited = set(a.check.get("cited", [])) if a.check else set()
    for i, r in enumerate(a.passages.itertuples(), 1):
        with st.container(border=True):
            who = r.speaker.title() if isinstance(r.speaker, str) else "?"
            group = f" ({r.group})" if isinstance(r.group, str) else ""
            role = f" · {r.role[0].lower()}{r.role[1:]}" if isinstance(r.role, str) and r.role else ""
            tag = f'<span class="tag">{t["cited"]}</span>' if str(i) in cited else ""
            kind = t["motion"] if r.source == "motion" else (t["vote_statement"] if r.is_vote_statement else "")
            st.markdown(f'<div class="src-head"><span class="cite">{i}</span> {html.escape(who + group)}'
                        f'{html.escape(role)}{tag}</div>', unsafe_allow_html=True)
            debate = " - ".join(x for x in (r.item, r.subitem) if isinstance(x, str) and x) or (r.title or "")
            sub = " · ".join(x for x in (house_name(r.house, t), day(r.date, lang), kind) if x)
            st.markdown(f'<div class="src-sub">{html.escape(sub)}<br>{html.escape(debate[:220])}</div>',
                        unsafe_allow_html=True)
            excerpt = r.text if len(r.text) <= 420 else r.text[:420].rsplit(" ", 1)[0] + " …"
            st.write(excerpt)
            if len(r.text) > 420:
                with st.expander(t["full_text"]):
                    st.write(r.text)


@st.cache_data(show_spinner=False, max_entries=64)
def members(rollcall_id: str, house: str) -> tuple[pd.Series, pd.DataFrame]:
    return hemicycle.load(assistant().votes, rollcall_id, house)


def party_chart(m: pd.DataFrame, t: dict, lang: str) -> alt.Chart:
    cats = dict(zip(["yes", "no", "abstain"], t["cats"][:3]))
    names = FAMILY_NAMES[lang]
    d = m.assign(vote=m["choice"].map(cats).fillna(t["cats"][3]), party=m["family"].map(names).fillna(t["no_group"]))
    counts = d.groupby(["party", "vote"]).size().reset_index(name="n")
    order = [names[f] for f in hemicycle.SEAT_ORDER if f in names] + [t["no_group"]]
    return alt.Chart(counts).mark_bar(cornerRadiusEnd=3).encode(
        y=alt.Y("party:N", sort=order, title=None, axis=alt.Axis(labelOverlap=False, labelLimit=220)),
        x=alt.X("n:Q", title=t["chart_x"]),
        color=alt.Color("vote:N", scale=alt.Scale(domain=t["cats"], range=COLORS), title=None,
                        legend=alt.Legend(orient="top")),
        order=alt.Order("vote_order:Q"),
        tooltip=[alt.Tooltip("party:N", title=" "), alt.Tooltip("vote:N", title=" "),
                 alt.Tooltip("n:Q", title=t["chart_x"])],
    ).transform_calculate(vote_order=f"indexof({json.dumps(t['cats'])}, datum.vote)").properties(height=alt.Step(24))


def show_rollcalls(a: Answer, t: dict, lang: str, jid: str) -> None:
    for i, r in enumerate(a.rollcalls.itertuples(), 1):
        with st.container(border=True):
            subject = (r.bill if isinstance(r.bill, str) and r.bill
                       else r.description if isinstance(r.description, str) else "")
            outcome = t["approved"] if r.approved else t["rejected"]
            abst = 0 if pd.isna(r.abstain) else int(r.abstain)
            st.markdown(f'<div class="src-head"><span class="cite">V{i}</span> {house_name(r.house, t)}, '
                        f'{day(r.date, lang)} · {html.escape(str(r.title))}</div>', unsafe_allow_html=True)
            if subject and subject != r.title:
                st.markdown(f'<div class="src-sub">{html.escape(subject[:300])}</div>', unsafe_allow_html=True)
            st.markdown(f"**{outcome.capitalize()}**: {r.yes} {t['yes']}, {r.no} {t['no']}, {abst} {t['abstain']}")
            if r.is_secret:
                st.info(t["secret"], icon=":material/lock:")
            if r.confidence_on_rejection:
                st.info(t["rejection"], icon=":material/info:")
            try:
                rc, m = members(r.rollcall_id, r.house)
            except Exception:  # noqa: BLE001 - a missing roll call must not break the answer
                st.caption(t["hemi_err"])
                continue
            if not r.is_secret:
                st.altair_chart(party_chart(m, t, lang), use_container_width=True)
            if st.toggle(t["show_hemi"], key=f"hemi_{jid}_{r.rollcall_id}"):
                components.html(hemicycle.page(rc, m, lang), height=820, scrolling=True)


def show_plan(a: Answer, t: dict, lang: str) -> None:
    st.write(t["how_intro"])
    p, names, lines = a.plan, FAMILY_NAMES[lang], []

    def where(x: dict) -> list[str]:
        out = [house_name(x["house"], t) if x.get("house") else t["both_houses"]]
        try:
            span = " ".join(s for s in (f"{t['from']} {day(x['date_from'], lang)}" if x.get("date_from") else "",
                                        f"{t['to']} {day(x['date_to'], lang)}" if x.get("date_to") else "") if s)
        except ValueError:
            span = ""
        return out + ([span] if span else [])

    if isinstance(p.get("texts"), dict):
        x = p["texts"]
        bits = [f"«{x.get('query') or a.question}»", *where(x),
                ", ".join(names.get(f, f) for f in x.get("families") or []) or t["all_parties"]]
        if x.get("speaker"):
            bits.append(str(x["speaker"]).title())
        if x.get("vote_statements"):
            bits.append(t["only_vs"])
        if x.get("source") == "motion":
            bits.append(t["only_motions"])
        lines.append(f"**{t['how_texts']}**: " + " · ".join(bits))
    if isinstance(p.get("votes"), dict):
        x = p["votes"]
        bits = [f"{t['words']} «{x['text']}»" if x.get("text") else t["debate_days"], *where(x)]
        if x.get("final"):
            bits.append(t["final"])
        if x.get("confidence"):
            bits.append(t["conf_votes"])
        lines.append(f"**{t['how_votes']}**: " + " · ".join(bits))
    if isinstance(p.get("agreement"), dict):
        x = p["agreement"]
        parties = [names.get(f, f) for f in (x.get("family"), x.get("other")) if f]
        lines.append(f"**{t['how_agree']}**: " + " · ".join(parties))
    if isinstance(p.get("confidence_support"), dict):
        x = p["confidence_support"]
        lines.append(f"**{t['how_conf']}**: " + " · ".join(
            s for s in (x.get("government"), house_name(x["house"], t) if x.get("house") else "") if s))
    for key in ("trend", "role", "cohesion", "record"):
        x = p.get(key)
        if isinstance(x, dict):
            what = [names.get(x["family"], x["family"]) if x.get("family") else "",
                    issue_name(x["issue"], lang) if x.get("issue") else "",
                    *(str(x[k]) for k in ("government", "name", "text") if x.get(k))]
            lines.append(f"**{t['how_' + key]}**: " + " · ".join(w for w in what if w))
    if lines:
        st.markdown("\n".join(f"- {line}" for line in lines))
    with st.expander(t["raw"]):
        st.json(a.plan)
    st.caption(t["models"].format(m=", ".join(MODEL_NAMES.get(m, m) for m in dict.fromkeys(a.models)), s=a.seconds))


def pct(x, digits: int = 0) -> str:
    """A share (0-1) as a percentage; empty when missing."""
    return "" if pd.isna(x) else f"{100 * float(x):.{digits}f}%"


def count(x) -> str:
    return "" if pd.isna(x) else str(int(x))


def data_head(key: str, title: str, cited: set, t: dict) -> None:
    """The heading of a data card, as for passages and roll calls: label, title, cited or not."""
    tag = f'<span class="tag">{t["cited"]}</span>' if key in cited else ""
    st.markdown(f'<div class="src-head"><span class="cite">{key}</span> {html.escape(title)}{tag}</div>',
                unsafe_allow_html=True)


def share_chart(d: pd.DataFrame, x: str, y: str, color: str, t: dict, sort: list | None = None) -> alt.Chart:
    """Bars of a share (0-1) per row, coloured by the party's role: the same look as the vote charts."""
    roles = [t["majority"], t["opposition"]]
    return alt.Chart(d).mark_bar(cornerRadiusEnd=3).encode(
        y=alt.Y(f"{y}:N", sort=sort or None, title=None, axis=alt.Axis(labelLimit=260)),
        x=alt.X(f"{x}:Q", title=None, scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
        color=alt.Color(f"{color}:N", scale=alt.Scale(domain=roles, range=COLORS[:1] + COLORS[2:3]), title=None,
                        legend=alt.Legend(orient="top")),
        tooltip=[alt.Tooltip(f"{y}:N", title=" "), alt.Tooltip(f"{x}:Q", format=".0%", title=" ")],
    ).properties(height=alt.Step(24))


def table(d: pd.DataFrame) -> None:
    st.dataframe(d, hide_index=True, use_container_width=True)


def analysis_card(x: dict, t: dict, lang: str) -> None:
    """One analysis ([T1] trend, [R1] majority and opposition, [C1] cohesion, [M1] a member's record):
    a chart where it helps, a table with the labels of the page's language, and the text given to
    the model."""
    c, d = t["col"], x["table"]
    titles = x.get("titles", {})
    pro_col = c["pro"].format(pro=titles.get("pro", {}).get(lang, "+"))
    house = d["house"].map(lambda h: house_name(h, t)) if "house" in d else None

    def role(in_majority) -> str:
        return t["majority"] if in_majority else t["opposition"]

    if x["kind"] == "trend":
        show = pd.DataFrame({c["government"]: d["government"],
                             c["period"]: [f"{f:%m/%Y}–{last:%m/%Y}" for f, last in zip(d["first"], d["last"])],
                             c["role"]: d["majority"].map(lambda m: role(m >= 0.5)), pro_col: d["pro_share"],
                             c["documents"]: d["documents"]})
        st.altair_chart(share_chart(show, pro_col, c["government"], c["role"], t, list(show[c["government"]])),
                        use_container_width=True)
        table(show.assign(**{pro_col: show[pro_col].map(pct)}))
    elif x["kind"] == "role" and "role" in d:
        show = pd.DataFrame({c["role"]: d["role"].map(lambda r: role(r == "majority")), pro_col: d["pro_share"],
                             c["documents"]: d["documents"], c["government"]: d["governments"]})
        st.altair_chart(share_chart(show, pro_col, c["role"], c["role"], t), use_container_width=True)
        table(show.assign(**{pro_col: show[pro_col].map(pct)}))
    elif x["kind"] == "role":
        show = pd.DataFrame({c["government"]: d["government"] + " · " + house, c["role"]: d["majority"].map(role),
                             c["with_line"]: d["with_line"], c["rollcalls"]: d["rollcalls"]})
        st.altair_chart(share_chart(show, c["with_line"], c["government"], c["role"], t, list(show[c["government"]])),
                        use_container_width=True)
        table(show.assign(**{c["with_line"]: show[c["with_line"]].map(pct)}))
    elif x["kind"] == "cohesion":
        table(pd.DataFrame({c["house"]: house, c["month"]: d["month"], c["split"]: d["split"].map(pct),
                            c["dissent"]: d["dissent"].map(lambda v: pct(v, 1)),
                            c["lost"]: [f"{count(n)} {t['of']} {count(of)}"
                                        for n, of in zip(d["n_defeats"], d["n_all"])],
                            c["alarms"]: d["n_alarms"].map(lambda v: "" if pd.isna(v) or v == 0 else count(v))}))
    elif x["kind"] == "record" and "choice" in d:
        vote = {"yes": t["cats"][0], "no": t["cats"][1], "abstain": t["cats"][2]}
        table(pd.DataFrame({c["date"]: d["date"].map(lambda v: day(v, lang)), c["house"]: house,
                            c["title"]: d["title"], c["choice"]: d["choice"].map(vote).fillna(d["choice"]),
                            c["group"]: d["group"],
                            c["group_vote"]: d["family_position"].map(vote).fillna(d["family_position"])}))
    elif x["kind"] == "record":  # no vote against the group: the groups over time
        table(pd.DataFrame({c["house"]: house, c["leg"]: d["leg"], c["group"]: d["group_name"],
                            c["from"]: d["start"].map(lambda v: day(v, lang)),
                            c["to"]: d["end"].map(lambda v: "" if pd.isna(v) else day(v, lang))}))
    with st.expander(t["analysis_text"]):
        st.text(x["source"])


def show_data(a: Answer, t: dict, lang: str) -> None:
    """The figures behind the answer, one card each, like the passages and the roll calls."""
    names, c = FAMILY_NAMES[lang], t["col"]
    cited = set(a.check.get("cited", [])) if a.check else set()
    analysis = getattr(a, "analysis", [])  # answers saved before the analyses have none
    if not a.agreement.empty:
        with st.container(border=True):
            data_head("A1", t["agreement"], cited, t)
            d = a.agreement
            table(pd.DataFrame({c["house"]: d["house"].map(lambda h: house_name(h, t)), c["period"]: d["period"],
                                c["party"]: d["other_family"].map(names).fillna(d["other_family"]),
                                c["agree"]: d["agree"].map(pct), c["rollcalls"]: d["rollcalls"]}))
    if not a.confidence.empty:
        with st.container(border=True):
            data_head("F1", t["confidence"], cited, t)
            d = a.confidence
            table(pd.DataFrame({c["government"]: d["government"],
                                c["house"]: d["house"].map(lambda h: house_name(h, t)),
                                c["party"]: d["family"].map(names).fillna(d["family"]),
                                c["supported"]: [f"{count(s)} {t['of']} {count(n)}"
                                                 for s, n in zip(d["supported"], d["confidence_votes"])]}))
    for x in analysis:
        with st.container(border=True):
            data_head(x["key"], x.get("titles", {}).get(lang, x["title"]), cited, t)
            analysis_card(x, t, lang)
    if a.agreement.empty and a.confidence.empty and not analysis:
        st.write(t["no_data"])


def show_answer(a: Answer, job: dict, jid: str, t: dict, lang: str) -> None:
    st.markdown(f'<div class="answer">{answer_html(a.text)}</div>', unsafe_allow_html=True)
    c = a.check or {}
    bits = []
    if a.models:
        bits.append(t["meta"].format(m=MODEL_NAMES.get(a.models[-1], a.models[-1]), s=round(sum(a.seconds.values()))))
    if job.get("saved"):
        bits.append(t["saved"])
    if c.get("cited") and not c.get("invalid") and not c.get("unverified_quotes"):
        bits.append(t["ok"] + (f", {t['quotes_ok'].format(n=c['quotes'])}" if c.get("quotes") else ""))
    if bits:
        st.markdown(f'<div class="meta">{html.escape(" · ".join(bits))}</div>', unsafe_allow_html=True)
    show_check(a, t)
    analysis = getattr(a, "analysis", [])  # answers saved before the analyses have none
    if not (len(a.passages) or len(a.rollcalls) or not a.agreement.empty or not a.confidence.empty or analysis):
        return
    n_data = int(not a.agreement.empty) + int(not a.confidence.empty) + len(analysis)
    tabs = st.tabs([t["tab_sources"].format(n=len(a.passages)), t["tab_votes"].format(n=len(a.rollcalls)),
                    t["tab_data_n"].format(n=n_data), t["tab_how"]])
    with tabs[0]:
        if len(a.passages):
            show_passages(a, t, lang)
        else:
            st.write(t["no_passages"])
    with tabs[1]:
        if len(a.rollcalls):
            show_rollcalls(a, t, lang, jid)
        else:
            st.write(t["no_votes"])
    with tabs[2]:
        show_data(a, t, lang)
    with tabs[3]:
        show_plan(a, t, lang)
    st.download_button(t["download"], as_markdown(a, t, lang), file_name=f"risposta-{jid}.md", mime="text/markdown",
                       icon=":material/download:", key=f"dl_{jid}")


EVAL_ANSWERS = RAG / "eval" / "answers"
REFERENCE = ROOT / "reference"


@st.cache_data(show_spinner=False)
def evaluation() -> pd.DataFrame:
    """The 100 evaluation questions with their manual grades (reference/rag_*.csv)."""
    q = pd.read_csv(REFERENCE / "rag_questions.csv", dtype=str, keep_default_na=False)
    g = pd.read_csv(REFERENCE / "rag_manual_grades.csv", dtype=str, keep_default_na=False)
    return q.merge(g, on="id", how="left").set_index("id")


def show_evaluation(t: dict, lang: str) -> None:
    """The evaluation questions, each with its saved answer (data/rag/eval/answers/) and grade: no model."""
    ev = evaluation()
    if not EVAL_ANSWERS.exists():
        st.error(t["eval_missing"])
        return
    sets, grades = ev["set"].value_counts(), ev["grade"].value_counts()
    st.markdown(t["eval_intro"].format(test=sets.get("test", 0), holdout=sets.get("holdout", 0),
                                       analysis=sets.get("analysis", 0), correct=grades.get("correct", 0),
                                       partial=grades.get("partial", 0)))
    c1, c2 = st.columns(2)
    which_set = c1.selectbox(t["eval_set"], ["*", "test", "holdout", "analysis"],
                             format_func=lambda x: t["eval_all"] if x == "*" else t["sets"][x], key="eval_set")
    which_grade = c2.selectbox(t["eval_grade"], ["*"] + sorted(set(ev["grade"]) - {""}),
                               format_func=lambda x: t["eval_all"] if x == "*" else t["grades"].get(x, x),
                               key="eval_grade")
    shown = ev[((ev["set"] == which_set) | (which_set == "*")) & ((ev["grade"] == which_grade) | (which_grade == "*"))]
    qid = st.selectbox(t["eval_pick"], shown.index.tolist(), key="eval_pick",
                       format_func=lambda i: f"{i} · {shown.at[i, 'question']}")
    if not qid:
        return
    r = ev.loc[qid]
    st.markdown(f"#### {html.escape(r['question'])}")
    st.markdown(t["eval_head"].format(id=qid, set=t["sets"].get(r["set"], r["set"]),
                                      grade=t["grades"].get(r["grade"], r["grade"])))
    with st.expander(t["eval_expected"]):
        st.write(r["expected"] or "–")
        if r["note"]:
            st.caption(f"{t['eval_note']}: {r['note']}")
    a = rag_answer.cached_file(EVAL_ANSWERS / f"{qid}.pkl")
    if a is None:
        st.error(t["eval_missing"])
        return
    show_answer(a, {}, f"eval_{qid}", t, lang)


def show_job(jid: str, t: dict, lang: str) -> None:
    job = jobs().get(jid)
    if job is None:
        return
    st.markdown(f"#### {html.escape(job['question'])}")
    if not job["future"].done():
        elapsed = t["elapsed"].format(s=int(time.time() - job["start"]))
        st.markdown(f'<div class="pending">{t["stage"][job["stage"]]} · {elapsed}'
                    f'<br><small>{t["wait_note"]}</small></div>', unsafe_allow_html=True)
        return
    a = job["future"].result()
    if a.error:
        st.error(t["err"], icon=":material/cloud_off:")
        cols = st.columns([1, 1, 4])
        if cols[0].button(t["retry"], key=f"retry_{jid}", icon=":material/refresh:"):
            st.session_state.history.remove(jid)
            submit(job["question"], job["lang"])
            st.rerun()
        if cols[1].button(t["remove"], key=f"rm_{jid}"):
            st.session_state.history.remove(jid)
            st.rerun()
        return
    show_answer(a, job, jid, t, lang)


@st.fragment(run_every=2)
def pending(t: dict, lang: str) -> None:
    """Shows the questions still being answered; reruns the page when one is done."""
    running = [jid for jid in st.session_state.history if jid in jobs() and not jobs()[jid]["future"].done()]
    if not running:
        if st.session_state.get("_waiting"):
            st.session_state._waiting = False
            st.rerun()
        return
    st.session_state._waiting = True
    for jid in running:
        show_job(jid, t, lang)


# ------------------------------------------------------------ the page

if "history" not in st.session_state:
    st.session_state.history = []

lang = st.segmented_control("Language", ["en", "it"], default="en", label_visibility="collapsed",
                            format_func=lambda x: {"it": "Italiano", "en": "English"}[x], key="lang") or "en"
t = T[lang]
st.title(t["title"])
need([ROOT / "data" / "clean" / "rollcalls.parquet", ROOT / "data" / "analysis"], "python -m parliament.clean", lang)
mode = st.segmented_control("View", ["ask", "eval"], default="ask", format_func=lambda m: t["mode"][m],
                            label_visibility="collapsed", key="ask_mode") or "ask"
if mode == "eval":
    show_evaluation(t, lang)
    st.stop()
st.write(t["intro"])
index_ok = not missing([RAG / "search.sqlite", RAG / "chunks.parquet",
                        RAG / "embeddings" / "BAAI__bge-m3" / "vectors.npy"])
if not index_ok:
    st.info(t["no_index"])
key_ok = warn_no_key(lang) and index_ok  # without them, only the saved answers can be read

with st.expander(t["about"]):
    cols = st.columns(2)
    cols[0].markdown(f"**{t['side_data']}**\n\n{t['side_text']}")
    cols[1].markdown(f"**{t['side_how']}**\n\n{t['side_how_text']}")
    st.caption(t["side_warn"])

with st.form("ask", border=False, clear_on_submit=True):
    question = st.text_input(t["field"], placeholder=t["placeholder"], max_chars=400)
    if st.form_submit_button(t["ask"], type="primary", disabled=not key_ok):
        submit(question, lang)

example = st.pills(t["examples"], t["examples_list"], key=f"ex_{lang}_{len(st.session_state.history)}",
                   disabled=not key_ok)
if example:
    submit(example, lang)
    st.rerun()

saved = archive()
if saved:
    with st.expander(t["archive"].format(n=len(saved))):
        old = st.selectbox(t["archive_pick"], saved, index=None, placeholder=t["archive_pick"],
                           label_visibility="collapsed", key=f"arch_{len(st.session_state.history)}")
        if old:
            submit(old, lang)
            st.rerun()

pending(t, lang)
done = [jid for jid in st.session_state.history if jid in jobs() and jobs()[jid]["future"].done()]
for jid in done:
    st.divider()
    show_job(jid, t, lang)
