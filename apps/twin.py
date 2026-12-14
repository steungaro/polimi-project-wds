"""Digital Parliament (parliament.twin.twin): the demo page, in English and Italian.

Run from the project folder (needs data/twin/ built and GEMINI_API_KEY in .env):
    .venv/bin/streamlit run apps/twin.py

Pick a real motion (listed by the short titles of parliament.twin.titles) and what the simulator
knows about it: the text only, the text and who signed it (a motion not yet voted), or also the
government's opinion given in the house before the vote. The models are called only when the
button is pressed. The simulator sees the motion as it stood on the day it was voted, with its own
vote and every later vote hidden. Gemini Decision 1 answers twice (with and without the families'
records and the day's other motions), and parliament.twin.stack weighs its answers with the
statistics of the earlier votes: that is each family's predicted vote, with how sure it is. Gemini
3.5 Flash Lite writes one sentence on why, citing the earlier motions shown. The page shows the
predicted hemicycle and each family's vote; a second tab shows how the vote really went.

The third view, the evaluated motions, reads only what the evaluation saved (data/twin/stack.parquet
and the precedents in data/twin/eval/): the final prediction of each family on the 765 motions the
report measures, in each scenario, beside the real vote. It needs no key, no model and no index.

A text never voted is voted as if today in the Chamber: an example of reference/invented_motions.csv
(its vector from Colab, see parliament.twin.invented) or a text written on the page (its precedents
found by words, Twin.words_vector). Who signs it (the majority, the opposition or unknown) is a
hypothesis; its prediction is Decision 1's alone, and the seats are those of the last roll call.

The seats are those of the real roll call; families the simulator does not predict (the mixed group,
members without a group) are left blank. Below, each member one by one: their family's predicted vote
and the chance of being in the house on the day (parliament.twin.attendance), and for a real motion
how they voted.
"""

import dataclasses
import html
import json
import re
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from parliament.rag import hemicycle  # noqa: E402
from parliament.rag.answer import SHORT  # noqa: E402
from parliament.rag.votes import FAMILY_ORDER, Votes  # noqa: E402
from apps.checks import ROOT, missing, need, warn_no_key  # noqa: E402
from parliament.rag.embed import DEFAULT_MODEL, model_dir  # noqa: E402
from parliament.twin.attendance import ATTENDANCE, Attendance  # noqa: E402
from parliament.twin.baselines import PREDICTIONS  # noqa: E402
from parliament.twin.data import VOTES  # noqa: E402
from parliament.twin.evaluate import path as stored_path  # noqa: E402
from parliament.twin.records import RECORDS  # noqa: E402
from parliament.twin.opinion import POSITION as OPINION_IT  # noqa: E402
from parliament.twin.stack import SCENARIOS, Final  # noqa: E402
from parliament.twin.titles import TITLES  # noqa: E402
from parliament.twin.invented import text as invented_text  # noqa: E402
from parliament.twin.twin import MAX_TEXT, Prediction, Twin, explain  # noqa: E402

STACK = VOTES.parent / "stack.parquet"  # the final predictions of the evaluation (parliament.twin.stack)
MOTIONS = ROOT / "data" / "clean" / "motions.parquet"
EXAMPLE = "aic1_00675_17"  # the motion shown first: recognising the State of Palestine, Chamber, 2015

T = {
    "it": {
        "title": "Il Parlamento digitale",
        "intro": "Scegli una mozione vera. Il simulatore la legge com'era il giorno del voto, senza sapere come è "
                 "andata, e prevede come vota ogni partito.",
        "pick": "Mozione", "pick_ph": "Scrivi una parola per cercare…",
        "text": "Leggi la mozione",
        "q_scenario": "Cosa sa il simulatore?",
        "scenario": {"blind": "Solo il testo",
                     "future": "Il testo e chi l'ha presentata ({s}): come per un voto futuro",
                     "debate": "Il testo, chi l'ha presentata ({s}) e il parere del Governo in Aula ({o}): come il "
                               "giorno del voto"},
        "no_opinion": "Il parere del Governo su questa mozione non è stato trovato nei resoconti.",
        "go": "Calcola la previsione",
        "stale": "Hai cambiato le risposte: premi «Calcola la previsione» per aggiornarla.",
        "working": "Il simulatore sta votando…",
        "no_reasons": "Il perché dei voti non è arrivato: il modello che lo scrive (Gemini 3.5 Flash Lite) è "
                      "sovraccarico. I voti restano validi.",
        "retry_reasons": "Riprova a scrivere il perché",
        "error": "Il modello non ha risposto: il servizio gratuito di Google può essere sovraccarico. Riprova tra "
                 "poco.",
        "tab_pred": "Previsione", "tab_real": "Com'è andata",
        "context": "{h}, {d} · {g}",
        "pred_head": "Il simulatore prevede: **{o}**",
        "real_head": "È stata **{o}**. Il simulatore ha indovinato il voto di **{k} partiti su {n}**.",
        "approved": "approvata", "rejected": "respinta",
        "majority": "maggioranza", "opposition": "opposizione",
        "vote_word": {"yes": "sì", "no": "no", "abstain": "astenuto"},
        "sure": "sicuro al {p}%",
        "not_voting": "non ha votato",
        "cat": {"yes": "Sì", "no": "No", "abstain": "Astenuti", "away": "Non previsti", "absent": "Assenti"},
        "blank": "In bianco i parlamentari del gruppo misto e senza gruppo, che il simulatore non prevede.",
        "precedents": "Le {n} mozioni precedenti che il simulatore ha letto",
        "prec_line": "**[P{i}]** {d}, {h} · di {s} · {o}. {summary}",
        "about": "Come funziona e quanto è affidabile",
        "about_text": "Il simulatore riceve il testo della mozione, la data, il governo in carica, quali partiti lo "
                      "sostengono e le 10 mozioni precedenti più vicine per argomento, con il voto di ogni partito; in "
                      "una seconda lettura anche come ha votato finora ogni partito in quel governo e le altre "
                      "mozioni del giorno. Gemini Decision 1 risponde alle due letture, e le sue risposte sono pesate "
                      "con le statistiche dei voti precedenti (l'accordo con chi ha presentato la mozione, il voto "
                      "con la maggioranza, il termometro della maggioranza…). Gemini 3.5 Flash Lite scrive il perché. "
                      "Il voto vero e quelli successivi restano nascosti.\n\n"
                      "Su 765 mozioni con il voto nascosto indovina l'82% dei voti dei partiti con il solo testo, "
                      "l'84,5% sapendo chi l'ha presentata, l'86% sapendo anche il parere del Governo; il miglior modello "
                      "statistico si ferma al 66-73%. Quando è sicuro almeno al 90% (più di metà dei voti) indovina "
                      "il 96-97%. Sbaglia soprattutto i voti dell'opposizione.",
        "summary_note": "",
        "q_kind": "Cosa vuoi far votare?", "kind": {"real": "Una mozione vera", "invented": "Un testo inventato",
                                                         "evaluated": "Le mozioni valutate"},
        "inv_intro": "Un testo che il Parlamento non ha mai votato. Il simulatore lo legge come se fosse votato "
                     "oggi, con i partiti e il governo di oggi.",
        "inv_pick": "Testo da votare", "inv_ph": "Scrivi il testo della mozione, o scegli un esempio…",
        "inv_short": "Scrivi almeno una frase su cosa chiede la mozione (per esempio: «Impegna il Governo a "
                     "costruire il ponte sullo Stretto di Messina»).",
        "inv_words": "Testo scritto da te: il simulatore trova le mozioni precedenti dalle parole del testo, non dal "
                     "suo significato come per gli esempi, quindi la previsione è più approssimativa. Controlla qui "
                     "sotto quali precedenti ha letto.",
        "q_sponsor": "Chi la presenta?",
        "side": {"unknown": "Non si sa", "majority": "La maggioranza", "opposition": "L'opposizione"},
        "inv_head": "Se fosse votata oggi, il simulatore prevede: **{o}**",
        "inv_note": "Per un testo inventato il simulatore usa la sola risposta di Gemini Decision 1, senza il peso "
                    "delle statistiche dei voti precedenti: sulle mozioni vere, così, indovina circa l'80% dei voti "
                    "dei partiti.",
        "reasons_no_key": "Il perché di ogni voto lo scrive Gemini 3.5 Flash Lite: senza chiave non c'è.",
        "arch_intro": "Le {n} mozioni su cui è misurato il Parlamento digitale: per ognuna la previsione finale di "
                      "ogni famiglia, calcolata senza sapere il voto, accanto al voto vero. Sono salvate: si vedono "
                      "senza chiave e senza modello.",
        "arch_table": {"scenario": "Cosa sa il simulatore", "right": "Voti delle famiglie giusti",
                       "sure": "Previsioni sicure almeno al 90%", "right_sure": "…di cui giuste"},
        "arch_scenario": {"blind": "Solo il testo", "future": "Il testo e chi l'ha presentata",
                          "debate": "Anche il parere del governo"},
        "arch_house": "Ramo", "arch_all": "Tutte", "arch_result": "Risultato",
        "arch_results": {"*": "Tutte", "wrong": "Con almeno un voto sbagliato", "right": "Tutte giuste"},
        "arch_none": "Nessuna mozione con questi filtri.",
        "out_families": "Non previsti: {f}. Queste famiglie non hanno una posizione sulla mozione: hanno votato meno "
                        "di 3 loro parlamentari (per esempio sono uscite dall'aula) o si sono divise a metà. Il "
                        "simulatore prevede solo le famiglie con una posizione.",
        "arch_stored": "Previsione salvata dalla valutazione: nessuna chiamata al modello. Il perché dei voti non c'è: "
                       "lo scrive Gemini 3.5 Flash Lite solo quando la previsione si calcola sulla pagina.",
        "only_sample": "Solo le {n} mozioni del campione di valutazione",
        "sample_note": "Per le mozioni del campione la previsione è quella calcolata per la valutazione, senza "
                       "nuove chiamate al modello; per le altre il modello viene chiamato.",
        "sample_no_key": "Senza chiave di Gemini qui si possono prevedere solo le mozioni del campione, con le "
                         "risposte già salvate: tutte insieme sono in «Le mozioni valutate».",
        "stored": "Previsione calcolata per la valutazione (risposte di Gemini Decision 1 salvate): è quella "
                  "misurata nel report.",
        "members": "I parlamentari uno per uno",
        "members_intro": "Chi vota segue il proprio partito 97 volte su 100: il voto previsto di ogni parlamentare è "
                         "quello del suo partito. Il simulatore stima anche quanto è probabile che sia in Aula, da "
                         "quante votazioni sulle mozioni ha votato nell'anno prima (indovina 78 presenze o assenze "
                         "su 100; dire sempre «presente» ne indovina 70). Chi si discosterà dal partito non si "
                         "riesce a prevedere: succede troppo di rado. Sotto il 50% di probabilità il simulatore lo "
                         "prevede assente, e tra parentesi c'è come voterebbe se ci fosse; «Giusto» guarda sia la "
                         "presenza sia il voto.",
        "expected": "Voti attesi, contando chi sarà probabilmente in Aula: **{y} sì, {n} no, {a} astenuti** su "
                    "{m} parlamentari.",
        "members_real": "Nella votazione vera erano in Aula {p} parlamentari su {m} (il simulatore ne attendeva {e}). "
                        "Presenza o assenza indovinata per **{a} su {n}**; chi era presente ha votato come il suo "
                        "partito previsto **{k} volte su {v}**. Presenza e voto insieme giusti per **{z} su {n}**.",
        "members_today": "I parlamentari sono quelli dell'ultima votazione in archivio ({d}).",
        "filter": "Partito", "all": "Tutti",
        "col": {"name": "Parlamentare", "group": "Gruppo", "pred": "Previsto", "chance": "In Aula",
                "real": "Vero", "ok": "Giusto"},
        "absent_word": "assente", "none_word": "non previsto", "if_there": "assente ({v})",
        "no_attendance": "I parlamentari uno per uno non sono disponibili: manca data/twin/attendance.parquet "
                         "(si crea in 20 secondi con `python -m parliament.twin.attendance`).",
    },
    "en": {
        "title": "Digital Parliament",
        "intro": "Pick a real motion. The simulator reads it as it stood on the day of the vote, without knowing how it "
                 "went, and predicts how each party votes.",
        "pick": "Motion", "pick_ph": "Type a word to search…",
        "text": "Read the motion",
        "q_scenario": "What does the simulator know?",
        "scenario": {"blind": "The text only",
                     "future": "The text and who signed it ({s}): as for a vote to come",
                     "debate": "The text, who signed it ({s}) and the government's opinion in the house ({o}): as "
                               "on the day of the vote"},
        "no_opinion": "The government's opinion on this motion was not found in the reports.",
        "go": "Compute the prediction",
        "stale": "You changed the answers: press “Compute the prediction” to update it.",
        "working": "The simulator is voting…",
        "no_reasons": "The reasons did not come: the model that writes them (Gemini 3.5 Flash Lite) is overloaded. "
                      "The votes stand.",
        "retry_reasons": "Try writing the reasons again",
        "error": "The model did not answer: Google's free service may be overloaded. Try again shortly.",
        "tab_pred": "Prediction", "tab_real": "How it went",
        "context": "{h}, {d} · {g}",
        "pred_head": "The simulator predicts: **{o}**",
        "real_head": "It was **{o}**. The simulator got **{k} of {n} parties** right.",
        "approved": "approved", "rejected": "rejected",
        "majority": "majority", "opposition": "opposition",
        "vote_word": {"yes": "yes", "no": "no", "abstain": "abstains"},
        "sure": "{p}% sure",
        "not_voting": "did not vote",
        "cat": {"yes": "Yes", "no": "No", "abstain": "Abstain", "away": "Not predicted", "absent": "Absent"},
        "blank": "Blank: members of the mixed group and without a group, whom the simulator does not predict.",
        "precedents": "The {n} earlier motions the simulator read",
        "prec_line": "**[P{i}]** {d}, {h} · by {s} · {o}. {summary}",
        "about": "How it works and how reliable it is",
        "about_text": "The simulator gets the text of the motion, the date, the government in office, which parties "
                      "support it and the 10 earlier motions closest in subject, with every party's vote; in a "
                      "second reading also how each party has voted so far under that government and the day's "
                      "other motions. Gemini Decision 1 answers both readings, and its answers are weighed with the "
                      "statistics of earlier votes (agreement with the sponsor, votes with the majority, the "
                      "majority's thermometer…). Gemini 3.5 Flash Lite writes why. The real vote and every later one "
                      "stay hidden.\n\n"
                      "On 765 motions with their votes hidden it gets 82% of the parties' votes right from the text "
                      "only, 84.5% knowing who signed the motion, 86% knowing also the government's opinion; the best "
                      "statistical model gets 66-73%. When at least 90% sure (more than half of the votes) it is "
                      "right 96-97% of the time. Most of its errors are on the opposition's votes.",
        "summary_note": "Motion texts and the reasons citing them are in Italian.",
        "q_kind": "What should Parliament vote on?", "kind": {"real": "A real motion", "invented": "An invented text",
                                                                  "evaluated": "The evaluated motions"},
        "inv_intro": "A text Parliament never voted on. The simulator reads it as if voted today, with today's "
                     "parties and government.",
        "inv_pick": "Text to vote on", "inv_ph": "Write the text of the motion, or pick an example…",
        "inv_short": "Write at least one sentence on what the motion asks (for example: «Impegna il Governo a "
                     "costruire il ponte sullo Stretto di Messina»).",
        "inv_words": "A text written by you: the simulator finds the earlier motions by the words of the text, not "
                     "by its meaning as for the examples, so the prediction is rougher. Check below which earlier "
                     "motions it read.",
        "q_sponsor": "Who signs it?",
        "side": {"unknown": "Unknown", "majority": "The majority", "opposition": "The opposition"},
        "inv_head": "If voted today, the simulator predicts: **{o}**",
        "inv_note": "For an invented text the simulator uses Gemini Decision 1's answer alone, without weighing it "
                    "with the statistics of earlier votes: on real motions that way it gets about 80% of the "
                    "parties' votes right.",
        "reasons_no_key": "The reason for each vote is written by Gemini 3.5 Flash Lite: without a key there is none.",
        "arch_intro": "The {n} motions the Digital Parliament is measured on: for each one the final prediction of "
                      "every family, computed without knowing the vote, beside the real vote. They are saved: they "
                      "can be seen without a key and without a model.",
        "arch_table": {"scenario": "What the simulator knows", "right": "Family votes right",
                       "sure": "Predictions at least 90% sure", "right_sure": "…of which right"},
        "arch_scenario": {"blind": "The text only", "future": "The text and who tabled it",
                          "debate": "Also the government's opinion"},
        "arch_house": "House", "arch_all": "All", "arch_result": "Result",
        "arch_results": {"*": "All", "wrong": "At least one vote wrong", "right": "All right"},
        "arch_none": "No motion with these filters.",
        "out_families": "Not predicted: {f}. These families have no position on the motion: fewer than 3 of their "
                        "members voted (for example they left the house) or they split evenly. The simulator "
                        "predicts only the families with a position.",
        "arch_stored": "Prediction saved by the evaluation: no call to the model. There are no reasons for the votes: "
                       "Gemini 3.5 Flash Lite writes them only when the prediction is computed on the page.",
        "only_sample": "Only the {n} motions of the evaluation sample",
        "sample_note": "For the motions of the sample the prediction is the one computed for the evaluation, with "
                       "no new call to the model; for the others the model is called.",
        "sample_no_key": "Without a Gemini key only the motions of the evaluation sample can be predicted here, "
                         "from the saved answers: all of them are under «The evaluated motions».",
        "stored": "Prediction computed for the evaluation (Gemini Decision 1's answers saved): the one the report "
                  "measures.",
        "members": "Members one by one",
        "members_intro": "A member who votes follows their party 97 times in 100: each member's predicted vote is "
                         "their party's. The simulator also estimates how likely each one is to be in the house, "
                         "from how many votes on motions they voted in over the year before (it gets 78 presences or "
                         "absences in 100 right; saying “present” every time gets 70). Who will break from their "
                         "party cannot be predicted: it happens too rarely. Below a 50% chance the simulator predicts "
                         "them absent, with how they would vote if there in brackets; «Right» looks at both the "
                         "presence and the vote.",
        "expected": "Expected votes, counting who will probably be in the house: **{y} yes, {n} no, {a} abstain** "
                    "of {m} members.",
        "members_real": "In the real vote {p} members of {m} were in the house (the simulator expected {e}). Presence "
                        "or absence right for **{a} of {n}**; those there voted like their party's prediction **{k} "
                        "times in {v}**. Presence and vote both right for **{z} of {n}**.",
        "members_today": "The members are those of the last roll call on record ({d}).",
        "filter": "Party", "all": "All",
        "col": {"name": "Member", "group": "Group", "pred": "Predicted", "chance": "In the house",
                "real": "Real", "ok": "Right"},
        "absent_word": "absent", "none_word": "not predicted", "if_there": "absent ({v})",
        "no_attendance": "Members one by one are not available: data/twin/attendance.parquet is missing (it takes "
                         "20 seconds with `python -m parliament.twin.attendance`).",
    },
}
HOUSES = {"chamber": {"it": "Camera", "en": "Chamber"}, "senate": {"it": "Senato", "en": "Senate"}}
OPINION_EN = {"favourable": "in favour", "reworded": "in favour if reworded", "against": "against",
              "house": "left to the house", "mixed": "in favour of some parts, against others"}
TODAY = f"{pd.Timestamp.today():%Y-%m-%d}"
# who signs an invented text, as the simulator reads it ("Presentata da: ...")
SIDE_SPONSOR = {"majority": "un gruppo della maggioranza", "opposition": "un gruppo dell'opposizione"}
MIN_TEXT = 30
CLASS = {"yes": "yes", "no": "no", "abstain": "abs", "away": "away"}
COLOR = {"yes": "#009E73", "no": "#D55E00", "abstain": "#5B6CC9"}

st.set_page_config(page_title="Digital Parliament", page_icon=":material/how_to_vote:", layout="centered",
                   initial_sidebar_state="collapsed")
st.markdown("""<style>
.party {margin: .15rem 0 .55rem; line-height: 1.45;}
.dot {display: inline-block; width: .7rem; height: .7rem; border-radius: 50%; margin-right: .35rem; vertical-align: 0;}
.why {color: #55554f; font-size: .92rem;}
.muted {color: #6b6b68; font-size: .88rem;}
.ok {color: #1f6e4a; font-weight: 600;} .ko {color: #b0440a; font-weight: 600;}
</style>""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Carico i voti e le mozioni… / Loading votes and motions…")
def twin() -> Twin:
    return Twin()


@st.cache_resource(show_spinner=False)
def votes() -> Votes:
    return Votes()


@st.cache_data(show_spinner=False)
def catalogue() -> pd.DataFrame:
    """The motions the simulator can predict (voted whole, with a stored vector), latest first."""
    t = twin()
    m = t.votes.drop_duplicates("motion_id")
    m = m[m["motion_id"].isin(t.vec.index)]
    m = m[["motion_id", "house", "date", "title", "sponsor_family", "approved", "rollcall_id"]]
    # Chamber titles only say "MOZIONE 1/00675 presentata da ...": short titles from
    # parliament.twin.titles, else the summary of what the motion asks
    summary = t.summary.reindex(m["motion_id"]).fillna("").to_numpy()
    short = (pd.read_csv(TITLES, dtype=str).set_index("motion_id") if TITLES.exists()
             else pd.DataFrame(columns=["title_it", "title_en"]))
    for lang_ in ("it", "en"):
        titles = short[f"title_{lang_}"].reindex(m["motion_id"]).to_numpy()
        m = m.assign(**{f"label_{lang_}": [a if isinstance(a, str) and a else b or str(c)
                                           for a, b, c in zip(titles, summary, m["title"])]})
    return m.sort_values("date", ascending=False).set_index("motion_id")


@st.cache_resource(show_spinner=False)
def final() -> Final:
    return Final()


@st.cache_resource(show_spinner=False)
def attendance() -> Attendance:
    return Attendance()


def stored(motion_id: str, scenario: str) -> dict | None:
    """Decision 1's answers to the scenario's two readings saved by the evaluation
    (data/twin/eval/, parliament.twin.evaluate), or None when one is missing."""
    answers = {}
    for v in SCENARIOS[scenario][0]:
        f = stored_path(motion_id, v)
        if not f.exists():
            return None
        answers[v] = {fam: x["probabilities"] for fam, x in json.loads(f.read_text())["votes"].items()}
    return answers


@st.cache_data(show_spinner=False)
def evaluated() -> set:
    """The motions of the evaluation sample with every scenario's answers saved."""
    return {m for m in catalogue().index if all(stored(m, s) is not None for s in ("blind", "future"))}


@st.cache_data(show_spinner=False, max_entries=64)
def predict(motion_id: str, scenario: str) -> dict:
    """Decision 1 on both readings of the scenario, weighed with the statistics (parliament.twin.stack).
    For a motion of the evaluation sample the answers saved by the evaluation are used, with no call
    to the model: the prediction is the one the report measures. If the second reading fails, Decision
    1's first answer stands."""
    tw = twin()
    variants, sponsor, with_opinion = SCENARIOS[scenario]
    opinion = tw.opinions.get(motion_id) if with_opinion else None
    # the opinion is in Decision 1's input only for the variants that had it; else it goes to stage 2 alone
    shown = opinion if any("opinion" in v for v in variants) else None
    saved = stored(motion_id, scenario)
    if saved is not None:
        p = tw.predict_motion(motion_id, sponsor, prompt_only=True, opinion=shown)  # precedents, no model
        return {"p": dataclasses.replace(p, votes=final().predict(motion_id, scenario, saved, opinion)),
                "stored": True}
    plain = tw.predict_motion(motion_id, sponsor, engine="decision", opinion=shown)
    if plain.error or not plain.votes:
        return {"p": plain}
    more = tw.predict_motion(motion_id, sponsor, engine="decision", opinion=shown, context=True)
    if more.error or not more.votes:
        return {"p": plain}
    answers = {v: {f: x["probabilities"] for f, x in r.votes.items()} for v, r in zip(variants, (plain, more))}
    return {"p": dataclasses.replace(plain, votes=final().predict(motion_id, scenario, answers, opinion))}


@st.cache_data(show_spinner=False, max_entries=64)
def reasons(motion_id: str, scenario: str, lang: str) -> dict:
    """Raises when the model does not answer, so that a failure is not cached (show_votes)."""
    why = explain(predict(motion_id, scenario)["p"], lang)
    if not why:
        raise ValueError("no reasons in the answer")
    return why


@st.cache_data(show_spinner=False, max_entries=64)
def predict_invented(choice: str, side: str) -> dict:
    """Decision 1 alone on an invented text, as if voted today in the Chamber (stage 2 needs the
    statistics of a real motion, which an invented one does not have). choice: an example of
    reference/invented_motions.csv, its vector from Colab, or a text written on the page, its
    precedents found by words (Twin.words_vector)."""
    tw = twin()
    sponsor = SIDE_SPONSOR.get(side)
    if choice in tw.invented.index:
        return {"p": tw.predict_invented(choice, TODAY, tw.invented.at[choice, "house"], sponsor)}
    return {"p": tw.predict(choice, TODAY, "chamber", sponsor, engine="decision", vector=tw.words_vector(choice))}


@st.cache_data(show_spinner=False, max_entries=64)
def reasons_invented(choice: str, side: str, lang: str) -> dict:
    why = explain(predict_invented(choice, side)["p"], lang)
    if not why:
        raise ValueError("no reasons in the answer")
    return why


@st.cache_data(show_spinner=False)
def latest_rollcall(house: str) -> str:
    """The last roll call on a motion in the house: its seats are today's."""
    v = twin().votes
    return v[v["house"] == house].sort_values("date")["rollcall_id"].iloc[-1]


@st.cache_data(show_spinner=False, max_entries=64)
def members(rollcall_id: str, house: str) -> pd.DataFrame:
    return hemicycle.load(votes(), rollcall_id, house)[1]


def opinion_name(o: str, lang: str) -> str:
    return OPINION_IT[o] if lang == "it" else OPINION_EN[o]


def party(f) -> str:
    return SHORT.get(f, f) if isinstance(f, str) else "?"


def hemicycle_html(m: pd.DataFrame, t: dict, lang: str, away: str = "away") -> str:
    counted = m["category"].value_counts()
    words = {**t["cat"], "away": t["cat"][away]}
    legend = "".join(
        f'<li><svg viewBox="0 0 12 12"><circle class="{CLASS[c]}" cx="6" cy="6" r="5"/></svg>{words[c]} '
        f'<b>{counted[c]}</b></li>' for c in CLASS if counted.get(c, 0))
    # the drawing leaves room above the arc for taller hemicycles: crop it
    svg = re.sub(r'viewBox="0 0 (\d+) (\d+)"', lambda g: f'viewBox="0 {0.22 * int(g[2]):.0f} {g[1]} '
                 f'{0.78 * int(g[2]):.0f}"', hemicycle.svg(m, lang=lang), count=1)
    # the page is light: keep the hemicycle light too, whatever the browser's colour scheme
    return (f'<!doctype html><html lang="{lang}" data-theme="light"><head><meta charset="utf-8">'
            f'<style>{hemicycle.CSS}html,body{{overflow:hidden}} body{{padding:0 0 4px;background:transparent}}'
            f' .legend{{margin:4px 0 0}}</style></head><body><main>{svg}'
            f'<ul class="legend">{legend}</ul></main></body></html>')


def dot(position: str) -> str:
    return f'<span class="dot" style="background:{COLOR.get(position, "#c4c4bf")}"></span>'


def party_line(f: str, p, t: dict, why: str = "", truth: str | None = None, show_truth: bool = False) -> str:
    v = p.votes[f]
    pos = v["position"]
    sure = round(100 * v.get("probabilities", {}).get(pos, 0))
    role = t[p.families.get(f, "opposition")]
    head = f'{dot(pos)}<b>{html.escape(party(f))}</b> <span class="muted">· {role}</span> · ' \
           f'{t["vote_word"][pos]} <span class="muted">({t["sure"].format(p=sure)})</span>'
    if show_truth:
        if truth is None:
            head += f' · <span class="muted">{t["not_voting"]}</span>'
        else:
            mark = "ok" if truth == pos else "ko"
            head += f' · <span class="{mark}">{"✓" if mark == "ok" else "✗ " + t["vote_word"][truth]}</span>'
    body = f'<div class="why">{html.escape(why)}</div>' if why and not show_truth else ""
    return f'<div class="party">{head}{body}</div>'


# ------------------------------------------------------------ the page

lang = st.segmented_control("Language", ["en", "it"], default="en", label_visibility="collapsed",
                            format_func=lambda x: {"it": "Italiano", "en": "English"}[x], key="lang") or "en"
t = T[lang]
st.title(t["title"])
BUILD = "python -m parliament.twin.data, baselines, records, stack (README, section \"Digital Parliament\")"
need([VOTES, STACK, MOTIONS], BUILD, lang)
# predicting needs the motions' vectors, from the retrieval index; the evaluated motions do not
INDEX = [PREDICTIONS, RECORDS, model_dir(DEFAULT_MODEL) / "vectors.npy", ROOT / "data" / "rag" / "chunks.parquet"]
key_ok = warn_no_key(lang)
can_predict = not missing(INDEX)
kind = st.segmented_control(t["q_kind"], ["real", "invented", "evaluated"],
                            default="real" if key_ok and can_predict else "evaluated", key="kind",
                            format_func=lambda k: t["kind"][k]) or "real"
if kind != "evaluated":
    need(INDEX, BUILD, lang)


def invented_page() -> None:
    """A text never voted, as if voted today: an example, or one written on the page. Who signs it
    is a hypothesis (the majority or the opposition)."""
    st.write(t["inv_intro"])
    tw = twin()
    ready = [i for i in tw.invented.index if i in tw.vec.index]
    titles = {i: tw.invented.at[i, f"title_{lang}"] for i in ready}
    choice = st.selectbox(t["inv_pick"], ready, index=None, placeholder=t["inv_ph"], key="inv_pick",
                          accept_new_options=True, format_func=lambda i: titles.get(i, i))
    if not choice:
        st.stop()
    written = choice not in tw.invented.index
    if written and len(choice.strip()) < MIN_TEXT:
        st.info(t["inv_short"])
        st.stop()
    if written:
        st.caption(t["inv_words"])
    else:
        with st.expander(t["text"]):
            st.write(invented_text(tw.invented.loc[choice]))
    side = st.radio(t["q_sponsor"], list(t["side"]), key="inv_side", horizontal=True,
                    format_func=lambda s: t["side"][s])
    key = ("invented", choice, side)
    if st.button(t["go"], type="primary", icon=":material/how_to_vote:", disabled=not key_ok):
        st.session_state.asked = key
    asked = st.session_state.get("asked")
    if not asked or asked[:2] != key[:2]:
        st.stop()
    if asked != key:
        st.info(t["stale"])
    with st.spinner(t["working"]):
        p = predict_invented(*asked[1:])["p"]
        why = get_reasons(lambda: reasons_invented(*asked[1:], lang)) if p.votes and not p.error else {}
    if p.error or not p.votes:
        st.error(t["error"])
        predict_invented.clear()
        st.stop()
    st.caption(t["context"].format(h=HOUSES[p.house][lang], d=f"{pd.Timestamp(p.date):%d/%m/%Y}", g=p.government))
    seats = members(latest_rollcall(p.house), p.house)
    pos = {f: v["position"] for f, v in p.votes.items()}
    pred = seats.assign(category=seats["family"].map(pos).fillna("away"))
    pred["choice"] = pred["category"]
    approved = (pred["category"] == "yes").sum() > (pred["category"] == "no").sum()
    st.markdown(t["inv_head"].format(o=t["approved"] if approved else t["rejected"]))
    st.iframe(hemicycle_html(pred, t, lang), height="content")
    st.caption(t["blank"])
    order = sorted(p.votes, key=FAMILY_ORDER.index)
    show_votes(p, order, why)
    st.caption(t["inv_note"])
    show_members(seats, p, real=False)
    show_precedents(p)
    st.stop()


def get_reasons(get) -> dict:
    """The reasons, or {} when the model does not answer (not cached, so the next run tries again)."""
    try:
        return get()
    except Exception:
        return {}


def show_votes(p, order: list, why: dict, saved: bool = False) -> None:
    """Each family's vote with its reason, all at once."""
    st.markdown("".join(party_line(f, p, t, why.get(f, "")) for f in order), unsafe_allow_html=True)
    if saved:
        return
    if not why and not key_ok:
        st.caption(t["reasons_no_key"])
    elif not why:
        st.caption(t["no_reasons"])
        st.button(t["retry_reasons"], icon=":material/refresh:", key="retry_reasons")


def show_members(seats: pd.DataFrame, p, real: bool) -> None:
    """Each member: their family's predicted vote and the chance of being in the house on the day,
    from the year before (parliament.twin.attendance); for a real motion also how they voted."""
    if not ATTENDANCE.exists():
        st.caption(t["no_attendance"])
        return
    pos = {f: v["position"] for f, v in p.votes.items()}
    m = seats.assign(pred=seats["family"].map(pos),
                     chance=attendance().frame(seats, p.house, p.date).to_numpy())
    with st.expander(t["members"]):
        st.caption(t["members_intro"])
        ex = {c: round(m.loc[m["pred"] == c, "chance"].sum()) for c in ("yes", "no", "abstain")}
        st.markdown(t["expected"].format(y=ex["yes"], n=ex["no"], a=ex["abstain"], m=len(m)))
        m["there"] = m["chance"] >= 0.5
        predicted = m["pred"].notna()
        if real:
            # right: absent when predicted absent; there and voting like the family when predicted there
            m["voted"] = m["choice"].isin(["yes", "no", "abstain"])
            m["ok"] = (m["voted"] == m["there"]) & (~m["voted"] | (m["choice"] == m["pred"]))
            on = m[predicted]
            st.markdown(t["members_real"].format(
                p=int(m["voted"].sum()), m=len(m), e=round(m["chance"].sum()), n=len(on),
                a=int((on["voted"] == on["there"]).sum()), v=int(on["voted"].sum()),
                k=int((on.loc[on["voted"], "choice"] == on.loc[on["voted"], "pred"]).sum()), z=int(on["ok"].sum())))
        else:
            st.caption(t["members_today"].format(d=f"{pd.Timestamp(p.date):%d/%m/%Y}"))
        fams = [f for f in FAMILY_ORDER if f in set(m["family"])] + sorted(set(m["family"]) - set(FAMILY_ORDER))
        pick = st.selectbox(t["filter"], ["*"] + fams, key="members_filter",
                            format_func=lambda f: t["all"] if f == "*" else party(f))
        if pick != "*":
            m = m[m["family"] == pick]
        c = t["col"]
        m = m.assign(_f=m["family"].map({f: i for i, f in enumerate(fams)})).sort_values(["_f", "acronym", "name"])
        vote = m["pred"].map(t["vote_word"])
        shown = vote.where(m["there"], vote.map(lambda w: t["if_there"].format(v=w)))
        out = pd.DataFrame({c["name"]: m["name"], c["group"]: m["acronym"],
                            c["chance"]: (100 * m["chance"]).round(),
                            c["pred"]: shown.where(m["pred"].notna(), t["none_word"])})
        if real:
            out[c["real"]] = m["choice"].map(t["vote_word"]).fillna(t["absent_word"])
            out[c["ok"]] = m["ok"].map({True: "✓", False: "✗"}).where(m["pred"].notna(), "")
        columns = {c["chance"]: st.column_config.ProgressColumn(c["chance"], format="%d%%", min_value=0,
                                                                max_value=100, width="small"),
                   c["group"]: st.column_config.TextColumn(c["group"], width="small")}
        st.dataframe(out, hide_index=True, width="stretch", column_config=columns)


def show_precedents(p) -> None:
    prec = p.precedents
    if len(prec):
        with st.expander(t["precedents"].format(n=len(prec))):
            for i, r in enumerate(prec.itertuples(), 1):
                st.markdown(t["prec_line"].format(
                    i=i, d=f"{r.date:%d/%m/%Y}", h=HOUSES[r.house][lang], s=party(r.sponsor_family),
                    o=t["approved"] if r.approved else t["rejected"], summary=html.escape(str(r.summary))))


def show_real(p, motion: pd.Series, motion_id: str, why: dict, saved: bool = False) -> None:
    """A real motion's prediction: the predicted hemicycle, the real one, each member, the precedents."""
    st.caption(t["context"].format(h=HOUSES[p.house][lang], d=f"{pd.Timestamp(p.date):%d/%m/%Y}", g=p.government))
    real = members(motion["rollcall_id"], motion["house"])
    pos = {f: v["position"] for f, v in p.votes.items()}
    pred = real.assign(category=real["family"].map(pos).fillna("away"))
    pred["choice"] = pred["category"]
    approved = (pred["category"] == "yes").sum() > (pred["category"] == "no").sum()
    mv = motion_votes()
    truth = mv[mv["motion_id"] == motion_id].set_index("family")["position"]
    order = sorted(p.votes, key=FAMILY_ORDER.index)

    tab_pred, tab_real = st.tabs([t["tab_pred"], t["tab_real"]])
    with tab_pred:
        st.markdown(t["pred_head"].format(o=t["approved"] if approved else t["rejected"]))
        st.iframe(hemicycle_html(pred, t, lang), height="content")
        st.caption(t["blank"])
        out = [f for f in FAMILY_ORDER if f in set(real["family"]) and f not in p.votes
               and f not in ("mixed", "m5s_splinters")]
        if out:
            st.caption(t["out_families"].format(f=", ".join(party(f) for f in out)))
        show_votes(p, order, why, saved)
    with tab_real:
        voted = [f for f in order if f in truth.index]
        hits = sum(truth[f] == pos[f] for f in voted)
        st.markdown(t["real_head"].format(o=t["approved"] if motion["approved"] else t["rejected"], k=hits, n=len(voted)))
        real_view = real.assign(category=real["category"].where(real["category"].isin(["yes", "no", "abstain"]), "away"))
        st.iframe(hemicycle_html(real_view, t, lang, away="absent"), height="content")
        st.markdown("".join(party_line(f, p, t, truth=truth.get(f), show_truth=True) for f in order),
                    unsafe_allow_html=True)

    show_members(real, p, real=True)
    show_precedents(p)
    with st.expander(t["about"]):
        st.write(t["about_text"])
        st.caption(t["summary_note"])


@st.cache_data(show_spinner=False)
def motion_votes() -> pd.DataFrame:
    return pd.read_parquet(VOTES)


@st.cache_data(show_spinner=False)
def saved_results() -> pd.DataFrame:
    """The final predictions of the evaluation (parliament.twin.stack) beside the real votes."""
    s = pd.read_parquet(STACK).dropna(subset=["stacked_blind"])
    return s.merge(motion_votes()[["motion_id", "family", "position"]], on=["motion_id", "family"], how="left")


@st.cache_data(show_spinner=False)
def labelled(ids: tuple) -> pd.DataFrame:
    """The motions with a short title in each language (parliament.twin.titles, else their summary), latest first."""
    m = motion_votes().drop_duplicates("motion_id")
    m = m[m["motion_id"].isin(ids)][["motion_id", "house", "date", "title", "sponsor_family", "approved",
                                     "rollcall_id", "government"]]
    summary = pd.read_csv(ROOT / "reference" / "motion_issues.csv", dtype=str,
                          keep_default_na=False).set_index("motion_id")["summary"]
    short = (pd.read_csv(TITLES, dtype=str).set_index("motion_id") if TITLES.exists()
             else pd.DataFrame(columns=["title_it", "title_en"]))
    sums = summary.reindex(m["motion_id"]).fillna("").to_numpy()
    for lang_ in ("it", "en"):
        titles = short[f"title_{lang_}"].reindex(m["motion_id"]).to_numpy()
        m = m.assign(**{f"label_{lang_}": [a if isinstance(a, str) and a else b or str(c)
                                           for a, b, c in zip(titles, sums, m["title"])]})
    return m.assign(summary=summary.reindex(m["motion_id"]).fillna("").to_numpy()).sort_values(
        "date", ascending=False).set_index("motion_id")


@st.cache_data(show_spinner=False)
def motion_texts() -> pd.DataFrame:
    return pd.read_parquet(MOTIONS, columns=["motion_id", "commitments", "premise"]).set_index("motion_id")


def saved_prediction(motion_id: str, scenario: str, cat: pd.DataFrame) -> Prediction:
    """The evaluation's prediction of a motion as a Prediction, with no model and no index: the
    families' final votes from stack.parquet, the precedents Decision 1 was shown from data/twin/eval/."""
    s = saved_results()
    rows = s[s["motion_id"] == motion_id]
    mv = motion_votes()
    fam = mv[mv["motion_id"] == motion_id]
    votes = {r.family: {"position": getattr(r, f"stacked_{scenario}"),
                        "probabilities": {getattr(r, f"stacked_{scenario}"): getattr(r, f"sure_{scenario}")}}
             for r in rows.itertuples() if isinstance(getattr(r, f"stacked_{scenario}"), str)}
    roles = {f: "majority" if m is True else "opposition" for f, m in zip(fam["family"], fam["family_majority"])}
    f = stored_path(motion_id, SCENARIOS[scenario][0][0])
    ids = json.loads(f.read_text()).get("precedents", []) if f.exists() else []
    prec = labelled(tuple(mv["motion_id"].unique())).reindex([i for i in ids])
    prec = prec.dropna(subset=["house"])
    m = cat.loc[motion_id]
    return Prediction(date=f"{m['date']:%Y-%m-%d}", house=m["house"], government=m["government"],
                      families=roles, precedents=prec, votes=votes, engine="saved")


def evaluated_page() -> None:
    """The motions the report measures, with the predictions saved by the evaluation: nothing is computed."""
    s = saved_results()
    st.write(t["arch_intro"].format(n=s["motion_id"].nunique()))
    c = t["arch_table"]
    rows = []
    for sc in ("blind", "future", "debate"):
        ok = s[f"stacked_{sc}"] == s["position"]
        sure = s[f"sure_{sc}"] >= 0.9
        rows.append({c["scenario"]: t["arch_scenario"][sc], c["right"]: f"{100 * ok.mean():.1f}%",
                     c["sure"]: f"{100 * sure.mean():.0f}%", c["right_sure"]: f"{100 * ok[sure].mean():.1f}%"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    scenario = st.radio(t["arch_table"]["scenario"], ["blind", "future", "debate"], index=1, horizontal=True,
                        key="arch_scenario", format_func=lambda x: t["arch_scenario"][x])
    cat = labelled(tuple(s["motion_id"].unique()))
    wrong = (s[f"stacked_{scenario}"] != s["position"]).groupby(s["motion_id"]).sum()
    hits = (s[f"stacked_{scenario}"] == s["position"]).groupby(s["motion_id"]).sum()
    c1, c2 = st.columns(2)
    house = c1.selectbox(t["arch_house"], ["*", "chamber", "senate"], key="arch_house",
                         format_func=lambda h: t["arch_all"] if h == "*" else HOUSES[h][lang])
    result = c2.selectbox(t["arch_result"], list(t["arch_results"]), key="arch_result",
                          format_func=lambda r: t["arch_results"][r])
    ids = [i for i in cat.index if (house == "*" or cat.at[i, "house"] == house)
           and (result == "*" or (wrong.get(i, 0) > 0) == (result == "wrong"))]
    if not ids:
        st.info(t["arch_none"])
        st.stop()
    motion_id = st.selectbox(
        t["pick"], ids, index=ids.index(EXAMPLE) if EXAMPLE in ids else 0, placeholder=t["pick_ph"], key="arch_pick",
        format_func=lambda i: f"{HOUSES[cat.at[i, 'house']][lang]} · {cat.at[i, 'date']:%d/%m/%Y} · "
                              f"{cat.at[i, f'label_{lang}']} · {hits.get(i, 0)}/{hits.get(i, 0) + wrong.get(i, 0)}")
    motion = cat.loc[motion_id]
    with st.expander(t["text"]):
        st.caption(motion["title"])
        m = motion_texts().loc[motion_id]
        st.write(f"Impegni: {m['commitments'] or ''}\n\nPremessa: {m['premise'] or ''}".strip()[:MAX_TEXT])
    st.caption(t["arch_stored"])
    show_real(saved_prediction(motion_id, scenario, cat), motion, motion_id, {}, saved=True)
    st.stop()


if kind == "invented":
    invented_page()
if kind == "evaluated":
    evaluated_page()
st.write(t["intro"])

cat = catalogue()
sample = evaluated()
if not key_ok:
    st.caption(t["sample_no_key"])
ids = cat.index.tolist()
motion_id = st.selectbox(
    t["pick"], ids, index=ids.index(EXAMPLE) if EXAMPLE in ids else 0, placeholder=t["pick_ph"], key="pick",
    format_func=lambda i: f"{HOUSES[cat.at[i, 'house']][lang]} · {cat.at[i, 'date']:%d/%m/%Y} · "
                          f"{cat.at[i, f'label_{lang}']}")
motion = cat.loc[motion_id]
with st.expander(t["text"]):
    st.caption(motion["title"])
    st.write(twin().motion_text(motion_id))

sponsor = motion["sponsor_family"]
real_op = twin().opinions.get(motion_id)
has_real_op = isinstance(real_op, str) and real_op in OPINION_EN
scenarios = ["blind"] + (["future", "debate"][:1 + has_real_op] if isinstance(sponsor, str) else [])
scenario = st.radio(t["q_scenario"], scenarios, index=scenarios.index("future") if "future" in scenarios else 0,
                    key=f"sc_{motion_id}", format_func=lambda s: t["scenario"][s].format(
                        s=party(sponsor), o=opinion_name(real_op, lang) if has_real_op else ""))
if not has_real_op:
    st.caption(t["no_opinion"])

# the models are called only on the button: each prediction costs requests on the free tier
key = (motion_id, scenario)
if st.button(t["go"], type="primary", icon=":material/how_to_vote:", disabled=not (key_ok or motion_id in sample)):
    st.session_state.asked = key
asked = st.session_state.get("asked")
if not asked or asked[0] != motion_id:
    st.stop()
if asked != key:
    st.info(t["stale"])
with st.spinner(t["working"]):
    got = predict(*asked)
    p = got["p"]
    why = get_reasons(lambda: reasons(*asked, lang)) if p.votes and not p.error and key_ok else {}
if p.error or not p.votes:
    st.error(t["error"])
    predict.clear()
    st.stop()
if got.get("stored"):
    st.caption(t["stored"])

show_real(p, motion, motion_id, why)
