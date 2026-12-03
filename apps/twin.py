"""Il Parlamento digitale / The digital Parliament (parliament.twin.twin).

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

The seats are those of the real roll call; families the simulator does not predict (the mixed group,
members without a group) are left blank.
"""

import dataclasses
import html
import re
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from parliament.rag import hemicycle  # noqa: E402
from parliament.rag.answer import SHORT  # noqa: E402
from parliament.rag.votes import FAMILY_ORDER, Votes  # noqa: E402
from parliament.twin.opinion import POSITION as OPINION_IT  # noqa: E402
from parliament.twin.stack import SCENARIOS, Final  # noqa: E402
from parliament.twin.titles import TITLES  # noqa: E402
from parliament.twin.twin import Twin, explain  # noqa: E402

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
                     "debate": "Anche il parere del Governo in Aula ({o})"},
        "no_opinion": "Il parere del Governo su questa mozione non è stato trovato nei resoconti.",
        "go": "Calcola la previsione",
        "stale": "Hai cambiato le risposte: premi «Calcola la previsione» per aggiornarla.",
        "working": "Il simulatore sta votando…",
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
                      "l'84,5% sapendo chi l'ha presentata, l'84% con il parere del Governo; il miglior modello "
                      "statistico si ferma al 66-73%. Quando è sicuro almeno al 90% (più di metà dei voti) indovina "
                      "il 96-97%. Sbaglia soprattutto i voti dell'opposizione.",
        "summary_note": "",
    },
    "en": {
        "title": "The digital Parliament",
        "intro": "Pick a real motion. The simulator reads it as it stood on the day of the vote, without knowing how it "
                 "went, and predicts how each party votes.",
        "pick": "Motion", "pick_ph": "Type a word to search…",
        "text": "Read the motion",
        "q_scenario": "What does the simulator know?",
        "scenario": {"blind": "The text only",
                     "future": "The text and who signed it ({s}): as for a vote to come",
                     "debate": "Also the government's opinion in the house ({o})"},
        "no_opinion": "The government's opinion on this motion was not found in the reports.",
        "go": "Compute the prediction",
        "stale": "You changed the answers: press “Compute the prediction” to update it.",
        "working": "The simulator is voting…",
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
                      "only, 84.5% knowing who signed the motion, 84% with the government's opinion; the best "
                      "statistical model gets 66-73%. When at least 90% sure (more than half of the votes) it is "
                      "right 96-97% of the time. Most of its errors are on the opposition's votes.",
        "summary_note": "Motion texts and the reasons citing them are in Italian.",
    },
}
HOUSES = {"chamber": {"it": "Camera", "en": "Chamber"}, "senate": {"it": "Senato", "en": "Senate"}}
OPINION_EN = {"favourable": "in favour", "reworded": "in favour if reworded", "against": "against",
              "house": "left to the house", "mixed": "in favour of some parts, against others"}
CLASS = {"yes": "yes", "no": "no", "abstain": "abs", "away": "away"}
COLOR = {"yes": "#009E73", "no": "#D55E00", "abstain": "#5B6CC9"}

st.set_page_config(page_title="Il Parlamento digitale", page_icon=":material/how_to_vote:", layout="centered",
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


@st.cache_data(show_spinner=False, max_entries=64)
def predict(motion_id: str, scenario: str) -> dict:
    """Decision 1 on both readings of the scenario, weighed with the statistics (parliament.twin.stack).
    If the second reading fails, Decision 1's first answer stands."""
    tw = twin()
    variants, sponsor, with_opinion = SCENARIOS[scenario]
    opinion = tw.opinions.get(motion_id) if with_opinion else None
    plain = tw.predict_motion(motion_id, sponsor, engine="decision", opinion=opinion)
    if plain.error or not plain.votes:
        return {"p": plain}
    more = tw.predict_motion(motion_id, sponsor, engine="decision", opinion=opinion, context=True)
    if more.error or not more.votes:
        return {"p": plain}
    answers = {v: {f: x["probabilities"] for f, x in r.votes.items()} for v, r in zip(variants, (plain, more))}
    return {"p": dataclasses.replace(plain, votes=final().predict(motion_id, scenario, answers, opinion))}


@st.cache_data(show_spinner=False, max_entries=64)
def reasons(motion_id: str, scenario: str, lang: str) -> dict:
    try:
        return explain(predict(motion_id, scenario)["p"], lang)
    except Exception:  # the votes stand without the reasons
        return {}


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

lang = st.segmented_control("Lingua / Language", ["it", "en"], default="it", label_visibility="collapsed",
                            format_func=lambda x: {"it": "Italiano", "en": "English"}[x], key="lang") or "it"
t = T[lang]
st.title(t["title"])
st.write(t["intro"])

cat = catalogue()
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
scenarios = ["blind"] + (["future"] if isinstance(sponsor, str) else []) + (["debate"] if has_real_op else [])
scenario = st.radio(t["q_scenario"], scenarios, index=scenarios.index("future") if "future" in scenarios else 0,
                    key=f"sc_{motion_id}", format_func=lambda s: t["scenario"][s].format(
                        s=party(sponsor), o=opinion_name(real_op, lang) if has_real_op else ""))
if not has_real_op:
    st.caption(t["no_opinion"])

# the models are called only on the button: each prediction costs requests on the free tier
key = (motion_id, scenario)
if st.button(t["go"], type="primary", icon=":material/how_to_vote:"):
    st.session_state.asked = key
asked = st.session_state.get("asked")
if not asked or asked[0] != motion_id:
    st.stop()
if asked != key:
    st.info(t["stale"])
with st.spinner(t["working"]):
    p = predict(*asked)["p"]
    why = reasons(*asked, lang) if p.votes else {}
if p.error or not p.votes:
    st.error(t["error"])
    predict.clear()
    st.stop()

st.caption(t["context"].format(h=HOUSES[p.house][lang], d=f"{pd.Timestamp(p.date):%d/%m/%Y}", g=p.government))
real = members(motion["rollcall_id"], motion["house"])
pos = {f: v["position"] for f, v in p.votes.items()}
pred = real.assign(category=real["family"].map(pos).fillna("away"))
pred["choice"] = pred["category"]
approved = (pred["category"] == "yes").sum() > (pred["category"] == "no").sum()
truth = twin().votes[twin().votes["motion_id"] == motion_id].set_index("family")["position"]
order = sorted(p.votes, key=FAMILY_ORDER.index)

tab_pred, tab_real = st.tabs([t["tab_pred"], t["tab_real"]])
with tab_pred:
    st.markdown(t["pred_head"].format(o=t["approved"] if approved else t["rejected"]))
    st.iframe(hemicycle_html(pred, t, lang), height="content")
    st.caption(t["blank"])
    st.markdown("".join(party_line(f, p, t, why.get(f, "")) for f in order), unsafe_allow_html=True)
with tab_real:
    voted = [f for f in order if f in truth.index]
    hits = sum(truth[f] == pos[f] for f in voted)
    st.markdown(t["real_head"].format(o=t["approved"] if motion["approved"] else t["rejected"], k=hits, n=len(voted)))
    real_view = real.assign(category=real["category"].where(real["category"].isin(["yes", "no", "abstain"]), "away"))
    st.iframe(hemicycle_html(real_view, t, lang, away="absent"), height="content")
    st.markdown("".join(party_line(f, p, t, truth=truth.get(f), show_truth=True) for f in order),
                unsafe_allow_html=True)

prec = p.precedents
if len(prec):
    with st.expander(t["precedents"].format(n=len(prec))):
        for i, r in enumerate(prec.itertuples(), 1):
            st.markdown(t["prec_line"].format(
                i=i, d=f"{r.date:%d/%m/%Y}", h=HOUSES[r.house][lang], s=party(r.sponsor_family),
                o=t["approved"] if r.approved else t["rejected"], summary=html.escape(str(r.summary))))
with st.expander(t["about"]):
    st.write(t["about_text"])
    st.caption(t["summary_note"])
