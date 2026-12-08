"""The digital Parliament: how each party family would vote on a text, at a given moment.

Usage (needs GEMINI_API_KEY in .env):
    python -m parliament.twin.twin --motion aic1_00253_19          # a real motion, its vote hidden
    python -m parliament.twin.twin --text "Impegna il Governo a ..." --date 2025-03-01 --house chamber
    python -m parliament.twin.twin --motion aic1_00253_19 --prompt-only
    python -m parliament.twin.twin --invented inv_nuclear --sponsor fdi --engine decision   # see invented.py

For a text and a date it gathers, without an LLM:
- the government in office and the role of each family (majority or opposition, from the last
  confidence vote before the date in that house);
- the earlier motions closest in meaning (bge-m3 vectors), with a one-line summary and how each
  family voted on them: the families' own precedents;
- optionally who signed the text (a family), as for a real motion;
- with context: each family's record in this government and house (how it voted on its side's
  motions and on the other side's), its record on motions of the same issue, the other motions voted
  in the same house that day (sponsor and subject, not their outcome), and precedents from the same
  government and house first.
Then one of two engines predicts each family's vote (yes, no or abstain):
- "gemma": Gemma 4 decides first whether the majority accepts the motion (the majority votes as a
  block: on the opposition's motions its families vote yes when the motion passes and no when it
  fails, 97-98% of the time), then each family's vote, with a reason citing the precedents
  ([P1], [P2]...);
- "decision": Gemini Decision 1 answers the same questions on the same input in one pass, with
  calibrated probabilities but no reasons. Each family's vote is its own most likely answer; the
  vote it would have if the majority families followed the answer on the majority as a block is
  kept as "block", for comparison (it was less accurate).
Only what was known before the date is shown: for a real motion its own vote, later votes and
later motions stay hidden.
"""

import argparse
import json
import logging
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from parliament.analysis.issues import CLEAN, REFERENCE
from parliament.rag import llm
from parliament.rag.answer import FAMILIES, SHORT
from parliament.rag.votes import FAMILY_ORDER
from parliament.twin import invented
from parliament.twin.baselines import motion_vectors
from parliament.twin.data import VOTES
from parliament.twin.opinion import OPINIONS, POSITION as OPINION_IT

log = logging.getLogger("twin")

MODELS = ["gemma-4-31b-it", "gemma-4-26b-a4b-it"]
N_PRECEDENTS = 10
N_SAME_GOVERNMENT = 6  # with context: precedents from the same government and house, of the 10
N_SAME_DAY = 8
MAX_TEXT = 3000
WORD_POOL = 60  # chunks of motions found by words, for a text written on the spot (words_vector)
WORD_MOTIONS = 3  # of their motions, the best: a mean of many drifts to long texts on everything
# words every motion has: searched for, they find the motions that repeat them most, not the subject
MOTION_WORDS = re.compile(r"\b(?:impegn\w*|governo|camera|senato|mozion\w*|premess\w*|considerat\w*|"
                          r"adottar\w*|iniziativ\w*|prevede\w*|promuover\w*|garantir\w*|necessari\w*|"
                          r"misur\w*|intervent\w*|nazional\w*|ital\w*|ambito|fine|parte|modo)\b", re.I)
POSITION_IT = {"yes": "sì", "no": "no", "abstain": "astenuto"}

SYSTEM = """You simulate how the party families of the Italian Parliament vote on a motion.

You get: the date, the house, the government in office and whether each family supported it
(majority) or not (opposition); the text of the motion; sometimes the family that signed it; and
earlier motions close to it in subject ([P1], [P2]...), each with how every family voted.

First decide whether the majority accepts this motion: the majority families vote as a block,
all yes or all no (rarely abstaining). Then predict the vote of every family listed: "yes", "no" or
"abstain". The majority families follow the block's decision; opposition families vary more (they
abstain more often, and sometimes vote with the majority).
Rules:
- Base each prediction on the precedents and on the family's role. Families usually vote like on
  close precedents from the same period and role; a family that changed role (from opposition to
  majority, or back) may vote differently from its older precedents.
- Majority families often approve opposition motions they agree with, usually after the text is
  reworded with the government; they reject those that attack the government's line.
- Do not use anything you may remember about this specific vote: only the sources given.
- reason: one short sentence in Italian, citing the precedents used ([P3], [P7]) when there are any.

Answer with JSON only:
{"majority_accepts": true | false, "reason": "...",
 "votes": {"<family id>": {"position": "yes" | "no" | "abstain", "reason": "..."}, ...}}"""

CHOICES = {"yes": "votes in favour", "no": "votes against", "abstain": "abstains"}


@dataclass
class Prediction:
    date: str
    house: str
    government: str
    families: dict = field(default_factory=dict)     # family id: "majority" / "opposition"
    precedents: pd.DataFrame = field(default_factory=pd.DataFrame)
    prompt: str = ""
    votes: dict = field(default_factory=dict)        # family id: {"position", "reason" or "probabilities"}
    majority_accepts: float | None = None            # probability (decision) or 0/1 (gemma)
    engine: str = ""
    model: str = ""
    seconds: float = 0.0
    error: str = ""


class Twin:
    def __init__(self):
        self.votes = pd.read_parquet(VOTES)
        self.vec = motion_vectors(pd.Index(self.votes["motion_id"].unique()))
        self.invented = invented.texts()
        found = invented.vectors()  # computed on Colab (parliament.twin.invented): not precedents, no votes
        if len(found):
            self.vec = pd.concat([self.vec, found[found.index.isin(self.invented.index)]])
        self.support = pd.read_parquet(CLEAN / "confidence_support.parquet").astype({"house": str})
        self.governments = pd.read_parquet(CLEAN / "governments.parquet")
        motions = pd.read_parquet(CLEAN / "motions.parquet").astype({"house": str})
        self.texts = motions.set_index("motion_id")
        labels = pd.read_csv(REFERENCE / "motion_issues.csv", dtype=str, keep_default_na=False)
        self.summary = labels.set_index("motion_id")["summary"]
        self.opinions = (pd.read_parquet(OPINIONS).set_index("motion_id")["opinion"]
                         if OPINIONS.exists() else pd.Series(dtype=str))
        self._searcher = None

    # ------------------------------------------------------------ context, no LLM

    def roles(self, date: pd.Timestamp, house: str) -> tuple[str, dict]:
        """The government in office and each family's role, from the last confidence vote before."""
        s = self.support[(self.support["house"] == house) & (self.support["date"] < date)]
        if s.empty:
            return "", {}
        last = s[s["date"] == s["date"].max()]
        g = self.governments[(pd.to_datetime(self.governments["start"]) <= date)
                             & (pd.to_datetime(self.governments["end"]).fillna(pd.Timestamp("2100-01-01")) >= date)]
        roles = {f: ("majority" if sup else "opposition") for f, sup in zip(last["family"], last["supports"])
                 if f in FAMILY_ORDER and f not in ("m5s_splinters", "mixed")}
        return (g.iloc[-1]["name"] if len(g) else ""), roles

    def vector(self, text: str) -> np.ndarray:
        if self._searcher is None:
            from parliament.rag.search import Searcher
            self._searcher = Searcher()
        return self._searcher.encode(text[:MAX_TEXT])

    def words_vector(self, text: str, k: int = WORD_POOL) -> np.ndarray | None:
        """Without the bge-m3 model, for a text written on the spot: the few motions whose chunks
        share the most words with it (BM25, parliament.rag.search), and the mean of their vectors
        weighted by the score. The precedents are then those closest to these motions: an approximation, not
        measured like the precedents found by meaning."""
        if self._searcher is None:
            from parliament.rag.search import Searcher
            self._searcher = Searcher()
        from parliament.rag.search import Filters
        s = self._searcher
        lx = s.lexical(MOTION_WORDS.sub(" ", text[:MAX_TEXT]), Filters(source="motion"), k)
        if lx.empty:
            return None
        docs = pd.Series(lx.to_numpy(), index=s.meta["doc_id"].iloc[lx.index.to_numpy()].astype(str).to_numpy())
        w = docs.groupby(level=0).sum()
        w = w[w.index.isin(self.vec.index) & ~w.index.isin(self.invented.index)].nlargest(WORD_MOTIONS)
        if w.empty:
            return None
        v = (self.vec.loc[w.index].to_numpy() * w.to_numpy()[:, None]).sum(axis=0)
        return (v / np.linalg.norm(v)).astype(np.float32)

    def precedents(self, v: np.ndarray, date: pd.Timestamp, exclude: str | None = None,
                   same: tuple[str, str] | None = None) -> pd.DataFrame:
        """The earlier motions closest in meaning, with each family's vote (one row per motion).
        same=(government, house): up to N_SAME_GOVERNMENT of them from that government and house,
        the rest from any (the closest in words were often from another time and house)."""
        past = self.votes[(self.votes["date"].dt.normalize() < date.normalize()) & (self.votes["motion_id"] != exclude)]
        ids = pd.Index(past["motion_id"].unique()).intersection(self.vec.index)
        if not len(ids):
            return pd.DataFrame()
        sims = pd.Series(self.vec.loc[ids].to_numpy() @ v, index=ids).sort_values(ascending=False)
        if same:  # among the 50 closest only: a weak match from the same government is no precedent
            pool = sims.head(50)
            first = past.drop_duplicates("motion_id").set_index("motion_id")
            near = first.loc[pool.index, ["government", "house"]].apply(tuple, axis=1) == same
            top = pool[near.to_numpy()].head(N_SAME_GOVERNMENT)
            sims = pd.concat([top, sims.drop(top.index)]).head(N_PRECEDENTS)
        else:
            sims = sims.head(N_PRECEDENTS)
        rows = past[past["motion_id"].isin(sims.index)]
        wide = rows.pivot_table(index="motion_id", columns="family", values="position", aggfunc="first")
        info = rows.drop_duplicates("motion_id").set_index("motion_id")[
            ["house", "date", "government", "sponsor_family", "sponsor_majority", "approved"]]
        out = info.join(wide).loc[sims.index]
        out["similarity"] = sims
        out["summary"] = self.summary.reindex(out.index).fillna("")
        return out.reset_index()

    def record(self, date: pd.Timestamp, house: str, government: str, roles: dict,
               issue: str | None = None, direction: str | None = None) -> list[str]:
        """Each family's votes before the date in this government and house: on its own side's
        motions and on the other side's (shares of yes, no, abstain); then, on any earlier motion
        of the same issue and direction, in the role it has now."""
        before = self.votes[self.votes["date"].dt.normalize() < date.normalize()]
        now = before[(before["house"] == house) & (before["government"] == government)
                     & before["sponsor_majority"].notna()]
        now = now.assign(same_side=now["sponsor_majority"].astype(bool) == now["family_majority"].astype(bool))
        lines = ["", f"Come ha votato ogni famiglia finora, nel {government}, in questa Camera "
                     "(quote di sì / no / astenuto, e su quante mozioni):"]

        def shares(df: pd.DataFrame) -> str:
            if df.empty:
                return "nessuna"
            s = df["position"].value_counts(normalize=True)
            return (f"sì {100 * s.get('yes', 0):.0f}%, no {100 * s.get('no', 0):.0f}%, "
                    f"astenuto {100 * s.get('abstain', 0):.0f}% su {len(df)}")
        for f in sorted(roles, key=FAMILY_ORDER.index):
            mine = now[now["family"] == f]
            lines.append(f"- {SHORT.get(f, f)}: sulle mozioni della propria parte {shares(mine[mine['same_side']])}; "
                         f"su quelle dell'altra parte {shares(mine[~mine['same_side']])}")
        if issue:
            topic = before[before["issue"] == issue]
            if direction and direction != "none":
                topic = topic[topic["direction"] == direction]
            lines += ["", f"Sulle mozioni precedenti dello stesso tema, in tutte e due le Camere ({issue}"
                          + (f", {direction}" if direction and direction != "none" else "")
                          + "), con lo stesso ruolo di oggi:"]
            for f, role in sorted(roles.items(), key=lambda x: FAMILY_ORDER.index(x[0])):
                mine = topic[(topic["family"] == f) & (topic["family_majority"] == (role == "majority"))]
                lines.append(f"- {SHORT.get(f, f)}: {shares(mine)}")
        return lines

    def same_day(self, date: pd.Timestamp, house: str, exclude: str | None) -> list[str]:
        """The other motions voted in the same house that day: who signed them and what they ask,
        not how they ended."""
        day = self.votes[(self.votes["date"].dt.normalize() == date.normalize()) & (self.votes["house"] == house)
                         & (self.votes["motion_id"] != exclude)].drop_duplicates("motion_id").head(N_SAME_DAY)
        if day.empty:
            return []
        lines = ["", "Altre mozioni votate lo stesso giorno in questa Camera (proponente e contenuto, non l'esito):"]
        for r in day.itertuples():
            spons = SHORT.get(r.sponsor_family, r.sponsor_family) if isinstance(r.sponsor_family, str) else "?"
            side = "" if pd.isna(r.sponsor_majority) else (" (maggioranza)" if r.sponsor_majority else " (opposizione)")
            lines.append(f"- di {spons}{side}: {self.summary.get(r.motion_id, '') or r.title}")
        return lines

    def motion_text(self, motion_id: str) -> str:
        m = self.texts.loc[motion_id]
        body = f"Impegni: {m['commitments'] or ''}\n\nPremessa: {m['premise'] or ''}".strip()
        return body[:MAX_TEXT]

    # ------------------------------------------------------------ the prompt

    def build(self, text: str, date: str, house: str, sponsor: str | None = None,
              motion_id: str | None = None, opinion: str | None = None, context: bool = False,
              vector: np.ndarray | None = None, with_precedents: bool = True) -> Prediction:
        """with_precedents=False: no earlier motions in the input, to measure what the retrieval adds."""
        d = pd.Timestamp(date)
        government, roles = self.roles(d, house)
        if not with_precedents:
            prec = pd.DataFrame()
        else:
            if vector is not None:
                v = vector
            else:
                v = self.vec.loc[motion_id].to_numpy() if motion_id in self.vec.index else self.vector(text)
            prec = self.precedents(v, d, exclude=motion_id, same=(government, house) if context else None)
        p = Prediction(date=f"{d:%Y-%m-%d}", house=house, government=government, families=roles, precedents=prec)
        lines = [f"Data: {d:%d/%m/%Y}. {'Camera dei deputati' if house == 'chamber' else 'Senato'}. "
                 f"Governo in carica: {government or 'non noto'}.", "", "Famiglie da prevedere e ruolo:"]
        lines += [f"- {f} ({FAMILIES[f]}): {'maggioranza' if r == 'majority' else 'opposizione'}"
                  for f, r in sorted(roles.items(), key=lambda x: FAMILY_ORDER.index(x[0]))]
        if sponsor:
            lines += ["", f"Presentata da: {FAMILIES.get(sponsor, sponsor)}"
                      + (f" ({'maggioranza' if roles.get(sponsor) == 'majority' else 'opposizione'})"
                         if sponsor in roles else "")]
        if OPINION_IT.get(opinion):
            lines += ["", f"Parere del Governo, espresso in Aula prima del voto: {OPINION_IT[opinion]}"]
        if context:
            own = self.votes[self.votes["motion_id"] == motion_id].head(1)
            issue, direction = ((own.iloc[0]["issue"], own.iloc[0]["direction"]) if len(own) else (None, None))
            lines += self.record(d, house, government, roles, issue, direction)
            lines += self.same_day(d, house, motion_id)
        lines += ["", "Testo della mozione:", text[:MAX_TEXT]]
        if with_precedents:
            lines += ["", "Mozioni precedenti vicine per argomento:"]
        for i, r in enumerate(prec.itertuples(), 1):
            spons = SHORT.get(r.sponsor_family, r.sponsor_family) if isinstance(r.sponsor_family, str) else "?"
            side = "" if pd.isna(r.sponsor_majority) else (" (maggioranza)" if r.sponsor_majority else " (opposizione)")
            fam_votes = "; ".join(f"{SHORT[f]} {POSITION_IT[getattr(r, f)]}" for f in FAMILY_ORDER
                                  if f in prec.columns and isinstance(getattr(r, f), str))
            outcome = "approvata" if r.approved else "respinta"
            lines.append(f"[P{i}] {r.date:%d/%m/%Y}, {'Camera' if r.house == 'chamber' else 'Senato'}, "
                         f"{r.government}; di {spons}{side}; {outcome}. {r.summary} Voti: {fam_votes}.")
        p.prompt = "\n".join(lines)
        return p

    def predict(self, text: str, date: str, house: str, sponsor: str | None = None,
                motion_id: str | None = None, prompt_only: bool = False, engine: str = "gemma",
                opinion: str | None = None, context: bool = False, vector: np.ndarray | None = None,
                with_precedents: bool = True) -> Prediction:
        p = self.build(text, date, house, sponsor, motion_id, opinion, context, vector, with_precedents)
        p.engine = engine
        if prompt_only or not p.families:
            return p
        try:
            if engine == "decision":
                self._decide(p)
            else:
                r = llm.generate(p.prompt, system=SYSTEM, json_output=True, models=MODELS, temperature=0.1,
                                 max_tokens=1500)
                p.model, p.seconds = r["model"], r["seconds"]
                got = llm.parse_json(r["text"])
                votes = got.get("votes", {})
                p.votes = {f: votes[f] for f in p.families if isinstance(votes.get(f), dict)
                           and votes[f].get("position") in POSITION_IT}
                if isinstance(got.get("majority_accepts"), bool):
                    p.majority_accepts = float(got["majority_accepts"])
        except (llm.LLMError, json.JSONDecodeError, AttributeError) as e:
            p.error = f"{type(e).__name__}: {e}"
        return p

    def _decide(self, p: Prediction) -> None:
        """Gemini Decision 1 on the same input: one question on the majority, one per family."""
        qs = {"majority_accepts": {"type": "noul", "instructions":
              "Do the majority families (those that support the government) vote in favour of this motion?"}}
        for f, role in p.families.items():
            qs[f] = {"type": "choice", "criteria": CHOICES, "instructions":
                     f"How does {FAMILIES[f]} ({'majority' if role == 'majority' else 'opposition'}) "
                     f"vote on this motion?"}
        r = llm.decide(p.prompt, qs)
        p.model, p.seconds = llm.DECISION_MODEL, r["seconds"]
        a = r["answers"]
        p.majority_accepts = float(a["majority_accepts"]["noul"])
        for f, role in p.families.items():
            probs = a[f]["probabilities"]
            block = a[f]["choice"]
            if role == "majority":  # the block's decision, unless abstaining is the family's clear answer
                block = "yes" if p.majority_accepts >= 0.5 else "no"
                if probs.get("abstain", 0) > max(probs.get("yes", 0), probs.get("no", 0)):
                    block = "abstain"
            p.votes[f] = {"position": a[f]["choice"], "block": block, "probabilities": probs}

    def predict_motion(self, motion_id: str, with_sponsor: bool = False, prompt_only: bool = False,
                       engine: str = "gemma", with_opinion: bool = False, opinion: str | None = None,
                       context: bool = False, with_precedents: bool = True) -> Prediction:
        """A real motion, its own vote hidden: as it stood the day it was voted. With the
        government's opinion, the one given in the house before the vote (parliament.twin.opinion),
        or `opinion` as a scenario ("and if the government were against?")."""
        row = self.votes[self.votes["motion_id"] == motion_id].iloc[0]
        sponsor = row["sponsor_family"] if with_sponsor and isinstance(row["sponsor_family"], str) else None
        if opinion is None and with_opinion:
            opinion = self.opinions.get(motion_id)
        return self.predict(self.motion_text(motion_id), f"{row['date']:%Y-%m-%d}", row["house"], sponsor,
                            motion_id, prompt_only, engine, opinion, context, with_precedents=with_precedents)


    def predict_invented(self, text_id: str, date: str, house: str, sponsor: str | None = None,
                         opinion: str | None = None, prompt_only: bool = False, engine: str = "decision") -> Prediction:
        """An invented motion (reference/invented_motions.csv), as if voted on `date` in `house`.
        The sponsor and the government's opinion are scenarios. Its vector comes from Colab
        (parliament.twin.invented); without it the model would be needed on this computer."""
        m = self.invented.loc[text_id]
        return self.predict(invented.text(m), date, house, sponsor, text_id, prompt_only, engine, opinion)


EXPLAIN = """You explain the predicted votes of the party families of the Italian Parliament on a motion.

You get the same input the prediction was made from (the date, the house, the government and each
family's role, the text of the motion, sometimes its sponsor and the government's opinion, and
earlier motions close to it [P1], [P2]... with how every family voted), then the predicted vote of
each family. For each family write one short sentence, in {language}, on why it would vote that
way: its role, the subject, and the precedents that point that way, cited as [P3], [P7]. Do not
argue against the predicted vote, and do not use anything you may remember about this vote.

Answer with JSON only: {{"<family id>": "<sentence>", ...}}"""
LANGUAGE = {"it": "Italian", "en": "English"}


def explain(p: Prediction, lang: str = "it") -> dict:
    """One sentence per family on its predicted vote, citing the precedents (Gemini 3.5 Flash Lite,
    the model of the answers of parliament.rag): Decision 1 gives the votes but no reasons."""
    votes = "\n".join(f"- {f} ({FAMILIES[f]}): {v['position']}" for f, v in p.votes.items())
    # Flash Lite only, and briefly: the reasons are an extra, and Gemma, the fallback of
    # parliament.rag, can take minutes when Flash Lite is busy
    r = llm.generate(f"{p.prompt}\n\nVoti previsti:\n{votes}", system=EXPLAIN.format(language=LANGUAGE[lang]),
                     json_output=True, temperature=0.2, max_tokens=3000, models=[llm.MODELS[0]], attempts=4,
                     timeout=45)
    got = llm.parse_json(r["text"])
    return {f: str(got[f]) for f in p.votes if isinstance(got.get(f), str)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--motion")
    p.add_argument("--text")
    p.add_argument("--invented", help="an invented motion of reference/invented_motions.csv, e.g. inv_nuclear")
    p.add_argument("--date", default=f"{pd.Timestamp.today():%Y-%m-%d}")
    p.add_argument("--house", default="chamber", choices=["chamber", "senate"])
    p.add_argument("--sponsor", help="family that signs the text, e.g. pd")
    p.add_argument("--with-sponsor", action="store_true", help="for --motion: show who signed it")
    p.add_argument("--with-opinion", action="store_true", help="for --motion: show the government's opinion")
    p.add_argument("--opinion", choices=list(OPINION_IT), help="for --text and --invented: the government's opinion, as a scenario")
    p.add_argument("--prompt-only", action="store_true")
    p.add_argument("--engine", default="gemma", choices=["gemma", "decision"])
    p.add_argument("--context", action="store_true", help="for --motion: add the families' records and the day")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    for noisy in ("sentence_transformers", "transformers", "httpx", "huggingface_hub", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    t = Twin()
    if a.motion:
        r = t.predict_motion(a.motion, a.with_sponsor, a.prompt_only, a.engine, a.with_opinion, context=a.context)
    elif a.invented:
        r = t.predict_invented(a.invented, a.date, a.house, a.sponsor, a.opinion, a.prompt_only, a.engine)
    elif a.text:
        r = t.predict(a.text, a.date, a.house, a.sponsor, prompt_only=a.prompt_only, engine=a.engine,
                      opinion=a.opinion)
    else:
        p.error("give --motion, --invented or --text")
    print(r.prompt if a.prompt_only else json.dumps(r.votes, ensure_ascii=False, indent=1) or r.error)
    if a.motion and not a.prompt_only:
        truth = t.votes[t.votes["motion_id"] == a.motion].set_index("family")["position"]
        hits = [f for f in r.votes if truth.get(f) == r.votes[f]["position"]]
        print(f"right: {len(hits)} of {len(truth)} ({', '.join(f'{f} {truth[f]}' for f in truth.index)})")


if __name__ == "__main__":
    main()
