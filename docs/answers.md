# Question answering: how well the system answers

`docs/retrieval.md` measures the search alone. This page measures the whole system on 100
questions: what it does, how the final test went, and where it still fails.

```bash
.venv/bin/python -m parliament.rag.evaluate_answers            # every question not answered yet
.venv/bin/python -m parliament.rag.evaluate_answers --redo     # all of them again
.venv/bin/python -m parliament.rag.evaluate_answers --report   # rebuild the summary and the report only
```

## How it answers

1. **Plan.** The model reads the question and returns, as JSON, what to look up: passages of speeches
   or motions (query, house, dates, party families, speaker), roll calls, and the analyses below.
2. **Fixed rules.** The code corrects the plan where the model is unreliable: the house and the party families
   only if the question names them; party names out of the search query (they are filters already); no
   guessed family when the question asks for one person's words; the official title words of laws known
   by a nickname (ddl Zan, decreto Cutro) or an acronym (MES, TAV, PNRR...); the period of a named
   government for its confidence votes.
3. **Tools.** Search by meaning in 758,000 passages, with names and rare words (Xylella, ILVA)
   searched as they are; the roll calls with each family's vote; four analyses computed on all the votes
   (below). The model never writes numbers or SQL of its own.
4. **Answer.** The model writes the answer from those sources only, citing each claim: [1] for
   passages, [V1] for roll calls, [T1] [R1] [C1] [M1] for the analyses.
5. **Check.** The code flags citations to sources that do not exist, quotes not found in the sources,
   sentences without a citation, and answers that loop or break off.

**Model.** Gemini 3.5 Flash Lite through the free Gemini API, with a short reasoning step before
each call; the open Gemma 4 31B is the fallback. With four project keys the 100 questions take about
five minutes. The same 100 questions were also run with Gemma 4 31B (see "Gemma 4 31B").

### The analyses

| Source | Look-up (`parliament/rag/votes.py`) | What it gives |
|---|---|---|
| [T1] | `trend(family, issue)` | per government, the share of a party family's votes on the pro side of an issue (docs/analysis.md, section 5) |
| [R1] | `role(family, issue)` | the same share in the majority and in the opposition; without an issue, how often the family took the majority's line |
| [C1] | `cohesion(government)` | the six signals of a weak majority by month (docs/analysis.md, section 6): split partners, rebels, votes lost, thin margins, confidence defections, members leaving; the months in alarm; the families siding with the opposition; who left the majority and how they voted at the next confidence vote |
| [M1] | `record(name)` | a member's groups over time; per group the votes against its line; in the mixed group, how often like the group left and like the majority; when they left a majority family, their votes against the group in the 180 days before (against the median of those who stayed) and their vote at the next confidence vote |

## The questions

100 questions in `reference/rag_questions.csv`, in three sets:

- **Test** (61): written while the system was built; the code was fixed after reading them, so their
  score is optimistic.
- **Holdout** (22): written after the system, including two light-hearted episodes (Sgarbi sent out
  of the chamber, the sea bass), the June 2024 brawl, the ESM ratification and the Cutro decree.
- **Analysis** (17): votes over time, majority and opposition, cohesion, single members.

The letter of each id gives the kind: `t` speeches, `m` motions, `v` votes, `b` a vote and its
reasons, `e` in English, `u` outside the data (the answer must say so), `a` analyses.

## Final test

Every answer was read against the sources the model was given and graded **correct** (right facts and
sources; minor slips noted), **partial** (a wrong or missing key part) or **wrong**. The grades and a
note for each answer are in `reference/rag_manual_grades.csv`; every answer with its sources and
measures is in `data/rag/eval/answers_report.md`.

| Set | Correct | Partial | Wrong |
|---|---|---|---|
| Test (61) | 60 | 1 | 0 |
| Holdout (22) | 22 | 0 | 0 |
| Analysis (17) | 17 | 0 | 0 |

Automatic measures (`data/rag/eval/answers_summary.csv`):

| Measure | Test | Holdout | Analysis |
|---|---|---|---|
| Right scope (out-of-data questions declined, the others answered) | 61/61 | 22/22 | 17/17 |
| At least one relevant passage among those given | 41/43 | 12/12 | - |
| Relevant passages, of those given | 233/323 | 80/88 | - |
| Expected roll call found | 19/19 | 8/8 | - |
| Expected yes/no counts written in the answer | 8/13 | 4/7 | - |
| Analysis asked for and computed | - | - | 17/17 |
| Answers citing a source that does not exist | 0 | 0 | 0 |
| Quotes not found word for word in the sources | 21/178 | 4/45 | 1/18 |
| Sentences without a citation | 10 | 1 | 2 |
| Median seconds per answer | 5.7 | 4.6 | 2.7 |

- **Yes/no counts:** a missing count is not always a fault; many questions ask how one party voted.
- **Quotes not found:** 11 of the 26 are in English answers, where the English translation that
  follows the Italian words is also in quotation marks; most of the others change a word or two.
- **Sentences without a citation:** mostly an opening sentence that sums up the cited ones after it.

### Questions worth a mention

- **t21, the only partial answer.** "Come ha giustificato la Lega il no alla ratifica del MES?" names no
  year: the answer mixes the December 2023 ratification with the 2020 debate on the ESM credit line.
  A question with the year finds the right debate.
- **v19, the ESM ratification.** No vote title says "MES", and the ratification fell at article 1, so
  there is no final vote: the code tries known acronyms with their official words and takes the main
  vote of the debate. The answer gives every family's vote on the rejected article (72 yes, 184 no).
- **v04, the "tagliola" on the ddl Zan.** A secret vote (154 to 131): the answer gives the totals and
  says that how each party voted is not known.
- **t36, Sgarbi sent out of the chamber (June 2020).** Asked *about* a person, not for his words: the
  search is not limited to his speeches, and it finds the debate of 25 June with the insults to
  Bartolozzi and the solidarity of the other groups.
- **t37, the sea bass.** Buonanno (Lega Nord) showed a sea bass in the chamber in April 2014, against
  pensioners who can only afford anchovies: a light-hearted question, in scope because it happened in
  the chamber. "Spigola" is a rare word, searched as it is.
- **t31, Conte's confidence speech (September 2019).** A premier speaks without a party group: the
  family the model guessed for Conte would have hidden his speech.
- **a09-a13, the departures.** "Quanto era unita la maggioranza del governo Draghi?" also counts
  who left: 131 deputies in the Chamber, among them the 50 who followed Di Maio in June 2022.
  Paragone voted against the M5S line in 1.5% of his votes in the six months before leaving it, against
  a median of 0.2% among those who stayed.
- **u01-u05, outside the data.** The 1970 divorce law, a 2010 vote, Milan's city council, the European
  Parliament and the Lombardy region: all five answers say the data do not cover them. On the page,
  requests for code, recipes, predictions or voting advice are declined with a fixed sentence, and any
  answer containing code is replaced by it.

### Gemma 4 31B

The same 100 questions were run with the open Gemma 4 31B (answers and grades in
`data/rag/eval_gemma/`): 98 correct, 2 partial (t21, and t36 before the rule on people asked about).

| | Gemini 3.5 Flash Lite | Gemma 4 31B |
|---|---|---|
| Correct / partial / wrong | 99 / 1 / 0 | 98 / 2 / 0 |
| Relevant passages, of those given | 313/411 | 295/417 |
| Quotes not found in the sources | 26/241 | 38/342 |
| Median seconds per answer | 5 | 109 |

The quality is close; the difference is time and reliability. On the free tier Gemma is often
overloaded (HTTP 503) and now and then writes a broken answer (a loop, stray text, a note to itself),
so a full run took a night and many questions had to be asked again. Flash Lite answered all 100 in
minutes.

## Method and its limits

- **Graded by an LLM (Claude), checked by a person.** The grades were given by an LLM (Claude), which
  also wrote the code, with two subagents reading half each and the doubtful cases read again. A
  member of the team then graded 10 answers without seeing these grades (v02, v04, t17, t36, t21, m02,
  e03, b05, a10, a16: easy and hard, of every kind, with the one partial answer among them), from the
  same sources. The two agree on all 10: nine correct, t21 partial. One note added: in v04 a quotation
  mark is misplaced, not enough to change the grade. Ten answers show that the grading is not
  lenient on these, not the rate on all 100.
- **The test set is optimistic.** The code was fixed after reading its answers. The holdout and the
  analysis questions are the fairer measure, but they too were seen before this final run.
- **Answers that broke off were asked again.** Nine answers of the final run were cut mid-sentence
  because the model's reasoning used up the output limit; the limit was raised (4,000 tokens) and those
  nine were asked again, with six others whose first answer had a misattribution or an unneeded caveat.
- **Small samples.** 61, 22 and 17 questions show the kind of errors, not precise rates.

## Limits of the system

- **Questions without a year** may get the wrong period (t21): the page does not ask for the year
  or the house, so the answer is only as precise as the question.
- **Nicknames and acronyms** of laws are found from a short list and from the debates that use them;
  others ("spazzacorrotti") depend on the search by meaning.
- **No fallback to the other house:** when the house named finds nothing relevant, the other is not
  tried.
- **The analyses are only as good as the issue labels** behind them; some governments have few votes
  on an issue, and the answers report the number.
- **Party families are today's labels:** Scelta Civica appears as "IV/Az/SC".
