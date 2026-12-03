# Digital Parliament: predicting how parties vote

Block B asks how each party family would vote on a text, at a given moment, including a text not
yet voted or invented. To know whether the predictions are worth anything, the simulator is
measured on real motions with their votes hidden: it sees only what was known before the day of
the vote.

```bash
.venv/bin/python -m parliament.twin.data          # the votes to predict
.venv/bin/python -m parliament.twin.baselines     # simple predictors, on every vote
.venv/bin/python -m parliament.twin.combined      # a statistical predictor learning from them
.venv/bin/python -m parliament.twin.opinion       # the government's opinion, read from the reports
.venv/bin/python -m parliament.twin.records       # what the analyses say about each family on the day
.venv/bin/python -m parliament.twin.evaluate --n 900 --engines decision \
    --variants no_sponsor sponsor opinion context context_sponsor context_opinion   # Decision 1, votes hidden
.venv/bin/python -m parliament.twin.stack         # the final prediction and its report (no API call)
.venv/bin/python -m parliament.twin.twin --motion aic1_00253_19 --engine decision --context --prompt-only
.venv/bin/streamlit run apps/twin.py              # the demo page
```

## What it predicts

`parliament/twin/data.py` writes `data/twin/motion_votes.parquet`, one row per motion and party
family: 18,701 votes of 11 families on 2,416 texts voted whole and not by secret ballot (1,532
motions, 831 resolutions, 53 orders of the day; 1,791 in the Chamber, 625 in the Senate). Positions
are 59% yes, 32% no, 8% abstain. Each row also gives the main issue and direction
(`reference/motion_issues.csv`), the family of the first signer (known for 95% of the texts) and
whether the signer's family and the voting family supported the government then.

Only the vote on the whole text is used. 82 of the 2,416 were also voted in parts; the 813 voted
only in parts or only on the premise are left out, since they have no single vote to predict.

Voting along the lines of majority and opposition is weaker than expected:

| The family, on a motion signed by... | Yes | No | Abstain | Votes |
|---|---|---|---|---|
| itself | 99% | 0% | 1% | 1,974 |
| its side, majority family | 92% | 7% | 1% | 2,922 |
| its side, opposition family | 55% | 27% | 18% | 4,327 |
| the other side, majority family | 39% | 59% | 2% | 5,060 |
| the other side, opposition family | 41% | 42% | 17% | 3,469 |

Majority families approve 39% of the opposition's motions, often after rewording them with the
government (524 of 1,361).

## How it predicts

**Placing the vote in time.** For a text, a date and a house, the simulator takes the government
in office, and each family's role from the last confidence vote before the date in that house:
the families listed are those present at that vote. Everything it reads comes from earlier days:
the motion's own vote, later votes and the same day's outcomes stay hidden.

**What Decision 1 reads** (`parliament/twin/twin.py`). Gemini Decision 1 (`gemini-decision-1`,
Gemini Decisions API) answers, for each family, yes, no or abstain with calibrated probabilities,
in under a second. It reads:
- the date, the house, the government and each family's role;
- the text (premise and commitments);
- the 10 earlier motions closest in meaning (bge-m3 vectors), each with a one-line summary, its
  sponsor, its outcome and every family's vote;
- depending on the scenario, who signed the text and the government's opinion given in the house;
- in a second reading (`--context`), each family's record in this government and house (its shares
  of yes, no and abstain on its own side's motions and on the other side's, and on earlier motions
  of the same issue), and the other motions voted that day, without their outcome.

**What the analyses add** (`parliament/twin/records.py`). For every vote, from the roll calls of
earlier days in the same house and government: the family's agreement with the sponsor's family
(in all and in the last 180 days), its votes with the majority's line, the majority's thermometer
of the month before (docs/analysis.md, section 6), how often it sided with the opposition, members
who left it in the last 90 days, and the government's age.

**The final prediction** (`parliament/twin/stack.py`), in two stages, each trained only on the
years before the vote:
1. gradient-boosted trees on all the votes, from the simple predictors' shares and the records
   above;
2. a logistic regression on Decision 1's probabilities (both readings) and those of stage 1. It
   learns where Decision 1 errs and where the statistics know better.

**Three scenarios**, by what is known about the text:
- **blind:** the text only, as for an invented text;
- **future:** the text and its sponsor, as for a motion not yet voted;
- **debate:** also the government's opinion, given in the house just before the vote.

The demo page (`apps/twin.py`) runs this on a real motion: the scenario is chosen on the page,
Decision 1 answers both readings, and each family's final vote is shown with how sure it is, with a
sentence on why (Gemini 3.5 Flash Lite, citing the precedents) and, on request, the real vote. The
motions are listed by short titles in Italian and English (`reference/motion_titles.csv`).

## Final test

A sample of 900 texts, 300 per legislature, drawn at random from the second year of each
legislature on (`evaluate.py`). Decision 1 was run on each with six variants (27 texts without a
stored vector of their text, needed for the precedents, are left out); the figures cover the 5,741
votes on 765 texts from 2015 on that have every variant, so that stage 2 always has earlier years
to learn from.

| Scenario | Simple predictor | Statistical | Decision 1 alone | **Final** |
|---|---|---|---|---|
| blind (text only) | 65% (issue) | 66% | 79.6% | **82.1%** |
| future (text and sponsor) | 67% (similar_side) | 73% | 81.0% | **84.5%** |
| debate (also the opinion) | – | – | 81.7% | **84.3%** |

The simple and statistical figures are those of all the 17,529 votes from 2014 on; "statistical"
is stage 1 with the records (66.4% and 72.9%, from 65.0% and 70.9% without them).

In the future scenario:
- **Majority and opposition:** the majority families are right 90.7% of the time, the opposition
  families 77.0%.
- **The two houses:** Chamber 84.4% (4,394 votes), Senate 84.8% (1,347).
- **Recent motions:** 85.8% on those of 2025 on, probably after the models' training data. Stage 2
  adds 1 to 3 points there too (blind: 81.0% to 81.9%; future: 82.9% to 85.8%).

**How sure it is.** Each prediction comes with its probability, and the probability means what it
says (future scenario):

| Predictions at least this sure | Share of the votes | Right |
|---|---|---|
| 60% | 88% | 89.5% |
| 80% | 73% | 93.8% |
| 90% | 58% | 96.8% |

`python -m parliament.twin.stack` prints the full report (`data/twin/eval/stack_report.csv`).

## What we learned

**Decision 1 does far better than statistics on the hard votes.** On the other side's motions it
gets about 73% without the sponsor, against 57% for the statistical predictor. Its own answer per
family also beats making the majority vote as a block, by up to 3 points, in every variant but one
(with the records and the opinion the block is 0.6 points better).

**It does not seem to remember the votes.** If it knew the outcomes it would do better on older
motions. It does not (Decision 1 alone, 873 motions):

| Period | Motions | Votes | Statistical, sponsor | Decision 1 | Decision 1, sponsor |
|---|---|---|---|---|---|
| before 2025 | 657 | 4,920 | 74.9% | 78.3% | 79.7% |
| 2025 on | 216 | 1,687 | 73.4% | 81.0% | 82.9% |

Under Meloni the majority rejects the opposition's motions almost always, so recent motions are
easier for anyone who knows the sponsor. Without the sponsor, Decision 1's margin over the
statistics is wider on the recent motions (19.2 points against 9.2), which points away from memory.

**The government's opinion helps less than expected.** `parliament/twin/opinion.py` reads it with
Decision 1 from the reports of the 614 days with a motion vote: the government's speeches that
mention "parere", the rapporteurs', and the short speeches between them (in the Chamber only the
President often names the motion). Speeches that announce a result are left out.

| Opinion read | Motions | Approved |
|---|---|---|
| favourable | 671 | 669 (100%) |
| against | 729 | 45 (6%) |
| reworded | 626 | 521 (83%) |
| mixed | 161 | 90 (56%) |
| none, or no speech found | 218 | 167 (77%) |
| house | 11 | 6 |

On 30 motions labelled blind by another model (`reference/opinion_check.csv`), 24 labels agree;
three differ between "reworded" and "mixed", two "risoluzioni di maggioranza" are read as
favourable, one is a real error. Yet the opinion adds little: Decision 1 already gets most of the
majority's votes from the text and the precedents, and the opposition's votes, where most errors
are, barely depend on it.

**Reading more helps Decision 1 only a little.** With each family's record and the day's other
motions it goes from 79.0% to 80.2% without the sponsor (81.5% with the opinion): better before
2025 (80.7% against 78.3%), worse from 2025 on (78.5% against 81.0%). The gain comes from weighing
its answers with the statistics (stage 2): 2.5 to 3.5 points depending on the scenario.

**Tried and left out** (no gain beyond noise on the first 300 texts of the sample):
- a threshold of its own for abstentions: stage 2 rightly almost never predicts one (3 of 139
  right), and moving the threshold trades as many wrong yes and no for each abstention found;
- the answers of the other families of the same side on the same motion;
- precedents from the same government in stage 1 (-0.5 points without the sponsor, +0.6 with it);
- the family itself in stage 2 (-0.4 to -0.7 points: too few motions to learn from).

## Method and its limits

- **Only the past.** Stage 1 is trained on the years before the vote (the demo: on every earlier
  day), stage 2 on the sample's earlier years, the records count only earlier days
  (`tests/test_twin_records.py`), and Decision 1 sees no later vote.
- **A sample.** Stage 2 learns from 765 texts; the figures are within about ±1.2 points. All 2,416
  texts (about 9,000 more Decision 1 requests) would make both firmer.
- **One check by a model.** The opinions were checked against another model, not a person.

## Limits of the system

- **The opposition's votes, above all abstentions,** are most of the errors left (74% right, against
  92% for the majority). An abstention is often decided in the house, with no trace before the vote.
- **Whether the sponsor accepts the rewording** decides the majority's vote on "reworded" motions,
  and is not read yet.
- **Texts only.** Bills are not predicted: their votes are used as records, but their text is not in
  the data.
- **Invented texts on the demo page** need the bge-m3 model (`requirements-rag.txt`) to find their
  precedents; the page offers real motions only.
