# Digital Parliament: predicting how parties vote

The Digital Parliament asks how each party family would vote on a text, at a given moment, including a text not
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
    --variants no_sponsor sponsor opinion context context_sponsor context_opinion no_precedents   # votes hidden
.venv/bin/python -m parliament.twin.stack         # the final prediction and its report (no API call)
.venv/bin/python -m parliament.twin.attendance    # each member's chance of being in the house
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
- **debate:** the text, its sponsor and the government's opinion given in the house just before the
  vote, as known on the day of the vote. Decision 1 reads the text and the sponsor; the opinion
  goes to stage 2, with its own weight for the majority and for the opposition.

The demo page (`apps/twin.py`) runs this on a real motion: the scenario is chosen on the page,
Decision 1 answers both readings, and each family's final vote is shown with how sure it is, with a
sentence on why (Gemini 3.5 Flash Lite, citing the precedents) and, on request, the real vote. The
motions are listed by short titles in Italian and English (`reference/motion_titles.csv`).

**Invented texts.** The page also votes texts never voted, as if voted today in the Chamber: who
signs them (the majority, the opposition, or unknown) is chosen on the page as a hypothesis. A text
can be one of the examples of `reference/invented_motions.csv`, whose precedents are found as for a
real motion, by the mean bge-m3 vector of its chunks, computed on Colab so that the model is not
needed on the computer that runs the page:

```bash
.venv/bin/python -m parliament.twin.invented chunks     # data/twin/invented_chunks.csv, to Drive
# on Colab: parliament/twin/embed_invented.ipynb writes invented_chunk_vectors.npz
.venv/bin/python -m parliament.twin.invented collect invented_chunk_vectors.npz
```

An invented text has no statistics of its own (agreement with the sponsor, records on the day), so
its prediction is Decision 1's first reading alone, without stage 2: on real motions that is about
80% right (79.0% on the text, 80.5% with the sponsor on the 873 motions with every variant; 79.6%
and 81.0% on the 765 texts of the final test below).

A text can also be written on the page. Without the model, its precedents are found by words
(`Twin.words_vector`): the three motions whose chunks share the most words with it (BM25, with the
words every motion has, such as "impegna il Governo", left out), and the mean of their vectors. This
finds the right subject for most texts (minimum wage, the Strait of Messina bridge, VAT) but can
drift to a nearby one (arms to Ukraine finds arms exports to Saudi Arabia), and it was not
measured; the page says so and lists the precedents read.

## Final test

A sample of 900 texts, 300 per legislature, drawn at random from the second year of each
legislature on (`evaluate.py`). Decision 1 was run on each with six variants (27 texts whose text is
missing from the data, so with no vector to find their precedents, are left out); the figures cover the 5,741
votes on 765 texts from 2015 on that have every variant, so that stage 2 always has earlier years
to learn from.

| Scenario | Simple predictor | Statistical | Decision 1 alone | **Final** |
|---|---|---|---|---|
| blind (text only) | 65% (issue) | 66% | 79.6% | **82.1%** |
| future (text and sponsor) | 67% (similar_side) | 73% | 81.0% | **84.5%** |
| debate (sponsor and opinion) | – | – | 81.0% | **86.4%** |

The simple and statistical figures are those of all the 17,529 votes from 2014 on; "statistical"
is stage 1 with the records (66.4% and 72.9%, from 65.0% and 70.9% without them).

In the future scenario:
- **Majority and opposition:** the majority families are right 90.7% of the time, the opposition
  families 77.0%.
- **The two houses:** Chamber 84.4% (4,394 votes), Senate 84.8% (1,347).
- **Recent motions:** 85.8% on those of 2025 on, probably after the models' training data. Stage 2
  adds 1 to 3 points there too (blind: 81.0% to 81.9%; future: 82.9% to 85.8%).

With the opinion too (debate), the majority families are right 93.5% of the time, the opposition
families 77.8%, and the motions of 2025 on 87.3%.

**How sure it is.** Each prediction comes with its probability, and the probability means what it
says:

| Predictions at least this sure | Future: share of the votes | Right | Debate: share | Right |
|---|---|---|---|---|
| 60% | 88% | 89.5% | 89% | 91.0% |
| 80% | 73% | 93.8% | 75% | 94.9% |
| 90% | 58% | 96.8% | 61% | 96.9% |

`python -m parliament.twin.stack` prints the full report (`data/twin/eval/stack_report.csv`).

## Members one by one

The simulator predicts families, but the demo also shows each member. A test on the individual
votes of the sample (656 motions from 2017 on, 383,918 member votes, future scenario, every model
trained on earlier years only) says what can be predicted for a person:
- **Their vote, if they vote:** their family's. A member who votes follows the real position of
  their family 99.1% of the time on these motions (97.5% on all motions); copying the family's
  *predicted* vote is right **86.1%** of the time, the family's own figure. A model of each member's
  dissent (their past votes against the family, their attendance, majority or opposition) did worse,
  82.9%: dissent is 0.85% of the votes, and of the members it flagged 1.75% dissented.
- **Whether they will be there:** about 3 in 10 of the possible votes on motions are not cast.
  `parliament/twin/attendance.py` takes the share of roll calls on motions each member voted in over
  the 365 days before, pulled towards 70% when they have few: **77.7%** right, against 69.8% for
  "always there", and 91% right on the third of the votes where it is at least 90% sure either way
  (all earlier days: 77.1%; the last 90 days: 76.7%).

**The demo's rule, measured.** A member is predicted there when their chance is at least 50%, and
then to vote like their family's prediction; below 50%, absent. On the 765 motions of the final test
(466,172 member votes, family predictions from the final test, attendance from the days before):

| | Future | Debate |
|---|---|---|
| Presence or absence right ("always there": 71.8%) | 78.0% | 78.0% |
| Vote right, of the members who voted | 85.3% | 87.3% |
| **Presence and vote both right** | **68.4%** | **69.7%** |

The vote and the presence are judged apart, so neither figure changes with the other: a member
predicted absent who came and voted as their family was predicted (4.8% of the votes) counts as a
right vote and a wrong presence, so a wrong row in the demo. Most of the rows judged wrong are a
presence missed: members predicted there who were absent (16.3% of the votes), then predicted
absent who voted (5.8%); a wrong vote by a member predicted there is 9.6% (future). The number of
members there is off by 39 on average, on 437 per roll call. The demo shows each member's
prediction and chance of being there, the votes expected, and for a real motion how each member
voted and whether both were right.

## What we learned

**The precedents help: retrieval adds 3 points.** The same question without the earlier motions
(`no_precedents`: the text, the date, the government and each family's role) gets 76.0% of the
6,607 votes on 873 motions right; with the 10 closest precedents, 79.0% (95% interval of the gain, resampling
the motions: 1.8 to 4.2 points). The gain is largest where the model has least to go on:

| Votes | Without precedents | With | Gain |
|---|---|---|---|
| all | 76.0% | 79.0% | +3.0 |
| majority families | 83.9% | 85.9% | +2.0 |
| opposition families | 66.7% | 70.9% | +4.2 |
| the other side's motions | 68.0% | 73.4% | +5.4 |
| motions of 2025 on | 75.7% | 81.0% | +5.3 |
| motions before 2025 | 76.1% | 78.3% | +2.2 |

The motions of 2025 on are probably after the model's training data: there it cannot know the
parties' recent positions, and the precedents supply them. Without precedents Decision 1 still
beats the statistical predictor (67.3%), so most of what it gets right comes from reading the text
and the roles.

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

**The government's opinion helps, for the majority.** `parliament/twin/opinion.py` reads it with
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

**Checked by hand.** 30 motions, 22 of the Chamber and 8 of the Senate, were labelled by a person
from the government's own words in the reports (`reference/opinion_check.csv`, column
`opinion_human`; a second model, labelling blind, agreed with the person on 19). The opinion read
agrees with the person on 24 of 30. Of the 6 differences:
- three "mixed" that are "reworded": the government was against some premises only and in favour
  of every commitment, as is or reworded. The convention, as in the Chamber's own practice ("ivi
  compresa l'espunzione dei capoversi della premessa su cui il Governo ha espresso parere
  contrario"), is "reworded", and "mixed" is kept for an opposed commitment;
- one opinion changed later in the debate ("il Governo si rimetterà all'Aula") and not seen;
- two in the Senate: an opinion given the day before the vote, recalled by the President on the
  day, and an opinion given on the order of the day G1 that the person extends to the resolution
  voted with it.

In Decision 1's input the opinion adds little (80.5% with the sponsor, 81.3% with the opinion
instead; 873 motions). It helps once stage 2 weighs it apart for each side, next to the sponsor: when the
government is in favour of an opposition motion, the majority votes yes on almost all of them (99%),
which Decision 1 with the sponsor alone predicted for 73%. With the opinion in stage 2 the majority
goes from 90.7% to 93.5% right, the opposition from 77.0% to 77.8%; in all, 84.5% to 86.4%.

**Where the errors are left** (future scenario, 889 errors on 5,741 votes):
- the opposition's abstentions: 404 in the sample, 43 found; 41% of the errors. An abstention is
  often decided in the house, with no trace before the vote;
- the opposition families on the other opposition parties' motions (75% right): yes or abstain;
- the majority on the opposition's motions the government wants reworded: whether the sponsor
  accepts the rewording is not read.

**Reading more helps Decision 1 only a little.** With each family's record and the day's other
motions it goes from 79.0% to 80.2% without the sponsor (81.5% with the opinion; 873 motions): better before
2025 (80.7% against 78.3%), worse from 2025 on (78.5% against 81.0%). The gain comes from weighing
its answers with the statistics (stage 2): 2.5 to 5.4 points depending on the scenario (5.4 in
the debate scenario, where stage 2 also weighs the opinion).

**Tried and left out** (no gain beyond noise on the first 300 texts of the sample):
- a threshold of its own for abstentions: stage 2 rightly almost never predicts one (3 of 139
  right), and moving the threshold trades as many wrong yes and no for each abstention found;
- the answers of the other families of the same side on the same motion;
- precedents from the same government in stage 1 (-0.5 points without the sponsor, +0.6 with it);
- the family itself in stage 2 (-0.4 to -0.7 points: too few motions to learn from).

## Method and its limits

- **Only the past.** Stage 1 is trained on the years before the vote (the demo: on every earlier
  day), stage 2 on the sample's earlier years, the records and the members' attendance count only
  earlier days (`tests/test_twin_records.py`, `tests/test_twin_attendance.py`), and Decision 1 sees
  no later vote.
- **A sample.** Stage 2 learns from 765 texts; the figures are within about ±1.2 points. All 2,416
  texts (about 9,000 more Decision 1 requests) would make both firmer.
- **A small check.** The opinions were checked by hand on 30 motions only (24 right): the reading
  misses opinions changed later in the debate or given on another day.

## Limits of the system

- **The opposition's votes, above all abstentions,** are most of the errors left (77% right, against
  91% for the majority). An abstention is often decided in the house, with no trace before the vote.
- **Whether the sponsor accepts the rewording** decides the majority's vote on "reworded" motions,
  and is not read.
- **Texts only.** Bills are not predicted: their votes are used as records, but their text is not in
  the data.
- **Members** get their family's vote: who will break from it is not predicted. For an invented
  text the members are those of the last roll call on record.
- **Invented texts** get Decision 1's answer alone; a text written on the page has its precedents
  found by words, an approximation not measured.
- **Motions without text.** 79 of the 2,416 texts voted have no text in the data, only a title:
  they cannot be predicted.
