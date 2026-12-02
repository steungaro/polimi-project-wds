# Digital Parliament: predicting how parties vote

Block B asks how each party family would vote on a text, at a given moment. The text may be
invented. To know whether the predictions are worth anything, the system is measured on real
motions with their votes hidden: it sees only what was known before the day of the vote.

```bash
.venv/bin/python -m parliament.twin.data          # the votes to predict
.venv/bin/python -m parliament.twin.baselines     # simple predictors, measured on every vote
.venv/bin/python -m parliament.twin.combined      # a statistical predictor learning from them
.venv/bin/python -m parliament.twin.twin --motion aic1_00253_19 --prompt-only
.venv/bin/python -m parliament.twin.twin --text "Impegna il Governo a ..." --date 2025-03-01 --house chamber
.venv/bin/python -m parliament.twin.twin --motion aic1_00279_19 --engine decision
.venv/bin/python -m parliament.twin.evaluate --n 60 --engines decision gemma  # 60 motions, votes hidden
.venv/bin/python -m parliament.twin.opinion --sample 300                       # the government's opinion
.venv/bin/python -m parliament.twin.evaluate --n 300 --variants opinion        # the simulator with the opinion
```

The demo page, `apps/twin.py`, runs the simulator on a real motion with its vote hidden. The
motions are listed by short titles in Italian and English (`reference/motion_titles.csv`, written
once by `python -m parliament.twin.titles` with Gemini 3.5 Flash Lite). The models are called only
when the button is pressed:

```bash
.venv/bin/streamlit run apps/twin.py
```

It shows the predicted hemicycle, each family's vote with its probabilities, a sentence on why
(Gemini 3.5 Flash Lite, citing the precedents) and, on request, the real vote. Who signed the
motion and the government's opinion given in the house can be given to the simulator.
Only real motions with a stored bge-m3 vector can be picked: an invented text needs
`requirements-rag.txt` to find its precedents.

## The votes to predict

`parliament/twin/data.py` writes `data/twin/motion_votes.parquet`. It has one row per motion and
party family:
- votes on a whole motion or resolution, not secret;
- 18,701 votes of 11 families on 2,416 motions (1,791 in the Chamber, 625 in the Senate);
- positions: 59% yes, 32% no, 8% abstain.

For each row it also gives:
- the main issue and direction, from `reference/motion_issues.csv`;
- the family of the first signer, known for 95% of the motions;
- whether the signer's family and the voting family supported the government then. This comes
  from the last confidence vote before the date.

Voting along the lines of majority and opposition is weaker than expected:

| The family, on a motion signed by... | Yes | No | Abstain | Votes |
|---|---|---|---|---|
| itself | 99% | 0% | 1% | 1,974 |
| its side, majority family | 92% | 7% | 1% | 2,922 |
| its side, opposition family | 55% | 27% | 18% | 4,327 |
| the other side, majority family | 39% | 59% | 2% | 5,060 |
| the other side, opposition family | 41% | 42% | 17% | 3,469 |

Majority families approve 39% of the opposition's motions, often after rewording them with the
government. 524 of the 1,361 opposition motions were approved.

## Simple predictors

`parliament/twin/baselines.py` predicts every vote, using only earlier days.

| Predictor | Uses the sponsor | Right |
|---|---|---|
| always yes | no | 59.2% |
| side: yes on its own and its side's motions, no on the other side's | yes | 65.0% |
| issue: the family's usual position on the same issue and direction, in its present role | no | 64.8% |
| similar: its votes on the 15 earlier motions closest in meaning, same role | no | 59.7% |
| similar_side: as similar, among motions whose sponsor stood in the same relation to it | yes | 67.4% |

By relation to the sponsor:
- **Its own and its side's motions:** "side" is hard to beat (99% and 70%).
- **The other side's motions** are the hard part: 52% for "side", 62% for "similar_side".

Without the sponsor, as for an invented text, the best simple predictor is the issue history
(65%).

## A combined statistical predictor

`parliament/twin/combined.py` learns how to weigh the simple predictors. It uses the shares
behind them (the family's past positions on the same issue and on the closest motions), the
family, its role, the house and the kind of text. It is trained year by year: each year from 2014
on is predicted by gradient-boosted trees trained on the years before.

Votes from 2014 on (17,529):

| Predictor | Without the sponsor | With the sponsor |
|---|---|---|
| best simple predictor | 65.4% (issue) | 67.6% (similar_side) |
| combined | 65.0% | **70.9%** |

These are the figures to beat: **71% with the sponsor, 65% without**. Without the sponsor the
combination adds nothing to the issue history.

**Why the other side's motions are hard.** On the opposition's motions, the majority families
vote as a block. When the motion passes they vote yes 97% of the time, and when it fails they vote
no 98% of the time. There is one decision, not one per family, and it follows the government's
opinion, given in the chamber just before the vote ("favorevole con riformulazione",
"contrario"). None of the predictors sees that opinion.

## The simulator

`parliament/twin/twin.py` builds, for a text, a date and a house, without an LLM:
1. the government in office and the role of each family, from the last confidence vote before
   the date;
2. the 10 earlier motions closest in meaning, from the mean bge-m3 vector of their text, each
   with a one-line summary, its sponsor, its outcome and every family's vote;
3. optionally, the family that signed the text.

Two engines predict each family's vote from the same input:
- **Gemma 4** decides first whether the majority accepts the motion, since the majority votes as
  a block. It then gives each family's vote with a one-sentence reason that cites the precedents
  ([P1], [P2]...).
- **Gemini Decision 1** (`gemini-decision-1`, Gemini Decisions API) answers the same questions in
  one pass. There is one yes/no question on the majority and one choice per family (yes, no,
  abstain), each with calibrated probabilities. It gives no reasons. It answers in under half a
  second, and its free tier allows about 50,000 tokens a minute against Gemma's 16,000, so it can
  be measured on far more motions. Each family's vote is its own most likely answer. The answer
  on the majority is kept as a probability, and the vote with the majority families following it
  as a block is kept as `block`, for comparison.

The demo page uses Decision for the votes and their probabilities. For the reasons it uses Gemini
3.5 Flash Lite (`twin.explain`), which writes one sentence per family on the vote Decision chose,
citing the precedents. It is faster than Gemma and cannot contradict the votes shown.

For a real motion its own vote and every later vote stay hidden.

## First result: Decision 1 on 60 motions (26 November 2026)

60 motions with their votes hidden, 20 per legislature, 450 family votes. The figures cover the
same votes for every predictor:

| Predictor | Without the sponsor | With the sponsor |
|---|---|---|
| side (simple) | – | 73.1% |
| combined (statistical) | 66.9% | 75.6% |
| Decision 1, majority as a block (`block`) | 80.7% | 78.4% |
| Decision 1, each family's own answer (the prediction) | **83.3%** | **82.9%** |

On the other side's motions, the hard part, Decision 1 gets 82.6% without the sponsor, against
55-65% for the others. Three findings:
- Making the majority vote as a block lowers its accuracy. Its own answer per family is better.
- Knowing the sponsor does not help it: the text and the precedents already tell it.
- It does as well without the sponsor, which is the case of an invented text.

This was a first, small measure: 60 motions, so about ±4 points.

## Decision 1 on 291 motions

The sample of 300 motions, 100 per legislature, includes the 60 above. 9 of them have no stored
bge-m3 vector and were not predicted, which leaves 291 motions and 2,199 family votes:

| Predictor | Without the sponsor | With the sponsor |
|---|---|---|
| side (simple) | – | 70.8% |
| similar_side (simple) | – | 73.4% |
| combined (statistical) | 66.5% | 74.1% |
| Decision 1, majority as a block (`block`) | 76.7% | 76.7% |
| Decision 1, each family's own answer (the prediction) | **79.0%** | **80.2%** |

The gain is smaller than on the first 60 motions, but it holds:
- **The overall gain.** Without the sponsor, Decision 1 is 12.5 points above the combined
  predictor. With the sponsor, it is 6 points above it.
- **The other side's motions.** Here it gets 74.8% without the sponsor, against 55.5% for the
  combined predictor.
- **Its own answer still beats the block,** by 2 to 4 points.

**Does it remember the votes?** The motions of 2025 on are probably after its training data.
If the model knew the outcomes, it would do better on the older ones. It does not:

| Period | Motions | Votes | combined | combined, sponsor | Decision 1 | Decision 1, sponsor |
|---|---|---|---|---|---|---|
| before 2025 | 215 | 1,610 | 68.6% | 73.5% | 78.4% | 79.2% |
| 2025 on | 76 | 589 | 61.0% | 75.9% | 80.5% | 82.9% |

**One caveat.** The recent motions are easier for anyone who knows the sponsor: under the Meloni
government the majority rejects the opposition's motions almost always ("side" gets 81% in
2025-2026 against 67% before). With the sponsor, Decision 1 is 2 points above "side" on the recent
motions and 12 points above it on the older ones. Memory would look like this, but so does a strong
"side" that leaves little room above it. Without the sponsor, which is the case of an invented
text, the margin over the combined predictor is wider on the recent motions (19.5 points against
9.8). This points away from memory.

## The government's opinion

On the day of the vote a member of the government gives the opinion on each motion: in favour,
in favour if reworded, against, or left to the house. `parliament/twin/opinion.py` reads it with
Decision 1, with one request per day and house. Each motion voted that day gets one question with
six answers: `favourable`, `reworded`, `against`, `house`, `mixed` (in favour of some parts,
against others) or `none`.

The input is the part of each item of the day where the opinions are given, in the order of the
sitting:
- the government's speeches that mention "parere";
- the rapporteurs' speeches, since the government may only say "parere conforme a quello della
  relatrice";
- the short speeches between them, mostly the President's. In the Chamber the government often
  gives the opinions one motion at a time, and only the President names the motion ("Sulla
  mozione Baldino n. 1-00320?").

Long speeches go in only around each "parere". Answers to questions in the house
(interpellanze, interrogazioni) are left out, and so is any speech that announces a result.

**Read on every day with a motion vote.** These are 614 days. For the 2,416 motions:

| Opinion read | Motions | Approved |
|---|---|---|
| favourable | 671 | 669 (100%) |
| against | 729 | 45 (6%) |
| reworded | 626 | 521 (83%) |
| mixed | 161 | 90 (56%) |
| none, or no speech found | 218 | 167 (77%) |
| house | 11 | 6 |

**Checked on 30 motions.** These were drawn by kind of opinion and labelled blind from the same
text, by a model and not by a person (`reference/opinion_check.csv`):
- **The same label:** 24 of 30.
- **Reworded or mixed:** three motions get one label from Decision 1 and the other from the check.
  On these the government is against the premises and in favour of reworded commitments.
- **The "risoluzione di maggioranza":** on two resolutions the minister names only that, and
  Decision 1 reads `favourable` where the check says `none`. Both were the majority's and passed.
- **A real error:** one motion gets an opinion that the text does not give.

**What it adds.** Without the sponsor, with and without the opinion, on the same 290 motions
(2,193 votes):

| Predictor | Right |
|---|---|
| combined (statistical) | 66.4% |
| the majority follows the opinion; others as combined | 76.0% |
| Decision 1, without the opinion | 79.0% |
| Decision 1, with the sponsor | 80.3% |
| Decision 1, with the opinion | **80.6%** |

The opinion adds less than expected, 1.6 points:
- **The majority families.** Decision 1 already gets 88.0% of their votes from the text and the
  precedents. With the opinion it gets 90.5%.
- **The opposition families.** Their votes are most of what is left wrong, and the opinion barely
  changes them (68.6% and 69.2%).
- **Opinions "reworded".** The majority votes yes on 78% of these motions, and Decision 1 says yes
  on 91% of them. When the sponsor refuses the rewording, the majority votes against. The sponsor
  says so in the house before the vote, so it can be read too.

## The final prediction: Decision 1 with the records

Decision 1 alone stops at about 81%. Two steps were tried to go further, both with what is known
before the day of the vote.

**More to read for Decision 1** (`twin.py --context`, variants `context`, `context_opinion`,
`context_sponsor` of `evaluate.py`). The input also gets:
- each family's record in this government and house: its shares of yes, no and abstain on its own
  side's motions and on the other side's;
- its shares on earlier motions of the same issue, in the role it has now;
- the other motions voted in the same house that day, with sponsor and subject but not outcome;
- precedents from the same government and house first.

On the 2,193 votes it moves Decision 1 from 79.0% to 80.7% without the sponsor (81.0% with the
opinion): better on the majority and on the older governments, slightly worse under Meloni, and
more inclined to "yes".

**Weighing Decision 1 with the statistics** (`parliament/twin/records.py`, `parliament/twin/stack.py`).
`records.py` computes for every vote, from the roll calls of earlier days in the same house and
government, what the analyses say about the family: its agreement with the sponsor's family (in
all and in the last 180 days), its votes with the majority's line, the majority's thermometer of
the month before (docs/analysis.md, section 6), how often it sided with the opposition, members
who left it in the last 90 days, and the government's age. `stack.py` then works in two stages,
each trained year by year on the years before only:
1. the combined predictor with these records, on all the votes: from 65.0% to 66.4% without the
   sponsor, from 70.9% to 72.9% with it (17,529 votes from 2014 on);
2. a logistic regression on Decision 1's probabilities and those of stage 1, on the sample.

Three scenarios, by what is known about the motion (1,910 votes of the sample from 2015 on):

| Scenario | What is known | Decision 1 alone | Final |
|---|---|---|---|
| blind | the text only (an invented text) | 79.5% | **82.1%** |
| future | the text and its sponsor (a motion not yet voted) | 80.9% | **83.8%** |
| debate | also the government's opinion given in the house | 81.1% | **83.4%** |

In the "future" scenario the majority families are right 91.9% of the time, the opposition
families 74.1%; on the motions of 2025 on, 83.2%.

**How sure it is.** Each prediction comes with its probability, and the probability means what it
says ("future" scenario):

| Predictions at least this sure | Share of the votes | Right |
|---|---|---|
| 60% | 88% | 88.9% |
| 80% | 73% | 93.6% |
| 90% | 58% | 96.7% |

**Tried, and left out** (no gain beyond noise on this sample):
- a threshold of its own for abstentions: stage 2 rightly almost never predicts one (it gets 3 of
  139 right), and moving the threshold trades as many wrong yes and no for each abstention found;
- the answers of the families of the same side on the same motion;
- precedents from the same government in stage 1 (-0.5 points without the sponsor, +0.6 with it);
- the family itself in stage 2 (it lowered two scenarios by 0.4-0.7 points: too few motions).

**The vote taken as truth.** Only the vote on the whole motion is used (`data.py`). 82 of the 2,416
motions were also voted in parts; the 813 voted only in parts or only on the premise are left out.

`python -m parliament.twin.stack` prints the report and writes `data/twin/stack.parquet` and
`data/twin/eval/stack_report.csv`; it needs no API call once the variants above are in
`data/twin/eval/`.

## Measuring it

`parliament/twin/evaluate.py` takes the sample:
- 60 motions voted whole, 20 per legislature, drawn at random with a fixed seed;
- only from the second year of each legislature, so that families have precedents in their role.

It predicts each motion twice, with and without the sponsor. It then compares Gemma with the simple
predictors on the same votes, overall and by relation to the sponsor.

Points to watch:
- **What Gemma may remember.** Gemma may know the outcome of well-known votes. Random motions are
  mostly obscure, and the 2025-2026 ones are probably after its training data.
- **What stays hidden.** Only earlier votes are shown. Speeches are not used yet. Explanations of
  vote given on the day would reveal the vote, so they must stay out if speeches are added.
- **The government's opinion.** It is given in the house before the vote, so the simulator may see
  it (see below). The speeches that announce a result are left out of what Decision 1 reads.

## Next steps

- **The 9 motions without a vector.** The context variants were run on all 300 motions; the earlier
  variants still miss them (`evaluate --n 300 --engines decision` predicts only those missing).
- **The final prediction on the demo page.** `apps/twin.py` shows Decision 1's own answer; it should
  show stage 2 of `stack.py`, with stage 1 trained on all the votes before the motion.
- **A larger sample.** Stage 2 learns from 290 motions; all 2,416 (about 5,000 Decision 1 requests)
  would make it, and the figures above, firmer.
- **A check of the opinions by a person.** The 30 motions of `reference/opinion_check.csv` were
  checked by a model only.
- **Whether the sponsor accepts the rewording.** Read it together with the opinion. It decides
  the majority's vote on the "reworded" motions.
- **The opposition's votes.** These are most of the errors left (74% right against 92% for the
  majority); neither the sponsor, the opinion nor the records help much with their abstentions.
- **Invented texts on the demo page.** They need the bge-m3 model (`requirements-rag.txt`) to find
  the precedents.
