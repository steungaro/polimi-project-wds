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
```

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

## The twin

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

The plan is to use both: Decision for the votes and their probabilities, Gemma for the reasons
shown in the demo.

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
- **The government's opinion.** It drives the majority's vote and is in the reports. On the day of
  the vote a member of the government gives it, for 1,765 of the 1,791 Chamber motions and 610 of
  the 625 Senate ones. The motion is named by its number in 70% of the Chamber cases and 46% of
  the Senate ones. Elsewhere the speech says "contrario su tutte le altre" or names motions by
  their signers. The plan is to read it with Decision 1, with one request per sitting: the
  government's speeches as input and one question per motion voted. It is known before the vote,
  so it can be shown to the twin. Its gain will be measured separately. For an invented text it
  becomes a choice of the demo: "and if the government were in favour?".

## Next steps

- **The 9 motions without a vector.** On a machine with `requirements-rag.txt` installed, the same
  command (`evaluate --n 300 --engines decision`) predicts only the motions still missing.
- **The government's opinion.** Read it from the reports of the vote day with Decision 1 (one
  request per sitting), check about 30 by hand, and measure what it adds.
- **Gemma for the reasons.** On the same sample, and then on the demo page.
- **The demo page.** An invented text, the moment (government, house), optionally the government's
  opinion as a scenario, and the hemicycle with the predicted votes and the reasons.
