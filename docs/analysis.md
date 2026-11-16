# Analyses

## 1. Who votes with whom (`parliament/analysis/agreement.py`)

Run `python -m parliament.analysis.agreement` after `parliament.clean`. It writes to `data/analysis/`:

- `family_positions.parquet`: one row per roll call and party family, holding the family's
  position, the number of members who voted and its cohesion.
- `family_agreement.parquet`: one row per period (government or year) and pair of families.

The explorer shows both on its **Agreement** page.

### Method

- **Roll calls**: those with individual votes, excluding secret ballots (how members voted is
  unknown) and Senate quorum checks (which express no position). Each house is analysed on its own.
- **Position of a family**: the most common choice (yes, no or abstain) among its members who
  cast one. A family has no position on a roll call when fewer than 3 of its members voted, or
  when two choices tie.
- **Senate abstentions up to the 17th legislature** are counted as "no". Under the old Senate
  rules an abstention counted as a vote against. The new rules apply from 2018.
- The **Mixed group** is left out: it has no common line.
- **Agreement** of two families in a period is the share of roll calls on which both took the
  same position, out of those on which both took one.
- **Contested roll calls** are those on which the families did not all take the same position.
  Many roll calls are near-unanimous (technical amendments, ratifications), and they push every
  pair towards agreement. The contested version is the main measure. It covers 87% of roll
  calls, because a single dissenting family is enough to make one contested.
- Pairs that share fewer than 50 roll calls in a period are not shown.

### Sanity checks (contested roll calls, Chamber)

| Pair | Letta | Renzi | Gentiloni | Conte I | Conte II | Draghi | Meloni |
|---|---|---|---|---|---|---|---|
| Lega–M5S | 39% | 48% | 42% | **100%** | 3% | 88% | 3% |
| M5S–PD | 22% | 19% | 26% | 20% | **100%** | 99% | 87% |
| FI–PD | **81%** | 49% | 36% | 55% | 4% | 91% | 5% |
| FdI–Lega | 65% | 71% | 73% | 20% | 95% | **10%** | 100% |

These match the known history:
- the yellow-green majority (Conte I) votes as one, and so does the yellow-red one (Conte II);
- Forza Italia stays close to the PD under Letta, its government until November 2013;
- under Draghi everyone agrees except FdI, the only opposition party;
- under Meloni the parties of the majority agree on almost 100% of roll calls.

### Caveats

- **The first axis is government against opposition.** A party that changes side looks like a
  different party, even if its ideas have not changed. Any "shift" must be read with this in mind.
- **Agreement is relative**: different periods vote on different bills. Numbers can be compared
  across periods only as relations between parties, not as absolute positions.
- **Senate gap in 2016–2017**: the Senate endpoint has no roll calls between 8 November 2016 and
  18 October 2017. This was checked against the endpoint: it holds 17,310 roll calls for the 17th
  legislature, all of which we have. The Senate's Gentiloni period therefore covers only Oct–Dec
  2017, which is dominated by the end-of-life law (DAT, Dec 2017). That law explains the unusual
  M5S–PD agreement there.
- **Families must not mix alliances.** At first a single "moderate centre-right" family held
  NCD (in government with the PD, 2013–2018) and Noi Moderati (in the Meloni coalition). Its
  agreement with the PD then fell from 99% to 5%, which looked like one party changing side.
  It was actually different parties under one label. The centrists who supported the
  centre-left governments are now a separate family, `centre_left_centrists`: NCD/AP and ALA,
  plus the Chamber's SC-ALA group. These groups voted with the PD 91–100% of the time.
  `moderate_centre_right` keeps the small allies of Forza Italia: GAL, FL, CoR, Noi con
  l'Italia (Senate), Coraggio Italia and Noi Moderati. Rule: a family groups parties that sat
  on the same side, not only parties with similar ideas.
- **Senate, Oct–Dec 2017**: NCD/AP agrees with the PD on only 17% of contested roll calls.
  Those roll calls are mostly on the end-of-life law, which NCD/AP opposed.

## 2. Topics by month (`parliament/analysis/topics.py`)

Run `python -m parliament.analysis.topics` after `parliament.clean`. It writes to `data/analysis/`:

- `rollcall_topics.parquet`: the topic(s) of each roll call.
- `topic_months.parquet`: roll calls and distinct bills per house, month and topic.
- `topic_seasons.parquet`: for each topic, its share of roll calls in each calendar month and
  the *lift* (that share divided by the share of all roll calls in the same month).

The explorer shows them on its **Topics by month** page.

### Where the topic comes from

Only the Senate publishes a topic classification (TESEO). Both houses, however, record the
**committee in charge** of each bill (`bill_committees` in `data/clean/`), and that committee
gives the topic. Coverage is 100% of the voted bills in both houses (17th–19th legislatures).

The committees differ between the houses, and in 2022 the Senate merged its 14 committees
into 10. To use the same topics everywhere, they are grouped into the areas common to all of
them (`TOPIC_RULES` in `parliament/clean.py`):

| Topic | Chamber committees | Senate committees |
|---|---|---|
| constitutional_affairs | I | 1ª |
| justice | II | 2ª |
| foreign_affairs_defence | III, IV | 3ª, 4ª (until 2022); 3ª (from 2022) |
| eu_affairs | XIV | 14ª (until 2022); 4ª (from 2022) |
| budget | V | 5ª |
| finance | VI | 6ª |
| culture_education | VII | 7ª |
| environment_infrastructure | VIII, IX | 8ª, 13ª (until 2022); 8ª (from 2022) |
| economy_agriculture | X, XIII | 9ª, 10ª (until 2022); 9ª (from 2022) |
| labour_health | XI, XII | 11ª, 12ª (until 2022); 10ª (from 2022) |

Bills sent to joint committees get the topic of each committee.

### Linking roll calls to bills

- Amendments, articles and final votes carry the link to their bill.
- **Chamber orders of the day** (`ordini del giorno`, 12,681 roll calls) carry no link, but
  their number names the bill: "9/1334-B/128" is order 128 on bill C.1334-B. This is used to
  link them, or failing that the bill of the previous roll call in the same sitting (94% linked).
- **Motions and resolutions** are not on bills and have no topic.

Coverage: 87% of Chamber roll calls and 91% of Senate roll calls have a topic.

### First results

- **Budget** concentrates in December: lift 3.6–4.8 at the Chamber and 3.0 at the Senate.
  This is the budget law, which must pass by 31 December.
- **Finance** peaks in August at the Chamber (lift 3.1–4.6), with the summer tax decrees.

### Caveats

- Counting roll calls favours bills with many amendments: the budget law alone can produce
  hundreds of them in a few days. The number of distinct bills voted is the steadier measure.
- A topic says what a bill is about, not where a party stands on it. Positions by topic come
  from how the families voted on those bills (next analysis).
