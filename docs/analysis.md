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
  M5S–PD agreement there. The confidence votes by name recovered from the reports (see
  docs/data.md) add 15 roll calls inside the gap (Nov 2016–Aug 2017), too few to change this.
- **Families must not mix alliances.** At first a single "moderate centre-right" family held
  NCD (in government with the PD, 2013–2018) and Noi Moderati (in the Meloni coalition). Its
  agreement with the PD then fell from 99% to 5%, which looked like one party changing side.
  It was actually different parties under one label. The centrists who supported the
  centre-left governments are now a separate family, `centre_left_centrists`: NCD/AP and ALA,
  plus the Chamber's SC-ALA group. These groups voted with the PD 91–100% of the time.
  `moderate_centre_right` keeps the small allies of Forza Italia: GAL, FL, CoR, Noi con
  l'Italia (Senate), Coraggio Italia and Noi Moderati. Rule: a family groups parties that sat
  on the same side, not only parties with similar ideas.
- **`left` in the Chamber, 2017**: it holds SI-SEL (`gr1609`, always in opposition) and Articolo
  1-MDP (`gr2749`, split from the PD in February 2017). The two groups voted alike on 69–90% of roll
  calls per quarter (MDP and PD on 45–62%), so they stay one family. But MDP voted confidence in
  Gentiloni from April to September 2017 and SI-SEL never did: with more deputies, MDP makes the
  family count as majority in those months. Both voted no from October 2017.
- **`left` in the Senate** is only MDP (2017–2018). Sinistra Italiana, LeU in the 18th and AVS in
  the 19th sat in the Mixed group, which has no family because its members follow no common line,
  so the Senate has no left family outside 2017–2018.
- **Senate, Oct–Dec 2017**: NCD/AP agrees with the PD on only 19% of contested roll calls.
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

### Results

- **Budget** concentrates in December: lift 3.6–4.8 at the Chamber and 3.0 at the Senate.
  This is the budget law, which must pass by 31 December.
- **Finance** peaks in August at the Chamber (lift 3.1–4.6), with the summer tax decrees.

### Caveats

- Counting roll calls favours bills with many amendments: the budget law alone can produce
  hundreds of them in a few days. The number of distinct bills voted is the steadier measure.
- A topic says what a bill is about, not where a party stands on it. Positions by topic come
  from how the families voted on those bills (next analysis).

## 3. Concrete issues of each bill (`reference/bill_issues.csv`)

Committee areas are too coarse to tell where a party stands ("justice" says nothing about
whether a law is tougher or softer). Every voted bill is therefore labelled with the concrete
**issues** it deals with and, where the issue has one, the **direction** it moves in.

### Codebook (`reference/issues.csv`)

There are 49 issues, each with a definition and one of 10 broad areas. Examples: migration, Ukraine and Russia,
Israel and Palestine, end of life, regional autonomy, taxation, labour market, housing. For 24
of them the codebook defines an axis, for example:

- migration: more open ↔ more restrictive;
- taxation: lower tax burden ↔ higher tax burden or more enforcement;
- labour market: more worker protection ↔ more flexibility.

### Labels

For each bill, `reference/bill_issues.csv` records:

- `issues`: 1 to 3 issue ids, the main one first;
- `directions`: one per issue, `pro` or `contra` along the issue's axis, compared with the law
  before the bill; `none` for issues without an axis or bills that do not move along it;
  `unclear` when the direction is mixed or cannot be told;
- `flags`: `ratification`, `omnibus`, `inquiry_commission`, `extension`;
- `basis`: `title` if the title alone supports the label, `knowledge` if it relies on what the
  labeller knows about the law (9% of the bills);
- `note`: one sentence on what the bill does and why the direction was chosen.

### How the labels were made

- **Who labelled them.** Claude (Claude Code, Opus 5.5) read the bill titles. 100 bills were
  labelled first as a pilot and reviewed with a team member. The remaining 1,860 were then split into
  6 batches, each labelled by a separate Claude subagent given the same codebook, rules and pilot.
- **One label per law.** 416 Chamber bills are the same law as a Senate bill: they take the
  Senate bill's labels, so the two houses stay consistent.
- **Consistency pass.** Readings of the same law (e.g. C.204 and C.204-B) take the labels of the
  latest reading, which aligned 12 bills. A housing issue was added after two batches labelled
  the Piano Casa differently, and the taxation axis was reworded to cover tax increases.
- **Result.** 2,370 bills. 506 of the bills labelled directly carry a pro/contra direction and
  158 issue labels are `unclear`.

### Validation

**1. Blind check of the issues.**
- `reference/validation/sample.csv` holds 120 bills, drawn at random with a fixed seed in two
  strata of 60: bills whose labels carry a direction, and all the others. Chamber copies of Senate
  labels are left out.
- A team member labelled them in `apps/validate.py`, which shows only the title. Answers are in
  `reference/validation/user_labels.csv`; `python -m parliament.analysis.validate_issues`
  compares them with the labels.
- Results, weighted to the population:

| Agreement | |
|---|---|
| Main issue identical | 57% |
| Team member's issue among the labels | 64% |
| Team member's **area** among the labels (10 areas) | **90%** |
| Same direction, when the issue matches | 83% |

- **The broad area is reliable; the fine issue less so.** Most disagreements came from the
  codebook, not from the labels:
  - Ratifications were placed by the team member under treaties, development cooperation or EU
    integration, because the codebook did not say where a ratification goes.
  - The four justice issues overlapped.
  - The rule "a constitutional bill takes its subject" was not shown on the page.
- The codebook was then sharpened:
  - every ratification has `international_treaties` as its main issue;
  - the justice issues have explicit boundaries;
  - the constitutional rule is in the definitions;
  - each issue belongs to one of 10 broad areas (`area`), to be used when robustness matters
    more than detail.
- These figures were computed after the 437 ratifications were reordered (treaties first).
  The team member's answers, given with the old codebook, were not changed.

**2. Directions cannot be checked blind from titles.** The team member answered "none" for 97 of 120
bills: a non-expert cannot tell from a title whether a law is more open or more restrictive.
Directions mostly rest on what the law contains. Directions are therefore relied on, and checked,
only for the 14 **flagship issues** (`flagship = yes`), the ones used to compare party
positions:
- migration, Ukraine, Israel and Palestine;
- civil rights, end of life, reproductive rights, citizenship, drugs;
- labour market, taxation;
- regional autonomy, environment;
- crime and security, justice system.

**3. Direction check with sources (not blind).**
- `reference/validation/direction_sample.csv` holds 60 flagship direction labels, up to 5 per
  issue.
- `apps/check_directions.py` shows each label with its reason and a link to the bill's official
  page, and a team member judges it: right, wrong direction, wrong issue, or can't tell. Answers go to
  `reference/validation/direction_checks.csv`.
- This measures how often a label holds up when checked against the source. It is not
  independent agreement, and must be reported as such.

Results (60 labels, 13 issues; none for Israel and Palestine, whose bills carry no direction):

| Verdict | Title-based (43) | Knowledge-based (17) | All (60) |
|---|---|---|---|
| Right | 42 | 16 | 58 (97%) |
| Wrong direction | 0 | 0 | 0 |
| Wrong issue | 0 | 0 | 0 |
| Can't tell, even from the source | 1 | 1 | 2 |

The two unclear cases and the team member's comments led to these fixes:
- **Tax treaties carry no direction.** A double-taxation convention that adds exchange of tax
  information had `taxation = contra` (more enforcement), but the treaty also removes double
  taxation, so it moves the tax burden neither way. All 24 ratifications with a taxation direction
  were set to `none`.
- **Same decree, same labels.** Decree 16/2023 (temporary protection for people from Ukraine) had
  `migration = pro` in the Senate and `none` in the Chamber. Both now have `none`: these
  Ukraine-specific measures are recorded under `ukraine_russia`, so that they do not count as a
  general position on migration. Decree 201/2025 had `defence_military = none` while the other arms
  decrees for Ukraine have `pro`; it now has `pro`.
- **Kept as labelled.** The other unclear case, an opposition constitutional bill on art. 116–117
  (Senate 57195), is `regional_autonomy = contra`. The title states a supremacy clause for state
  law and moves shared powers to the state, so the label stays.

### Known limits

- Titles do not always say what a law does. Where they do not, labels rely on the labeller's
  knowledge (`basis = knowledge`), which may be wrong and is weaker for 2025–2026.
- Some directions are contested by nature (e.g. separation of judges' and prosecutors' careers:
  `pro` = more guarantees for the accused). They follow the codebook and are listed in the notes.
- Few laws deal with some issues (Israel and Palestine 3, drugs 4, reproductive rights 5): in
  Parliament these are mostly voted as motions, labelled separately (section 4).

## 4. Motions and resolutions (`reference/motion_issues.csv`)

Many positions are taken in motions and resolutions, not in laws: Israel and Gaza, Ukraine before
and after 2022, European Councils, international missions. These documents are labelled with
the same codebook.

### Data (`parliament/motions.py`, see docs/data.md)

- 3,241 documents voted in the Assembly from 2013: 2,571 in the Chamber (1,819 motions and 752
  resolutions) and 670 in the Senate. They are linked to 5,889 roll calls.
- **Chamber:** full text from the PDF of each act. Two documents are missing because their PDFs
  are broken on the server.
- **Senate:** the text of 294 of the 299 voted motions. `senato.it` refuses scripts, so these
  pages were opened by hand and saved (see docs/data.md). Missing: 1-00062 of the 19th (page not
  available), one 18th-legislature motion whose roll-call title has no number, and three
  proposals of the Giunta delle elezioni filed as motions. Resolutions are printed in the
  Allegato A of the sitting report, saved the same way for the 125 sittings with a voted
  resolution: 310 of the 318 voted resolutions have their text. The other 8 are 7 committee
  resolutions, whose text is a separate document, and a 2015 Senate decision recorded as a
  resolution; they rest on the roll-call title.
- Each roll call records which part was voted (`part`):
  - `whole`: the whole document;
  - `premise`: the premise only;
  - `part`: some commitments;
  - `amendment`: an amendment to the document.

  Many motions are voted by parts. A part is given the label of its document, which is an
  approximation.

### Labels

- Columns: house, leg, motion_id, issues (1 to 3), directions, summary (one sentence on what
  the document asks), basis, note.
- **Direction** means which way the document pushes compared with the government policy of the
  time, on the issue's axis. For example, asking to recognise the State of Palestine gives
  `israel_palestine = pro`. Asking to keep sending support to Ukraine gives `ukraine_russia = pro`,
  even when the government already does it.
- Labelled by 18 LLM subagents (Claude). Each worked on about 180 documents, with the documents of
  one sitting kept together. A script checked every output: ids, issue codes, and one direction
  per issue.
- **Basis:**

  | Basis | Rows | What the label rests on |
  |---|---|---|
  | `text` | 3,172 | The text of the document: Chamber, Senate motions and Senate resolutions. |
  | `title` | 60 | The Senate title (orders of the day, committee resolutions). |
  | `knowledge` | 9 | The labeller's knowledge, when the title gives only the debate. |

- **Truncated text.** Labellers saw the first 300 characters of the premise and the first 1,800
  of the commitments. Long resolutions (international missions, European Councils) were labelled
  from their first points only, so 674 Chamber documents with a flagship issue have a longer text
  than was read.
- **One fix after merging.** 18 resolutions that explicitly ask to keep supporting Ukraine had
  `none` in some batches. They were set to `pro`, as the codebook says.

### Validation (not blind)

- **Sample:** `reference/validation/motion_sample.csv`, 40 documents in three strata:
  - 26 Chamber motions with a direction on a flagship issue, 2 per issue (none of the flagship
    issues has fewer than 2). 19 of the 26 have commitments longer than the 1,800 characters the
    labellers read, which tests whether the truncation matters;
  - 8 other Chamber motions;
  - 6 Senate documents labelled from the title.
- **App:** `apps/check_motions.py` shows the full operative part of each motion, or the Senate
  title, next to its labels, and asks three questions:
  - is the summary right?
  - are the issues right?
  - is the direction right?

  Answers go to `reference/validation/motion_checks.csv`.
- Like the direction check of the bills, this measures how often a label holds up when checked
  against the source.

**Results:**

| Question | Right |
|---|---|
| Summary | 40 of 40 |
| Issues | 40 of 40 |
| Direction (27 documents with one) | 26 of 27 |
| Direction, commitments truncated for the labellers (13) | 13 of 13 |
| Direction, commitments read in full (14) | 13 of 14 |

- **Truncation does not matter.** The 13 documents whose commitments were cut were all labelled
  correctly, so no second pass on the full texts is needed.
- **The one error** is a 2015 motion on the cash limit and card fees. It was labelled
  `taxation = contra` (more enforcement), but cutting merchant fees lowers the burden, so it is
  now `pro`.
- **One fix from a comment.** A 2024 resolution asking for humanitarian aid and reception for
  Ukrainians had `ukraine_russia = unclear`. It is now `pro`.
- Both fixes are recorded in the label notes.
- The Senate documents labelled from the title have very few directions (one in the sample), since
  most titles do not say which way a document pushes.

### Senate motions relabelled on their text

The 293 Senate motions with a saved text were labelled again from their commitments by 6
subagents, with the same instructions, without seeing the old labels: first the 106 on flagship
issues, then the other 187.

- Main issue unchanged for 85% of them (84% for the second group); 97% of the new labels share at
  least one issue with the old one.
- Directions: no direction flipped from pro to contra or back. The first 106 have 72 usable
  directions instead of 57, the other 187 have 41 instead of 7: most titles do not say which way a
  motion pushes. Of the issues in both labels of the first group, 27 changed direction:
  mostly `unclear` or `none` became `pro` once the commitments were visible (e.g. the 2014 motions
  on Mare Nostrum that ask for EU-wide reception), and a few `pro` became `none` (the ecobonus
  motions are about lower taxes, not the environment).
- One label set by hand: the PD motion of 10 October 2023 on Israel (1-00076) is `none`, not `pro`.
  It asks what the majority and Italia Viva motions of the same day ask (hostages, Israel's
  defence, two states) and adds humanitarian corridors only.
- 1-00051 of the 18th (gender violence), saved later, was labelled by hand from its text.
- Two documents on Patrick Zaki (Chamber motion 1/00421 of the 18th and a Senate order of the day)
  had `citizenship = pro`. They ask to grant citizenship to one person for merit and do not change
  the citizenship rules, so their direction is now `none`.

### Senate resolutions relabelled on their text

The 310 Senate resolutions with a saved text were labelled again by 5 subagents, with the same
instructions plus an addendum (approval-only resolutions, deficit reports, justice reports).
Before, 158 rested on the title and 152 on the labeller's knowledge, so none had a direction
usable for party positions.

- Main issue unchanged for 91%. No direction flipped between pro and contra.
- 209 usable directions now, against none before.
- About 66 resolutions have no operative part: majority texts that only approve the government's
  communications ("udite le comunicazioni, le approva") or authorise new borrowing. They are
  labelled with the subject of the debate and direction `none`.
- The labellers read up to 6,000 characters of commitments. In 14 longer texts a flagship issue
  appears only later; each was read and 4 labels were completed by hand (two AVS/SEL resolutions
  asking the EU to recognise Palestine, one asking for shared reception of refugees, one FdI
  resolution asking to close the sea borders), recorded in the note column.
- Known inconsistency, not fixed: on `eu_integration`, asking to drop EU fiscal rules is `contra`
  in some batches and `unclear` or `none` in others. It is not a flagship issue.

### Rule for party positions

`basis = knowledge` directions are **never** used to measure party positions. For many Senate
resolutions the labellers inferred the direction from the group that tabled them, e.g. "a Lega
resolution on the EU is contra". Using those directions to measure the Lega's position would be
circular. Their issues are still usable.

### First look (share of a family's votes on the pro side of an issue)

Roll calls on the whole document or on some of its commitments, with directions based on the
text or the title. A `yes` on a `pro` document or a `no` on a `contra` document counts as pro.

| Issue | What it shows |
|---|---|
| Israel and Palestine | 19th legislature: left 93%, M5S 89% and PD 90% on the side of more pressure on Israel; FdI, Lega and FI 18%. In the 17th the PD was at 33%. |
| Ukraine and Russia | 17th (sanctions after Crimea): PD 100%; M5S 46%, left 25%, Lega 22%, FI 19%, FdI 0%. 18th (Draghi, 2022): 91–93% for most families, FdI (in opposition) 84%. 19th: M5S 18%, left 20%, PD 69%, FdI, Lega and FI 71%. |
| Migration | M5S 85% in the 17th, 48% in the 18th (government with the Lega), 89% in the 19th. FdI, Lega and FI 7–16% throughout, except the Lega at 30% in the 18th. |

With the Senate resolutions, part of the majority's "pro" share on Israel in the 19th comes from
opposition resolutions voted by parts: the majority approved some of their points (e.g.
humanitarian aid) and rejected others, and a part takes the direction of its whole document.

Shares are computed as in section 5: main issue of motions and bills, every issue of resolutions,
each document counted once per family.

**Caveat.** The majority usually votes against opposition motions whatever they say. This
explains, for instance, the 71% of FdI and Lega on Ukraine in the 19th: they vote down opposition
motions that ask for even more support. To tell a real position from opposition dynamics, compare
votes on the motions of one's own side with votes on the other side's.

## 5. One table for bills and motions (`parliament/analysis/issues.py`)

Bills and motions are labelled separately, because their sources differ (titles, motion texts),
but they answer the same question: how a party votes on an issue. `rollcall_issues.parquet`
gives every roll call its issues and directions, whatever the document. `issue_positions.parquet`
gives the family positions on the roll calls that count.

### Which roll calls carry a direction

| Document | Roll calls with the document's direction | Roll calls with its issue only |
|---|---|---|
| Bill | final vote | articles, amendments, orders of the day (they can go either way) |
| Motion or resolution | whole text, or some of its commitments | premise only, amendments |

- Motion directions with `basis = knowledge` are dropped, as section 4 explains.
- Bill directions with `basis = knowledge` are kept: there the knowledge is about what the law
  does, and it was checked against the official pages.

This gives 2,859 roll calls with a direction (421 final votes on bills, 2,438 votes on motions and
resolutions), 3,738 roll call–issue pairs in all.

### Which issues count, and how much each document weighs

A document has up to three issues, main first. Two checks on the first results showed that
counting every issue of every roll call distorts the positions:

- **Secondary issues.** About half of the roll call–issue pairs are a second or third issue. In
  motions and bills these are often side details: school fees labelled as taxation, the powers of
  municipalities over gambling as regional autonomy. The vote is about the main issue, so a share
  built on them says little about the secondary one. In resolutions it is different: they close
  a debate on government communications (European Councils, DEF, missions) and cover several
  subjects by nature, and the labellers added an issue only when the commitments take a clear
  position on it (e.g. a ceasefire in Gaza in a European Council resolution). Most of the evidence
  on Israel and Ukraine comes from there: 26 of the 42 documents with a direction on Israel and
  105 of the 180 on Ukraine have it as a second or third issue of a resolution.
- **Votes by parts.** Some motions are voted in 7–10 parts. Counted roll call by roll call, a
  handful of documents dominated an issue (e.g. the fair-pay motions made up most of the labour
  votes of the 18th).

Rules:

| Case | Counts in the main results (`headline`)? |
|---|---|
| Main issue of any document | yes |
| Second and third issues of a resolution | yes |
| Second and third issues of a motion, bill or order of the day | no, kept for a sensitivity check |

- **One document, one vote per family.** `weight` = 1 / the number of roll calls on the document
  where the family voted yes or no, so the parts of a document together count as one document,
  with the share of parts the family voted on the pro side. Shares are weighted means.
- No intermediate weights (e.g. 1, 0.5, 0.25 by rank): any value would be arbitrary, while the
  rule above rests on what the documents are.
- With these rules 2,213 roll calls and 1,458 documents count (1,698 document–issue pairs, out of
  2,299 with any direction).

**Effect.** The flagship issues barely move, since their evidence is main issues and resolutions
(e.g. Israel in the 19th: left 96% → 93%, PD 88% → 94%, the right 16% → 14%). The tangential
issues move most: regional autonomy in the 19th goes from 75–85% for every family to 17–33% for
the opposition and 93% for the majority, which is the vote on the Calderoli law and not motions on
cohesion funds or gambling. Labour in the 18th no longer rests on the fair-pay motions.

### Two issues split, and contested documents

Checks on the 19th legislature showed two issues mixing contested and consensual documents:

- `civil_rights_lgbt` held the civil unions and the ddl Zan, but also antisemitism laws, the right
  to be forgotten for former cancer patients and motions against racism, voted by almost
  everyone. The right came out at 82% "extends rights".
- `crime_security` held self-defence and the security decrees, but also the motions to dissolve
  neo-fascist groups, labelled "tougher on crime", so the left looked tough on crime.

Two issues were added to the codebook (now 49): `anti_discrimination` (racism, antisemitism,
equality between women and men, disability, former cancer patients) and `political_extremism`
(neo-fascist and other extremist groups; jihadist terrorism stays in `crime_security`).
`civil_rights_lgbt` now covers LGBT rights and family law only. The 408 documents carrying one of
the two old issues were checked by 2 subagents, which only decided whether the issue stays or
moves to a new one, keeping its direction: 68 moved to `anti_discrimination` and 10 to
`political_extremism`. On the 19th legislature, `crime_security` now reads FdI, Lega and FI 95%,
PD 27%, M5S 40% on the "tougher" side.

`contested` (in `issue_positions`) marks a document–issue on which at least one family is mostly
on the pro side and another mostly on the other side. 75% of the position rows are on contested
documents, but the share varies by issue: 19% for gender-based violence (almost everything
unanimous), about 54% for anti-mafia and regional autonomy, 86% for Israel, 92% for migration.
The explorer can hide the uncontested documents.

### Camp of the sponsor

- **Sponsor of a motion:** the group of its first signer on the day of the vote.
  - Chamber: the signer's name from the PDF. Found for 96% of documents.
  - Senate: the first signer of the saved text, otherwise the surname in the roll-call title; kept
    when only one senator has that surname. Found for 91%.
- **Majority or opposition:** a family is in the majority if most of its members voted for the
  government at the last confidence vote in that house.
- **`sponsor_side`:** `own` when the voting family and the sponsor are on the same side of that
  line, `other` when they are not. Two opposition parties are in the same camp. Bills have no
  sponsor here (`unknown`).

Reading positions on each camp's documents separately is how the explorer separates a position
from the majority's habit of rejecting opposition motions. For example, on Ukraine in the 19th
legislature FdI, Lega and FI vote on the pro side 100% of the time on majority documents and 62%
on opposition documents.

### Explorer: Issues page

The page has three parts:
- **Filters:** issue (flagship issues first), house, and documents of the family's own camp, of the
  other camp, or all. A switch adds the second and third issues of motions and bills (sensitivity
  check), another hides the documents every family voted the same way.
- **Heatmap:** the share of each family's documents on the pro side, by year (weighted as above;
  cells with fewer than 2 documents are hidden).
- **Table:** the documents, each with its summary, sponsor, outcome and how every family voted.

## 6. Majority cohesion (`parliament/analysis/cohesion.py`)

Run `python -m parliament.analysis.cohesion` after `parliament.analysis.agreement`. It measures, month
by month and for each government from Letta to Meloni, whether the parties that support the
government vote together. It writes to `data/analysis/`:

- `majority_support.parquet`: how each party family voted on each confidence vote, on all its members.
- `majority_rollcalls.parquet`: per roll call, the majority line, whether the partners split, the votes
  against the own party, whether the majority lost, the margin.
- `majority_monthly.parquet`: per house, government and month, the six signals and their scores.
- `majority_departures.parquet`: one row per member who left a majority family, and their vote at the next
  confidence vote.
- `majority_rebels.parquet`: per member who left, the votes against their own group in the six months before,
  compared with the members who stayed.
- `majority_seats.parquet`: seats of the majority and yes votes at each confidence vote.
- `majority_pressure.parquet`: per government and month, the signals in alarm in the two houses.
- `majority_drift.parquet`: per majority family and month, how often it sided with the opposition.
- `majority_robustness.parquet`: the results under other choices of the rules.

`streamlit run apps/cohesion.py` opens the charts.

### Majority

A family is in the majority from a confidence vote on which it supports the government to the next
one, within the same government. It **supports** the government when its yes outnumber its no and
abstentions and come from at least 25% of its members. The Mixed group is left out.

The threshold is needed because parties withdraw in two ways. Some vote against or abstain (Italia
Viva in January 2021). Others leave the chamber: on 20 July 2022 no M5S or Lega senator voted, and 2 of
51 from Forza Italia voted yes, so counting only the members who voted would keep Forza Italia in the
majority. But loyal parties also miss confidence votes: asking for half of the members gives 33
withdrawals, 23 of them by families that support the same government again later (on 29 July 2021 only
17 of 50 Forza Italia senators voted). With 25% there are 15, 5 of them followed by new support.

This differs from `confidence_support.supports` (used in section 5), which counts only the members
who voted.

### Six signals

Per house, government and month; higher means a weaker majority. The line of the majority is the
position of most of its voting members. Roll calls are those of section 1 (no secret ballots, no quorum
checks): 87,851 with a majority, 58% of them on government bills, i.e. bills presented by the
government, a minister or the President of the Council (1,434 of 2,370).

| Signal | Definition | Roll calls |
|---|---|---|
| Partners split | share of roll calls on which at least two majority families took different positions | government bills |
| Rebels | share of the votes of majority members against their own family's position | government bills |
| Defeats | share of roll calls lost: line yes and rejected, or line no and approved | all |
| Thin margin | 1 - median of (votes with the line - votes against) / votes cast (the app shows the margin itself) | government bills on which a family outside the majority took another position |
| Confidence defections | members of the families that supported the government at the vote before who voted no or abstained, plus all who did not vote yes in a family that withdrew | confidence votes |
| Departures | members who left the majority families for another family or the Mixed group, as a share of the seats of the majority at the latest confidence vote | none (group memberships) |

- An abstaining majority is not defeated: it lets the text pass.
- Departures leave out the groups dissolved as a whole (all their members move on the same day, e.g. Coraggio
  Italia in June 2022) and the members who leave Parliament. At least 5 members of a group on the same day leave
  together. A split may keep supporting the government (NCD in November 2013): the signal counts who leaves
  a party, not who leaves the majority.
- Absences in a family that still supports the government are not defections.
- A month with fewer than 10 roll calls for a signal has no value for it (19 of 161 Chamber months and
  41 of 160 Senate months for the partners' split).
- Government bills leave out most votes of conscience, which are on bills of members of Parliament.

**Score**: (value - mean of the government's previous months) / scale. The scale is the larger of the
standard deviation of those months and that of the signal over all the months of the house. The first
three months of a government have no score. A signal is **in alarm** from a score of 2; the colour of a
month counts the signals in alarm in the two houses together (none green, one orange, two or more red).

**Drift**: on the votes on government bills where the other majority families and the opposition
took different positions, how often a family sided with the opposition.

### Results

| Government | How it ended (`reference/government_ends.csv`) | Months with an alarm | Alarms |
|---|---|---|---|
| Letta | decision of the PD leadership | 4 of 8 | rebels (Sep 2013), departures of NCD from Forza Italia and Forza Italia leaving the majority (Nov), Chamber defections (Dec), partners split (Feb 2014) |
| Renzi | referendum | 4 of 32 | rebels (Jul 2014, Dec 2015), 8 departures in the Senate (Dec 2014), 2 votes lost of 82 (Sep 2015); none in the last year |
| Gentiloni | end of the legislature | 3 of 11 | partners split (Apr and Jun 2017), rebels (Apr), confidence defections (May) |
| Conte I | the Lega withdrew | 1 of 12 | 5 votes lost of 214 in August 2019, on the TAV motions, the day before the Lega ended the majority |
| Conte II | Italia Viva withdrew | 4 of 14 | 5 votes lost in the Senate (Jun-Aug 2020), confidence defections (Jan 2021) |
| Draghi | M5S, Lega and Forza Italia withdrew | 7 of 15 | rebels (May 2021), partners split (Jul 2021, Apr 2022), one vote lost (Oct and Dec 2021), departures from the M5S (Jun 2022), confidence defections (Jul 2022) |
| Meloni | in office | 1 of 47 | rebels (Apr 2024) |

- **Draghi, April 2022**: the partners split on 119 of 266 Chamber votes on government bills, all on the
  reform of the judiciary (C. 2681); Italia Viva voted against the line of the majority on 116. It is also
  the largest drift before a withdrawal: 26% of the divided votes, three months before the crisis.
- **Departures**: the largest exit before a withdrawal is that of Di Maio from the M5S, 50 of 155 deputies on 21 June
  2022, a month before the end of the Draghi government. NCD left Forza Italia (29 of 96 deputies) three months before
  the end of Letta. The exits that created Italia Viva (September 2019) and Articolo 1-MDP (February 2017) came 16 and
  13 months before the end of Conte II and Gentiloni, in the first months of those governments, which have no score.
  Conte I has no exit at all (9 single departures).
- **Seats**: without Italia Viva the families supporting Conte II hold 47% of the Chamber and 43% of the Senate (54% and
  52% at the start). With the Mixed group the yes were 51% and 49%.
- **Conte I and Conte II**: no drift. Lega and M5S took the same position on government bills until the end.
- **Conte II**: none of the five votes lost in 2020 is on a government bill.
- **Letta, Renzi, Gentiloni**: the votes do not explain how they ended, which was decided elsewhere.

Months with an alarm in the last year of the governments, by how they ended, and in all the other
months (months after the resignation left out):

| Rules | A partner withdrew (Conte I, Conte II, Draghi) | Decision of the largest party (Letta) | Referendum (Renzi) | Elections (Gentiloni) | Other months |
|---|---|---|---|---|---|
| main | 10/36 (28%) | 4/8 (50%) | 0/12 (0%) | 3/10 (30%) | 7/73 (10%) |
| only the signals from the votes | 9/36 (25%) | 4/8 (50%) | 0/12 (0%) | 3/9 (33%) | 6/73 (8%) |
| support: half of the members | 11/36 (31%) | 3/8 (38%) | 0/12 (0%) | 2/10 (20%) | 10/73 (14%) |
| support: a third | 10/36 (28%) | 3/8 (38%) | 0/12 (0%) | 3/10 (30%) | 7/73 (10%) |
| support: a tenth | 10/36 (28%) | 4/8 (50%) | 1/12 (8%) | 3/10 (30%) | 6/73 (8%) |
| defeats on government bills only | 6/36 (17%) | 4/8 (50%) | 1/12 (8%) | 3/10 (30%) | 6/73 (8%) |
| scale from the past only | 11/36 (31%) | 8/8 (100%) | 1/12 (8%) | 3/10 (30%) | 11/73 (15%) |

### Leaving the majority

540 members left a party of the majority between 2013 and today, 261 of them in groups (at least 5 members
of the same group on the same day). We asked two more questions about them.

**Where did they go?** A group that leaves forms a new group or moves to the Mixed group, so its name does
not say whether it joined the opposition. We look instead at how its members voted at the next confidence
vote of the same government: yes, no or abstain, or did not vote.

| | yes | no or abstain | did not vote | no later confidence vote |
|---|---|---|---|---|
| left in a group (261) | 198 | 26 | 37 | 0 |
| left alone or in a small group (279) | 109 | 51 | 69 | 50 |

Most splits stay in the majority: NCD with Letta (November 2013), MDP with Gentiloni (February 2017),
Italia Viva with Conte II (September 2019), Coraggio Italia and Di Maio's group with Draghi (2021 and June
2022). The only group that went straight to the opposition is the M5S members expelled in February 2021
for voting against the Draghi government. Italia Viva and MDP left the majority later, as new parties: the
split and the withdrawal are two different moments, months apart.

This is not used in the score of the departures: counting only the members who did not vote yes would
need votes taken after the month, it is already in the confidence defections when they vote no, and it
gives more alarms in the other months (14% against 10%). The app reports it next to each alarm on the
departures instead.

**Were they rebels before leaving?** The line of a group on a vote is the choice of most of its members who
voted. For each member who left, we take the 180 days before and compute the share of their votes against
that line, and do the same for the members of the group who stayed (at least 30 votes each, at least 10
members who stayed). A leaver is an outlier when this share is above the 90th percentile of those who
stayed. If leavers voted like everybody else, about 10% of them would be outliers.

| | compared | outliers |
|---|---|---|
| left alone or in a small group | 233 | 64 (27%) |
| left in a group | 245 | 45 (18%) |

Members who leave alone often were already voting against their group: 27%, almost three times what we
would expect, with a median of 0.8% of their votes against the group, against 0.4% for those who stayed.
Large splits mostly were not: 4% of the deputies and none of the senators who left Forza Italia for NCD in
2013, 7% of the deputies who left the M5S with Di Maio in 2022. Those splits were decided by the leaders and
the votes do not announce them. The groups with many outliers are the M5S members expelled in 2021 (who
had voted against the Draghi government before being expelled), and MDP (50%) and Italia Viva (31%) in
the Senate.

### Limits

- **It describes, it does not predict.** Three governments fell because a partner withdrew. The scale
  of the scores uses all the months, so a score was not available at the time: with a scale from the past
  only, the other months have alarms more often (15% against 10%).
- **The rules were settled on these same data.** These were changed after seeing the first results:
  counting the signals in alarm instead of averaging their scores, not counting an abstaining majority as
  defeated, the definition of support, leaving out scattered absences from the defections, the margin only
  on opposed votes. Some of these changes were prompted by crises that did not show up (Conte II, Draghi),
  so the table above cannot confirm them.
- **Adding signals adds alarms**, true and false: the departures were added after the others, and the table above gives
  the results with and without them. Also looked at and not used: absences of majority members, number of confidence
  votes, quorum checks, motions of no confidence (small or similar changes before all the endings, or too few),
  mentions of a government crisis in the speeches (few).
- **Some alarms rest on few votes**: a single vote lost in a month is enough for several of them.
- **Families** are those of section 1. In 2017 `left` holds both SI-SEL (opposition) and Articolo 1-MDP
  (majority until September), which affects the drift and the defections under Gentiloni.
- **Events and endings** (`reference/government_events.csv`, `reference/government_ends.csv`) are
  hand-made; the sources are in the tables.
- **Leaving the majority**: the vote at the next confidence vote can be months after the departure, and
  some members who "did not vote" were absent for other reasons. The outliers depend on the window (180
  days) and on the 90th percentile; members with few votes in the window are left out.
- Gaps in the sources: Senate roll calls from November 2016 to October 2017, individual votes of 580
  Chamber roll calls of 2021.
