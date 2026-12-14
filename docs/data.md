# Data: what is available and how we download it

What the SPARQL endpoints held in November 2026.

## Coverage

| Chamber of Deputies | Roll calls | Individual votes |
|---|---|---|
| 13th–16th (1996–2013) | yes (totals only) | **no** |
| 17th (2013–2018) | ~25,000 | yes |
| 18th (2018–2022) | ~10,700 | yes |
| 19th (2022–today) | ~20,500 | yes |

| Senate | Roll calls | Individual votes |
|---|---|---|
| 13th–19th (1996–today) | 64,345 total | **yes, all of them**, with two gaps (see "Cleaning notes") |

The Senate gaps: no roll calls at all from November 2016 to October 2017, and no roll calls by
name (the confidence votes) before 2021, recovered from the stenographic reports.

Window common to both houses: **17th, 18th, 19th legislatures (2013–today)**.
The Senate alone supports a long-run analysis from 1996.

## Chamber (`https://dati.camera.it/sparql`, OCD ontology)

- `ocd:votazione` (roll call): date (`dc:date`, `YYYYMMDD`), sitting, bill (`ocd:rif_attoCamera`),
  totals, `votazioneFinale`, `richiestaFiducia` (confidence vote), `votazioneSegreta`.
- `ocd:voto` (individual vote): one record per deputy and roll call, with the choice (`dc:type`:
  Favorevole / Contrario / Astensione / Non ha votato / Ha votato) and **the group at the time of
  the vote** (`ocd:rif_gruppoParlamentare`), so group switches are handled for free.
  "Ha votato" appears in secret ballots: we know the deputy voted, not how.
  The vote has no `rif_leg`: filter through the roll call.
- Deputy ids look like `d<person>_<leg>` (e.g. `d307822_19`): the number identifies the person
  across legislatures.
- Bills: title, nature (e.g. `proposta_legge_ordinaria`), initiative, government.
- Motions and resolutions (`ocd:aic`, "atti di indirizzo e controllo"): roll calls point to them
  with `ocd:rif_aic` (e.g. `aic1_00233_19` = motion 1/00233 of the 19th). The record has the
  signers and dates but no subject; `dcterms:isReferencedBy` links the full text, a PDF on
  `documenti.camera.it`. The PDF server often answers "Documento non disponibile" to a request
  that works a moment later, so `parliament.download_motions` retries. Two documents of the 17th
  (1/01460, 6/00620) are broken on the server and are missing. Orders of the day (`aic9_...`)
  are not downloaded: they are linked to their bill.

## Senate (`https://dati.senato.it/sparql`, OSR ontology)

- `osr:Votazione`: legislature, sitting (the date is on the sitting, `osr:dataSeduta`),
  `tipoVotazione` (electronic, secret, roll-call by name, ...), outcome, totals,
  `oggetto` → `OggettoTrattazione` → `relativoA` → bill (DDL).
- Individual votes are predicates of the roll call pointing at the senator:
  `osr:favorevole`, `osr:contrario`, `osr:astenuto`, `osr:presenteNonVotante`,
  `osr:inCongedoMissione`, `osr:richiedenteNonVotante`.
  Absent senators are not listed: derive them from the chamber composition.
- The vote does **not** carry the group: rebuild it from memberships (`ocd:aderisce` →
  `osr:gruppo`, `osr:inizio`, `osr:fine`).
- Groups are renamed over time (`osr:denominazione`, with dates).
- Bills have an **official topic classification** (TESEO thesaurus,
  `osr:classificazione` → `dcterms:subject` → `skos:prefLabel`, e.g. "OPERE PUBBLICHE").
  Usable as topic labels.
- Motions and resolutions are `osr:SindacatoIspettivo` records (`osr:tipo` "Mozione",
  "Risoluzione in Assemblea"), with no subject and a link to the text on `senato.it`
  (`osr:URLTesto`; resolutions have an empty id). `senato.it` sits behind an AWS WAF that answers
  scripted requests with a bot challenge (HTTP 202, `x-amzn-waf-action: challenge`, empty body),
  so the texts are not downloaded by script. The voted motions of the 17th-19th were opened by
  hand in a browser, in blocks of 40-90 pages (the site also blocks a person who opens too many
  in a row), and their text saved as `data/raw/senate/motions/leg<N>_1-<number>.txt` (list and
  links in `data/raw/senate/motions_to_save.html`): 294 of 299. Missing: 1-00062 of the 19th,
  whose page answers "Pagina non disponibile", a motion of the 18th whose roll-call title has no
  number, and three Giunta proposals filed as motions. The resolutions are printed in the Allegato A of each
  sitting report: the 125 sittings with a voted resolution were opened the same way (links built
  from the yearly lists of Assembly reports, `.../resoconti-elenco-cronologico?year=YYYY`) and
  saved as `data/raw/senate/resolutions/res_leg<N>_s<sitting>.txt` (list in
  `data/raw/senate/resolutions_to_save.html`). 310 of the 318 voted resolutions are found there;
  the 7 committee resolutions are printed elsewhere. Each page holds one version of
  the motion, the last one ("Testo 2", ...). Roll calls do not link them, but their titles name the document and usually
  the subject ("Mozione n. 76, Boccia e altri, ... su situazione Medio Oriente ..."), so
  `parliament.motions` identifies Senate documents from the titles.
- Senators also carry their Chamber terms (`osr:mandato` `C_<leg>_...`): useful to follow people
  across houses.

## Speeches in the Assembly

**Chamber** (`parliament/download_speeches.py`, `parliament/speeches.py`). The open data link every
Assembly sitting (`ocd:seduta`, `dc:relation`) to its stenographic report on `documenti.camera.it`,
which answers scripts. The HTML version is used
(`https://documenti.camera.it/leg<N>/resoconti/assemblea/html/sed<NNNN>/stenografico.htm`): every
speech is a `p.intervento` whose speaker links to the deputy's page with `idPersona`, the person id
of the vote tables, and agenda items and their phases are `p.titolo` and `p.sottotitolo`. The list of
sittings from the open data is incomplete (in the 19th legislature 108 sittings are missing, almost
all of July-October 2026; 42 in the 17th, one in the 18th), while their reports are online, so the
download tries every sitting number up to the last one listed and a few after it, taking the date
from the report's title when the open data lack it. All 2,393 sittings of the 17th-19th
legislatures are on disk (905, 741, 747, up to 17 November 2026; one request per second), split into 228,974 speeches besides the chair's.
99.9% have a member id; the group and family come from the memberships on the day, as for the
votes, and agreed with the group printed next to the name in all but 3 of the 93,508 speeches where
it was printed (checked on the first download). Speeches under a "Dichiarazioni di voto" phase are flagged.
Members of the government who are not deputies speak too (10,676 speeches without a family): those
who are senators get the group and family of their Senate group that day, found through the list of
government members by surname and birth date (3,690 speeches by 66 senators: Urso, Sisto, Ciriani,
Calderoli, Crimi...); the 7,038 left are by members from outside Parliament (Conte in 2018, Padoan,
Piantedosi...). With the Senate fix below, 96.6% of the retrieval chunks have a family.

**Senate.** `osr:Intervento` records say who spoke, in which sitting and on which subject, but carry
no text. The text is only in the stenographic report on `senato.it`, behind the WAF, so it has to be
opened by hand like the motions. The lists `data/raw/senate/speeches_to_save.html` (646 sittings of
the 19th legislature) and `speeches_to_save_2.html` (1,219 of the 17th and 18th, final and trust
votes first), built from the yearly lists of Assembly reports, were opened in the browser and each
page's text saved as `data/raw/senate/speeches/sen_leg<L>_s<NNN>.txt`: all 1,865 sittings
(checked against the lists by a one-off script, not kept).

`parliament/senate_speeches.py` splits them into speeches (`data/clean/senate_speeches.parquet`,
same columns as the Chamber's). The text has no HTML classes, so a speech starts at a line
"SURNAME (Group). ...", "SURNAME, role. ..." or "PRESIDENTE. ...", and an agenda item at a line that
begins like the next entry of the report's table of contents (97.5% of the entries found).
Speakers are matched to senators by surname (first name or group for homonyms) among those in
office on the day: 290,228 speeches, 139,416 by the chair; 22,039 vote statements, flagged from the
request "Domando di parlare per dichiarazione di voto".

Members of the government are printed "SURNAME, ministro ..." with no group, and many are not
senators. Matching the surname alone gave them to namesake senators: Giorgia Meloni's 116 speeches
went to the PD senator Marco Meloni, Antonio Tajani's 77 to the PD senator Cristina Tajani,
Giuseppina Castiello's 106 to the M5S senator Francesco Castiello, and a few others (Simone
Valente, Mario Giro, Enrico Zanetti, Elisabetta Trenta). So a speaker with a government role is
looked up first in the members of the government in office that day
(`data/raw/chamber/government_members.parquet`, `queries/chamber/government_members.rq`: 5,486
offices of 1,717 people, with birth date for 81%). The speaker becomes the full name; the person is
the senator with the same surname and birth date (without a birth date: same first name, or the
only senator with that surname and gender if the person is not a deputy, since the list has the
registered first name, "Sebastiano" for Nello Musumeci); a deputy gets the group and family of
their Chamber group that day; a minister from outside Parliament gets none. Of 9,416 speeches by
members of the government, 2,387 are by senators, 4,178 by deputies (before, most of these had no
family) and 2,851 by others; 98.0% of the speeches besides the chair's have a family.

**Chunks for retrieval** (`parliament/rag/chunks.py`): speeches of both houses (without the chair
and without speeches under 200 characters) and motion texts are cut into chunks of about 1,500
characters at paragraph and sentence boundaries, repeating a short last sentence in the next chunk,
reading 20,000 speeches at a time to keep the memory under 3 GB. 758,290 chunks (484,063 Chamber
speeches, 249,521 Senate speeches, 24,706 motions), 838 million characters
(`data/rag/chunks.parquet`, 456 MB). Each chunk keeps the speaker's role (minister, rapporteur...)
for the citation; motion chunks have the first signer as speaker, with the group and family of the
day (96% of the Chamber's, 92% of the Senate's), as in the issue analysis. Embeddings are computed by
`parliament/rag/embed.py`, which can split the work between computers (see its docstring). On a
CPU bge-m3 would take a day or more; `parliament/rag/embed_gpu.ipynb` runs it on a Colab or Kaggle
GPU instead: on a Colab T4 the first 725,701 chunks took about 2 hours, and the 32,589 chunks of
the Chamber sittings downloaded later took 6 minutes on a Kaggle T4 (the old chunks were unchanged,
same ids and text, so their vectors were kept). `data/rag/embeddings/BAAI__bge-m3/`: `vectors.npy`
758,290 x 1024 float16, unit length, rows in the order of `chunk_ids.parquet` and of
`chunks.parquet`.

## Endpoint quirks

- At most 10,000 rows per response.
- Virtuoso rejects `ORDER BY` with `OFFSET + LIMIT` above 10,000 (error SR353). Workaround:
  sort inside a subquery and paginate outside (`SELECT * WHERE { { ... ORDER BY } } LIMIT OFFSET`),
  implemented in `parliament/sparql.py:run_paged`.
- **Duplicated triples**: parts of the store (e.g. the Chamber votes of 2023-11-07) contain the
  same triples several times, and joins multiply rows up to ×60. All queries use `DISTINCT`.
- The **Senate endpoint is SPARQL 1.0 only**: no property paths (`a/b`), `VALUES`, `BIND`,
  `SAMPLE`. Use explicit triples and `FILTER`.
- The **Senate firewall** returns 403 for requests containing `&&` or longer than roughly
  1,500 characters (comments are stripped before sending), and the gateway returns 502 when a
  query runs too long, which is what happens with sorted pagination. Heavy sittings (more than
  10,000 vote rows) are therefore fetched in batches of 15 roll calls instead of being paginated.
- The Senate firewall also **blocks the whole IP** (HTTP 403 on every request, including
  www.senato.it) after sustained fast traffic: it happened with 4 parallel workers. The Senate
  download uses one worker and stops at the first 403. With 1.5 s between requests the block
  came back after about an hour, so the interval is 4 s.
- Legislature-wide COUNTs on the Chamber time out: work in chunks.
- Download unit for votes: one sitting day (Chamber) or one sitting (Senate).
  The busiest Chamber day (2015-07-16) has 284 roll calls, about 180,000 votes.

## Vote codes (`choice` column)

| Code | Chamber | Senate |
|---|---|---|
| `yes` | Favorevole | favorevole |
| `no` | Contrario | contrario |
| `abstain` | Astensione | astenuto |
| `not_voting` | Non ha votato (includes absent) | – |
| `voted_secret` | Ha votato (secret ballot) | – |
| `present_not_voting` | – | presenteNonVotante |
| `requester_not_voting` | – | richiedenteNonVotante |
| `on_leave` | – | inCongedoMissione |

## Consistency with official totals

`python -m parliament.verify` compares the official yes/no totals of each roll call with the
individual votes. On the 19th Chamber about 1.2% of roll calls differ, almost always by a single
vote (likely corrections recorded after the vote), plus a few roll calls with official totals but
no individual choices. On the Senate about 0.2% differ. Duplicated metadata rows (about 120 roll
calls with two slightly different titles) must be deduplicated in the cleaning step.

## Cleaning notes (`parliament/clean.py`)

- **Confidence flags.** The Chamber's `richiestaFiducia` flag also marks motions of *no* confidence
  against the government or a minister (art. 115(3) of the Chamber rules), which have the opposite
  meaning. We split them into `is_confidence` and `is_no_confidence` using the description.
  After the split every confidence vote is approved and every no-confidence motion is rejected,
  as expected. The Senate has no flag: we use roll calls by name (`nominale con appello`) or the
  word "fiducia" in the title.
- **Chamber group ids on votes are unreliable**: many votes carry ids of old group names that
  are not in the groups table (e.g. `gr2069`, an earlier name of AP-NCD: 370,000 votes in the
  17th), no id at all for the Mixed group, or placeholders (`gr0`, `gr-1`, `gr9999`).
  Cross-checked with the memberships, the unknown ids map 100% to one group, so the group at
  the time of the vote is taken from the memberships for both houses.
- **Group at the time of the vote**: taken from the memberships valid on the day. New members
  who vote before their membership starts get the group they join within a week. Senators
  never in a group (some life senators) have no group.
- **Unidentified deputies** (`d0_<leg>`): rows with no person behind them. In 2020–22 they are
  real votes missing from the named ones; in 2013–14 and 2024 they duplicate named votes. They
  are kept, roll call by roll call, only where they bring the counts closer to the official
  totals (1,286 rows kept out of 5,730).
- **Absent senators**: the Senate lists only senators present or on leave. We add an `absent`
  row for every other senator in office that day, so both houses have one row per member and
  roll call (on the Chamber side absences are inside `not_voting`).
- **Roll calls without individual votes** (`has_votes = False`): 580 Chamber roll calls on 13
  days of 2021 (the endpoint has the roll calls but no votes for them) and 3 on 2024-11-21. Every
  Senate roll call has its votes.
- **Senate roll calls missing from November 2016 to October 2017**: the 17th legislature jumps
  from sitting 716 (8 Nov 2016) to sitting 901 (18 Oct 2017). The sittings exist on the endpoint
  but have no `osr:Votazione`. The endpoint total, 17,310 roll calls, equals ours, so this is a
  gap in the source and not in the download.
- **Agreement with the official totals** (`totals_match`, secret ballots excluded): Chamber
  17th 0.4% of roll calls disagree, 18th 1.3%, 19th one roll call. Almost all differ by a
  single vote. Senate 18th and 19th: none. Senate 17th: 322 roll calls (1.9%), always with
  *fewer* named votes than the official totals (median 3, up to 17), concentrated in
  Nov–Dec 2013, Aug 2015, Nov 2015 and Jan 2016. The gap is in the source: e.g. the endpoint
  lists 139 yes votes for roll call 17-141-1 against an official 153. The senators missing
  there end up as `absent`.
- **Wrong confidence flags (Chamber)**: two final votes on decrees and the two budget-deviation
  resolutions of spring 2020 carry the flag but are not confidence votes (the opposition voted
  yes too). Final votes and resolutions whose text never mentions "fiducia" are not counted.
- **Confidence asked on rejecting a text**: on 17 September 2014 (Senate, `17-312-A1`) the
  government put the question of confidence on the rejection of amendment 24.0.100, so the
  amendment was voted and the government side voted no. `rollcalls.confidence_on_rejection` marks
  such votes (only this one, from the title "sulla reiezione del quale"), and `confidence_support`
  swaps yes and no for them.
- **Majority and opposition** are measured, not written by hand: `confidence_support` records
  how each party family voted on each confidence vote (`supports` = most of its members who
  cast a vote said yes), and `governments` gives the government in office on each date
  (from the Chamber data). This also catches changes during a government, e.g. Forza Italia
  supporting Letta until the 2013 split, or Articolo 1 leaving the Gentiloni majority.
- **Senate roll calls by name before 2021 are recovered from the reports**: the open data have no
  roll call "nominale con appello" (the way the Senate votes confidence) before 2021, although
  many took place (e.g. the Conte I government, June 2018). The stenographic reports print each
  one in full: the senators who answered yes, no or abstained, and the official totals.
  `parliament/senate_appello.py` reads them and writes `data/raw/senate/leg<N>/appello/`
  (roll calls with ids `<leg>-<sitting>-A<k>`, and votes), which `parliament/clean.py` adds to the
  downloaded ones: 109 roll calls (71 of the 17th, 37 of the 18th, one of the 19th missing from the
  open data): 98 on confidence, 10 on no-confidence motions and the budget-deviation resolution of
  March 2020, which also needs a vote by name (absolute majority) but is not a confidence vote, so
  for recovered roll calls the title must say "fiducia". Names are matched to the
  senators in office on the day (surname, first name for homonyms, a few missing commas in the
  lists); 104 of 109 agree with the official yes and no totals, the others by one or two votes,
  and 8 count one or two abstentions the lists do not print. `confidence_support` covers the Senate
  in all three legislatures (65, 59 and 60 confidence votes). The families of the small groups of
  the Senate 17th were chosen before this, from how often each group voted like PD, FI and M5S
  (`reference/party_families.csv`, notes column).

## Size

Parquet with short ids and categorical choices takes about 1 byte per vote.
Chamber 17th–19th (~30M votes) plus Senate 13th–19th (~10M votes): roughly **50 MB** in total.
