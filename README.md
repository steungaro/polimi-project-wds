# Parliament: votes, topics and polarisation (W&DS, PoliMi)

The roll-call votes of the Italian Chamber of Deputies and Senate, from the official Linked Open
Data and the stenographic reports, in three blocks:
- **A. "Ask the Parliament"** (`parliament/rag/`, `apps/ask.py`): questions in plain language
  answered from the speeches, the motions and the votes, each claim with its source, evaluated on
  100 questions (`docs/retrieval.md`, `docs/answers.md`);
- **B. The digital Parliament** (`parliament/twin/`, `apps/twin.py`): how each party family, and
  each member, would vote on a motion, measured on real motions with their votes hidden
  (`docs/twin.md`);
- **C. Majority cohesion** (`parliament/analysis/`, `apps/cohesion.py`): agreement between parties,
  the issues they vote on and monthly signals that the governing coalition is dividing
  (`docs/analysis.md`).

`docs/data.md` describes the data: what the sources contain, coverage and quirks.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Downloading the data

```bash
# Chamber: individual votes available from the 17th legislature (2013) only
.venv/bin/python -m parliament.download_chamber --leg 17 18 19

# Senate: individual votes available from the 13th legislature (1996)
.venv/bin/python -m parliament.download_senate --leg 13 14 15 16 17 18 19

# Full texts (PDF) of the Chamber motions and resolutions voted in the Assembly (about 2,600)
.venv/bin/python -m parliament.download_motions --leg 17 18 19

# Stenographic reports of the Chamber Assembly (HTML, about 850 MB)
.venv/bin/python -m parliament.download_speeches --leg 17 18 19

# Completeness checks
.venv/bin/python -m parliament.verify
```

Downloads are restartable: re-running the same command only fetches the missing days or
sittings. Data goes to `data/raw/` (not versioned).

senato.it blocks scripts, so the Senate motion texts, resolutions and stenographic reports were
opened by hand in a browser and their page text saved in `data/raw/senate/` (see `docs/data.md`).

## Cleaning and exploring

```bash
# Build the clean tables in data/clean/ from data/raw/ (re-run after new downloads)
.venv/bin/python -m parliament.clean
# Motions and resolutions of both houses, their texts and the roll calls on them
.venv/bin/python -m parliament.motions
# Speeches of both houses: data/clean/speeches.parquet, data/clean/senate_speeches.parquet
.venv/bin/python -m parliament.speeches
.venv/bin/python -m parliament.senate_speeches
# Senate roll calls by name before 2021, from the reports (run before parliament.clean)
.venv/bin/python -m parliament.senate_appello
# Analyses (data/analysis/, see docs/analysis.md)
.venv/bin/python -m parliament.analysis.agreement
.venv/bin/python -m parliament.analysis.topics
# Issues of every roll call (bills and motions together) and party positions on them
.venv/bin/python -m parliament.analysis.issues
# Majority cohesion: monthly signals that the governing coalition is dividing, and their charts
.venv/bin/python -m parliament.analysis.cohesion
.venv/bin/streamlit run apps/cohesion.py
.venv/bin/python -m pytest tests

# Data explorer (opens in the browser)
.venv/bin/streamlit run apps/explorer.py

# Blind check of the bill issue labels, then the comparison
.venv/bin/streamlit run apps/validate.py
.venv/bin/python -m parliament.analysis.validate_issues
# Check of the flagship directions against the official bill pages
.venv/bin/streamlit run apps/check_directions.py
# Check of the motion labels against the motion texts
.venv/bin/streamlit run apps/check_motions.py
```

## Retrieval ("Ask the Parliament")

```bash
.venv/bin/pip install -r requirements-rag.txt   # see the file for the CPU-only PyTorch
# Chunks of speeches and motions: data/rag/chunks.parquet
.venv/bin/python -m parliament.rag.chunks
# Their vectors (bge-m3): on a GPU with parliament/rag/embed_gpu.ipynb (Colab or Kaggle),
# or on CPUs, split between computers (slow: see the docstring)
.venv/bin/python -m parliament.rag.embed --share 0 1
.venv/bin/python -m parliament.rag.embed --merge
# Word index for search by exact words (SQLite FTS5): data/rag/search.sqlite
.venv/bin/python -m parliament.rag.index
# Search: by meaning and by words, filters, rerank, diversity (see the docstring)
.venv/bin/python -m parliament.rag.search "reddito di cittadinanza" --house senate --leg 18
# How they voted: ready-made SQL queries (DuckDB on data/clean and data/analysis)
.venv/bin/python -m parliament.rag.votes rollcalls "reddito di cittadinanza" --final
.venv/bin/python -m parliament.rag.votes families <rollcall_id>
# How well retrieval finds the sources, on reference/rag_questions.csv (see docs/retrieval.md)
.venv/bin/python -m parliament.rag.evaluate --variants lexical dense hybrid
# One roll call as a hemicycle (HTML page in data/charts/, --lang en for English): one dot per member
.venv/bin/python -m parliament.rag.hemicycle <rollcall_id>
# Answers with Gemini 3.5 Flash Lite (Gemini API key in .env as GEMINI_API_KEY; .env is not in git)
.venv/bin/python -m parliament.rag.answer "Come ha votato la Lega sulla fiducia a Draghi?"
.venv/bin/streamlit run apps/ask.py
# How well the whole system answers, on the 100 evaluation questions (see docs/answers.md)
.venv/bin/python -m parliament.rag.evaluate_answers --report
```

Retrieval uses no LLM: it finds the passages and the votes an answer must rest on
(`parliament/rag/search.py`, `parliament/rag/votes.py`). The answers add two calls to Gemini 3.5
Flash Lite through the free Gemini API, with the open Gemma 4 31B as fallback
(`parliament/rag/llm.py`, `parliament/rag/answer.py`): one turns the question into the filters and
look-ups (checked by fixed rules on houses and party names), one writes the answer from the sources
found, citing each claim; an automatic check flags citations to nothing and quotes not found in the
sources. `apps/ask.py` is the page, in Italian and English.

## The digital Parliament

```bash
.venv/bin/python -m parliament.twin.data          # the motion votes to predict, one row per family
.venv/bin/python -m parliament.twin.baselines     # simple predictors, on every vote
.venv/bin/python -m parliament.twin.combined      # a statistical predictor learning from them
.venv/bin/python -m parliament.twin.opinion       # the government's opinion, read from the reports
.venv/bin/python -m parliament.twin.records       # what the analyses say about each family on the day
.venv/bin/python -m parliament.twin.evaluate --n 900 --engines decision \
    --variants no_sponsor sponsor opinion context context_sponsor context_opinion no_precedents
.venv/bin/python -m parliament.twin.stack         # the final prediction and its report (no API call)
.venv/bin/python -m parliament.twin.attendance    # each member's chance of being in the house
.venv/bin/streamlit run apps/twin.py              # the demo page
```

`evaluate` calls Gemini Decision 1 on a sample of motions, each seen as on the day of its vote,
with its own vote and every later one hidden; the other steps use no API. `docs/twin.md` gives the
method, the results and the invented texts (`parliament/twin/invented.py`).

## Layout

- `queries/chamber/`, `queries/senate/`: SPARQL queries (`.rq`) with `$leg`, `$day`, ... placeholders
- `parliament/sparql.py`: SPARQL client with retries and pagination
- `parliament/download.py`: shared download logic (metadata, parallel vote download)
- `parliament/download_chamber.py`, `parliament/download_senate.py`: download to Parquet
- `parliament/verify.py`: completeness checks
- `parliament/download_motions.py`: downloads the texts of the Chamber motions and resolutions
- `parliament/motions.py`: motions and resolutions of both houses, their texts and the roll calls on them
- `parliament/download_speeches.py`, `parliament/speeches.py`: Chamber stenographic reports and their speeches
- `parliament/senate_speeches.py`: speeches from the Senate reports saved by hand
- `parliament/senate_appello.py`: Senate roll calls by name (confidence votes) recovered from the reports
- `parliament/rag/`: retrieval: chunks, embeddings (`embed.py`, `embed_gpu.ipynb`), word index (`index.py`),
  hybrid search with rerank (`search.py`), SQL queries on the votes (`votes.py`), hemicycle chart
  of a roll call (`hemicycle.py`), evaluation on the test questions (`evaluate.py`), answers with
  an LLM (`llm.py`, `answer.py`)
- `apps/ask.py`: "Chiedi al Parlamento", the question and answer page (Streamlit, Italian and English)
- `parliament/clean.py`: builds the harmonised Chamber + Senate tables in `data/clean/`
- `parliament/analysis/agreement.py`: how often party families vote the same way, by government and year
- `parliament/analysis/topics.py`: topic of each roll call (from the committee in charge) and topics by month
- `parliament/analysis/issues.py`: issues of every roll call from bills and motions, and party positions on them
- `parliament/analysis/cohesion.py`: monthly signals that the governing coalition is dividing
- `apps/cohesion.py`: charts of the majority cohesion (Streamlit)
- `reference/government_ends.csv`, `reference/government_events.csv`: how each government ended and key events
- `tests/`: tests of the majority cohesion analysis, of the answers' checks and of the digital
  Parliament (only earlier days counted, opinions, invented texts, attendance)
- `reference/issues.csv`, `reference/bill_issues.csv`, `reference/motion_issues.csv`: issue codebook and the issues of each bill and motion
- `apps/validate.py`, `parliament/analysis/validate_issues.py`, `apps/check_directions.py`, `apps/check_motions.py`: validation of the issue and direction labels
- `apps/explorer.py`: explorer of the clean data (Streamlit)
- `docs/data.md`: what the endpoints contain, coverage, quirks, vote codes
- `docs/retrieval.md`, `docs/answers.md`: how well the search finds the sources and how well the system answers
- `parliament/twin/`, `docs/twin.md`: block B, the digital Parliament that predicts party votes, measured on motions with their votes hidden
- `apps/twin.py`: the digital Parliament's demo page: a real motion, an example of
  `reference/invented_motions.csv` (vectors from `parliament/twin/embed_invented.ipynb` on Colab)
  or a text written on the page; its predicted hemicycle, each member's predicted vote and chance
  of being there and, for a real motion, the real vote (Streamlit)

## Data licence

- Chamber of Deputies: CC BY-SA 4.0 (dati.camera.it).
- Senate: see the terms of use on dati.senato.it (to be checked before publishing the repo).
