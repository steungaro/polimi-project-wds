"""Build the word index of the chunks, for search by exact words (parliament.rag.search).

Usage (after parliament.rag.chunks):
    python -m parliament.rag.index

Writes data/rag/search.sqlite, an SQLite database with:
- chunk: one row per chunk of data/rag/chunks.parquet, with all its columns; the rowid is the
  position of the chunk in chunks.parquet (and so in the vectors file of parliament.rag.embed);
- chunk_fts: an FTS5 full-text index of the chunk text and of its heading (agenda item,
  sub-item and title), searched with BM25;
- info: the number of chunks and a checksum of their ids, so that search refuses an index
  built from another version of chunks.parquet.

Words are indexed as they are, without stemming (accents and case ignored): this half of the
search is for names, acronyms, numbers of laws and exact phrases; the vectors cover the meaning.
SQLite comes with Python, so nothing else has to be installed. The chunks are read in batches,
so memory stays low; the database takes about 2-3 GB on disk.
"""

import logging
import sqlite3
import time
import zlib

import pyarrow.parquet as pq

from parliament.download import DATA_DIR

log = logging.getLogger("index")

RAG = DATA_DIR.parent / "rag"
CHUNKS = RAG / "chunks.parquet"
DB = RAG / "search.sqlite"
BATCH = 20000
COLUMNS = ["chunk_id", "source", "house", "leg", "date", "doc_id", "chunk_no", "n_chunks", "speaker",
           "role", "member_id", "family", "group_id", "item", "subitem", "is_vote_statement", "title", "text"]
# unicode61 splits at apostrophes ("dell'Unione" -> dell, unione); remove_diacritics 2 makes
# "perché" and "perche" the same word
TOKENIZER = "unicode61 remove_diacritics 2"


def ids_checksum(ids) -> int:
    """A checksum of the chunk ids in order: search compares it with chunks.parquet."""
    c = 0
    for i in ids:
        c = zlib.crc32(i.encode("utf-8"), c)
    return c


def build() -> None:
    tmp = DB.with_name(DB.name + ".tmp")
    tmp.unlink(missing_ok=True)
    con = sqlite3.connect(tmp)
    con.executescript(f"""
        PRAGMA journal_mode = OFF;
        PRAGMA synchronous = OFF;
        CREATE TABLE chunk (
            rowid INTEGER PRIMARY KEY, chunk_id TEXT NOT NULL, source TEXT, house TEXT, leg INTEGER,
            date TEXT, doc_id TEXT, chunk_no INTEGER, n_chunks INTEGER, speaker TEXT, role TEXT, member_id TEXT,
            family TEXT, group_id TEXT, item TEXT, subitem TEXT, is_vote_statement INTEGER, title TEXT,
            text TEXT, heading TEXT);
        CREATE VIRTUAL TABLE chunk_fts USING fts5(
            text, heading, content='chunk', content_rowid='rowid', tokenize='{TOKENIZER}');
        CREATE TABLE info (key TEXT PRIMARY KEY, value TEXT);
    """)
    t0, row, crc = time.perf_counter(), 0, 0
    placeholders = ", ".join("?" * (len(COLUMNS) + 2))
    date = COLUMNS.index("date")
    for batch in pq.ParquetFile(CHUNKS).iter_batches(batch_size=BATCH, columns=COLUMNS):
        d = batch.to_pydict()
        rows = []
        for i in range(batch.num_rows):
            r = [d[c][i] for c in COLUMNS]
            r[date] = r[date].date().isoformat() if r[date] else None
            heading = " ".join(x for x in (d["item"][i], d["subitem"][i], d["title"][i]) if x)
            rows.append([row, *r, heading])
            crc = zlib.crc32(d["chunk_id"][i].encode("utf-8"), crc)
            row += 1
        con.executemany(f"INSERT INTO chunk (rowid, {', '.join(COLUMNS)}, heading) VALUES ({placeholders})", rows)
        log.info("%d chunks stored", row)
    log.info("building the word index (a few minutes)")
    con.execute("INSERT INTO chunk_fts (chunk_fts) VALUES ('rebuild')")
    con.execute("INSERT INTO chunk_fts (chunk_fts) VALUES ('optimize')")
    con.execute("CREATE UNIQUE INDEX chunk_id ON chunk (chunk_id)")
    con.execute("CREATE INDEX chunk_doc ON chunk (doc_id, chunk_no)")
    con.executemany("INSERT INTO info VALUES (?, ?)", [("n_chunks", str(row)), ("ids_checksum", str(crc))])
    con.commit()
    con.close()
    tmp.replace(DB)
    log.info("%d chunks indexed in %.0f s -> %s (%.1f GB)", row, time.perf_counter() - t0, DB, DB.stat().st_size / 1e9)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    build()


if __name__ == "__main__":
    main()
