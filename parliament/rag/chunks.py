"""Cut speeches and motion texts into chunks for retrieval.

Usage (after parliament.speeches, parliament.senate_speeches and parliament.motions):
    python -m parliament.rag.chunks

Writes data/rag/chunks.parquet, one row per chunk:
    chunk_id, source (speech / motion), house, leg, date, doc_id, chunk_no, n_chunks,
    speaker, role, member_id, family, group_id, item, subitem, is_vote_statement, title, text

- Speeches: the chair's speeches and speeches shorter than MIN_CHARS ("Chiedo di parlare") are
  left out. A speech is cut at paragraph, then sentence boundaries into chunks of about
  TARGET_CHARS, each starting with the last sentence of the previous one (overlap), so that a
  passage cut in two is still found whole in one of the chunks.
- Motions and resolutions (both houses): premise and commitments, cut the same way; the speaker,
  group and family are those of the first signer on the day of the motion (found for about 96%
  of Chamber and 91% of Senate documents, see docs/analysis.md, "Camp of the sponsor").
- Every chunk keeps who said it, when and in which debate, so the answer can cite them and
  retrieval can be limited to sources before a date (the Digital Parliament).

The chunk_id is stable as long as the inputs and the parameters do not change: the embeddings
(parliament.rag.embed) are stored by chunk_id, so a change here means computing them again.
"""

import itertools
import logging
import re

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from parliament.analysis.issues import motion_sponsors
from parliament.download import DATA_DIR

log = logging.getLogger("chunks")

CLEAN = DATA_DIR.parent / "clean"
OUT = DATA_DIR.parent / "rag"
TARGET_CHARS = 1500  # about 350-400 tokens: within the 512 of the smaller embedding models
MIN_CHARS = 200
BATCH = 20000
SPEECHES = ["speeches.parquet", "senate_speeches.parquet"]
MAX_OVERLAP = 300  # the last sentence is repeated in the next chunk only if it is short
SENTENCE = re.compile(r"(?<=[.!?;:])\s+(?=[A-ZÀ-Ý«\"(])")


def pieces(text: str) -> list[str]:
    """Paragraphs, and sentences of the paragraphs longer than a chunk."""
    out = []
    for par in (p.strip() for p in text.split("\n")):
        if not par:
            continue
        if len(par) <= TARGET_CHARS:
            out.append(par)
        else:
            out.extend(s for s in SENTENCE.split(par) if s)
    return out


def cut(text: str) -> list[str]:
    chunks, current = [], []
    for piece in pieces(text):
        if current and sum(len(p) + 1 for p in current) + len(piece) > TARGET_CHARS:
            chunks.append(" ".join(current))
            last = SENTENCE.split(current[-1])[-1]
            current = [last] if len(last) <= MAX_OVERLAP else []
        current.append(piece)
    if current:
        chunks.append(" ".join(current))
    # a sentence longer than a chunk (rare: lists, tables) is cut hard
    return [c[i:i + 2 * TARGET_CHARS] for c in chunks for i in range(0, len(c), 2 * TARGET_CHARS)]


def explode(df: pd.DataFrame, text_col: str, id_col: str) -> pd.DataFrame:
    df = df.assign(text=df[text_col].map(cut)).explode("text").dropna(subset=["text"])
    df["chunk_no"] = df.groupby(id_col).cumcount()
    df["n_chunks"] = df.groupby(id_col)["chunk_no"].transform("size")
    return df


def speech_chunks():
    """Chamber (parliament.speeches) and Senate (parliament.senate_speeches), read BATCH speeches at a
    time: the two files hold about 600M characters, too many to cut in memory at once."""
    cols = ["house", "leg", "date", "speech_id", "item", "subitem", "speaker", "role", "member_id", "group_id", "family",
            "is_president", "is_vote_statement", "n_chars", "text"]
    for name in SPEECHES:
        if not (CLEAN / name).exists():
            continue
        for batch in pq.ParquetFile(CLEAN / name).iter_batches(batch_size=BATCH, columns=cols):
            s = batch.to_pandas()
            s = s[~s["is_president"] & (s["n_chars"] >= MIN_CHARS)].rename(columns={"text": "body"})
            s = explode(s, "body", "speech_id").drop(columns="body")
            s = s.rename(columns={"speech_id": "doc_id"}).assign(source="speech", title="")
            s["chunk_id"] = s["doc_id"] + "#" + s["chunk_no"].astype(str)
            yield s


def motion_chunks():
    m = pd.read_parquet(CLEAN / "motions.parquet").astype({"house": str})
    m = m[m["commitments"].notna() | m["premise"].notna()]
    body = ("Premessa: " + m["premise"].fillna("") + "\nImpegni: " + m["commitments"].fillna("")).str.strip()
    m = m.assign(body=body)
    m = m[m["body"].str.len() >= MIN_CHARS]
    # the first signer, their group and family on the day of the motion (as in the issue analysis);
    # the speaker shown is the member's name when the signer is found, else the signer as written
    sponsors = motion_sponsors(m).rename(columns={"doc_id": "motion_id", "sponsor_family": "family"})
    members = pd.read_parquet(CLEAN / "members.parquet").astype({"house": str})
    members = members.assign(name=members["first_name"] + " " + members["last_name"]).drop_duplicates(
        ["house", "member_id"])[["house", "member_id", "name"]]
    m = m.merge(sponsors, on=["house", "motion_id"], how="left").merge(members, on=["house", "member_id"], how="left")
    m["signer"] = m["name"].fillna(m["signer"])
    m = explode(m, "body", "motion_id").rename(columns={"motion_id": "doc_id", "signer": "speaker"})
    m = m.assign(source="motion", item="", subitem="", role="", is_vote_statement=False)
    m["chunk_id"] = m["house"] + ":" + m["doc_id"] + "#" + m["chunk_no"].astype(str)
    yield m


SCHEMA = pa.schema([(c, pa.large_string()) for c in ["chunk_id", "source", "house"]]
                   + [("leg", pa.int64()), ("date", pa.timestamp("us")), ("doc_id", pa.large_string()),
                      ("chunk_no", pa.int64()), ("n_chunks", pa.int64())]
                   + [(c, pa.large_string()) for c in ["speaker", "role", "member_id", "family", "group_id", "item",
                                                       "subitem"]]
                   + [("is_vote_statement", pa.bool_())]
                   + [(c, pa.large_string()) for c in ["title", "text"]])


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / "chunks.tmp.parquet"
    ids, sources, lengths = set(), {}, []
    with pq.ParquetWriter(tmp, SCHEMA) as writer:
        for part in itertools.chain(speech_chunks(), motion_chunks()):
            part = part[part["text"].str.len() >= 50]  # tails of hard cuts
            part = part.reindex(columns=SCHEMA.names).astype({"house": str, "date": "datetime64[us]"})
            new = set(part["chunk_id"])
            assert len(new) == len(part) and not ids & new, "duplicate chunk_id"
            ids |= new
            for src, n in part["source"].value_counts().items():
                sources[src] = sources.get(src, 0) + n
            lengths.extend(part["text"].str.len().tolist())
            writer.write_table(pa.Table.from_pandas(part, schema=SCHEMA, preserve_index=False))
            log.info("%d chunks so far", len(ids))
    tmp.replace(OUT / "chunks.parquet")
    log.info("%d chunks (%s), %.0fM characters, median %d characters per chunk",
             len(ids), sources, sum(lengths) / 1e6, sorted(lengths)[len(lengths) // 2])


if __name__ == "__main__":
    main()
