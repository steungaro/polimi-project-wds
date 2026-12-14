"""Search the chunks of speeches and motions. No LLM: this is the retrieval half of the RAG.

Usage (after parliament.rag.embed --merge and parliament.rag.index):
    python -m parliament.rag.search "reddito di cittadinanza" --house senate --leg 18 --family m5s
    python -m parliament.rag.search '"salario minimo"' --mode lexical --from 2023-01-01 --k 5
    python -m parliament.rag.search "immigrazione" --balance-families --no-rerank

    from parliament.rag.search import Searcher, Filters
    s = Searcher()
    s.search("superbonus", Filters(house="chamber", families=["fi", "m5s"]), k=8)

How a search works:
1. Filters (house, legislatures, dates, families, member, speaker, speeches or motions,
   explanations of vote) choose the chunks that can be found. `date_to` keeps out everything
   after a date: the Digital Parliament uses it so that a prediction never sees the debate it predicts.
2. By meaning: the query is turned into a bge-m3 vector and compared with the vector of every
   chosen chunk (dot product over the memory-mapped vectors file, about a second; no vector
   database is needed for 760,000 chunks).
3. By exact words: BM25 on the SQLite FTS5 index (parliament.rag.index). Words in "double
   quotes" are an exact phrase, a word ending in * matches every word starting with it.
4. The two rankings are joined by reciprocal rank fusion (RRF): a chunk ranked high by either
   comes up, one ranked high by both comes first.
5. A cross-encoder (bge-reranker-v2-m3) reads the query and each of the best candidates
   together and orders them again: slower (seconds on a CPU) but more precise than vectors.
6. Diversity: at most `per_doc` chunks of the same speech or motion and `per_speaker` of the
   same person, no repeated texts and, if asked, families taken in turn, so that the answer to
   "what did the parties say about X" does not come from one party or one long speech.
7. A budget of characters (`max_chars`) can cut the list to what fits in an LLM prompt.

The result is a DataFrame with the scores of every step, the chunk metadata and its text.
"""

import argparse
import functools
import logging
import re
import sqlite3
import time
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from parliament.rag.embed import DEFAULT_MODEL, RAG, load_model, model_dir
from parliament.rag.index import DB, ids_checksum

log = logging.getLogger("search")

CLEAN = RAG.parent / "clean"
DEFAULT_RERANKER = "BAAI/bge-reranker-v2-m3"  # multilingual, made to go with bge-m3
QUERY_PREFIX = {"intfloat/multilingual-e5-small": "query: ", "intfloat/multilingual-e5-base": "query: ",
                "intfloat/multilingual-e5-large": "query: "}
META = ["chunk_id", "source", "house", "leg", "date", "doc_id", "speaker", "member_id", "family",
        "is_vote_statement"]
SHOW = ["chunk_id", "source", "house", "leg", "date", "doc_id", "chunk_no", "n_chunks", "speaker", "role", "member_id",
        "family", "group_id", "item", "subitem", "title", "is_vote_statement", "text"]
RRF_K = 60  # the usual constant of reciprocal rank fusion
BLOCK = 32768  # vectors compared at a time: 128 MB in float32
WORD = re.compile(r"\w+\*?")
# frequent Italian words: they would match almost every chunk and slow the word search down
STOPWORDS = set("""
a ad al alla alle allo agli ai all anche avere aveva c che chi ci cio come con contro cosa cui da dal dalla
dalle dallo dagli dai dall degli dei del della delle dello dell di dove e ed era essere fa fra gli ha hanno
ho i il in io la le lei li lo loro lui ma mi ne nei nel nella nelle nello negli nell no noi non o per perche
piu poi quale quali quando quanto quella quelle quello quelli questa queste questo questi se si sia sono su
sua sue sul sulla sulle sullo sugli sui sull suo suoi tra tu tutti tutto un una uno vi voi gia stato stata
anche ancora molto essere sono siamo siete quindi pero cosi ogni altro altri altra
""".split())


def norm(text: str) -> str:
    """Lower case, without accents: "Perché" -> "perche"."""
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()


@dataclass
class Filters:
    """Which chunks a search may return. None means no limit."""
    house: str | None = None  # "chamber" or "senate"
    legs: Sequence[int] | None = None
    date_from: str | None = None  # "YYYY-MM-DD", included
    date_to: str | None = None  # "YYYY-MM-DD", included
    families: Sequence[str] | None = None  # party families of reference/party_families.csv
    member_ids: Sequence[str] | None = None
    speaker: str | None = None  # part of the name as written in the report, e.g. "meloni"
    source: str | None = None  # "speech" or "motion"
    vote_statements: bool | None = None  # True: only explanations of vote; False: none of them

    def sql(self) -> tuple[str, list]:
        """The same filters as a WHERE condition on the chunk table, with its parameters."""
        where, params = [], []

        def among(column, values):
            where.append(f"c.{column} IN ({', '.join('?' * len(values))})")
            params.extend(values)

        if self.house:
            among("house", [self.house])
        if self.legs:
            among("leg", [int(x) for x in self.legs])
        if self.date_from:
            where.append("c.date >= ?")
            params.append(str(self.date_from)[:10])
        if self.date_to:
            where.append("c.date <= ?")
            params.append(str(self.date_to)[:10])
        if self.families:
            among("family", list(self.families))
        if self.member_ids:
            among("member_id", list(self.member_ids))
        if self.speaker:
            where.append("norm(c.speaker) LIKE ?")
            params.append(f"%{norm(self.speaker)}%")
        if self.source:
            among("source", [self.source])
        if self.vote_statements is not None:
            where.append("c.is_vote_statement = ?")
            params.append(int(self.vote_statements))
        return " AND ".join(where) or "1", params

    def active(self) -> bool:
        return any(v not in (None, [], ()) for v in vars(self).values())


def fts_query(text: str, all_words: bool = False) -> str | None:
    """An FTS5 query from free text: phrases in double quotes stay phrases, every other word that
    is not a stopword is searched on its own (any of them, or all of them with all_words)."""
    phrases = [" ".join(WORD.findall(p)) for p in re.findall(r'"([^"]+)"', text)]
    rest = re.sub(r'"[^"]*"', " ", text)
    words = [w for w in WORD.findall(rest.lower()) if norm(w.rstrip("*")) not in STOPWORDS and len(w.rstrip("*")) > 1]
    parts = [f'"{p}"' for p in phrases if p]
    parts += [f'"{w[:-1]}"*' if w.endswith("*") else f'"{w}"' for w in dict.fromkeys(words)]
    if not parts:
        return None
    return (" AND " if all_words else " OR ").join(parts)


class Searcher:
    """Loads the index lazily: the vectors when the first search by meaning runs, the
    cross-encoder when the first rerank runs. Keep one Searcher and reuse it."""

    def __init__(self, model: str = DEFAULT_MODEL, reranker: str = DEFAULT_RERANKER, backend: str = "torch",
                 quantize_reranker: bool = False):
        """quantize_reranker: keep the cross-encoder's weights in 8-bit integers (dynamic
        quantization): about 2.3 times faster on a CPU, scores slightly different."""
        self.model_name, self.reranker_name, self.backend = model, reranker, backend
        self.quantize_reranker = quantize_reranker
        if not DB.exists():
            raise SystemExit(f"{DB} not found: run python -m parliament.rag.index")
        self.db = sqlite3.connect(DB, check_same_thread=False)
        self.db.create_function("norm", 1, lambda s: norm(s) if s else "", deterministic=True)
        self.meta = pd.read_parquet(RAG / "chunks.parquet", columns=META)
        for c in ("source", "house", "doc_id", "speaker", "member_id", "family"):
            self.meta[c] = self.meta[c].astype("category")
        n, crc = self._info()
        if n != len(self.meta) or crc != ids_checksum(self.meta["chunk_id"].tolist()):
            raise SystemExit(f"{DB} was built from another chunks.parquet: run python -m parliament.rag.index again")
        self._vectors = self._model = self._reranker = None

    def _info(self) -> tuple[int, int]:
        info = dict(self.db.execute("SELECT key, value FROM info").fetchall())
        return int(info["n_chunks"]), int(info["ids_checksum"])

    # ------------------------------------------------------------ lazily loaded parts

    @property
    def vectors(self) -> np.ndarray:
        if self._vectors is None:
            folder = model_dir(self.model_name)
            ids = pd.read_parquet(folder / "chunk_ids.parquet")["chunk_id"]
            if len(ids) != len(self.meta) or not ids.equals(self.meta["chunk_id"]):
                raise SystemExit(f"the vectors in {folder} are not those of chunks.parquet: run parliament.rag.embed")
            self._vectors = np.load(folder / "vectors.npy", mmap_mode="r")
        return self._vectors

    @property
    def model(self):
        if self._model is None:
            log.info("loading %s", self.model_name)
            self._model = load_model(self.model_name, self.backend)
        return self._model

    @property
    def reranker(self):
        if self._reranker is None:
            from sentence_transformers import CrossEncoder
            log.info("loading %s", self.reranker_name)
            self._reranker = CrossEncoder(self.reranker_name, max_length=512, device="cpu")
            if self.quantize_reranker:
                import torch
                inner = next(m for m in self._reranker.modules() if type(m).__name__.endswith("ForSequenceClassification"))
                torch.quantization.quantize_dynamic(inner, {torch.nn.Linear}, dtype=torch.qint8, inplace=True)
        return self._reranker

    # ------------------------------------------------------------ the steps

    def mask(self, f: Filters) -> np.ndarray | None:
        """Positions of the chunks the filters allow (None: all of them)."""
        if not f.active():
            return None
        m, keep = self.meta, np.ones(len(self.meta), dtype=bool)
        if f.house:
            keep &= (m["house"] == f.house).to_numpy()
        if f.legs:
            keep &= m["leg"].isin([int(x) for x in f.legs]).to_numpy()
        if f.date_from:
            keep &= (m["date"] >= pd.Timestamp(f.date_from)).to_numpy()
        if f.date_to:
            keep &= (m["date"] < pd.Timestamp(f.date_to) + pd.Timedelta(days=1)).to_numpy()
        if f.families:
            keep &= m["family"].isin(f.families).to_numpy()
        if f.member_ids:
            keep &= m["member_id"].isin(f.member_ids).to_numpy()
        if f.speaker:
            names = [s for s in m["speaker"].cat.categories if norm(f.speaker) in norm(s)]
            keep &= m["speaker"].isin(names).to_numpy()
        if f.source:
            keep &= (m["source"] == f.source).to_numpy()
        if f.vote_statements is not None:
            keep &= (m["is_vote_statement"] == f.vote_statements).to_numpy()
        return np.flatnonzero(keep)

    def encode(self, query: str) -> np.ndarray:
        prefix = QUERY_PREFIX.get(self.model_name, "")
        return self.model.encode([prefix + query], normalize_embeddings=True, convert_to_numpy=True)[0].astype(np.float32)

    def dense(self, query: str, rows: np.ndarray | None, k: int) -> pd.Series:
        """The k chunks closest in meaning: cosine similarity by position."""
        q, v = self.encode(query), self.vectors
        n = len(v) if rows is None else len(rows)
        best_pos, best_score = [], []
        for start in range(0, n, BLOCK):
            idx = np.arange(start, min(start + BLOCK, n)) if rows is None else rows[start:start + BLOCK]
            block = v[idx[0]:idx[-1] + 1] if rows is None else v[idx]
            scores = block.astype(np.float32) @ q
            top = np.argpartition(-scores, min(k, len(scores)) - 1)[:k] if len(scores) > k else np.arange(len(scores))
            best_pos.append(idx[top])
            best_score.append(scores[top])
        if not best_pos:
            return pd.Series(dtype=float)
        pos, score = np.concatenate(best_pos), np.concatenate(best_score)
        order = np.argsort(-score)[:k]
        return pd.Series(score[order], index=pos[order], name="dense")

    def lexical(self, query: str, f: Filters, k: int, all_words: bool = False) -> pd.Series:
        """The k chunks with the best BM25 score; the heading weighs less than the text. FTS5 gives
        lower (more negative) scores to better matches: the sign is turned."""
        match = fts_query(query, all_words)
        if match is None:
            return pd.Series(dtype=float)
        where, params = f.sql()
        rows = self.db.execute(
            f"SELECT f.rowid, -bm25(chunk_fts, 1.0, 0.3) FROM chunk_fts f JOIN chunk c ON c.rowid = f.rowid "
            f"WHERE chunk_fts MATCH ? AND {where} ORDER BY bm25(chunk_fts, 1.0, 0.3) LIMIT ?",
            [match, *params, k]).fetchall()
        return pd.Series([r[1] for r in rows], index=[r[0] for r in rows], name="lexical", dtype=float)

    @functools.lru_cache(maxsize=4096)
    def doc_count(self, word: str) -> int:
        """In how many chunks the word appears (any filter aside): a few milliseconds."""
        return self.db.execute("SELECT count(*) FROM chunk_fts WHERE chunk_fts MATCH ?", [f'"{word}"']).fetchone()[0]

    def fetch(self, positions) -> pd.DataFrame:
        """Metadata and text of the chunks at these positions, in that order."""
        positions = [int(p) for p in positions]
        if not positions:
            return pd.DataFrame(columns=["pos", *SHOW])
        rows = self.db.execute(f"SELECT rowid, {', '.join(SHOW)} FROM chunk WHERE rowid IN "
                               f"({', '.join('?' * len(positions))})", positions).fetchall()
        df = pd.DataFrame(rows, columns=["pos", *SHOW]).set_index("pos").loc[positions].reset_index()
        df["date"] = pd.to_datetime(df["date"])
        df["is_vote_statement"] = df["is_vote_statement"].astype(bool)
        df["group"] = [group_name(h, lg, g) for h, lg, g in zip(df["house"], df["leg"], df["group_id"])]
        return df

    def rerank(self, query: str, df: pd.DataFrame) -> pd.DataFrame:
        pairs = [(query, t) for t in df["text"]]
        scores = self.reranker.predict(pairs, batch_size=8, show_progress_bar=False)
        return df.assign(rerank=np.asarray(scores, dtype=float)).sort_values("rerank", ascending=False)

    # ------------------------------------------------------------ the whole search

    def search(self, query: str, filters: Filters | None = None, k: int = 10, mode: str = "hybrid",
               pool: int = 100, rerank: bool = True, rerank_pool: int = 40, per_doc: int = 2,
               per_speaker: int = 3, balance_families: bool = False, max_chars: int | None = None,
               all_words: bool = False) -> pd.DataFrame:
        """The best k chunks for the query.

        mode: "hybrid" (meaning + words), "dense" (meaning only) or "lexical" (words only).
        pool: candidates taken from each of the two searches before fusion.
        rerank_pool: how many of the fused candidates the cross-encoder reads (the slow step; at
            least 3 * k).
        per_doc, per_speaker: at most this many chunks of one speech/motion and of one person
            (0 = no limit).
        balance_families: take the families in turn (each family's best, then each one's second...).
        max_chars: stop when the texts together would exceed this many characters.
        all_words: in the word search, every word must be in the chunk (default: any of them).
        """
        f = filters or Filters()
        t = {"start": time.perf_counter()}
        rows = self.mask(f)
        if rows is not None and len(rows) == 0:
            return pd.DataFrame()
        ranks = []
        if mode in ("hybrid", "dense"):
            d = self.dense(query, rows, pool)
            ranks.append(d)
            t["dense"] = time.perf_counter()
        if mode in ("hybrid", "lexical"):
            lx = self.lexical(query, f, pool, all_words)
            ranks.append(lx)
            t["lexical"] = time.perf_counter()
        if mode not in ("hybrid", "dense", "lexical"):
            raise ValueError(f"unknown mode {mode!r}")
        fused = pd.Series(0.0, index=pd.Index(sorted(set().union(*(r.index for r in ranks))), dtype=int))
        cand = pd.DataFrame(index=fused.index)
        for r in ranks:
            rank = pd.Series(np.arange(1, len(r) + 1), index=r.index)
            fused = fused.add(1.0 / (RRF_K + rank), fill_value=0)
            cand[f"{r.name}_score"] = r
            cand[f"{r.name}_rank"] = rank
        cand["rrf"] = fused
        cand = cand.sort_values("rrf", ascending=False)
        # extra candidates, because diversify() drops some
        n_fetch = max(rerank_pool, 3 * k) if rerank else 4 * k
        df = self.fetch(cand.index[:n_fetch]).join(cand, on="pos")
        if rerank and len(df):
            df = self.rerank(query, df)
            t["rerank"] = time.perf_counter()
        df = diversify(df, k, per_doc, per_speaker, balance_families, max_chars)
        df.insert(0, "rank", np.arange(1, len(df) + 1))
        df["label"] = [label(r) for r in df.itertuples()]
        steps = list(t)
        df.attrs["seconds"] = {s: round(t[s] - t[steps[i - 1]], 2) for i, s in enumerate(steps) if i}
        df.attrs["candidates"] = int(len(cand))
        return df.reset_index(drop=True)

    def document(self, doc_id: str) -> pd.DataFrame:
        """All chunks of one speech or motion, in order."""
        pos = [r[0] for r in self.db.execute("SELECT rowid FROM chunk WHERE doc_id = ? ORDER BY chunk_no", [doc_id])]
        return self.fetch(pos)

    def around(self, chunk_id: str, before: int = 1, after: int = 1) -> pd.DataFrame:
        """A chunk with the chunks before and after it in the same speech or motion."""
        doc, no = self.db.execute("SELECT doc_id, chunk_no FROM chunk WHERE chunk_id = ?", [chunk_id]).fetchone()
        pos = [r[0] for r in self.db.execute(
            "SELECT rowid FROM chunk WHERE doc_id = ? AND chunk_no BETWEEN ? AND ? ORDER BY chunk_no",
            [doc, no - before, no + after])]
        return self.fetch(pos)


def diversify(df: pd.DataFrame, k: int, per_doc: int, per_speaker: int, balance_families: bool,
              max_chars: int | None) -> pd.DataFrame:
    """Keep the order but skip repeated texts and chunks over the limits per document and per
    speaker; with balance_families, take the families' best chunks in turn."""
    seen_text, n_doc, n_speaker, keep = set(), {}, {}, []
    for i, r in enumerate(df.itertuples()):
        text_key = norm(r.text[:300])
        speaker = r.member_id or r.speaker or r.doc_id
        if text_key in seen_text:
            continue
        if per_doc and n_doc.get(r.doc_id, 0) >= per_doc:
            continue
        if per_speaker and n_speaker.get(speaker, 0) >= per_speaker:
            continue
        seen_text.add(text_key)
        n_doc[r.doc_id] = n_doc.get(r.doc_id, 0) + 1
        n_speaker[speaker] = n_speaker.get(speaker, 0) + 1
        keep.append(i)
    df = df.iloc[keep]
    if balance_families:
        turn = df.groupby(df["family"].fillna("(none)"), sort=False).cumcount()
        df = df.assign(_turn=turn).sort_values("_turn", kind="stable").drop(columns="_turn")
    df = df.head(k)
    if max_chars:
        total = df["text"].str.len().cumsum()
        df = df[total <= max_chars] if (total <= max_chars).any() else df.head(1)
    return df


@functools.cache
def _group_names() -> dict:
    g = pd.read_parquet(CLEAN / "groups.parquet").sort_values("start")
    g = g.drop_duplicates(["house", "leg", "group_id"], keep="last")
    return {(h, int(lg), gid): a for h, lg, gid, a in zip(g["house"], g["leg"], g["group_id"], g["acronym"])}


def group_name(house, leg, group_id) -> str | None:
    if not isinstance(group_id, str) or not group_id:
        return None
    names = _group_names()
    # a minister who is a deputy speaking in the Senate keeps the Chamber group
    other = "chamber" if house == "senate" else "senate"
    return names.get((house, int(leg), group_id)) or names.get((other, int(leg), group_id), group_id)


HOUSE_NAMES = {"chamber": "Camera", "senate": "Senato"}


def label(r) -> str:
    """A short citation: house, date, speaker and group (or the motion title)."""
    when = f"{HOUSE_NAMES.get(r.house, r.house)}, {r.date:%d/%m/%Y}"
    if r.source == "motion":
        return f"{when}, {r.title}"
    who = r.speaker.title() if isinstance(r.speaker, str) else "?"
    role = getattr(r, "role", None)
    return (f"{when}, {who}" + (f" ({r.group})" if isinstance(r.group, str) else "")
            + (f", {role[0].lower()}{role[1:]}" if isinstance(role, str) and role else "")
            + (", dichiarazione di voto" if r.is_vote_statement else ""))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("query")
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--mode", default="hybrid", choices=["hybrid", "dense", "lexical"])
    p.add_argument("--house", choices=["chamber", "senate"])
    p.add_argument("--leg", type=int, nargs="+")
    p.add_argument("--from", dest="date_from")
    p.add_argument("--to", dest="date_to")
    p.add_argument("--family", nargs="+")
    p.add_argument("--speaker")
    p.add_argument("--source", choices=["speech", "motion"])
    p.add_argument("--vote-statements", action="store_true", help="only explanations of vote")
    p.add_argument("--no-rerank", action="store_true")
    p.add_argument("--balance-families", action="store_true")
    p.add_argument("--all-words", action="store_true")
    p.add_argument("--per-doc", type=int, default=2)
    p.add_argument("--per-speaker", type=int, default=3)
    p.add_argument("--max-chars", type=int)
    p.add_argument("--width", type=int, default=400, help="characters of text shown per result")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    for noisy in ("sentence_transformers", "transformers", "httpx", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    f = Filters(house=a.house, legs=a.leg, date_from=a.date_from, date_to=a.date_to, families=a.family,
                speaker=a.speaker, source=a.source, vote_statements=True if a.vote_statements else None)
    df = Searcher().search(a.query, f, k=a.k, mode=a.mode, rerank=not a.no_rerank, per_doc=a.per_doc,
                           per_speaker=a.per_speaker, balance_families=a.balance_families, max_chars=a.max_chars,
                           all_words=a.all_words)
    for r in df.itertuples():
        scores = " ".join(f"{c}={getattr(r, c):.3f}" for c in ("rerank", "dense_score", "lexical_score")
                          if c in df.columns and pd.notna(getattr(r, c)))
        print(f"\n[{r.rank}] {r.label} | {r.family or '-'} | {r.chunk_id} | {scores}")
        if r.item:
            print(f"    {r.item[:160]}")
        print("    " + r.text[:a.width].replace("\n", " ") + ("..." if len(r.text) > a.width else ""))
    print(f"\n{df.attrs.get('candidates', 0)} candidates; seconds per step: {df.attrs.get('seconds')}")


if __name__ == "__main__":
    main()
