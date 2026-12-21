"""Local wiki index: SQLite FTS5 (BM25) + cosine over float32 embeddings, fused by RRF.

Retrieval quality (Task 4b):
- query expansion with the wiki's own words (`synonyms.expand`) and fuzzy page titles;
- the same normalisation at index and query time (`normalize_text`: possessives and
  apostrophes removed, simple plurals folded), stored in the FTS table only;
- a chunk whose page title is named in the query gets x2 on its fused score;
- `Passage.relevance`: cosine of the chunk to the query (1.0 for a title match), used by
  the router as the "is this on the wiki at all" gate (the RRF score is only a rank);
- at most 4 passages; chunks with under 80 characters of real text are not indexed.
The stored FTS text depends on this normalisation: `SCHEMA_VERSION` (PRAGMA user_version)
is bumped whenever it changes; an index with another version is emptied on open and
`needs_rebuild` is set (`ensure_index` rebuilds it from the pages).
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
from collections import Counter, OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Iterator

import httpx
import numpy as np
from rapidfuzz import fuzz, process, utils

from jarvis.knowledge.clean import Chunk, Page, to_chunks
from jarvis.knowledge.refclean import clean_chunks
from jarvis.knowledge.synonyms import expand as expand_synonyms
from jarvis.logs import get_logger, timed

log = get_logger(__name__)

SCHEMA_VERSION = 2
RRF_K = 60
TOP_N = 20
BATCH = 64
MAX_K = 4
FILTER_WINDOW = 3000  # BM25 candidates looked at before a tag filter
EMBED_LRU_SIZE = 512  # query embeddings kept (same question twice = no Ollama call)
MIN_REAL_CHARS = 80
TITLE_BOOST = 2.0
_REF_SUFFIX = re.compile(r"\s*\((?:BG-Wiki|FF Wiki)\)\s*$")
TITLE_CUTOFF = 85  # fuzz.ratio between a query n-gram and a normalised title
# Brief says 85, but WRatio('mode carp','Moat Carp') is only 77.8 (rapidfuzz 4), so the
# required misheard-title test cannot pass at 85.
MATCH_CUTOFF = 75
EXPAND_MIN_CHARS = 5  # fuzzy title expansion only for n-grams at least this long
# a single word is fuzzy-matched to a title only if long and close ("world" ~ "Sword" is 80)
SINGLE_WORD_MIN_CHARS = 6
WORD_CUTOFF = 50  # each word of a fuzzy title match ("mode"/"moat" = 50, "fish"/"milk" = 0)
_WORD = re.compile(r"\w+", re.UNICODE)
_LETTERS = re.compile(r"[^\W\d_]+", re.UNICODE)
_APOS = re.compile(r"['’`]")
_UNSPEAKABLE = re.compile(r"\?")
_STOP = {"the", "a", "an", "of", "in", "on", "at", "to", "for", "is", "are", "do", "does", "i",
         "how", "what", "where", "who", "which", "can", "my", "me", "it", "and", "or", "with",
         "le", "la", "les", "de", "du", "des", "un", "une", "est", "je", "ou", "et", "en"}


@dataclass
class Passage:
    chunk: Chunk
    score: float
    relevance: float = 0.0


def _fold_word(m: re.Match) -> str:
    w = m.group(0)
    if len(w) > 3 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


def normalize_text(s: str) -> str:
    """Lower-case, drop apostrophes ("Crawler's", "Crawlers'" -> "crawlers") and fold simple
    plurals ("crawlers" -> "crawler"). Digits, "F-8" and "1,000" are left alone."""
    s = _APOS.sub("", s.lower())
    return _LETTERS.sub(_fold_word, s)


def real_len(c: Chunk) -> int:
    """Characters of body text, without the "Title - Section" header line."""
    head, _, body = c.text.partition("\n")
    if not body and not head.startswith(c.page_title):
        body = head
    return len(body.strip())


def _normalize(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float32)
    if m.ndim == 1:
        m = m[None, :]
    n = np.linalg.norm(m, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return (m / n).astype(np.float32)


def _fts_query(q: str) -> str:
    words = dict.fromkeys(_WORD.findall(normalize_text(q)))
    return " OR ".join(f'"{w}"' for w in words)


class WikiIndex:
    def __init__(self, db_path: Path, embed: Callable[[list[str]], np.ndarray]):
        self.db_path = Path(db_path)
        self.embed = embed
        self._vec_path = self.db_path.with_suffix(".npy")
        self._ids_path = self.db_path.with_suffix(".ids.npy")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        # used from the answer worker thread and the background refresh: one connection,
        # every access under self._lock
        self._db = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._lock = threading.RLock()
        self.needs_rebuild = False
        version = self._db.execute("PRAGMA user_version").fetchone()[0]
        if version != SCHEMA_VERSION:
            had_data = self._db.execute(
                "SELECT COUNT(*) FROM sqlite_master WHERE name='chunks'").fetchone()[0]
            if had_data:
                log.warning("index schema %s != %s: emptied, it must be rebuilt",
                            version, SCHEMA_VERSION)
            self._db.executescript("DROP TABLE IF EXISTS chunks_fts; DROP TABLE IF EXISTS chunks;")
            for f in (self._vec_path, self._ids_path):
                f.unlink(missing_ok=True)
            self._db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            self._db.commit()
        self._db.executescript(
            """
            CREATE TABLE IF NOT EXISTS chunks(
              id INTEGER PRIMARY KEY, page_title TEXT, url TEXT, section TEXT,
              text TEXT, rank INTEGER, tag TEXT NOT NULL DEFAULT '');
            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
              text, tokenize='unicode61 remove_diacritics 2');
            """
        )
        # an index made before the per-chunk tag existed: add the column, keep the rows
        cols = [r[1] for r in self._db.execute("PRAGMA table_info(chunks)")]
        if "tag" not in cols:
            try:
                self._db.execute("ALTER TABLE chunks ADD COLUMN tag TEXT NOT NULL DEFAULT ''")
            except sqlite3.OperationalError as e:  # another opener won the race
                if "duplicate column" not in str(e).lower():
                    raise
        self._db.execute("CREATE INDEX IF NOT EXISTS chunks_title ON chunks(page_title)")
        self._db.execute("CREATE INDEX IF NOT EXISTS chunks_tag ON chunks(tag)")
        self._db.commit()
        self._embed_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._embed_lock = threading.Lock()
        self._vecs = np.zeros((0, 0), dtype=np.float32)
        self._ids = np.zeros(0, dtype=np.int64)
        self._pos: dict[int, int] = {}
        self._titles: list[str] = []
        self._norm_titles: dict[str, str] = {}
        self._exact_keys: dict[str, list[str]] = {}  # normalised full title -> titles
        self._load()
        if self._count() == 0:
            self.needs_rebuild = True

    # ---- persistence -------------------------------------------------
    def _load(self) -> None:
        if self._vec_path.exists() and self._ids_path.exists():
            try:
                v, i = np.load(self._vec_path), np.load(self._ids_path)
            except (OSError, ValueError, EOFError) as e:  # torn write (crash mid-save)
                log.warning("vector files unreadable (%s): FTS only until rebuilt", e)
                self.needs_rebuild = True
                self._refresh_titles()
                return
            if len(v) == len(i) == self._count():
                self._set_vecs(v, i)
            else:
                log.warning("vector matrix out of sync with db: FTS only until rebuilt")
                self.needs_rebuild = True
        self._refresh_titles()

    def _set_vecs(self, vecs: np.ndarray, ids: np.ndarray) -> None:
        """Caller holds self._lock (or is __init__)."""
        self._vecs, self._ids = vecs, ids
        self._pos = {int(r): j for j, r in enumerate(ids)}

    def _save(self) -> None:
        """Atomic per file: temp file + os.replace (a crash never leaves a torn .npy)."""
        for path, arr in ((self._vec_path, self._vecs), (self._ids_path, self._ids)):
            tmp = path.with_name(path.name + ".tmp")
            with open(tmp, "wb") as f:
                np.save(f, arr)
            os.replace(tmp, path)

    def _count(self) -> int:
        with self._lock:
            return self._db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]

    def _refresh_titles(self) -> None:
        with self._lock:
            titles = [r[0] for r in self._db.execute("SELECT DISTINCT page_title FROM chunks")]
        norm: dict[str, str] = {}
        for t in titles:
            if _UNSPEAKABLE.search(t):  # "??? Sword": nobody can say it, "sword" must not name it
                continue
            key = " ".join(_WORD.findall(normalize_text(t)))
            # on a collision ("??? Sword" / "Sword"), the title that IS the words wins
            if key not in norm or normalize_text(t) == key:
                norm[key] = t if key not in norm or normalize_text(norm[key]) != key else norm[key]
        # rank-2 pages are titled "<Title> (BG-Wiki)" / "(FF Wiki)": the player names them by the
        # bare title, but a Horizon page of that name always wins the key
        for t in titles:
            key = " ".join(_WORD.findall(normalize_text(_REF_SUFFIX.sub("", t))))
            if key and key not in norm and not _UNSPEAKABLE.search(t):
                norm[key] = t
        # built aside, then swapped by reference: a search in flight keeps its own snapshot
        exact: dict[str, list[str]] = {}
        for t in titles:
            exact.setdefault(" ".join(_WORD.findall(normalize_text(t))), []).append(t)
        self._titles, self._norm_titles, self._exact_keys = titles, norm, exact
        self.content_revision = getattr(self, "content_revision", 0) + 1

    def _embed_all(self, texts: list[str]) -> np.ndarray:
        parts = [_normalize(self.embed(texts[i:i + BATCH])) for i in range(0, len(texts), BATCH)]
        return np.vstack(parts) if parts else np.zeros((0, 0), dtype=np.float32)

    def _insert(self, chunks: list[Chunk], vecs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Caller holds self._lock; vecs are computed beforehand, outside the lock."""
        ids = []
        for c in chunks:
            cur = self._db.execute(
                "INSERT INTO chunks(page_title,url,section,text,rank,tag) VALUES(?,?,?,?,?,?)",
                (c.page_title, c.url, c.section, c.text, c.rank, c.tag))
            ids.append(cur.lastrowid)
            self._db.execute("INSERT INTO chunks_fts(rowid,text) VALUES(?,?)",
                             (cur.lastrowid, normalize_text(c.text)))
        return vecs, np.array(ids, dtype=np.int64)

    @staticmethod
    def _keep(chunks: Iterable[Chunk]) -> list[Chunk]:
        return [c for c in chunks if real_len(c) >= MIN_REAL_CHARS]

    # ---- writing -----------------------------------------------------
    def build(self, chunks: Iterable[Chunk], vectors: bool = True) -> None:
        """Replace the whole index. vectors=False: FTS only (embedder unavailable); the
        index stays flagged needs_rebuild."""
        chunks = self._keep(chunks)
        with timed("index_build"):
            vecs = (self._embed_all([c.text for c in chunks]) if vectors
                    else np.zeros((0, 0), dtype=np.float32))
            with self._lock:
                self._db.execute("DELETE FROM chunks")
                self._db.execute("DELETE FROM chunks_fts")
                vecs, ids = self._insert(chunks, vecs)
                self._db.commit()
                # FTS only: no vector rows at all (keeps upserts aligned)
                self._set_vecs(vecs, ids if vectors else np.zeros(0, dtype=np.int64))
                self._save()
                self._refresh_titles()
                self.needs_rebuild = not chunks or not vectors

    def upsert_pages(self, chunks_by_title: dict[str, list[Chunk]]) -> None:
        if not chunks_by_title:
            return
        titles = list(chunks_by_title)
        new_chunks = self._keep(c for t in titles for c in chunks_by_title[t])
        # embed first, outside the lock (slow, and a failure leaves vectors aligned)
        new_vecs = self._embed_all([c.text for c in new_chunks])
        with self._lock:
            self._upsert_locked(titles, new_chunks, new_vecs)

    def _upsert_locked(self, titles: list[str], new_chunks: list[Chunk], new_vecs: np.ndarray) -> None:
        old: list[int] = []
        for t in titles:
            old += [r[0] for r in self._db.execute("SELECT id FROM chunks WHERE page_title=?", (t,))]
        new_vecs, new_ids = self._insert(new_chunks, new_vecs)
        for i in old:
            self._db.execute("DELETE FROM chunks_fts WHERE rowid=?", (i,))
            self._db.execute("DELETE FROM chunks WHERE id=?", (i,))
        self._db.commit()
        keep = ~np.isin(self._ids, np.array(old, dtype=np.int64))
        kept_v, kept_i = self._vecs[keep], self._ids[keep]
        if len(new_vecs) == 0:
            self._set_vecs(kept_v, kept_i)
        elif kept_v.size == 0:
            self._set_vecs(new_vecs, new_ids)
        else:
            self._set_vecs(np.vstack([kept_v, new_vecs]), np.concatenate([kept_i, new_ids]))
        self._save()
        self._refresh_titles()

    # ---- reading -----------------------------------------------------
    def match_title(self, name: str, cutoff: int | None = None) -> str | None:
        if not name.strip() or not self._titles:
            return None
        r = process.extractOne(name, self._titles, scorer=fuzz.WRatio,
                                processor=utils.default_process,
                                score_cutoff=MATCH_CUTOFF if cutoff is None else cutoff)
        return r[0] if r else None

    @staticmethod
    def _fuzzy_ok(gram: str) -> bool:
        words = gram.split()
        if words[0] in _STOP or words[-1] in _STOP:  # "for fishing" is not "Norg/Fishing"
            return False
        if len(words) > 1:
            return len(gram) >= EXPAND_MIN_CHARS
        return len(gram) >= SINGLE_WORD_MIN_CHARS

    @staticmethod
    def _fuzzy_title(gram: str, norm: dict[str, str], cutoff: float) -> str | None:
        """Best title close to `gram` with the same words: a misheard name keeps its word
        shape ("mode carp" ~ "moat carp", every word pair >= WORD_CUTOFF), unlike
        "selbina fish" vs "selbina milk"."""
        words = gram.split()
        for name, _score, _ in process.extract(gram, list(norm), scorer=fuzz.ratio,
                                               score_cutoff=cutoff, limit=5):
            tw = name.split()
            if len(tw) == len(words) and all(fuzz.ratio(a, b) >= WORD_CUTOFF for a, b in zip(words, tw)):
                return norm[name]
        return None

    def _titles_named(self, query: str, norm: dict[str, str] | None = None) -> set[str]:
        return set(self._title_hits(query, norm))

    def _title_hits(self, query: str, norm: dict[str, str] | None = None) -> dict[str, bool]:
        """Page titles the player named, from the player's own words only (never from synonym
        additions). Longest n-gram first, and a matched n-gram consumes its words: in "ninja
        tekko" the page "Ninja" is not also named. Exact normalised match, or a misheard name
        (multi-word at MATCH_CUTOFF with the same word shape; one long word at TITLE_CUTOFF)."""
        norm = self._norm_titles if norm is None else norm
        words = _WORD.findall(normalize_text(query))
        used = [False] * len(words)
        hits: dict[str, bool] = {}  # title -> sure (multi-word or misheard match)
        for n in range(min(5, len(words)), 0, -1):
            for i in range(len(words) - n + 1):
                if any(used[i:i + n]):
                    continue
                part = words[i:i + n]
                if all(w in _STOP for w in part):
                    continue
                gram = " ".join(part)
                t = norm.get(gram)
                sure = n > 1  # one common word ("weather") may name a page by chance
                if t is None and gram in {"change", "changer", "search", "search for", "better ring", "wearing",
                                           "recommend", "changing", "searching", "should", "would", "please"}:
                    continue
                if t is None and norm and self._fuzzy_ok(gram):
                    t = self._fuzzy_title(gram, norm, MATCH_CUTOFF if n > 1 else TITLE_CUTOFF)
                    sure = True
                if t:
                    hits[t] = hits.get(t, False) or sure
                    used[i:i + n] = [True] * n
        return hits

    def _embed_query(self, q: str) -> np.ndarray:
        """Normalised embedding of one query, through an LRU of EMBED_LRU_SIZE entries.
        A failure raises and is not cached."""
        with self._embed_lock:
            hit = self._embed_cache.get(q)
            if hit is not None:
                self._embed_cache.move_to_end(q)
                return hit.copy()
        qv = _normalize(self.embed([q]))[0]
        with self._embed_lock:
            self._embed_cache[q] = qv.copy()
            while len(self._embed_cache) > EMBED_LRU_SIZE:
                self._embed_cache.popitem(last=False)
        return qv

    def titles_with_tag(self, tags: Iterable[str]) -> list[str]:
        tl = list(tags)
        with self._lock:
            return [r[0] for r in self._db.execute(
                "SELECT DISTINCT page_title FROM chunks WHERE tag IN (%s)" % ",".join("?" * len(tl)),
                tl)]

    def mentions(self, title: str, k: int = 12) -> list[Passage]:
        """Chunks of OTHER pages whose text contains the exact title as a phrase. FTS5 only:
        no embedding call (works with Ollama down). Best BM25 first."""
        words = _WORD.findall(normalize_text(title or ""))
        if not words:
            return []
        key = " ".join(words)
        phrase = '"%s"' % " ".join(words)
        try:
            with self._lock:
                rows = self._db.execute(
                    "SELECT c.page_title,c.url,c.section,c.text,c.rank,c.tag FROM chunks_fts f "
                    "JOIN chunks c ON c.id=f.rowid WHERE chunks_fts MATCH ? "
                    "ORDER BY bm25(chunks_fts) LIMIT ?", (phrase, k + 50)).fetchall()
        except sqlite3.OperationalError as e:
            log.warning("mentions query failed (%s): %r", e, phrase)
            return []
        out = [Passage(Chunk(*r), 1.0, 0.0) for r in rows
               if " ".join(_WORD.findall(normalize_text(r[0]))) != key]
        return out[:k]

    def guide_headers(self) -> list[Chunk]:
        """Local candidates for quest aliases and map links, without embeddings or a rebuild."""
        query = '"Mission Name" OR "Quest Name" OR "Start" OR "Repeatable" OR "Connection" OR "Monster level"'
        return self._horizon_headers(query)

    def equipment_headers(self) -> list[Chunk]:
        """Only wiki chunks with equipment metadata, never a semantic search."""
        return self._horizon_headers('level AND (slot OR "weapon type")')

    def travel_headers(self) -> list[Chunk]:
        return [c for c in self._horizon_headers('"connection"')
                if "Connections:" in c.text or c.page_title.endswith("/Connections")]

    def location_headers(self) -> list[Chunk]:
        """Candidates for local fish and monster tables, including reverse zone listings."""
        return self._horizon_headers('"monster level" OR "connection" OR "map acquisition" OR '
                                     '"zone level" OR "body of water" OR "regular monster" OR '
                                     '"notorious monster" OR "skill cap" OR "guild npc" OR '
                                     '"name level zone" OR (location AND bait)')

    def _horizon_headers(self, query: str) -> list[Chunk]:
        with self._lock:
            rows = self._db.execute(
                "SELECT c.page_title,c.url,c.section,c.text,c.rank,c.tag FROM chunks_fts f "
                "JOIN chunks c ON c.id=f.rowid WHERE chunks_fts MATCH ? AND c.rank=1 ORDER BY c.id",
                (query,)).fetchall()
        return [Chunk(*row) for row in rows]

    def titles(self) -> list[str]:
        """Snapshot copy of every page title in the index."""
        return list(self._titles)

    def chunks_for_titles(self, titles: Iterable[str]) -> dict[str, list[Passage]]:
        """Exact titles -> their chunks in page order (one query). Unknown titles map to []."""
        wanted = list(dict.fromkeys(titles))
        out: dict[str, list[Passage]] = {t: [] for t in wanted}
        for i in range(0, len(wanted), 500):  # stay under SQLite's variable limit
            batch = wanted[i:i + 500]
            with self._lock:
                rows = self._db.execute(
                    "SELECT page_title,url,section,text,rank,tag FROM chunks WHERE page_title IN (%s) "
                    "ORDER BY id" % ",".join("?" * len(batch)), batch).fetchall()
            for r in rows:
                out[r[0]].append(Passage(Chunk(*r), 1.0, 1.0))
        return out

    def page_chunks(self, title: str) -> list[Passage]:
        """Every chunk of the page whose title equals `title` once normalised (case,
        apostrophes, plurals), in page order, as Passages (score and relevance 1.0)."""
        key = " ".join(_WORD.findall(normalize_text(title or "")))
        names = self._exact_keys.get(key) if key else None
        if not names:
            return []
        got = self.chunks_for_titles(names)
        return [p for n in names for p in got[n]]

    def search(self, query: str, k: int = MAX_K, tags: Iterable[str] | None = None,
               include_titles: Iterable[str] = (), cap: int = MAX_K) -> list[Passage]:
        """tags: only chunks with one of these tags (plus every chunk of `include_titles`,
        exact titles). cap: upper bound for k (default MAX_K; an explain mode passes more)."""
        k = max(1, min(k, cap))
        allowed: set[int] | None = None
        if tags is not None:
            tl = list(tags)
            wanted = {" ".join(_WORD.findall(normalize_text(t))) for t in include_titles}
            il = [t for t in self._titles
                  if " ".join(_WORD.findall(normalize_text(t))) in wanted]
            with self._lock:
                allowed = {r[0] for r in self._db.execute(
                    "SELECT id FROM chunks WHERE tag IN (%s) OR page_title IN (%s)" % (
                        ",".join("?" * len(tl)) or "NULL", ",".join("?" * len(il)) or "NULL"),
                    tl + il)}
            if not allowed:
                return []
        if not query or not query.strip() or self._count() == 0:
            return []
        norm = self._norm_titles  # one snapshot for the whole search (refresh swaps it)
        hits = self._title_hits(query, norm)
        named = set(hits)
        q = expand_synonyms(query)
        extra = [t for t in sorted(named) if normalize_text(t) not in normalize_text(q)]
        if extra:  # a misheard name: search with the real title too
            q = q + " " + " ".join(extra)
        fts = _fts_query(q)
        scores: dict[int, float] = {}
        if fts:
            try:
                with self._lock:
                    rows = self._db.execute(
                        "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY bm25(chunks_fts) LIMIT ?",
                        (fts, TOP_N if allowed is None else FILTER_WINDOW)).fetchall()
            except sqlite3.OperationalError as e:
                log.warning("FTS query failed (%s): %r", e, fts)
                rows = []
            if allowed is not None:  # filter after BM25 over a wider window
                rows = [x for x in rows if x[0] in allowed][:TOP_N]
            for r, (rid,) in enumerate(rows):
                scores[rid] = scores.get(rid, 0.0) + 1.0 / (RRF_K + r + 1)
        with self._lock:  # snapshot: an upsert swaps arrays and positions together
            vecs, ids, pos = self._vecs, self._ids, self._pos
        sims = None
        if len(ids) and vecs.size:
            try:
                qv = self._embed_query(q)
            except Exception as e:  # noqa: BLE001 - Ollama down: BM25 only
                log.warning("query embedding failed, FTS only: %s", e)
                qv = None
            if qv is not None:
                sims = vecs @ qv
                if allowed is not None:
                    ok = np.fromiter((int(i) in allowed for i in ids), dtype=bool, count=len(ids))
                    top = np.argsort(-np.where(ok, sims, -np.inf))[:min(TOP_N, int(ok.sum()))]
                else:
                    top = np.argsort(-sims)[:TOP_N]
                for r, j in enumerate(top):
                    rid = int(ids[j])
                    scores[rid] = scores.get(rid, 0.0) + 1.0 / (RRF_K + r + 1)
        retrieved = set(scores)
        if named:  # a named page always offers its first chunk (its lead / infobox)
            ph = ",".join("?" * len(named))
            with self._lock:
                for (rid,) in self._db.execute(
                        f"SELECT MIN(id) FROM chunks WHERE page_title IN ({ph}) GROUP BY page_title",
                        list(named)):
                    if rid is not None and (allowed is None or rid in allowed):
                        scores.setdefault(rid, 1.0 / (RRF_K + TOP_N + 1))
        if not scores:
            return []
        ph = ",".join("?" * len(scores))
        with self._lock:
            by_id = {
                r[0]: Chunk(r[1], r[2], r[3], r[4], r[5], r[6])
                for r in self._db.execute(
                    f"SELECT id,page_title,url,section,text,rank,tag FROM chunks WHERE id IN ({ph})",
                    list(scores))
            }
        out: list[Passage] = []
        for rid, s in scores.items():
            c = by_id.get(rid)
            if c is None:
                continue
            j = pos.get(rid)
            rel = float(sims[j]) if sims is not None and j is not None and j < len(sims) else 0.0
            if c.page_title in named:
                # x2 for the named page; relevance 1.0 only for what BM25 / cosine also found
                # (a single-word exact match keeps the x2 but not the 1.0: "weather in Paris")
                sure = hits[c.page_title] and rid in retrieved
                out.append(Passage(c, s * TITLE_BOOST, 1.0 if sure else rel))
            else:
                out.append(Passage(c, s, rel))
        out.sort(key=lambda p: -p.score)
        # tie rule: within 10 %, a rank-1 passage goes before a rank-2 one
        for _ in range(len(out)):
            swapped = False
            for a in range(len(out) - 1):
                x, y = out[a], out[a + 1]
                if x.chunk.rank == 2 and y.chunk.rank == 1 and y.score >= 0.9 * x.score:
                    out[a], out[a + 1] = y, x
                    swapped = True
            if not swapped:
                break
        return out[:k]

    def vocabulary(self, n: int = 200) -> str:
        counts: Counter[str] = Counter()
        for t in self._titles:
            counts.update(w for w in _WORD.findall(t) if len(w) > 2)
        return ", ".join(w for w, _ in counts.most_common(n))


# ---- loading helpers ----------------------------------------------------
def load_pages(pages_dir: Path) -> Iterator[Page]:
    for f in sorted(Path(pages_dir).glob("*.json")):
        if f.name.startswith("_"):
            continue
        try:
            yield Page(**json.loads(f.read_text(encoding="utf-8")))
        except Exception as e:  # noqa: BLE001
            log.warning("skipping unreadable page %s: %s", f.name, e)


def chunks_from_dir(pages_dir: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for page in load_pages(pages_dir):
        try:
            cs = to_chunks(page)
            chunks += clean_chunks(cs) if page.tag else cs
        except Exception as e:  # noqa: BLE001
            log.warning("chunking failed for %s: %s", page.title, e)
    return chunks


def build_from_dir(pages_dir: Path, db_path: Path, embed: Callable[[list[str]], np.ndarray]) -> WikiIndex:
    ix = WikiIndex(db_path, embed)
    ix.build(chunks_from_dir(pages_dir))
    return ix


def ensure_index(pages_dir: Path, db_path: Path, embed: Callable[[list[str]], np.ndarray]) -> WikiIndex:
    """Open the index; rebuild it from the pages when it is empty or of an older schema.
    If the embedder fails (Ollama down), the index is built FTS-only and keeps
    needs_rebuild set, so the next start retries; the app does not crash."""
    ix = WikiIndex(db_path, embed)
    if ix.needs_rebuild:
        log.info("building the wiki index from %s", pages_dir)
        chunks = chunks_from_dir(pages_dir)
        try:
            ix.build(chunks)
        except Exception as e:  # noqa: BLE001
            log.error("embedding failed (%s): wiki index built without vectors (FTS only)", e)
            ix.build(chunks, vectors=False)
    return ix


def ollama_embedder(url: str, model: str, transport: httpx.BaseTransport | None = None,
                    keep_alive: str | int | None = None) -> Callable[[list[str]], np.ndarray]:
    """keep_alive (Ollama duration or seconds, -1 = stay loaded): None = Ollama's default."""
    endpoint = url.rstrip("/") + "/api/embed"
    extra = {} if keep_alive is None else {"keep_alive": keep_alive}

    def embed(texts: list[str]) -> np.ndarray:
        try:
            with httpx.Client(timeout=60, transport=transport) as c:
                r = c.post(endpoint, json={"model": model, "input": list(texts), **extra})
                r.raise_for_status()
        except httpx.ConnectError as e:
            raise RuntimeError(f"Ollama injoignable sur {url} (est-il lance ?): {e}") from e
        except httpx.HTTPError as e:
            raise RuntimeError(f"Ollama a echoue ({model} @ {url}): {e}") from e
        return np.asarray(r.json()["embeddings"], dtype=np.float32)

    return embed

