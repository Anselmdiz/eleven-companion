"""Answer cache: replay a finished wiki answer without touching the LLM.

Only `wiki` route answers are stored (price, web, character and conflict answers change too
fast or depend on the player). The key is the normalised question + language + index schema
version + the wiki's `last_update` + the model name + the system prompt, so a wiki update or a model change makes
every older entry unreachable; entries also expire after 7 days. Stored: the Say texts, the
Detail (with its sources) and the MapMarks. `Done` is not stored: the caller emits its own.

Wiring (answer.py):
    hit = cache.lookup(question, lang, route, cacheable=ok, turn_id=..., wiki_updated=..., model=...)
    if hit is not None: yield from hit; yield Done(...)
    ...after a normal wiki turn:
    cache.store(question, lang, route, events, cacheable=ok, completed=..., wiki_updated=..., model=...)

`cacheable` is REQUIRED. The wiring passes cacheable=False whenever the turn used player or
character data (comparison, unlock, self, context), stated player facts, conversation history,
follow-up resolution, or a query rewritten from history. With False, store() does nothing and
lookup() returns None. `completed` (store only) must be True only when the turn ran to its end
without cancellation or error; otherwise nothing is stored. A falsy `wiki_updated` disables
the cache too (unknown wiki state). After close(), lookup returns None and store False.
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
import time
import unicodedata
from pathlib import Path
from typing import Callable, Iterable

from jarvis.knowledge.synonyms import expand
from jarvis.logs import get_logger

log = get_logger(__name__)

TTL_S = 7 * 86400
CACHEABLE_ROUTES = frozenset({"wiki"})
_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)
_SPACES = re.compile(r"\s+")
# keys of the "nothing found / failed" phrases: such answers must not be kept
_FAILURE_KEYS = ("not_found", "too_slow", "ollama_down", "web_unavailable")


def normalise(question: str) -> str:
    """Lower-case, synonyms expanded, accents and punctuation stripped, spaces collapsed."""
    s = unicodedata.normalize("NFKD", expand(question).lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return _SPACES.sub(" ", _PUNCT.sub(" ", s)).strip()


def _failure_texts() -> set[str]:
    from jarvis.texts import say
    return {say(k) for k in _FAILURE_KEYS}


def _default_schema() -> str:
    """Index schema version + synonyms file mtime: editing the synonyms changes every key."""
    from jarvis.knowledge import synonyms
    from jarvis.knowledge.index import SCHEMA_VERSION
    try:
        stamp = int(Path(synonyms.__file__).stat().st_mtime)
    except OSError:
        stamp = 0
    # Older turns contain spoken map notices and destinations picked before zone matching.
    return f"{SCHEMA_VERSION}.{stamp}.english-companion-1"


class AnswerCache:
    def __init__(self, db_path: Path, ttl_s: float = TTL_S,
                 clock: Callable[[], float] = time.time):
        self.ttl_s, self._clock = ttl_s, clock
        self._lock = threading.Lock()
        self._closed = False
        db_path = Path(db_path)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self._db = self._open(db_path)
        except sqlite3.DatabaseError:
            log.warning("answer cache corrupt, recreating: %s", db_path)
            db_path.replace(db_path.with_name(db_path.name + ".corrupt"))
            self._db = self._open(db_path)

    @staticmethod
    def _open(db_path: Path) -> sqlite3.Connection:
        db = sqlite3.connect(str(db_path), check_same_thread=False)
        try:
            with db:
                db.execute("CREATE TABLE IF NOT EXISTS answers ("
                           "key TEXT PRIMARY KEY, created REAL NOT NULL, events TEXT NOT NULL)")
            db.execute("SELECT count(*) FROM answers").fetchone()
        except sqlite3.DatabaseError:
            db.close()
            raise
        return db

    @staticmethod
    def key(question: str, lang: str, wiki_updated: str, model: str,
            schema_version: int | str | None = None) -> str:
        sv = _default_schema() if schema_version is None else schema_version
        from jarvis import prompts  # noqa: PLC0415 - new instructions: old answers are stale
        rules = hashlib.sha256(prompts.SYSTEM_PROMPT.encode("utf-8")).hexdigest()[:12]
        raw = "\x1f".join([normalise(question), lang, str(sv), str(wiki_updated), model, rules])
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def lookup(self, question: str, lang: str, route: str, *, cacheable: bool, wiki_updated: str,
               model: str, schema_version: int | str | None = None, turn_id: int = 0) -> list | None:
        """Events to replay (Say turn ids rewritten to `turn_id`), or None on a miss."""
        if not cacheable or not wiki_updated or route not in CACHEABLE_ROUTES:
            return None
        k = self.key(question, lang, wiki_updated, model, schema_version)
        with self._lock:
            if self._closed:
                return None
            row = self._db.execute("SELECT created, events FROM answers WHERE key=?", (k,)).fetchone()
            if row is None:
                return None
            if self._clock() - row[0] > self.ttl_s:
                with self._db:
                    self._db.execute("DELETE FROM answers WHERE key=?", (k,))
                return None
        try:
            return _decode(row[1], turn_id)
        except Exception:  # noqa: BLE001
            log.exception("answer cache entry unreadable")
            return None

    def store(self, question: str, lang: str, route: str, events: Iterable, *, cacheable: bool,
              completed: bool, wiki_updated: str, model: str,
              schema_version: int | str | None = None) -> bool:
        """Keep a finished answer. Returns False when it is not cacheable or not completed."""
        if (not cacheable or not completed or not wiki_updated
                or route not in CACHEABLE_ROUTES):
            return False
        data = _encode(list(events))
        if data is None:
            return False
        k = self.key(question, lang, wiki_updated, model, schema_version)
        now = self._clock()
        with self._lock:
            if self._closed:
                return False
            with self._db:
                self._db.execute("DELETE FROM answers WHERE ? - created > ?", (now, self.ttl_s))
                self._db.execute("INSERT OR REPLACE INTO answers VALUES (?,?,?)", (k, now, data))
        return True

    def clear(self) -> None:
        with self._lock:
            if not self._closed:
                with self._db:
                    self._db.execute("DELETE FROM answers")

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._closed = True
                self._db.close()


def _encode(events: list) -> str | None:
    from jarvis.answer import Detail, MapMarks, Say
    out, spoke = [], False
    bad = _failure_texts()
    for e in events:
        if isinstance(e, Say):
            if e.text in bad:
                return None
            spoke = True
            out.append(["say", e.text, e.lang])
        elif isinstance(e, Detail):
            out.append(["detail", e.markdown, [[s.title, s.url, s.rank] for s in e.sources]])
        elif isinstance(e, MapMarks):
            out.append(["map", e.zone, list(e.cells), list(e.targets)])
    return json.dumps(out, ensure_ascii=False) if spoke else None


def _decode(data: str, turn_id: int) -> list:
    from jarvis.answer import Detail, MapMarks, Say, Source
    out = []
    for item in json.loads(data):
        if item[0] == "say":
            out.append(Say(item[1], item[2], turn_id))
        elif item[0] == "detail":
            out.append(Detail(item[1], [Source(*s) for s in item[2]]))
        elif item[0] == "map":
            out.append(MapMarks(item[1], list(item[2]), targets=tuple(item[3]) if len(item) > 3 else ()))
    return out
