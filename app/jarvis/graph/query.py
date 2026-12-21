"""Read-only access to graph.db: fuzzy find, neighbours and zone routes."""
from __future__ import annotations

import collections
import json
import sqlite3
import threading
from pathlib import Path
from typing import Iterable

from rapidfuzz import fuzz, process

from jarvis.graph.store import Edge, Entity, freeze_attrs, norm


def _entity(row) -> Entity:
    i, kind, name, page_title, url, rank, horizon, attrs = row
    return Entity(i, kind, name, page_title or "", url or "", rank or 1, horizon or "inconnu",
                  freeze_attrs(json.loads(attrs or "{}")))


def _edge(row) -> Edge:
    src, rel, dst, page_title, confidence, attrs = row
    return Edge(src, rel, dst, page_title or "", confidence, freeze_attrs(json.loads(attrs or "{}")))


class Graph:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.con = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True, check_same_thread=False)
        self._lock = threading.Lock()
        self._names: list[tuple[str, str, str]] | None = None  # (normed name, id, kind)

    def _q(self, sql: str, *args) -> list:
        with self._lock:
            return self.con.execute(sql, args).fetchall()

    def get(self, entity_id: str) -> Entity | None:
        rows = self._q("SELECT * FROM entity WHERE id=?", entity_id)
        return _entity(rows[0]) if rows else None

    def out(self, entity_id: str, rel: str | None = None) -> list[Edge]:
        if rel is None:
            return [_edge(r) for r in self._q("SELECT * FROM edge WHERE src=?", entity_id)]
        return [_edge(r) for r in self._q("SELECT * FROM edge WHERE src=? AND rel=?", entity_id, rel)]

    def inc(self, entity_id: str, rel: str | None = None) -> list[Edge]:
        if rel is None:
            return [_edge(r) for r in self._q("SELECT * FROM edge WHERE dst=?", entity_id)]
        return [_edge(r) for r in self._q("SELECT * FROM edge WHERE dst=? AND rel=?", entity_id, rel)]

    def find(self, name: str, kinds: Iterable[str] | None = None,
             limit: int = 5) -> list[tuple[Entity, float]]:
        kinds = set(kinds) if kinds else None
        key = norm(name)
        if self._names is None:
            self._names = [(norm(n), i, k) for i, n, k in self._q("SELECT id, name, kind FROM entity")]
        pool = [(n, i) for n, i, k in self._names if kinds is None or k in kinds]
        exact = [i for n, i in pool if n == key]
        hits: list[tuple[str, float]] = [(i, 100.0) for i in exact]
        if len(hits) < limit:
            choices = {i: n for n, i in pool if i not in exact}
            for _n, score, i in process.extract(key, choices, scorer=fuzz.WRatio,
                                                limit=limit - len(hits), score_cutoff=85):
                hits.append((i, float(score)))
        out = []
        for i, score in hits:
            e = self.get(i)
            if e is not None:
                out.append((e, score))
        return out

    def route(self, from_zone: str, to_zone: str, max_hops: int = 12) -> list[str] | None:
        start, goal = "zone:" + norm(from_zone), "zone:" + norm(to_zone)
        names = {start: from_zone, goal: to_zone}
        if start == goal:
            return [from_zone]
        prev: dict[str, str | None] = {start: None}
        frontier = collections.deque([(start, 0)])
        while frontier:
            z, d = frontier.popleft()
            if d >= max_hops:
                continue
            for e in self.out(z, "exit_to"):
                if e.dst not in prev:
                    prev[e.dst] = z
                    if e.dst == goal:
                        path = [goal]
                        while prev[path[-1]] is not None:
                            path.append(prev[path[-1]])
                        return [names.get(p) or self._name(p) for p in reversed(path)]
                    frontier.append((e.dst, d + 1))
        return None

    def _name(self, entity_id: str) -> str:
        e = self.get(entity_id)
        return e.name if e else entity_id.split(":", 1)[1]

    def close(self) -> None:
        with self._lock:
            self.con.close()
