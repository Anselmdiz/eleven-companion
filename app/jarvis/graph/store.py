"""Knowledge graph storage: entities, edges, ids and the merge rules of graph.db.

Every edge comes from a page (``page_title``) and carries its confidence: ``extracted`` (read
as is from a template, a table or the Atlas) or ``derived`` (computed by code from extracted
data). ``inferred`` is reserved and never written here.
"""
from __future__ import annotations

import json
import re
import sqlite3
import unicodedata
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable

FORMAT_VERSION = 2
KINDS = ("item", "mob", "npc", "zone", "quest", "mission", "recipe", "job", "key_item", "map")

_SCHEMA = """
CREATE TABLE entity(id TEXT PRIMARY KEY, kind TEXT, name TEXT, page_title TEXT, url TEXT,
                    rank INTEGER, horizon TEXT, attrs TEXT);
CREATE TABLE edge(src TEXT, rel TEXT, dst TEXT, page_title TEXT, confidence TEXT, attrs TEXT);
CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT);
CREATE INDEX i_entity_kind ON entity(kind);
CREATE INDEX i_entity_name ON entity(name);
CREATE INDEX i_edge_src ON edge(src, rel);
CREATE INDEX i_edge_dst ON edge(dst, rel);
"""


def norm(name: str) -> str:
    s = (name or "").replace("[[", "").replace("]]", "").replace("’", "'").replace("‘", "'")
    s = unicodedata.normalize("NFKD", s.casefold())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", s).strip()


def eid(kind: str, name: str) -> str:
    return f"{kind}:{norm(name)}"


class _Dict(tuple):
    """A frozen dict (sorted key/value pairs), told apart from a frozen list."""
    _dict = True


def freeze_attrs(attrs: dict) -> tuple:
    out = []
    for k, v in sorted(attrs.items()):
        if v is None or v == "" or v == [] or v == {}:
            continue
        out.append((k, _freeze_value(v)))
    return tuple(out)


def _freeze_value(v: Any) -> Any:
    if isinstance(v, dict):
        return _Dict(sorted((k, _freeze_value(x)) for k, x in v.items()))
    if isinstance(v, (list, tuple)):
        return tuple(_freeze_value(x) for x in v)
    return v


def _thaw_value(v: Any) -> Any:
    if isinstance(v, _Dict):
        return {k: _thaw_value(x) for k, x in v}
    if isinstance(v, tuple):
        return [_thaw_value(x) for x in v]
    return v


def _attrs_dict(attrs: tuple) -> dict:
    return {k: _thaw_value(v) for k, v in attrs}


@dataclass(frozen=True)
class Entity:
    id: str
    kind: str
    name: str
    page_title: str = ""
    url: str = ""
    rank: int = 1
    horizon: str = "inconnu"
    attrs: tuple = ()

    @classmethod
    def make(cls, kind: str, name: str, page_title: str = "", url: str = "", rank: int = 1,
             horizon: str = "inconnu", **attrs) -> "Entity":
        return cls(eid(kind, name), kind, name, page_title, url, rank, horizon,
                   freeze_attrs(attrs))

    def attr(self, key: str) -> Any:
        for k, v in self.attrs:
            if k == key:
                return _thaw_value(v)
        return None

    def attrs_dict(self) -> dict:
        return _attrs_dict(self.attrs)


@dataclass(frozen=True)
class Edge:
    src: str
    rel: str
    dst: str
    page_title: str
    confidence: str = "extracted"
    attrs: tuple = ()
    src_name: str = field(default="", compare=False, hash=False)
    dst_name: str = field(default="", compare=False, hash=False)

    @classmethod
    def make(cls, src: str, rel: str, dst: str, page_title: str, confidence: str = "extracted",
             src_name: str = "", dst_name: str = "", **attrs) -> "Edge":
        return cls(src, rel, dst, page_title, confidence, freeze_attrs(attrs), src_name, dst_name)

    def attr(self, key: str) -> Any:
        for k, v in self.attrs:
            if k == key:
                return _thaw_value(v)
        return None

    def attrs_dict(self) -> dict:
        return _attrs_dict(self.attrs)


def _empty(v: Any) -> bool:
    return v is None or v == "" or v == [] or v == {}


def _merge(old: Entity, new: Entity) -> Entity:
    """Rank 1 wins over rank 2; otherwise the first non-empty value is kept."""
    first, second = (new, old) if new.rank < old.rank else (old, new)
    fields = {}
    for f in ("name", "page_title", "url", "horizon"):
        a, b = getattr(first, f), getattr(second, f)
        fields[f] = b if _empty(a) or (f == "horizon" and a == "inconnu") else a
    attrs = second.attrs_dict()
    attrs.update({k: v for k, v in first.attrs_dict().items() if not _empty(v)})
    return replace(first, rank=min(old.rank, new.rank), attrs=freeze_attrs(attrs), **fields)


class GraphWriter:
    """Collects entities and edges in memory, then writes them to a new SQLite file."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._entities: dict[str, Entity] = {}
        self._edges: dict[Edge, None] = {}
        self._names: dict[str, str] = {}

    def add(self, entities: Iterable[Entity], edges: Iterable[Edge]) -> None:
        for e in entities:
            old = self._entities.get(e.id)
            self._entities[e.id] = e if old is None else _merge(old, e)
        for ed in edges:
            self._edges.setdefault(ed, None)
            for i, name in ((ed.src, ed.src_name), (ed.dst, ed.dst_name)):
                if name and i not in self._names:
                    self._names[i] = name

    def _stubs(self) -> None:
        for ed in self._edges:
            for i in (ed.src, ed.dst):
                if i not in self._entities:
                    kind, _, key = i.partition(":")
                    self._entities[i] = Entity(i, kind, self._names.get(i) or key)

    def finish(self, meta: dict) -> tuple[int, int]:
        self._stubs()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.unlink(missing_ok=True)
        con = sqlite3.connect(self.path)
        try:
            con.executescript(_SCHEMA)
            con.executemany(
                "INSERT INTO entity VALUES (?,?,?,?,?,?,?,?)",
                [(e.id, e.kind, e.name, e.page_title, e.url, e.rank, e.horizon,
                  json.dumps(e.attrs_dict(), ensure_ascii=False)) for e in self._entities.values()])
            con.executemany(
                "INSERT INTO edge VALUES (?,?,?,?,?,?)",
                [(d.src, d.rel, d.dst, d.page_title, d.confidence,
                  json.dumps(d.attrs_dict(), ensure_ascii=False)) for d in self._edges])
            meta = {**meta, "format_version": FORMAT_VERSION}
            con.executemany("INSERT INTO meta VALUES (?,?)",
                            [(k, json.dumps(v, ensure_ascii=False)) for k, v in meta.items()])
            con.commit()
        finally:
            con.close()
        return len(self._entities), len(self._edges)


def read_version(path: Path) -> int | None:
    path = Path(path)
    if not path.exists():
        return None
    try:
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            row = con.execute("SELECT value FROM meta WHERE key='format_version'").fetchone()
        finally:
            con.close()
        return int(json.loads(row[0])) if row else None
    except (sqlite3.Error, ValueError, TypeError):
        return None
