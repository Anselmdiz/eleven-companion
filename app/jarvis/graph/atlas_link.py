"""Atlas (FFXIMap) catalog -> map entities, markers on maps and map exits."""
from __future__ import annotations

import re
from dataclasses import replace
from typing import Callable

from jarvis.graph.store import Edge, Entity, eid

_PAGE = "Atlas"


def _zone_of(name: str, known: Callable[[str], bool]) -> str | None:
    """Zone id for a map name: exact, else without a trailing ' - …' part. ' (S)' is kept."""
    for cand in (name, re.sub(r"\s+-\s+[^-]*$", "", name)):
        zid = eid("zone", cand)
        if cand and known(zid):
            return zid
    return None


def link(catalog: dict, known: Callable[[str], bool]):
    ents: list[Entity] = []
    edges: list[Edge] = []
    unmatched: list[str] = []
    zone_of: dict[str, str] = {}
    for mid, m in catalog.items():
        if mid == "0" or not isinstance(m, dict):
            continue
        name = str(m.get("name") or "")
        ents.append(replace(Entity.make("map", name, page_title=_PAGE,
                                        filename=m.get("filename")), id=f"map:{mid}"))
        zid = _zone_of(name, known)
        if zid is None:
            unmatched.append(name)
            continue
        zone_of[mid] = zid
        edges.append(Edge.make(zid, "has_map", f"map:{mid}", _PAGE))
    for mid, zid in zone_of.items():
        m = catalog[mid]
        for row in m.get("points") or []:
            if not isinstance(row, list) or len(row) < 4 or not isinstance(row[1], str):
                continue
            for kind in ("npc", "mob"):
                pid = eid(kind, row[1])
                if known(pid):
                    edges.append(Edge.make(pid, "on_map", f"map:{mid}", _PAGE, y=row[2], x=row[3]))
        for dest in (m.get("connections") or {}):
            if dest in zone_of and zone_of[dest] != zid:
                edges.append(Edge.make(zid, "exit_to", zone_of[dest], _PAGE, source="atlas"))
    return ents, edges, unmatched
