"""Zone pages: infobox, connections, mobs, NPCs, quests and missions listed there."""
from __future__ import annotations

import re

import mwparserfromhell as mwp

from jarvis.graph import wikitext as wt
from jarvis.graph.store import Edge, Entity, eid
from jarvis.knowledge.clean import Page

_LINE_KINDS = ("tablemobline", "tablenpcline", "tablequestline", "tablemissionline")


def levels(raw: str) -> tuple[int | None, int | None]:
    nums = [int(n) for n in re.findall(r"\d+", raw or "")]
    if not nums:
        return None, None
    return min(nums), max(nums)


def _name(raw: str) -> str:
    ls = wt.links(raw)
    return ls[0] if ls else wt.plain(raw)


def _starter(raw: str) -> str:
    s = _name(raw)
    return "" if not s or set(s) <= {"-", " "} else s


def _connections(zone: str, zid: str, raw: str, page: Page) -> list[Edge]:
    edges = []
    for line in wt.strip_comments(raw).split("\n"):
        line = line.strip()
        if not line.startswith("*"):
            continue
        ls = wt.links(line)
        if not ls:
            continue
        other = ls[0]
        oid = eid("zone", other)
        cells = wt.grid_refs(line)
        if "exit only" in line.lower():
            edges.append(Edge.make(oid, "exit_to", zid, page.title, src_name=other,
                                   cells=cells, exit_only=True))
        else:
            edges.append(Edge.make(zid, "exit_to", oid, page.title, dst_name=other, cells=cells))
            edges.append(Edge.make(oid, "exit_to", zid, page.title, confidence="derived",
                                   src_name=other))
    return edges


def parse(page: Page, code=None) -> tuple[list[Entity], list[Edge]]:
    code = code if code is not None else mwp.parse(page.text_wiki)
    infobox = next((t for t in code.filter_templates(recursive=True)
                    if wt.tname(t) == "zone infobox"), None)
    lines = [t for t in code.filter_templates(recursive=True)
             if wt.tname(t).startswith(_LINE_KINDS)]
    if infobox is None and not lines:
        return [], []
    zone = page.title
    zid = eid("zone", zone)
    ents: list[Entity] = []
    edges: list[Edge] = []
    if infobox is not None:
        ents.append(Entity.make(
            "zone", zone, page_title=page.title, url=page.url, rank=page.rank,
            expansion=wt.plain(wt.param(infobox, "expansion")),
            region=wt.plain(wt.param(infobox, "region")), type=wt.plain(wt.param(infobox, "type")),
            requirements=_none(wt.plain(wt.param(infobox, "requirements"))),
            restrictions=_none(wt.plain(wt.param(infobox, "restrictions")))))
        edges += _connections(zone, zid, wt.param(infobox, "connections"), page)
    for t in lines:
        n = wt.tname(t)
        if n.startswith("tablemobline"):
            mob = _name(wt.param(t, "name"))
            if not mob:
                continue
            mid = eid("mob", mob)
            ents.append(Entity.make("mob", mob, family=wt.plain(wt.param(t, "family"))))
            raw = wt.plain(wt.param(t, "lvl"))
            lo, hi = levels(raw)
            edges.append(Edge.make(mid, "located_in", zid, page.title, src_name=mob,
                                   dst_name=zone, level=raw, level_min=lo, level_max=hi,
                                   nm=n.endswith("-nm") or None,
                                   special=n.endswith("-special") or None,
                                   spawns=wt.plain(wt.param(t, "numspawns")),
                                   notes=wt.plain(wt.param(t, "note")),
                                   aggressive=wt.aggro(wt.param(t, "note")),
                                   regular=n.endswith("-regular"),
                                   fished_up="fished up" in wt.plain(wt.param(t, "spawn")).lower() or None))
            for rel, key in (("drops", "drop"), ("steal", "steal")):
                for item in wt.links(wt.param(t, key)):
                    edges.append(Edge.make(mid, rel, eid("item", item), page.title,
                                           src_name=mob, dst_name=item, zone=zone))
        elif n == "tablenpcline":
            npc = _name(wt.param(t, "name"))
            if npc:
                cells = wt.grid_refs(wt.param(t, "coordinates"))
                edges.append(Edge.make(eid("npc", npc), "located_in", zid, page.title,
                                       src_name=npc, dst_name=zone,
                                       cell=cells[0] if cells else "",
                                       npc_type=wt.plain(wt.param(t, "type"))))
        elif n in ("tablequestline", "tablemissionline"):
            kind = "quest" if n == "tablequestline" else "mission"
            name = wt.plain(wt.param(t, "name").split("|")[0])
            if not name:
                continue
            extra = ({"quest_type": wt.plain(wt.param(t, "type"))} if kind == "quest"
                     else {"nation": wt.plain(wt.param(t, "nation"))})
            ents.append(Entity.make(kind, name, **extra))
            starter = _starter(wt.param(t, "starter"))
            if starter:
                cells = wt.grid_refs(wt.param(t, "coordinates"))
                edges.append(Edge.make(eid(kind, name), "starts_at", eid("npc", starter),
                                       page.title, src_name=name, dst_name=starter,
                                       zone=_name(wt.param(t, "zone")),
                                       cell=cells[0] if cells else ""))
    return ents, edges


def _none(s: str) -> str:
    return "" if s.strip().lower() in ("none", "") else s
