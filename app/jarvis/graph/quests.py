"""Quest pages ({{Quest Header}}) and key item pages ({{Infobox Key Item}})."""
from __future__ import annotations

import re

import mwparserfromhell as mwp

from jarvis.graph import wikitext as wt
from jarvis.graph.store import Edge, Entity, eid
from jarvis.knowledge.clean import Page

_KEYITEM = re.compile(r"\{\{\s*keyitem\s*\}\}\s*\[\[([^\]|]+)", re.I)
_LOC = re.compile(r"\{\{\s*location\s*\|\s*([^|}]+?)\s*\|(?:[^|}]*\|)*?\s*([A-P]-\d{1,2})\s*\}\}", re.I)
_TOOLTIP = re.compile(r"\{\{\s*location tooltip\s*\|[^}]*?area\s*=\s*([^|}]+?)\s*\|[^}]*?pos\s*=\s*([A-P]-\d{1,2})",
                      re.I | re.S)


# Entity.make's own arguments: an infobox param with one of these names must not reach it.
_RESERVED = {"kind", "name", "page_title", "url", "rank", "horizon"}


def _box(code, name: str):
    return next((t for t in code.filter_templates(recursive=True) if wt.tname(t) == name), None)


def _start(raw: str) -> tuple[str, str]:
    for rx in (_LOC, _TOOLTIP):
        m = rx.search(raw or "")
        if m:
            return m.group(1).strip(), m.group(2).upper()
    return "", ""


def _level(raw: str) -> int | None:
    m = re.search(r"level\s*(\d+)", wt.plain(raw), re.I)
    return int(m.group(1)) if m else None


def _requires(qid: str, quest: str, raw: str, page: Page) -> list[Edge]:
    keys = {k.strip() for k in _KEYITEM.findall(raw or "")}
    out = []
    for name in wt.links(raw):
        kind = "key_item" if name in keys else "item"
        out.append(Edge.make(qid, "requires", eid(kind, name), page.title, src_name=quest, dst_name=name))
    return out


def parse(page: Page, code=None) -> tuple[list[Entity], list[Edge]]:
    code = code if code is not None else mwp.parse(page.text_wiki)
    ki = _box(code, "infobox key item")
    if ki is not None:
        attrs = {str(p.name).strip().lower(): wt.plain(str(p.value)) for p in ki.params if p.showkey}
        return [Entity.make("key_item", page.title, page_title=page.title, url=page.url,
                            rank=page.rank, **{k: v for k, v in attrs.items() if v and k not in _RESERVED})], []
    box = _box(code, "quest header")
    if box is None:
        return [], []
    quest = page.title
    qid = eid("quest", quest)
    start_raw = wt.param(box, "start")
    starters = wt.links(start_raw)
    npc = starters[0] if starters else ""
    zone, cell = _start(wt.param(box, "start location") or start_raw)
    if not zone and len(starters) > 1:
        zone = starters[1]
    req = wt.param(box, "requirements")
    rep = wt.plain(wt.param(box, "repeatable")).lower()
    ent = Entity.make("quest", quest, page_title=page.title, url=page.url, rank=page.rank,
                      start_npc=npc, start_zone=zone, start_cell=cell,
                      fame=wt.plain(wt.param(box, "fame")), level_req=_level(req),
                      requirements=wt.plain(req)[:300], rewards=wt.plain(wt.param(box, "rewards")),
                      title=wt.plain(wt.param(box, "title")),
                      repeatable=(rep.startswith("yes") if rep else None))
    edges: list[Edge] = []
    if npc:
        edges.append(Edge.make(qid, "starts_at", eid("npc", npc), page.title, src_name=quest,
                               dst_name=npc, zone=zone, cell=cell))
    edges += _requires(qid, quest, wt.param(box, "items needed"), page)
    edges += [d for d in _requires(qid, quest, req, page) if d.dst.startswith("key_item:")]
    for prev in wt.links(wt.param(box, "previous")):
        edges.append(Edge.make(qid, "requires", eid("quest", prev), page.title, src_name=quest, dst_name=prev))
    for item in wt.links(wt.param(box, "rewards")):
        edges.append(Edge.make(eid("item", item), "reward_of", qid, page.title, src_name=item, dst_name=quest))
    return [ent], edges
