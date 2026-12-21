"""Fishing: {{Fishing}} on fish pages and the raw tables of '<Zone>/Fishing' pages."""
from __future__ import annotations

import re

import mwparserfromhell as mwp

from jarvis.graph import wikitext as wt
from jarvis.graph.store import Edge, Entity, eid
from jarvis.knowledge.clean import Page

_SUFFIXES = ("/Fishing", " Fishing")


def _int(s: str) -> int | None:
    m = re.search(r"\d+", s or "")
    return int(m.group()) if m else None


def _template(page: Page, code) -> tuple[list[Entity], list[Edge]]:
    tpl = next((t for t in code.filter_templates(recursive=True) if wt.tname(t) == "fishing"), None)
    if tpl is None:
        return [], []
    iid = eid("item", page.title)
    rods_raw = re.split(r"May Break", wt.param(tpl, "rods"), flags=re.I)[0]
    fish = Entity.make("item", page.title, page_title=page.title, url=page.url, rank=page.rank,
                       skill_cap=_int(wt.param(tpl, "skill cap")),
                       bait=wt.links(wt.param(tpl, "bait")), rods=wt.links(rods_raw),
                       guild_npc=wt.plain(wt.param(tpl, "guild npc")))
    edges = []
    loc = wt.drop_post75(wt.param(tpl, "location"))
    for m in re.finditer(r"<li([^>]*)>(.*?)</li>", loc, re.S):
        cls = re.search(r'class="([^"]*)"', m.group(1))
        exp = "toau" if cls and "toau" in cls.group(1) else ""
        body = m.group(2)
        lt = next(iter(wt.templates(mwp.parse(body), "location")), None)
        if lt is not None:
            pos = wt.positional(lt)
            zone = pos[0] if pos else ""
            cell = next((c for c in pos[1:] if wt.GRID.fullmatch(c)), "")
        else:
            ls = wt.links(body)
            zone, cell = (ls[0] if ls else ""), ""
        if zone:
            edges.append(Edge.make(iid, "fished_in", eid("zone", zone), page.title,
                                   dst_name=zone, cell=cell, expansion=exp))
    for line in loc.split("\n"):
        ls = wt.links(line) if line.lstrip().startswith("*") else []
        if ls:
            edges.append(Edge.make(iid, "fished_in", eid("zone", ls[0]), page.title, dst_name=ls[0],
                                   recommended=("fishing/recommended" in line.lower()) or None))
    return [fish], edges


def _zone_table(page: Page) -> tuple[list[Entity], list[Edge]]:
    zone = next((page.title[: -len(s)] for s in _SUFFIXES if page.title.endswith(s)), "")
    if not zone:
        return [], []
    zid = eid("zone", zone)
    edges = []
    for block in re.findall(r"\{\|.*?\n\|\}", page.text_wiki, re.S):
        for cells in wt.table_rows(block):
            if len(cells) < 3:
                continue
            fish = wt.links(cells[0])
            cap = _int(wt.plain(cells[1]))
            if not fish or cap is None:
                continue
            edges.append(Edge.make(eid("item", fish[0]), "fished_in", zid, page.title,
                                   src_name=fish[0], dst_name=zone, cap=cap,
                                   water=wt.plain(cells[2])))
    return [], edges


def parse(page: Page, code=None) -> tuple[list[Entity], list[Edge]]:
    ents, edges = _template(page, code if code is not None else mwp.parse(page.text_wiki))
    e2, d2 = _zone_table(page)
    return ents + e2, edges + d2
