"""Mob pages: {{Infobox Monster}} and the page's own 'droppedby' table (zone, level, drops with
the Horizon drop rate, aggro flags)."""
from __future__ import annotations

import re

import mwparserfromhell as mwp

from jarvis.graph import wikitext as wt
from jarvis.graph.store import Edge, Entity, eid
from jarvis.graph.zones import levels
from jarvis.knowledge.clean import Page


def parse(page: Page, code=None) -> tuple[list[Entity], list[Edge]]:
    code = code if code is not None else mwp.parse(page.text_wiki)
    box = next((t for t in code.filter_templates(recursive=True)
                if wt.tname(t) == "infobox monster"), None)
    if box is None:
        return [], []
    mob = page.title
    mid = eid("mob", mob)
    weak = [wt.plain(str(t.params[0].value)) for t in wt.templates(mwp.parse(wt.param(box, "weaknesses")), "element")
            if t.params]
    ent = Entity.make("mob", mob, page_title=page.title, url=page.url, rank=page.rank,
                      family=wt.plain(wt.param(box, "family")), job=wt.plain(wt.param(box, "job")),
                      crystal=wt.plain(wt.param(box, "crystal")), weaknesses=weak)
    edges: list[Edge] = []
    text = wt.drop_post75(page.text_wiki)
    for block in re.findall(r'\{\|[^\n]*class="[^"]*droppedby.*?\n\|\}', text, re.S):
        for cells in wt.table_rows(block):
            if len(cells) < 6:
                continue
            zones = wt.links(cells[0])
            if not zones:
                continue
            zone = zones[0]
            zid = eid("zone", zone)
            lo, hi = levels(wt.plain(cells[1]))
            edges.append(Edge.make(mid, "located_in", zid, page.title, src_name=mob, dst_name=zone,
                                   level=wt.plain(cells[1]), level_min=lo, level_max=hi,
                                   aggressive=wt.aggro(cells[5]), spawns=wt.plain(cells[4]),
                                   source="mob_page"))
            for line in re.split(r"\n|<br\s*/?>", cells[2]):
                for item in wt.links(line):
                    edges.append(Edge.make(mid, "drops", eid("item", item), page.title,
                                           src_name=mob, dst_name=item, zone=zone,
                                           rate=wt.drop_rate(line)))
            for item in wt.links(cells[3]):
                edges.append(Edge.make(mid, "steal", eid("item", item), page.title,
                                       src_name=mob, dst_name=item, zone=zone))
    return [ent], edges
