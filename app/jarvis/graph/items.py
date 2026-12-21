"""Item pages ({{Item Statistics}}) -> item entity, recipes, merchants, drops, uses."""
from __future__ import annotations

import re
from dataclasses import replace

import mwparserfromhell as mwp

from jarvis.graph import wikitext as wt
from jarvis.graph.store import Edge, Entity, eid, freeze_attrs
from jarvis.knowledge.clean import Page

_HEADING = re.compile(r"^(=+)\s*(.*?)\s*\1\s*$", re.M)
_INT = re.compile(r"-?\d+")
_JOB = re.compile(r"^[A-Z]{3}$")
_PRICE_TPL = re.compile(r"\{\{\s*Price\s*\|([^}]*)\}\}", re.I)
_QUEST_KEY = re.compile(r"^quest(?: \d+)?$")
_HQ_KEY = re.compile(r"^hq(?: \d+)? result$")
_ING_KEY = re.compile(r"^ingredient(?: (\d+))?$")


def _int(s: str) -> int | None:
    m = _INT.search(s or "")
    return int(m.group()) if m else None


def _sections(text: str) -> list[tuple[str, str]]:
    """(heading, body) pairs; the text before the first heading has heading ''."""
    out, last, head = [], 0, ""
    for m in _HEADING.finditer(text):
        out.append((head, text[last:m.start()]))
        head, last = wt.plain(m.group(2)).lower(), m.end()
    out.append((head, text[last:]))
    return out


def _stats(raw: str) -> str:
    parts = []
    for t in wt.templates(mwp.parse(raw), "stat"):
        pos = wt.positional(t)
        if pos:
            parts.append(" ".join([pos[0].upper() if len(pos[0]) <= 3 else pos[0]] + pos[1:]))
    return ", ".join(parts)


def _item_entity(page: Page, tpl, code) -> Entity:
    tags = wt.param(tpl, "tags")
    tag_names = {wt.tname(t) for t in mwp.parse(tags).filter_templates()}
    jobs = [j.upper() for j in wt.links(wt.drop_post75(wt.param(tpl, "jobs")))
            if _JOB.match(j.upper())]
    ah = next(iter(wt.templates(code, "ah")), None)
    return Entity.make(
        "item", page.title, page_title=page.title, url=page.url, rank=page.rank,
        type=wt.param(tpl, "type"), slot=wt.param(tpl, "slot"),
        weapon_type=wt.param(tpl, "weapon type"), damage=_int(wt.param(tpl, "damage")),
        delay=_int(wt.param(tpl, "delay")), level=_int(wt.param(tpl, "level")), jobs=jobs,
        rare="rare" in tag_names or None, ex=bool(tag_names & {"ex", "exclusive"}) or None,
        stackable=wt.param(tpl, "stackable"), set=wt.plain(wt.param(tpl, "set")),
        stats=_stats(wt.param(tpl, "stats")),
        crafted_only=any(wt.tname(t) == "crafted only" for t in code.filter_templates()) or None,
        auction_category=" > ".join(wt.positional(ah)) if ah is not None else None)


def _recipe(tpl, page: Page) -> tuple[Entity, list[Edge]] | None:
    result = wt.plain(wt.param(tpl, "result"))
    craft = wt.plain(wt.param(tpl, "craft"))
    cap = _int(wt.param(tpl, "cap"))
    if not result or not craft:
        return None
    subs, n = [], 1
    while True:
        key = "subcraft" if n == 1 else f"subcraft {n}"
        name = wt.plain(wt.param(tpl, key))
        if not name:
            break
        subs.append({"craft": name, "cap": _int(wt.param(tpl, key + " cap"))})
        n += 1
    hq = [wt.plain(str(p.value)) for p in tpl.params
          if p.showkey and _HQ_KEY.match(str(p.name).strip().lower())]
    rid = eid("recipe", f"{result}|{craft}|{cap}")
    rec = Entity.make("recipe", f"{result}|{craft}|{cap}", page_title=page.title, rank=page.rank,
                      result=result, craft=craft, cap=cap, crystal=wt.plain(wt.param(tpl, "crystal")),
                      hq=[h for h in hq if h], subcrafts=subs)
    edges = []
    for p in tpl.params:
        m = _ING_KEY.match(str(p.name).strip().lower()) if p.showkey else None
        if not m:
            continue
        ing = wt.plain(str(p.value))
        if not ing:
            continue
        qkey = "ingredient quantity" if not m.group(1) else f"ingredient {m.group(1)} quantity"
        edges.append(Edge.make(rid, "uses", eid("item", ing), page.title, dst_name=ing,
                               quantity=_int(wt.param(tpl, qkey)) or 1))
    return rec, edges


def _price(header: str) -> str:
    m = re.search(r"Price:'*\s*(.*)", header)
    if not m:
        return ""
    raw = _PRICE_TPL.sub(lambda t: " - ".join(x.strip() for x in t.group(1).split("|")) + " gil",
                         m.group(1))
    return wt.plain(raw)


def _merchants(page: Page, item: str) -> list[Edge]:
    edges = []
    for block in re.findall(r'\{\|[^\n]*class="npc-table.*?\n\|\}', page.text_wiki, re.S):
        header = next((ln for ln in block.split("\n") if "Price:" in ln), "")
        price = _price(header)
        for cls, cells in wt.table_rows(block, with_class=True):
            if len(cells) < 2:
                continue
            loc = next(iter(wt.templates(mwp.parse(cells[1]), "location")), None)
            if loc is None:
                continue
            pos = wt.positional(loc)
            zone = pos[0] if pos else ""
            cell = next((c for c in pos[1:] if wt.GRID.fullmatch(c)), "")
            merch = next(iter(wt.templates(mwp.parse(cells[2]), "merchant")), None) \
                if len(cells) > 2 else None
            kind = (wt.positional(merch) or [""])[0] if merch is not None else ""
            exp = cls if cls in ("toau", "wotg", "soa", "rov", "cop", "rotz") else ""
            for npc in wt.links(cells[0]):
                edges.append(Edge.make(item, "sold_by", eid("npc", npc), page.title, dst_name=npc,
                                       zone=zone, cell=cell, price=price, merchant=kind,
                                       expansion=exp))
    return edges


def _dropped_by(page: Page, item: str) -> list[Edge]:
    edges = []
    for block in re.findall(r'\{\|[^\n]*class="[^"]*droppedby.*?\n\|\}', page.text_wiki, re.S):
        for cells in wt.table_rows(block):
            if len(cells) < 3:
                continue
            mobs, zones = wt.links(cells[0]), wt.links(cells[2])
            if not mobs:
                continue
            for mob in mobs:
                edges.append(Edge.make(item, "dropped_by", eid("mob", mob), page.title,
                                       dst_name=mob, level=wt.plain(cells[1]),
                                       zone=zones[0] if zones else ""))
    return edges


def _resale(code) -> str:
    """{{Used In|resale price={{Resale Price|700|717}}}} -> '700-717' ('26' for one value)."""
    for tpl in wt.templates(code, "resale price"):
        if wt.tname(tpl) == "resale price":
            vals = [v for v in wt.positional(tpl) if v]
            return "-".join(vals[:2])
    return ""


def parse(page: Page, code=None) -> tuple[list[Entity], list[Edge]]:
    code = code if code is not None else mwp.parse(page.text_wiki)
    stats = next((t for t in code.filter_templates(recursive=True)
                  if wt.tname(t) == "item statistics"), None)
    if stats is None:
        return [], []
    item = _item_entity(page, stats, code)
    resale = _resale(code)
    if resale:
        item = replace(item, attrs=freeze_attrs({**item.attrs_dict(), "resale_price": resale}))
    iid = item.id
    ents: list[Entity] = [item]
    edges: list[Edge] = []
    level = item.attr("level")
    for job in item.attr("jobs") or []:
        edges.append(Edge.make(iid, "equippable_by", eid("job", job), page.title, dst_name=job,
                               level=level))
    for head, body in _sections(page.text_wiki):
        sec = mwp.parse(body)
        if head.startswith("synthesis recipe"):
            for tpl in wt.templates(sec, "synthesis recipe"):
                if wt.tname(tpl) != "synthesis recipe":
                    continue
                got = _recipe(tpl, page)
                if got and eid("item", got[0].attr("result")) == iid:
                    ents.append(got[0])
                    edges.append(Edge.make(iid, "crafted_by", got[0].id, page.title))
                    edges += got[1]
        elif head.startswith("desynthesis recipe"):
            for tpl in wt.templates(sec, "synthesis recipe"):
                result = wt.plain(wt.param(tpl, "result"))
                if result:
                    edges.append(Edge.make(eid("item", result), "desynth_from", iid, page.title,
                                           src_name=result, craft=wt.plain(wt.param(tpl, "craft")),
                                           cap=_int(wt.param(tpl, "cap"))))
        elif head.startswith("used in recipe"):
            for tpl in wt.templates(sec, "rl"):
                pos = wt.positional(tpl)
                if wt.tname(tpl) == "rl" and len(pos) >= 2:
                    name = f"{pos[0]}|{pos[1]}|{_int(pos[2]) if len(pos) > 2 else None}"
                    edges.append(Edge.make(iid, "used_in", eid("recipe", name), page.title,
                                           dst_name=name))
        elif head.startswith("obtained from desynthesis"):
            for tpl in wt.templates(sec, "rl"):
                pos = wt.positional(tpl)
                if wt.tname(tpl) == "rl" and pos:
                    edges.append(Edge.make(iid, "desynth_from", eid("item", pos[0]), page.title,
                                           dst_name=pos[0]))
    for tpl in wt.templates(code, "used in"):
        if wt.tname(tpl) != "used in":
            continue
        for p in tpl.params:
            if p.showkey and _QUEST_KEY.match(str(p.name).strip().lower()):
                q = wt.plain(str(p.value))
                if q:
                    edges.append(Edge.make(iid, "used_in", eid("quest", q), page.title, dst_name=q))
    edges += _merchants(page, iid)
    edges += _dropped_by(page, iid)
    return ents, edges
