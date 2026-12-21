"""Facts read from the graph into small dataclasses: where an item comes from, where a fish
bites, how dangerous a zone is, and a short card per entity. Pure reads, no wording."""
from __future__ import annotations

import json

from dataclasses import dataclass, field

from jarvis.graph.store import eid

KINDS = ("merchant", "auction", "fishing", "craft", "drop", "quest", "desynth")


@dataclass(frozen=True)
class Source:
    kind: str
    where: str = ""
    cell: str = ""
    detail: str = ""
    level: int | None = None
    rate: float | None = None
    price: str | None = None  # as written on the page ("486 - 573 gil")
    page: str = ""
    horizon: str = "inconnu"
    recommended: bool = False


@dataclass(frozen=True)
class ZoneDanger:
    zone: str
    level_min: int | None
    level_max: int | None
    aggressive_max: int | None
    nms: list = field(default_factory=list)
    horizon: str = "inconnu"


def _zone_name(g, zone: str) -> tuple[str, str]:
    z = g.get(eid("zone", zone)) if zone else None
    return (z.name, z.horizon) if z else (zone, "inconnu")


def fishing_spots(g, item_id: str) -> list[Source]:
    item = g.get(item_id)
    cap = item.attr("skill_cap") if item else None
    spots: dict[str, Source] = {}
    for d in g.out(item_id, "fished_in"):
        name, horizon = _zone_name(g, d.attr("dst_name") or g._name(d.dst))
        old = spots.get(d.dst)
        water = d.attr("water") or ""
        level = d.attr("cap") if d.attr("cap") is not None else cap
        if old is None:
            spots[d.dst] = Source("fishing", name, d.attr("cell") or "", water, level, None, None,
                                  d.page_title, horizon, bool(d.attr("recommended")))
        else:
            detail = ", ".join(x for x in (old.detail, water) if x and x not in old.detail)
            spots[d.dst] = Source("fishing", name, old.cell or d.attr("cell") or "", detail or old.detail,
                                  old.level if old.level is not None else level, None, None,
                                  old.page or d.page_title, horizon,
                                  old.recommended or bool(d.attr("recommended")))
    return list(spots.values())


def _drop_rates(g, item_id: str) -> dict[tuple[str, str], float]:
    return {(d.src, d.attr("zone") or ""): d.attr("rate") for d in g.inc(item_id, "drops")
            if d.attr("rate") is not None}


def sources_of(g, item_id: str) -> list[Source]:
    item = g.get(item_id)
    out: list[Source] = []
    for d in g.out(item_id, "sold_by"):
        zone, h = _zone_name(g, d.attr("zone") or "")
        out.append(Source("merchant", zone, d.attr("cell") or "", g._name(d.dst), None, None,
                          d.attr("price"), d.page_title, h))
    cat = (item.attr("auction_category") or "") if item else ""
    if cat and "undeliverable" not in cat.lower() and not (item.attr("ex")):
        out.append(Source("auction", "", "", cat, None, None, None, item.page_title, "oui"))
    out += fishing_spots(g, item_id)
    for d in g.out(item_id, "crafted_by"):
        r = g.get(d.dst)
        craft = (r.attr("craft") if r else "") or ""
        cap = r.attr("cap") if r else None
        out.append(Source("craft", "", "", craft, cap, None, None, d.page_title, "oui"))
    rates = _drop_rates(g, item_id)
    seen: set[tuple[str, str]] = set()
    drops = [(d.dst, d.attr("zone") or "", d.attr("level"), d.page_title) for d in g.out(item_id, "dropped_by")]
    drops += [(d.src, d.attr("zone") or "", None, d.page_title) for d in g.inc(item_id, "drops")]
    for mob, zone, level, page in drops:
        if (mob, zone) in seen:
            continue
        seen.add((mob, zone))
        zname, h = _zone_name(g, zone)
        lvl = level
        if lvl is None:
            loc = next((e for e in g.out(mob, "located_in") if e.dst == eid("zone", zone)), None)
            lvl = loc.attr("level_max") if loc else None
        if isinstance(lvl, str):
            nums = [int(x) for x in lvl.replace("-", " ").split() if x.isdigit()]
            lvl = max(nums) if nums else None
        out.append(Source("drop", zname, "", g._name(mob), lvl, rates.get((mob, zone)), None, page, h))
    for d in g.out(item_id, "reward_of"):
        q = g.get(d.dst)
        out.append(Source("quest", (q.attr("start_zone") if q else "") or "", (q.attr("start_cell") if q else "") or "",
                          g._name(d.dst), q.attr("level_req") if q else None, None, None, d.page_title,
                          _zone_name(g, q.attr("start_zone") or "")[1] if q else "inconnu"))
    for d in g.out(item_id, "desynth_from"):
        out.append(Source("desynth", "", "", g._name(d.dst), d.attr("cap"), None, None, d.page_title, "oui"))
    return out


def zone_danger(g, zone_id: str) -> ZoneDanger:
    z = g.get(zone_id)
    name = z.name if z else zone_id.split(":", 1)[1]
    lo = hi = agg = None
    nms: list[str] = []
    for d in g.inc(zone_id, "located_in"):
        if not d.src.startswith("mob:") or d.page_title != name:
            continue
        mob = g._name(d.src)
        if d.attr("nm") or d.attr("special"):
            nms.append(mob)
            continue
        if not d.attr("regular") or d.attr("fished_up"):
            continue
        a, b = d.attr("level_min"), d.attr("level_max")
        if a is not None:
            lo = a if lo is None else min(lo, a)
        if b is not None:
            hi = b if hi is None else max(hi, b)
            if d.attr("aggressive"):
                agg = b if agg is None else max(agg, b)
    return ZoneDanger(name, lo, hi, agg, sorted(set(nms)), z.horizon if z else "inconnu")


def card(g, entity_id: str) -> dict:
    e = g.get(entity_id)
    if e is None:
        return {}
    c = {"kind": e.kind, "name": e.name, "page": e.page_title, "url": e.url, "horizon": e.horizon,
         "horizon_changes": e.attr("horizon_changes")}
    if e.kind == "item":
        for k in ("type", "level", "jobs", "rare", "ex", "skill_cap", "bait", "rods", "resale_price",
                  "damage", "delay", "slot"):
            c[k] = e.attr(k)
    elif e.kind == "mob":
        c["family"] = e.attr("family")
        c["zones"] = [(g._name(d.dst), d.attr("level"), bool(d.attr("aggressive")))
                      for d in g.out(entity_id, "located_in")]
        c["drops"] = [(g._name(d.dst), d.attr("rate")) for d in g.out(entity_id, "drops")]
    elif e.kind == "npc":
        loc = g.out(entity_id, "located_in")
        c["zone"] = g._name(loc[0].dst) if loc else ""
        c["cell"] = loc[0].attr("cell") if loc else ""
    elif e.kind == "quest":
        for k in ("start_npc", "start_zone", "start_cell", "level_req", "requirements", "rewards"):
            c[k] = e.attr(k)
    elif e.kind == "zone":
        d = zone_danger(g, entity_id)
        c["level_min"], c["level_max"], c["nms"] = d.level_min, d.level_max, d.nms
        c["connections"] = sorted({g._name(x.dst) for x in g.out(entity_id, "exit_to")})
        for k in ("type", "region", "expansion"):
            c[k] = e.attr(k)
    return c


def equippable(g, job: str, level: int, slot: str | None = None, weapon_type: str | None = None,
               limit: int = 8) -> list[dict]:
    """Items `job` can wear at `level`, best first: highest level, then damage per delay (weapons).
    slot / weapon_type: case-insensitive filters ("main", "sword")."""
    job = (job or "").upper()
    rows = g._q("SELECT name, page_title, attrs FROM entity WHERE kind='item' AND attrs LIKE ?",
                f'%"{job}"%')
    out = []
    for name, page, raw in rows:
        a = json.loads(raw or "{}")
        lv = a.get("level")
        if job not in (a.get("jobs") or []) or not isinstance(lv, int) or lv > level:
            continue
        if slot and slot.lower() not in str(a.get("slot") or "").lower():
            continue
        if weapon_type and weapon_type.lower() not in str(a.get("weapon_type") or "").lower():
            continue
        dmg, dly = a.get("damage"), a.get("delay")
        out.append({"name": name, "level": lv, "slot": a.get("slot") or "", "type": a.get("weapon_type") or a.get("type") or "",
                    "damage": dmg, "delay": dly, "page": page or name,
                    "_dps": dmg / dly if isinstance(dmg, int) and isinstance(dly, int) and dly else 0.0})
    out.sort(key=lambda x: (-x["level"], -x["_dps"], x["name"]))
    for x in out:
        del x["_dps"]
    return out[:limit]


def fish_above(g, skill: int, span: int = 10) -> list:
    """Fish whose skill cap is just above `skill` (skill-ups come from fish a little harder
    than you): [(item entity, cap)], easiest first."""
    rows = g._q("SELECT id FROM entity WHERE kind='item' AND attrs LIKE '%skill_cap%'")
    got = []
    for (id_,) in rows:
        e = g.get(id_)
        cap = e.attr("skill_cap") if e else None
        if isinstance(cap, int) and skill < cap <= skill + span and g.out(id_, "fished_in"):
            got.append((e, cap))
    return sorted(got, key=lambda x: (x[1], x[0].name))
