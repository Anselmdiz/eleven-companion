"""Questions answered from the knowledge graph, without the LLM: understand the question
(intent + entity, follow-ups included), rank the facts for the character, add the checks and
compose the spoken sentences. Anything not understood returns None: the wiki path answers."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from rapidfuzz import fuzz

from jarvis.graph import facts, names
from jarvis.graph.facts import Source
from jarvis.graph.store import eid, norm

INTENTS = ("list_places", "fish_where", "route", "obtain", "danger", "about")
KINDS = {
    "fish_where": ("item",),
    "obtain": ("item", "key_item"),
    "list_places": ("item", "mob", "npc"),
    "danger": ("zone",),
    # regular mobs too (see _regular_mob); quests, NMs, NPCs: their lore and walkthrough are wiki text
    "about": ("item", "zone", "mob"),
}
FOLLOW = ("list_places", "fish_where", "obtain")
AMBIGUOUS_GAP = 3
ABOUT_CUTOFF = 85

_TRIGGERS = {
    "list_places": re.compile(
        r"\b(tous les|toutes les|every|all the|all)\s+(endroits|places|zones|spots|lieux)\b"
        r"|\bou d'autre\b|\bwhere else\b"),
    "fish_where": re.compile(r"\b(pech\w*|fish|catch)\b"),
    "obtain": re.compile(
        r"\bou\b.{0,30}\b(trouver|obtenir|acheter|avoir|recuperer)\b"
        r"|\bcomment\b.{0,15}\b(avoir|obtenir|trouver|recuperer)\b"
        r"|\bwhere\b.{0,20}\b(get|find|buy|obtain)\b|\bhow\b.{0,15}\b(get|obtain)\b"),
    "danger": re.compile(r"dangereu|\bdanger|\bsafe\b|\baggro"),
    "about": re.compile(r"\bparle[- ]moi d\w*|\bc'est quoi\b|\btell me about\b|\bwhat is\b|\bwhat's\b"),
}
# "où se trouve X" / "where is X": the answer depends on what X is (see _where)
_WHERE = re.compile(r"\bou (?:est|sont|se trouv\w*|trouv\w*|je peux|peut[- ]on|on peut|puis[- ]je|"
                    r"vit|vivent|spawn\w*|aller)\b|\bwhere (?:is|are|can|do|does|to)\b")
_ROUTE = (
    re.compile(r"comment (?:aller|me rendre|on va|je vais) (?:de|depuis|du) (.+?) (?:a|jusqu'a|vers) (.+?)\s*\??$"),
    re.compile(r"how (?:do i|can i|to) (?:get|go|travel) from (.+?) to (.+?)\s*\??$"),
)
_ARTICLES = re.compile(r"\b(le|la|les|l|un|une|des|du|de|d|the|a|an)\b|[?!.,'’]")


@dataclass(frozen=True)
class Asked:
    intent: str
    entity_id: str
    entity_name: str
    kind: str
    zone_from: str = ""
    zone_to: str = ""


def _ids_named(g, title: str) -> list[str]:
    exact, _ = names._pool(g)
    return list(exact.get(" ".join(names.words(title)), ()))


def _candidates(g, q: str, titles: list[str], fuzzy: bool = True) -> list[tuple[str, int]] | None:
    """(id, score) the question names: titles the index found first, then the misheard-name
    matcher. None when two close fuzzy candidates disagree (the wiki path decides)."""
    hits = [(i, 100) for t in titles for i in _ids_named(g, t)]
    if hits or not fuzzy:
        return hits
    found = names.match(q, g)
    if len(found) > 1 and found[0][1] < 100 and found[0][1] - found[1][1] <= AMBIGUOUS_GAP:
        return None
    return found


def _bare(q: str, titles: list[str]) -> bool:
    """A follow-up that names nothing at all ("liste-moi tous les endroits", "where else?"):
    no index title and no word left once question words are removed."""
    return not titles and not names.words(q)


def _pick(g, cands: list[tuple[str, int]], kinds) -> str | None:
    for i, _s in cands:
        if kinds is None or i.split(":", 1)[0] in kinds:
            return i
    return None


def _zone(g, text: str) -> str:
    for i, _s in names.match(text, g):
        if i.startswith("zone:"):
            return g._name(i)
    return ""


def _regular_mob(g, eid_: str) -> bool:
    """A zone's regular monster (level, place, drops); an NM's strategy is wiki text."""
    locs = g.out(eid_, "located_in")
    return any(d.attr("regular") for d in locs) and not any(d.attr("nm") or d.attr("special")
                                                             for d in locs)


def _about_ok(qn: str, name: str) -> bool:
    rest = _TRIGGERS["about"].sub(" ", qn)
    rest = re.sub(r"\s+", " ", _ARTICLES.sub(" ", rest)).strip()
    return fuzz.ratio(rest, norm(name)) >= ABOUT_CUTOFF


def understand(q: str, lang: str, g, titles: list[str], prev_name: str | None,
               fuzzy: bool = True) -> Asked | None:
    """fuzzy=False (a swap "et pour la Crayfish ?"): only the exact new name counts."""
    qn = norm(q).replace("’", "'")
    for rx in _ROUTE:
        m = rx.search(qn)
        if m:
            a, b = _zone(g, m.group(1)), _zone(g, m.group(2))
            if a and b:
                return Asked("route", "zone:" + norm(b), b, "zone", a, b)
            return None
    cands = _candidates(g, q, titles, fuzzy)
    if cands is None:
        return None
    bare = _bare(q, titles)
    for intent in ("list_places", "fish_where", "obtain", "danger", "about"):
        if not _TRIGGERS[intent].search(qn):
            continue
        kinds = KINDS[intent]
        eid_ = _pick(g, cands, kinds)
        if eid_ is None and bare and prev_name and intent in FOLLOW:
            eid_ = _pick(g, [(i, 100) for i in _ids_named(g, prev_name)], kinds)
        if eid_ is None:
            continue
        if intent == "fish_where" and not g.out(eid_, "fished_in"):
            continue
        name = g._name(eid_)
        if intent == "about" and not _about_ok(qn, name):
            continue
        if intent == "about" and eid_.startswith("mob:") and not _regular_mob(g, eid_):
            continue
        return Asked(intent, eid_, name, eid_.split(":", 1)[0])
    if _WHERE.search(qn) or _only_a_name(g, q, cands):
        return _where(g, cands, bare, prev_name)
    return None


def asked_for(g, intent: str, eid_: str) -> Asked | None:
    """The same checks as understand() for an intent chosen elsewhere (the AI's translation):
    the entity kind fits the intent, a fish has spots, an "about" monster is a regular one."""
    kind = eid_.split(":", 1)[0]
    if intent not in KINDS or kind not in KINDS[intent] or g.get(eid_) is None:
        return None
    if intent == "fish_where" and not g.out(eid_, "fished_in"):
        return None
    if intent == "about" and kind == "mob" and not _regular_mob(g, eid_):
        return None
    return Asked(intent, eid_, g._name(eid_), kind)


def _only_a_name(g, q: str, cands) -> bool:
    """"Moat Carp" said alone (or "et la Moat Carp ?"): where to find it."""
    if not cands:
        return False
    raw = re.findall(r"[^\W_]+", re.sub(r"\b(l|d)'", " ", norm(q).replace("’", "'")).replace("'", ""))
    said = [w for w in raw if w not in _NAME_ALONE_OK]
    return any(said == names.words(g._name(i)) for i, _s in cands)


# the only words allowed around a name said alone ("et la Moat Carp ?"); a question word
# ("how do I get to X") makes it a real question for the other paths
_NAME_ALONE_OK = {"et", "and", "alors", "so", "la", "le", "les", "l", "des", "du", "un", "une", "the",
                  "a", "an", "some"}


def _where(g, cands, bare: bool, prev_name: str | None) -> Asked | None:
    """A fish: its spots; an item: how to get it; a regular mob, an NPC, a zone: where it is."""
    eid_ = _pick(g, cands, ("item", "mob", "npc", "zone"))
    if eid_ is None and bare and prev_name:
        eid_ = _pick(g, [(i, 100) for i in _ids_named(g, prev_name)], ("item", "mob", "npc", "zone"))
    if eid_ is None:
        return None
    kind = eid_.split(":", 1)[0]
    if kind == "mob" and not _regular_mob(g, eid_):
        return None
    intent = ("fish_where" if kind == "item" and g.out(eid_, "fished_in") else
              "obtain" if kind == "item" else "about")
    return Asked(intent, eid_, g._name(eid_), kind)


# ---- ranking and checks for the character ------------------------------------------------


KIND_ORDER = {k: n for n, k in enumerate(("merchant", "auction", "fishing", "craft", "drop", "quest", "desynth"))}
UNKNOWN_LEVEL_SAFE = 20
DANGER_MARGIN = 5


@dataclass(frozen=True)
class Player:
    level: int | None = None
    job: str | None = None
    jobs: dict = field(default_factory=dict)
    crafts: dict = field(default_factory=dict)
    gil: int | None = None


@dataclass(frozen=True)
class Warning:
    blocking: bool
    key: str
    values: dict = field(default_factory=dict)


def danger_tier(g, zone: str, level: int | None) -> int:
    """0 safe, 1 unknown or close to the player's level, 2 dangerous (aggressive mobs more
    than DANGER_MARGIN levels above the player)."""
    if not zone:
        return 0
    d = facts.zone_danger(g, eid("zone", zone))
    if d.level_max is None:
        return 1
    agg = d.aggressive_max
    if agg is None:
        return 0
    if level is None:
        return 0 if agg <= UNKNOWN_LEVEL_SAFE else 1
    if agg <= level:
        return 0
    return 1 if agg <= level + DANGER_MARGIN else 2


def unconfirmed_zones(g, zones) -> set[str]:
    """Only flag zones the graph knows about. Missing coverage leaves wiki results intact."""
    return {name for name in zones if (zone := g.get(eid("zone", name))) and zone.horizon != "oui"}


def rank_sources(g, sources: list[Source], player: Player) -> list[Source]:
    """Dangerous last, then unknown-on-Horizon after open, then danger tier, kind, ★, name."""
    tiers = {s.where: danger_tier(g, s.where, player.level) for s in sources}

    def key(s: Source):
        t = tiers[s.where]
        return (t == 2, s.horizon != "oui", t, KIND_ORDER.get(s.kind, 9), not s.recommended, s.where)
    return sorted(sources, key=key)


def _gil(price) -> int | None:
    m = re.search(r"\d[\d,]*", str(price or ""))
    return int(m.group().replace(",", "")) if m else None


def _access(g, quest_id: str, player: Player) -> list[str]:
    q = g.get(quest_id)
    if q is None:
        return []
    need = []
    lv = q.attr("level_req")
    if lv and (player.level is None or lv > player.level):
        need.append(f"level {lv}")
    for d in g.out(quest_id, "requires"):
        if d.dst.startswith(("key_item:", "quest:")):
            need.append(g._name(d.dst))
    return need


def checks(g, asked: Asked, best: Source | None, player: Player) -> list[Warning]:
    out: list[Warning] = []
    ent = g.get(asked.entity_id)
    if best is not None and best.kind == "fishing" and best.level is not None:
        skill = player.crafts.get("Fishing")
        if skill is None:
            out.append(Warning(False, "g_warn_cap_unknown", {"cap": best.level}))
        elif best.level > skill:
            out.append(Warning(True, "g_warn_cap", {"cap": best.level, "skill": skill}))
    lvl = ent.attr("level") if ent is not None and ent.kind == "item" else None
    if lvl and player.level is not None and lvl > player.level:
        out.append(Warning(True, "g_warn_level", {"level": lvl, "mine": player.level}))
    if best is not None and best.where and danger_tier(g, best.where, player.level) == 2:
        d = facts.zone_danger(g, eid("zone", best.where))
        out.append(Warning(False, "g_warn_danger", {"zone": best.where, "level": d.aggressive_max}))
    if best is not None and best.horizon == "inconnu":
        out.append(Warning(False, "g_warn_horizon", {"zone": best.where or best.detail}))
    if ent is not None and ent.kind == "item" and not g.out(asked.entity_id, "sold_by"):
        if ent.attr("ex"):
            out.append(Warning(False, "g_warn_ex", {}))
        elif ent.attr("rare"):
            out.append(Warning(False, "g_warn_rare", {}))
    quest = asked.entity_id if asked.kind == "quest" else (
        eid("quest", best.detail) if best is not None and best.kind == "quest" else "")
    need = _access(g, quest, player) if quest else []
    if need:
        out.append(Warning(False, "g_warn_access", {"need": ", ".join(need)}))
    price = _gil(best.price) if best is not None and best.kind == "merchant" else None
    if price is not None and player.gil is not None and price > player.gil:
        out.append(Warning(False, "g_warn_budget", {"price": price, "gil": player.gil}))
    return sorted(out, key=lambda w: not w.blocking)


# ---- composed answers --------------------------------------------------------------------

WIKI = "https://horizonffxi.wiki/"
SPOKEN_MAX = {"short": 1, "normal": 2, "long": 4, "full": 4}
PLACES_SAID = 6


@dataclass(frozen=True)
class Reply:
    say: list
    detail_md: str
    sources: list  # (page title, url)
    map_zone: str | None
    map_cells: list
    entity: str
    map_targets: tuple[str, ...] = ()


def _source_targets(asked: Asked, source: Source) -> tuple[str, ...]:
    # Only pass a named atlas entity, never a fish, recipe or item title.
    if asked.kind in ("mob", "npc"):
        return (asked.entity_name,)
    if source.kind in ("merchant", "drop") and source.detail:
        return (source.detail,)
    return ()


def _url(title: str) -> str:
    return WIKI + title.replace(" ", "_")


def _t(key: str, lang: str, **kw) -> str:
    from jarvis.texts import say
    return say(key, lang).format(**kw)


def _cell(cell: str, lang: str) -> str:
    return f" ({cell})" if cell else ""


def _join(items: list[str], lang: str) -> str:
    items = [i for i in items if i]
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def _how(s: Source, lang: str) -> str:
    c = _cell(s.cell, lang)
    if s.kind == "merchant":
        return _t("g_how_merchant", lang, npc=s.detail, zone=s.where, cell=c,
                  price=f", {s.price}" if s.price else "")
    if s.kind == "auction":
        return _t("g_how_auction", lang, cat=s.detail)
    if s.kind == "fishing":
        return _t("g_how_fishing", lang, zone=s.where, cell=c)
    if s.kind == "craft":
        return _t("g_how_craft", lang, craft=s.detail, cap=s.level if s.level is not None else "?")
    if s.kind == "drop":
        lvl = f" (level {s.level})" if s.level else ""
        rate = f", {s.rate:g} %" if s.rate is not None else ""
        return _t("g_how_drop", lang, mob=s.detail, zone=s.where, lvl=lvl, rate=rate)
    if s.kind == "quest":
        return _t("g_how_quest", lang, quest=s.detail)
    return _t("g_how_desynth", lang, item=s.detail)


def _line(s: Source, g, player: Player) -> str:
    """One markdown list row of the window detail."""
    bits = [s.where or s.kind]
    if s.cell:
        bits[0] += f" ({s.cell})"
    if s.kind != "fishing" and s.detail:
        bits.append(s.detail)
    if s.kind == "fishing" and s.detail:
        bits.append(s.detail)
    if s.level is not None:
        bits.append(f"cap {s.level}" if s.kind == "fishing" else f"lv {s.level}")
    if s.rate is not None:
        bits.append(f"{s.rate:g} %")
    if s.price:
        bits.append(str(s.price))
    if s.where and danger_tier(g, s.where, player.level) == 2:
        bits.append("⚠")
    if s.horizon != "oui":
        bits.append("Horizon ?")
    star = "★ " if s.recommended else ""
    return f"- {star}{s.kind}: " + " · ".join(bits) if s.kind != "fishing" else f"- {star}" + " · ".join(bits)


def _compose(head: list[str], warnings: list[Warning], lang: str, length: str) -> list[str]:
    said = [_t(w.key, lang, **w.values) for w in warnings if w.blocking]
    said += head[:SPOKEN_MAX.get(length, 2)]
    said += [_t(w.key, lang, **w.values) for w in warnings if not w.blocking]
    return said


def _detail(title: str, rows: list[str], warnings: list[Warning], pages: list[str], lang: str) -> tuple[str, list]:
    md = [f"**{title}**", ""] + rows
    if warnings:
        md += [""] + [f"> {_t(w.key, lang, **w.values)}" for w in warnings]
    srcs = [(p, _url(p)) for p in dict.fromkeys(p for p in pages if p)]
    if srcs:
        md += ["", f"{_t('g_detail_sources', lang)} : " + ", ".join(f"[{p}]({u})" for p, u in srcs)]
    return "\n".join(md), srcs


def _fish_where(g, asked: Asked, player: Player, lang: str, length: str) -> Reply | None:
    spots = rank_sources(g, facts.fishing_spots(g, asked.entity_id), player)
    if not spots:
        return None
    best = spots[0]
    item = g.get(asked.entity_id)
    cap = best.level
    key = "g_fish_best" if cap is not None else "g_fish_best_nocap"
    head = [_t(key, lang, name=asked.entity_name, zone=best.where, cell=_cell(best.cell, lang), cap=cap)]
    bait, rods = (item.attr("bait") or [], item.attr("rods") or []) if item else ([], [])
    if bait or rods:
        head.append(_t("g_fish_gear", lang, bait=_join(bait[:2], lang) or "?", rod=rods[0] if rods else "?"))
    if len(spots) > 1:
        head.append(_t("g_fish_more", lang, n=len(spots) - 1))
    warns = checks(g, asked, best, player)
    md, srcs = _detail(asked.entity_name, [_line(s, g, player) for s in spots], warns,
                       [asked.entity_name] + [s.page for s in spots], lang)
    return Reply(_compose(head, warns, lang, length), md, srcs, best.where,
                 [best.cell] if best.cell else [], asked.entity_name, _source_targets(asked, best))


def _places(g, asked: Asked) -> list[Source]:
    if asked.kind == "item":
        out, seen = [], set()
        for s in facts.fishing_spots(g, asked.entity_id) + facts.sources_of(g, asked.entity_id):
            if s.where and s.where not in seen:
                seen.add(s.where)
                out.append(s)
        return out
    out = []
    for d in g.out(asked.entity_id, "located_in"):
        z = g.get(d.dst)
        out.append(Source("place", z.name if z else g._name(d.dst), d.attr("cell") or "",
                          d.attr("level") or "", None, None, None, d.page_title,
                          z.horizon if z else "inconnu"))
    return list({s.where: s for s in out}.values())


def _list_places(g, asked: Asked, player: Player, lang: str, length: str) -> Reply | None:
    places = rank_sources(g, _places(g, asked), player)
    if not places:
        return None
    zones = _join([p.where for p in places[:PLACES_SAID]], lang)
    head = [_t("g_places_count", lang, name=asked.entity_name, n=len(places), zones=zones)]
    if len(places) > PLACES_SAID:
        head.append(_t("g_places_rest", lang))
    md, srcs = _detail(asked.entity_name, [_line(p, g, player) for p in places], [],
                       [asked.entity_name] + [p.page for p in places], lang)
    best = places[0]
    return Reply(head[:max(2, SPOKEN_MAX.get(length, 2))], md, srcs, best.where,
                 [best.cell] if best.cell else [], asked.entity_name, _source_targets(asked, best))


def _obtain(g, asked: Asked, player: Player, lang: str, length: str) -> Reply | None:
    sources = rank_sources(g, facts.sources_of(g, asked.entity_id), player)
    if not sources:
        return None
    best = sources[0]
    head = [_t("g_obtain_best", lang, name=asked.entity_name, how=_how(best, lang))]
    if len(sources) > 1:
        head.append(_t("g_obtain_more", lang, n=len(sources) - 1))
    warns = checks(g, asked, best, player)
    md, srcs = _detail(asked.entity_name, [_line(s, g, player) for s in sources], warns,
                       [asked.entity_name] + [s.page for s in sources], lang)
    return Reply(_compose(head, warns, lang, length), md, srcs, best.where or None,
                 [best.cell] if best.cell else [], asked.entity_name, _source_targets(asked, best))


def _about(g, asked: Asked, player: Player, lang: str, length: str) -> Reply | None:
    c = facts.card(g, asked.entity_id)
    if not c:
        return None
    name, kind = asked.entity_name, c["kind"]
    zone, cells = None, []
    lv = "level"
    if kind == "item":
        what = [c.get("type") or ""]
        if c.get("level"):
            what.append(f"{lv} {c['level']}")
        if c.get("jobs"):
            what.append("/".join(c["jobs"]))
        if c.get("skill_cap"):
            what.append(f"cap {c['skill_cap']}")
        if c.get("rare") or c.get("ex"):
            what.append("Rare/Ex" if c.get("rare") and c.get("ex") else ("Rare" if c.get("rare") else "Ex"))
        what = ", ".join(w for w in what if w)
        if not what:
            return None
        head = [_t("g_about_item", lang, name=name, what=what)]
    elif kind == "mob":
        if not c["zones"]:
            return None
        agg = any(a for _z, _l, a in c["zones"])
        zs = _join([f"{z} ({lv} {l})" if l else z for z, l, _a in c["zones"][:3]], lang)
        head = [_t("g_about_mob", lang, name=name, agg=_t("g_aggressive" if agg else "g_passive", lang), zones=zs)]
        zone = c["zones"][0][0]
    elif kind == "npc":
        if not c["zone"]:
            return None
        head = [_t("g_about_npc", lang, name=name, zone=c["zone"], cell=_cell(c["cell"], lang))]
        zone, cells = c["zone"], [c["cell"]] if c["cell"] else []
    elif kind == "quest":
        if not c.get("start_npc"):
            return None
        lvl = f", {lv} {c['level_req']}" if c.get("level_req") else ""
        head = [_t("g_about_quest", lang, name=name, npc=c["start_npc"], zone=c.get("start_zone") or "?",
                   cell=_cell(c.get("start_cell") or "", lang), lvl=lvl)]
        zone = c.get("start_zone") or None
        cells = [c["start_cell"]] if c.get("start_cell") else []
    elif kind == "zone":
        exits = _join(c["connections"][:4], lang)
        if c["level_min"] is not None:
            head = [_t("g_about_zone", lang, name=name, lo=c["level_min"], hi=c["level_max"],
                       exits=exits or "?")]
        elif exits:  # a city: no monsters, its connections
            head = [_t("g_about_city", lang, name=name, exits=exits)]
        elif c.get("type") or c.get("region"):
            head = [_t("g_about_place", lang, name=name, what=", ".join(
                x for x in (c.get("type"), c.get("region"), c.get("expansion")) if x))]
        else:
            return None
        zone = name
    else:
        return None
    warns = checks(g, asked, None, player)
    rows = [f"- {k}: {v}" for k, v in c.items() if v not in (None, "", [], False) and k not in ("kind", "name", "url", "page")]
    md, srcs = _detail(name, rows, warns, [c.get("page") or name], lang)
    target = c.get("start_npc") if kind == "quest" else name if kind in ("mob", "npc") else None
    return Reply(_compose(head, warns, lang, length), md, srcs, zone, cells, name,
                 (target,) if target else ())


def _danger(g, asked: Asked, player: Player, lang: str, length: str) -> Reply | None:
    if asked.kind != "zone":
        return _about(g, asked, player, lang, length)
    d = facts.zone_danger(g, asked.entity_id)
    if d.level_max is None:
        z = g.get(asked.entity_id)
        ztype = str((z.attr("type") if z else "") or "").lower()
        key = ("g_safe_city" if any(w in ztype for w in ("city", "town")) else
               "g_safe_arena" if any(w in ztype for w in ("battlefield", "arena")) else None)
        if key is None:
            return None
        line = _t(key, lang, zone=asked.entity_name)
        md, srcs = _detail(asked.entity_name, [f"- type: {z.attr('type')}"], [], [asked.entity_name], lang)
        return Reply([line], md, srcs, asked.entity_name, [], asked.entity_name)
    tier = danger_tier(g, d.zone, player.level)
    if d.aggressive_max is None:
        line = _t("g_safe_noagg", lang, zone=d.zone)
    else:
        key = "g_danger" if tier == 2 else "g_safe" if tier == 0 else (
            "g_danger_unknown" if player.level is None else "g_danger_close")
        line = _t(key, lang, zone=d.zone, agg=d.aggressive_max)
    rows = [f"- levels: {d.level_min}–{d.level_max}"]
    if d.nms:
        rows.append("- NM: " + ", ".join(d.nms))
    md, srcs = _detail(d.zone, rows, [], [d.zone], lang)
    return Reply([line], md, srcs, d.zone, [], d.zone)


def _route(g, asked: Asked, player: Player, lang: str, length: str) -> Reply | None:
    a, b = asked.zone_from, asked.zone_to
    path = g.route(a, b)
    if path is None:  # airship, boat, teleport: the wiki path explains them
        return None
    line = _t("g_route", lang, a=a, b=b, path=" → ".join(path))
    rows = [f"{n}. {z}" for n, z in enumerate(path, 1)]
    md, srcs = _detail(f"{a} → {b}", rows, [], [a, b], lang)
    return Reply([line], md, srcs, b, [], b)


_REPLIES = {"fish_where": _fish_where, "list_places": _list_places, "obtain": _obtain,
            "about": _about, "danger": _danger, "route": _route}


def reply(g, asked: Asked, player: Player, lang: str, length: str = "normal") -> Reply | None:
    fn = _REPLIES.get(asked.intent)
    return fn(g, asked, player, "en", length) if fn else None
