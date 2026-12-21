"""Step 3, tier 2: the read-only tools the AI may call (graph, character sheet, wiki).

Every result is short English text (at most MAX_RESULT_CHARS) with the wiki pages it came
from and the warnings to say. A wrong argument or an unknown name gives a text the AI can
read ("not found: ...", "error: ..."), never an exception. No tool reaches the internet.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from jarvis import graph_answers as ga
from jarvis.graph import facts
from jarvis.graph.store import eid
from jarvis.understand import verified_ids

MAX_RESULT_CHARS = 1200
WIKI_PASSAGE_CHARS = 500


def _fn(name: str, desc: str, props: dict | None = None, required: list | None = None) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": desc,
        "parameters": {"type": "object", "properties": props or {}, "required": required or []}}}


_S = {"type": "string"}
TOOL_SPECS = [
    _fn("character", "The player's character: jobs and levels, crafts and fishing skill, gil."),
    _fn("lookup", "Facts about one game entity (item, monster, NPC, zone, quest).",
        {"name": {**_S, "description": "English game name"}}, ["name"]),
    _fn("sources", "How to get an item, best ways first for this player, with warnings.",
        {"item": _S}, ["item"]),
    _fn("fishing", "Where to fish a fish: zones, cells, skill cap, with warnings.", {"item": _S}, ["item"]),
    _fn("danger", "Monster levels in a zone and how dangerous it is for this player.", {"zone": _S}, ["zone"]),
    _fn("equippable", "Gear a job can wear at a level, best first. Defaults: the player's main job and level.",
        {"job": {**_S, "description": "WAR, WHM, ..."}, "level": {"type": "integer"},
         "slot": {**_S, "description": "Main, Sub, Ranged, Head, Body, Hands, Legs, Feet, ..."},
         "weapon_type": {**_S, "description": "Sword, Axe, Dagger, Club, ..."}}),
    _fn("route", "Zones to cross to go from one zone to another.",
        {"from_zone": _S, "to_zone": _S}, ["from_zone", "to_zone"]),
    _fn("wiki", "Two short HorizonXI wiki passages for a search (mechanics, quests, lore).",
        {"query": _S}, ["query"]),
]


@dataclass
class ToolResult:
    text: str
    pages: list = field(default_factory=list)  # (title, url)
    warnings: list = field(default_factory=list)  # (texts key, values): said in the reply language

    def capped(self) -> "ToolResult":
        if len(self.text) > MAX_RESULT_CHARS:
            self.text = self.text[:MAX_RESULT_CHARS - 1] + "…"
        return self


class ToolBox:
    def __init__(self, g, index, player: Callable[[], "ga.Player | None"],
                 sheet: Callable[[], str | None], style: Callable[[], str | None] = lambda: None):
        """style: the stored play style ("solo" / "group"), None when never asked."""
        self.g, self.index, self.player, self.sheet, self.style = g, index, player, sheet, style

    def run(self, name: str, args: dict) -> ToolResult:
        fn = getattr(self, "_t_" + str(name), None) if name in {s["function"]["name"] for s in TOOL_SPECS} else None
        if fn is None:
            return ToolResult(f"error: no tool {name!r}")
        try:
            return fn(**(args if isinstance(args, dict) else {})).capped()
        except TypeError as e:
            return ToolResult(f"error: bad arguments for {name}: {e}")
        except Exception as e:  # noqa: BLE001 - the AI reads the failure and goes on
            return ToolResult(f"error: {name} failed: {e}")

    # helpers ---------------------------------------------------------------------------
    def _p(self) -> "ga.Player":
        return self.player() or ga.Player()

    def _one(self, name: str, kinds: tuple) -> str | None:
        if self.g is None:
            return None
        return next((i for i in verified_ids(self.g, (str(name),)) if i.split(":", 1)[0] in kinds), None)

    def _warn(self, intent: str, id_: str, best) -> list[tuple[str, dict]]:
        asked = ga.Asked(intent, id_, self.g._name(id_), id_.split(":", 1)[0])
        return [(w.key, dict(w.values)) for w in ga.checks(self.g, asked, best, self._p())]

    def _page(self, title: str) -> tuple[str, str]:
        return (title, ga._url(title))

    # tools -----------------------------------------------------------------------------
    def _t_character(self) -> ToolResult:
        return ToolResult(self.sheet() or "unknown: no character set in Settings")

    def _t_lookup(self, name: str) -> ToolResult:
        id_ = self._one(name, ("item", "mob", "npc", "zone", "quest", "key_item", "mission"))
        if id_ is None:
            return ToolResult(f"not found: {name}")
        c = facts.card(self.g, id_)
        lines = [f"{k}: {v}" for k, v in c.items() if v not in (None, "", [], {}) and k not in ("url",)]
        return ToolResult("\n".join(lines), [self._page(c.get("page") or c["name"])])

    def _sources_like(self, item: str, intent: str, spots) -> ToolResult:
        id_ = self._one(item, ("item", "key_item"))
        if id_ is None:
            return ToolResult(f"not found: {item}")
        ranked = ga.rank_sources(self.g, spots(self.g, id_), self._p())
        if not ranked:
            return ToolResult(f"{self.g._name(id_)}: no known source in the graph")
        warns = self._warn(intent, id_, ranked[0])
        rows = []
        for s in ranked[:6]:
            line = ga._line(s, self.g, self._p()).lstrip("- ")
            rows.append(line if line.startswith(s.kind + ":") else f"{s.kind}: {line}")
        more = f"\n(+{len(ranked) - 6} more)" if len(ranked) > 6 else ""
        text = f"{self.g._name(id_)}:\n" + "\n".join(rows) + more
        if warns:
            text += "\nWarnings: " + " ".join(ga._t(k, "en", **v) for k, v in warns)
        pages = list(dict.fromkeys(s.page for s in ranked[:6] if s.page))
        return ToolResult(text, [self._page(p) for p in pages], warns)

    def _t_sources(self, item: str) -> ToolResult:
        return self._sources_like(item, "obtain", facts.sources_of)

    def _t_fishing(self, item: str) -> ToolResult:
        return self._sources_like(item, "fish_where", facts.fishing_spots)

    def _t_danger(self, zone: str) -> ToolResult:
        id_ = self._one(zone, ("zone",))
        if id_ is None:
            return ToolResult(f"not found: {zone}")
        d = facts.zone_danger(self.g, id_)
        lv = self._p().level
        tier = ga.danger_tier(self.g, d.zone, lv)
        verdict = ("unknown" if d.level_max is None else
                   ("safe", "careful: close to your level", "dangerous: aggressive monsters above your level")[tier])
        text = (f"{d.zone}: monster levels {d.level_min}-{d.level_max}, aggressive up to "
                f"{d.aggressive_max}, NMs: {', '.join(d.nms) or 'none'}. Player level {lv}. Verdict: {verdict}.")
        return ToolResult(text, [self._page(d.zone)])

    def _t_equippable(self, job: str = "", level: int | None = None, slot: str = "",
                      weapon_type: str = "") -> ToolResult:
        p = self._p()
        job = job or p.job or ""
        level = level if isinstance(level, int) else p.level
        if not job or level is None:
            return ToolResult("unknown: the player's job and level are not known")
        got = facts.equippable(self.g, job, level, slot or None, weapon_type or None)
        if not got:
            return ToolResult(f"nothing found for {job} {level} {slot} {weapon_type}".strip())
        rows = []
        for x in got:
            stats = f", DMG {x['damage']} delay {x['delay']}" if x["damage"] else ""
            rows.append(f"- {x['name']} (lv {x['level']}, {x['slot']}{', ' + x['type'] if x['type'] else ''}{stats})")
        play = "party play" if self.style() == "group" else "solo"
        text = f"{job} {level}, assumed: {play}, no budget limit. Best first:\n" + "\n".join(rows)
        return ToolResult(text, [self._page(x["page"]) for x in got[:4]])

    def _t_route(self, from_zone: str, to_zone: str) -> ToolResult:
        a = self._one(from_zone, ("zone",))
        b = self._one(to_zone, ("zone",))
        if a is None or b is None:
            return ToolResult(f"not found: {from_zone if a is None else to_zone}")
        an, bn = self.g._name(a), self.g._name(b)
        path = self.g.route(an, bn)
        if path is None:
            return ToolResult(f"no walking route from {an} to {bn} in the graph (airship, boat or teleport?)")
        return ToolResult(" -> ".join(path), [self._page(an), self._page(bn)])

    def _t_wiki(self, query: str) -> ToolResult:
        if self.index is None:
            return ToolResult("error: the wiki is not available")
        ps = self.index.search(str(query), k=6)
        ps = sorted(ps, key=lambda p: p.chunk.rank)[:2]  # stable: best first inside each rank
        if not ps:
            return ToolResult(f"not found: {query}")
        text = "\n\n".join(f"[{p.chunk.page_title}] {p.chunk.text[:WIKI_PASSAGE_CHARS]}" for p in ps)
        return ToolResult(text, [(p.chunk.page_title, p.chunk.url) for p in ps])
