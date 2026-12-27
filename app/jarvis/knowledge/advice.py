"""Profile-aware recommendations from exact guide rows and Horizon item records."""
from __future__ import annotations

import re
from dataclasses import dataclass

from jarvis import gear
from jarvis.consistency import _wiki_flags
from jarvis.conversation import fold
from jarvis.knowledge import whm
from jarvis.knowledge.clean import Chunk
from jarvis.knowledge.index import Passage
from jarvis.knowledge.refclean import _POST75
from jarvis.tools.character import ERA_JOBS, _job_ok
from jarvis.tools.prices import PriceInfo


@dataclass(frozen=True)
class Request:
    mode: str
    slot: str
    job: str
    level: int | None
    goal: str


def request(question, last):
    q = re.sub(r"[^a-z0-9]+", " ", fold(question)).strip()
    if re.search(r"\b(?:crafting|fishing|skill|skills|quest|spell|spells|leveling|better than|how much|where)\b", q):
        return None
    if re.search(r"\b(?:get it|obtain|acquire|how much|am i wearing|do i have equipped|what is my new gear)\b", q):
        return None
    prior = last and last.mode in ("advisor", "job_guide", "bargain")
    if not prior and last and last.gear_slot and re.search(r"\b(?:upgrade|improve|replace) (?:it|them)\b", q):
        return None  # the existing slot dialogue includes future level breakpoints
    follow = prior and re.match(r"^(?:and|what about|how about|for|or|just|only)\b", q)
    job = explicit_job = gear.comparison_job(q)
    slots = [m.lastgroup for m in gear._SLOT.finditer(q)]
    if re.search(r"\b(?:in my hand|my hand|hand slot)\b", q) and "sub" not in slots:
        slots.insert(0, "main")
    slot = next((s for s in slots if s != "all"), "all" if slots or "gearwise" in q else "")
    if slot in ("ear", "ring"):
        slot += gear._number(q)
    cheap = re.search(r"\b(?:cheap(?:er|est)?|affordable|inexpensive|lowest price|low cost|budget)\b", q)
    improve = re.search(r"\b(?:upgrades?|upgradeable|better|improve|replace|swap|new gear|new equipment)\b", q)
    guide = "guide" in q.split()
    if not slot and not (prior or re.search(r"\bupgrades?\b", q)):
        return None
    if not slot and re.search(r"\b(?:app|client|game|inventory|bag|rank|spell|mission)\b", q):
        return None
    if not slot and re.search(r"\b(?:upgrade|improve) (?:my |the )?(?:job|craft)\b", q):
        return None
    if not slot and not re.search(r"\b(?:upgrades?|cheapest|cheap|budget|affordable|it|them|overall)\b", q):
        return None
    if not ((follow and slot) or improve or guide or cheap or gear.budget(question) is not None
            or (job and slot and re.search(r"\b(?:should|recommend|gearwise|can i have|suggest)\b", q))):
        return None
    if job == "WHM" and not cheap and not improve:
        return None  # preserve role-specific Classic guide dialogue
    if (not slot and prior and (follow or re.search(r"\b(?:it|them|budget)\b", q))
            and not re.search(r"\b(?:all|entire|character|overall)\b", q)):
        slot = last.gear_slot
    if not slot:
        slot = "all"
    if not job and prior and (follow or guide) and "my character" not in q:
        job = last.gear_job
    level = re.search(r"\b(?:level|lvl|lv|at) (\d{1,3})\b(?! gil)", q)
    inherited = last.guide_level if follow and job == last.gear_job and "my level" not in q else None
    level = int(level[1]) if level else inherited
    if cheap or gear.budget(question) is not None or (follow and last.mode == "bargain"):
        mode = "bargain"
    elif guide or (explicit_job and not improve) or (follow and last.mode == "job_guide"):
        mode = "job_guide"
    else:
        mode = "advisor"
    return Request(mode, slot, job, level, gear.goal(q) or (last.gear_goal if follow else ""))


def guide_entries(index, job, items):
    """Use only structured recommendations, never incidental prose or price fields."""
    if not hasattr(index, "titles") or not hasattr(index, "page_chunks"):
        return {}
    entries = {}
    for title in index.titles():
        if not re.search(r"\b(?:gear|equipment|armor|weapons)\b", title, re.I) or "guide" not in title.lower():
            continue
        if gear.comparison_job(title) != job or _POST75.search(title):
            continue
        for p in index.page_chunks(title):
            if p.chunk.rank != 1:
                continue
            for line in p.chunk.text.splitlines():
                if whm._UNAVAILABLE.search(line) or re.search(r"\bonly\b|tarutaru|mithra|elvaan|galka|hume", line, re.I):
                    continue
                row = re.match(r"^(?:Level |Lv\.? ?)(\d+)[:. -]+\s*(.+)", line.strip(), re.I)
                if not row:
                    continue
                base = ""
                for part in re.split(r" / | or |, ", row[2]):
                    name = re.split(r" \(| - | \| ", part)[0].strip(" .")
                    if name == "+1":
                        name = base + " +1"
                    base = name
                    item = items.get(name.casefold())
                    if item and item.level == int(row[1]):
                        entries.setdefault(item.name, p)
    if job == "WHM":
        guide = whm._guide()
        for table in guide["tables"]:
            if table["role"] not in ("party", "either"):
                continue
            for row in table["rows"]:
                if "race" in row.get("tags", []):
                    continue
                for name in row["names"]:
                    item = items.get(name.casefold())
                    if item and item.slot == table["slot"]:
                        entries.setdefault(item.name, Passage(Chunk(guide["title"], guide["url"],
                                                                    table["anchor"], name, 2), 1.0))
    return entries


@dataclass
class Pick:
    slot: str
    item: gear.Item
    current: gear.Item | None
    metric: str
    guide: Passage | None
    price: PriceInfo | None = None


def candidates(index, info, slot, goal, guide_only):
    """Never infer a baseline from an unreported stat or from another job's outfit."""
    if info.main_job not in ERA_JOBS or not info.main_level or not 1 <= info.main_level <= 75:
        return []
    items = gear.catalog(index)
    guides = guide_entries(index, info.main_job, items)
    worn = {k: items.get(n.casefold()) for k, n in info.equipment.items() if n and
            (slot == "all" or k in gear.members(slot))}
    results = []
    for item in items.values():
        if (item.level > info.main_level or (slot != "all" and item.slot != slot.rstrip("12"))
                or re.search(r"^races?:", item.chunk.text, re.I | re.M)
                or _POST75.search(item.name) or whm._UNAVAILABLE.search(item.chunk.text)
                or _job_ok(info, item.chunk.text) is not True):
            continue
        guide = guides.get(item.name)
        if guide_only:
            if guide and (not goal or goal in item.stats):
                results.append(Pick(item.slot, item, None, goal, guide))
            continue
        if item.name in info.equipment.values():
            continue
        for key, old in worn.items():
            if (not old or old.slot != key.rstrip("12") or item.slot != old.slot or item.family != old.family
                    or old.level > info.main_level or _job_ok(info, old.chunk.text) is False):
                continue
            priorities = gear._priorities(info.main_job)
            metrics = (goal,) if goal else priorities + (gear._metric(old, info.main_job),)
            for stat in metrics:
                if not stat or stat not in old.stats or stat not in item.stats or item.stats[stat] <= old.stats[stat]:
                    continue
                if stat == "DMG" and not 0 < item.stats.get("Delay", 0) <= old.stats.get("Delay", 0):
                    continue
                results.append(Pick(key, item, old, stat, guide))
                break

    def order(p):
        if guide_only:
            return (p.guide.chunk.rank, -p.item.level, p.item.name)
        priority = gear._priorities(info.main_job)
        rank = priority.index(p.metric) if p.metric in priority else len(priority)
        return (rank, p.guide.chunk.rank if p.guide else 3,
                p.current.stats[p.metric] - p.item.stats[p.metric], p.item.name)
    return sorted(results, key=order)


def market_choices(prices, choices, timeout):
    if not prices or not prices.available():
        return []
    names = {p.item.name for p in choices if not _wiki_flags(p.item.chunk.text).get("ex")}
    if not names:
        return []
    if hasattr(prices, "exact_prices"):
        quotes = prices.exact_prices(names, timeout)
    else:
        quotes = {n.casefold(): prices.lookup(n, timeout) for n in names}
    found = []
    for option in choices:
        price = quotes.get(option.item.name.casefold())
        if (price and price.item.casefold() == option.item.name.casefold()
                and type(price.median) is int and price.median > 0
                and (price.stock is None or price.stock > 0)):
            option.price = price
            found.append(option)
    return sorted(found, key=lambda p: p.price.median)


def per_slot(options):
    seen = set()
    for option in options:
        if option.slot not in seen:
            seen.add(option.slot)
            yield option
