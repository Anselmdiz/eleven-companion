"""Personal craft questions and a source-backed Fishing progression."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from jarvis.conversation import CRAFT_WORDS, TurnRecord, fold
from jarvis.knowledge.wiki_fetch import page_url, slug
from jarvis.texts import say

GUIDE = "Fishing Like a Pro 1-100 by Pepen"
_CRAFT = re.compile(r"\b(" + "|".join(CRAFT_WORDS) + r")\b")
_ROUTE = re.compile(
    r"\b(?:route|path|progression|parcours|itineraire|levell?ing|level up|skill[ -]?ups?|"
    r"level (?:my )?fishing|monter|progresser|what (?:should|do|can) i (?:need to )?fish|"
    r"where should i fish|quoi pecher|que dois-je pecher)\b")
_FOLLOW = {
    "next": r"what next|what now|what.s next|then what|after that|la suite|ensuite|et apres",
    "gear": r"(?:what|which) (?:fishing )?(?:bait|rod|lure)|quel(?:le)? (?:appat|canne|leurre)",
    "spot": r"where (?:exactly|do i (?:go|fish))|ou (?:ca|exactement)",
}
GUIDE_INTENTS = {"route", *_FOLLOW}
# "how do I raise it": asking how to progress, not what the level is
_RAISE = re.compile(r"\b(?:ameliorer|augmenter|faire monter|progresser|improve|raise|increase|"
                    r"boost)\b")
_HOW = re.compile(r"\b(?:conseils?|astuces?|tips?|advice|how (?:do|can|should) i|how to|monter|"
                  r"comment (?:je|faire|on)|que dois-je|qu'est-ce que je dois|qu'est ce que je dois|"
                  r"what (?:should|do) i (?:do|need))\b")
_LEVEL_WORD = r"(?:niveau|niveaux|level|levels|lvl|skill|niv)"
# "no, I mean fishing" / "je parle en/de la pêche": the previous question, about this craft
_CORRECTION = re.compile(
    r"\b(?:i mean|i meant|i'?m talking about|talking about|je parle|je parlais|"
    r"je voulais dire|je veux dire|non,? (?:en|de|la|le|pour|the)?)\b")


def _raise(q: str) -> bool:
    """"améliorer ma pêche", "des conseils pour mon niveau de fishing": how to progress."""
    return bool(_RAISE.search(q) or (_HOW.search(q) and re.search(r"\b" + _LEVEL_WORD + r"\b|\bma (?:peche|fishing)\b", q)))


def intent(question: str, previous: TurnRecord | None) -> str | None:
    """Canonical craft, '*' for a summary, or a Fishing guide request."""
    q = " ".join(fold(question).split())
    names = {CRAFT_WORDS[x] for x in _CRAFT.findall(q)}
    if previous and len(names) == 1 and len(q.split()) <= 9 and _CORRECTION.search(q) \
            and not _CRAFT.search(" ".join(fold(previous.question).split())):
        craft = next(iter(names))
        again = intent(f"{previous.question} {craft}", None)
        if again:
            return again
        if re.search(r"\b" + _LEVEL_WORD + r"\b", fold(previous.question)):
            return craft
    if previous and previous.route == "craft" and previous.entity and not names and \
            re.fullmatch(r"(?:(?:et |and )?(?:mon |my |le |the )?" + _LEVEL_WORD + r")[?.!, ]*", q):
        return previous.entity  # "Niveau ?" right after a craft answer
    fishing = "Fishing" in names or re.search(r"\b(?:where should i fish|what should i fish|quoi pecher)\b", q)
    prior = previous and previous.entity == "Fishing" and previous.route == "craft"
    if previous and previous.route == "craft" and len(names) == 1 and re.fullmatch(
            r"(?:and|et|what about|how about) (?:la |le |my )?\w+[?.! ]*", q):
        return next(iter(names))
    if fishing or (prior and not names):
        if not fishing and re.search(r"\b(?:route|path|itineraire) (?:to|for|vers|pour) "
                                     r"(?!(?:me|moi|take|follow|use)\b)", q):
            return None
        if _ROUTE.search(q) or _raise(q) or (prior and re.search(
                r"\b(?:talking about|meant|parle de) (?:la )?(?:fishing|peche)\b", q)):
            return "route"
        if prior and len(q.split()) <= 9 and not re.search(r"\b(?:for|pour) (?!it\b|that\b|ca\b)", q):
            for kind, pattern in _FOLLOW.items():
                if re.search(r"\b(?:" + pattern + r")\b", q):
                    return kind
    generic = re.search(r"\b(?:crafts?|crafting|metiers?|artisanat)\b", q)
    if not names and not generic:
        return None
    if re.search(r"\b(?:need|required|requirement|start|unlock|can i|should|cap|"
                 r"faut|requis|commencer|necessaire|rod|price|bait|recipe|recette)\b", q):
        return None
    personal = re.search(r"\b(?:my|mine|am i|i'?m|mon|ma|mes|j'ai|suis|perso)\b", q)
    level = re.search(r"\b(?:levels?|lvl|skills?|ranks?|niveau[x]?|combien)\b", q)
    if (level and personal) or (generic and level and re.search(r"\bi mean\b", q)) or \
            re.fullmatch(r"(?:what(?:'s| is) |show |tell me )?(?:my|mes|mon|ma) "
                         r"(?:crafts|crafting|fishing|peche)[?.! ]*", q):
        return next(iter(names)) if len(names) == 1 else "*"
    return None


@dataclass(frozen=True)
class Step:
    cap: int
    fish: str
    rod: str
    bait: str
    zone: str


def _steps(text: str):
    """Read only the guide's skill path. Its Lu Shang alternatives overlap."""
    section = text.partition("== Pure Skill Fishing ==")[2]
    for line in section.splitlines():
        if re.match(r"^={2,3} ", line):
            break
        m = re.match(r"^'{5}(.+?)'{5}\s*\((\d+)\)(.*)", line)
        if not m:
            continue
        fish, cap, rest = m.groups()
        fish = fish.strip("[]").split("|")[-1]
        links = [x.split("|")[-1].strip() for x in re.findall(r"\[\[([^]]+)]]", rest)]
        if "Any Rod" in rest:
            links.insert(0, "Any Rod")
        # Select one rod, bait and location, keeping their order in the source.
        rods = [x for x in links if x.endswith(" Rod")]
        if not rods or len(links) < len(rods) + 2:
            continue
        bait = links[len(rods)]
        zone_index = len(rods) + 1
        if "]]/[[" in rest.split(bait, 1)[-1]:
            zone_index += 1
        if zone_index >= len(links):
            continue
        zone = links[zone_index]
        if "Knightswell" in rest:
            zone = f"Knightswell ({zone})"
        yield Step(int(cap), fish, rods[-1], bait, zone)


@dataclass(frozen=True)
class Plan:
    voice: list[str]
    detail: str
    cap: int


def fishing_plan(data_dir: Path, level: int, lang: str, kind: str, previous_cap: int | None) -> Plan | None:
    try:
        page = json.loads((data_dir / "wiki" / (slug(GUIDE) + ".json")).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(page, dict) or page.get("rank") != 1 or page.get("title") != GUIDE or \
            page.get("url") != page_url(GUIDE) or not isinstance(page.get("text_wiki"), str):
        return None
    text = page["text_wiki"]
    steps = [s for s in _steps(text) if s.cap > level]
    start = next((i for i, s in enumerate(steps) if s.cap == previous_cap), 0)
    if kind == "route":
        start = 0
    elif kind == "next" and previous_cap is not None and previous_cap > level:
        start += 1
    if start >= len(steps):
        return None
    step = steps[start]
    rows = [say("fish_step", lang).format(**vars(s)) for s in steps]
    test = ""
    for low, high, item, rank in re.findall(r"(?m)^\| (\d+)-(\d+) \|\| (.*?) \|\| (.+)$", text):
        if int(low) <= level <= int(high):
            test = say("fish_test", lang).format(item=item.strip(), rank=rank.strip())
            break
    if kind in ("gear", "spot"):
        voice = [say("fish_" + kind, lang).format(**vars(step))]
    elif kind == "next":
        voice = [rows[start]]
    else:
        voice = [rows[0]]
        if test and previous_cap != step.cap:
            voice.append(test)
        if len(steps) > 1:
            voice.append(say("fish_next", lang).format(**vars(steps[1])))
    detail = f"**Fishing {level}**\n\n"
    if test:
        detail += test + "\n\n"
    detail += "\n".join(f"- {row}" for row in rows)
    return Plan(voice, detail, step.cap)


def graph_fishing_plan(g, level: int, job_level: int | None, lang: str, n: int = 3) -> Plan | None:
    """No guide page: fish a little above the player's Fishing skill, each at its safest
    Horizon spot (graph). None when the graph knows no such fish."""
    from jarvis.graph import facts  # noqa: PLC0415
    from jarvis.graph_answers import danger_tier  # noqa: PLC0415
    picks = []
    for fish, cap in facts.fish_above(g, level):
        spots = facts.fishing_spots(g, fish.id)
        if not spots:
            continue
        best = min(spots, key=lambda s: (danger_tier(g, s.where, job_level), s.horizon != "oui",
                                         not s.recommended, s.where))
        if danger_tier(g, best.where, job_level) == 2:
            continue  # only dangerous waters: not a plan for now
        picks.append((fish, cap, best))
        if len(picks) >= n:
            break
    if not picks:
        return None
    rows = []
    for fish, cap, sp in picks:
        bait = fish.attr("bait")
        bait = ", ".join(bait[:2]) if isinstance(bait, list) else (bait or "")
        where = sp.where + (f" ({sp.cell})" if sp.cell else "")
        rows.append(say("fish_graph_row", lang).format(fish=fish.name, cap=cap, zone=where)
                    + (say("fish_graph_bait", lang).format(bait=bait) if bait else ""))
    voice = [say("fish_graph", lang).format(level=level, first=rows[0])]
    if len(rows) > 1:
        voice.append(say("fish_graph_more", lang).format(rest="; ".join(rows[1:])))
    detail = f"**Fishing {level}**\n\n" + "\n".join(f"- {r}" for r in rows)
    return Plan(voice, detail, picks[0][1])
