"""White Mage guide. Only the editorial shortlist and strategies come from Classic.
Every item shown must match a Horizon item by exact name, slot, job and era.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from jarvis import gear
from jarvis.knowledge.clean import Chunk
from jarvis.knowledge.index import Passage
from jarvis.knowledge.refclean import _POST75
from jarvis.texts import say
from jarvis.tools.character import CharacterInfo, _job_ok, job_level


@lru_cache(maxsize=1)
def _guide():
    return json.loads((Path(__file__).resolve().parents[2] / "data/whm_guide.json").read_text(encoding="utf-8"))


_ROLES = {
    "rest": r"rest(?:ing)?|hmp|recover(?:ing)? mp|mp recovery",
    "ws": r"weapon skills?|hexa strike|black halo|retribution|spirit taker|ws",
    "melee": r"melee|solo(?:ing)?|tp|physical|farming",
    "debuff": r"debuffs?|enfeebl\w*",
    "repose": r"repose",
    "devotion": r"devotion",
    "utsusemi": r"utsusemi",
    "haste": r"haste set|haste gear",
    "general": r"general|all purpose|universal",
    "party": r"party|partying|heals?|healer|healing|cures?|curing",
}
_LABEL = {"party": "party healing", "melee": "melee", "rest": "resting", "general": "general use",
          "debuff": "enfeebling", "repose": "Repose", "devotion": "Devotion", "ws": "weapon skills",
          "utsusemi": "Utsusemi", "haste": "Haste"}
_WHM = re.compile(r"\b(?:white ?mage|w ?h ?m)\b")
_LEVEL = re.compile(r"\b(?:level|lvl?|at|whm|white mage|when i hit|once i hit|when i reach)\s*(\d{1,3})\b"
                    r"(?!\s*(?:gil|k\b))|\b(\d{1,3})\s*(?:whm|white mage)\b")
_ADVICE = re.compile(r"\b(?:should|best|good|recommend\w*|suggest\w*|upgrade\w*|progression|prioriti[sz]\w*|"
                     r"better|look for|aim for|focus on|replace|improve|worth|pick|need|advice|choose|want)\b")
_UNAVAILABLE = re.compile(r"coming soon|not (?:yet )?(?:available|implemented|obtainable)|unobtainable|"
                          r"not (?:currently )?on horizon|out of era", re.I)
_NOTES = {"Light Staff": "light", "Apollo's Staff": "light", "Dark Staff": "dark",
          "Pluto's Staff": "dark", "Pilgrim's Wand": "wand", "Cure Clogs": "clogs",
          "Medicine Ring": "latent", "Solace Ring": "solace", "Solace Ring +1": "solace",
          "Ether Ring": "ether", "Carect Ring": "carect", "Dia Wand": "dia", "Pixie Mace": "mace"}


def _note(name):
    return say("whm_" + _NOTES[name]) if name in _NOTES else ""


@dataclass
class Request:
    slot: str
    role: str
    level: int | None
    explicit: bool
    strategy: bool
    later: bool
    item: str
    goal: str
    explain: bool
    family: str
    obtain: bool
    after: str


@lru_cache(maxsize=1)
def _names():
    return sorted({n for t in _guide()["tables"] for row in t["rows"] for n in row["names"]},
                  key=len, reverse=True)


def request(question, last):
    q = question.lower().replace("’", "'").strip(" ?.!")
    follow = bool(last and last.mode.startswith("whm:"))
    whm = bool(_WHM.search(q))
    guide = bool(re.search(r"\b(?:guide|classicffxi|classic ffxi|fandom)\b", q))
    obtain = bool(follow and last.entity and last.entity != _guide()["title"] and re.fullmatch(
        r"(?:and )?(?:how|where) (?:do|can|would) i (?:get|find|buy|obtain|make) (?:it|that|one|that one|those)", q))
    if (gear.comparison_job(q) not in ("", "WHM") or re.search(
            r"\b(?:fishing|crafting|main job|sub job|job level|leveling|skill up|unlock)\b", q) or
            (not obtain and re.search(r"\b(?:where|how much|price|cost|drop|quest|missions?|am i wearing|do i have|"
                      r"have equipped|currently wearing|can i equip|can i wear|what level do i need|what level am i)\b", q))):
        return None
    role = next((k for k, pattern in _ROLES.items() if re.search(rf"\b(?:{pattern})\b", q)), "")
    slots = [m.lastgroup for m in gear._SLOT.finditer(q)]
    slot = next((s for s in slots if s != "all"), "all" if slots else "")
    family = ("staff" if re.search(r"\b(?:staffs?|staves)\b", q) else
              "club" if re.search(r"\b(?:clubs?|wands?|hammers?)\b", q) else "")
    if family or re.search(r"\bweapons\b", q):
        slot = "main"
    if "weapons and armor" in q:
        slot = "all"
    if re.search(r"\bgrips?\b", q):
        slot = "grip"
    if re.search(r"\b(?:set|build|wear|equip|gearing)\b", q) and not slot:
        slot = "all"
    stats = bool(re.search(r"\b(?:stats?|priorit(?:y|ies|ize|ise)|focus on)\b", q))
    later = bool(re.search(r"\b(?:next|after that|later|afterwards|after this)\b", q))
    level = _LEVEL.search(q)
    if follow and re.fullmatch(r"\d{1,3}", q):
        level = _LEVEL.search("level " + q)
    personal = bool(re.search(r"\b(?:my (?:current )?level|right now)\b", q))
    explain = bool(follow and last.entity and last.entity != _guide()["title"] and re.fullmatch(
        r"(?:and )?why(?: that(?: one)?| this one| that item| do you recommend (?:it|that))?", q))
    goal = gear.goal(q) if not role else ""
    resume = bool(follow and (role or level or later or personal or explain or goal or obtain))
    advice = bool(_ADVICE.search(q))
    if not (whm or follow or (slot and (guide or advice or role))):
        return None
    if not (guide or advice or (whm and (slot or stats)) or resume or (follow and (
            stats or re.match(r"^(?:and|what about|how about|for)\b", q)))):
        return None
    if not (guide or slot or stats or resume):
        return None
    if not (guide or advice or role or level or follow or stats) and re.search(r"\bmy\b", q):
        return None
    if not guide and re.search(r"\b(?:spells?|subjob|support job|farm gil)\b", q):
        return None
    named = ""
    if guide or (whm and advice) or (follow and "about" in q):
        named = next((n for n in _names() if n.lower() in q and
                      re.search(r"(?<!\w)" + re.escape(n.lower()) + r"(?![\w+])", q)), "")
        if not named and guide and re.search(r"\bsay about\b", q) and not (stats or role):
            named = "?"  # An unknown item is not a request for a general loadout.
    if explain or obtain:
        named = last.entity
    if not (slot or named or stats or follow or (whm and guide)):
        return None
    if whm and not role and not explain and not later:
        follow = False
    override = int(level[1] or level[2]) if level else (last.guide_level if follow and not personal else None)
    if guide and (level or personal) and not slot:
        slot = "all"
    if follow and not slot and not stats:
        slot = last.gear_slot
    strategy = not named and (stats or not slot or (role == "ws" and "gear" not in q))
    after = last.entity if follow and later and not level and last.gear_slot == slot else ""
    return Request(slot or "all", role or (last.mode[4:] if follow else "party"), override,
                   whm or follow or (guide and "classic" in q), strategy, later, named, goal, explain,
                   family, obtain, after)


@dataclass
class Pick:
    item: gear.Item
    verified: bool
    tags: list[str]
    role: str
    metric: str
    value: int
    benefit: str


def _benefit(item, role, goal):
    # Only unconditional bonuses can enter a comparison. Never assign a number to "enhances".
    stats = dict(item.stats)
    raw = item.description
    for label, pattern in (("MP while resting", r"(?:hmp|mp recovered while healing)"),
                           ("Haste", "haste"), ("Magic accuracy", "magic accuracy"),
                           ("Enfeebling skill", "enfeebling magic skill"), ("Divine skill", "divine magic skill")):
        m = re.search(r"\b" + pattern + r"\s*\+(\d+)(?![\d.~])", raw, re.I)
        if m and not re.search(r"latent|enchantment|set bonus|during|while equipped|when", raw, re.I):
            stats[label] = int(m[1])
    if re.search(r"\bEnhances Cure Potency\b", gear._CONDITION.split(raw, 1)[0], re.I):
        match = re.search(r'^"?Cure"? potency \+(\d+)%$', item.chunk.text, re.I | re.M)
        stats.setdefault("CURE POTENCY%", int(match[1]) if match else 0)
    # Magic accuracy does not improve the chance of hitting a target in melee.
    if re.search(r"\bmagic accuracy\b", raw, re.I):
        stats.pop("ACCURACY", None)
    if role == "melee" and item.slot == "main" and not goal and stats.get("DMG"):
        return 0, "DMG", stats["DMG"], f"{stats['DMG']} base damage"
    priorities = {
        "party": ("CURE POTENCY%", "MND", "MP"),
        "general": ("Haste", "MP", "MND"), "rest": ("MP while resting",),
        "melee": ("Haste", "ACCURACY", "ATTACK", "STR", "DEX", "DMG"),
        "ws": ("STR", "MND", "ACCURACY", "DMG"), "devotion": ("HP",),
        "debuff": ("Magic accuracy", "Enfeebling skill", "MND"),
        "repose": ("Divine skill", "Magic accuracy", "MND"),
        "haste": ("Haste",), "utsusemi": ("Haste", "EVASION"),
    }
    keys = (goal,) if goal else priorities[role]
    for pos, key in enumerate(keys):
        if key in stats and (stats[key] > 0 or (key == "CURE POTENCY%" and stats[key] == 0)):
            amount = stats[key]
            label = {"CURE POTENCY%": "Cure Potency", "DMG": "base damage"}.get(key, key)
            unit = "%" if key.endswith("%") or key == "Haste" else ""
            return pos, key, amount, (f"{amount}{unit} {label}" if amount else label)
    return len(keys), "", 0, ""


def _options(index, req, whm):
    catalog = gear.catalog(index)
    group = "melee" if req.role in ("melee", "ws", "utsusemi") else "party"
    options = {}
    for table in _guide()["tables"]:
        slot = table["slot"]
        if not req.item and (req.slot not in ("all", slot) or table["role"] not in (group, "either")):
            continue
        for row in table["rows"]:
            tags = row.get("tags", [])
            for name in row["names"]:
                if req.item and name != req.item:
                    continue
                it = catalog.get(name.casefold())
                if (not it or it.slot != ("sub" if slot == "grip" else slot)
                        or (req.family and not req.item and req.family != it.family)
                        or (req.family == "staff" and table["anchor"] == "Clubs")
                        or (req.family == "club" and table["anchor"] == "Staves")
                        or _UNAVAILABLE.search(it.chunk.text) or _POST75.search(it.name)):
                    continue
                ok = _job_ok(whm, it.chunk.text)
                if ok is False or ("race" in tags and not req.item):
                    continue
                pos, key, value, benefit = _benefit(it, req.role, req.goal)
                if not benefit and not req.item:
                    continue
                # Break MND ties with MP. For equivalent rings, follow the guide's later replacements.
                secondary = it.stats.get("MP", 0) if req.role == "party" and key == "MND" else 0
                score = (pos, -value, ok is not True, -secondary, -it.level if slot == "ring" else it.level)
                pick = Pick(it, ok is True, tags, table["role"], key, value, benefit)
                options.setdefault(slot, []).append((score, pick))
    return {slot: [p for _, p in sorted(rows, key=lambda x: x[0])] for slot, rows in options.items()}


def _obtain(index, item, hint):
    pages = [p for p in index.page_chunks(item.name) if p.chunk.rank == 1]
    for p in pages:
        quest = re.search(r"^Quest:\s*\n([^|\n]{1,140})$", p.chunk.text, re.M)
        if quest:
            hint = say("whm_quest").format(quest=quest[1])
            break
    hq = re.fullmatch(r"HQ of (.+) \(([^,]+), cap (\d+)\)", hint or "")
    if hq:
        text = say("whm_hq").format(item=item.name, base=hq[1], craft=hq[2], cap=hq[3])
    elif hint == "Auction House":
        text = say("whm_ah").format(item=item.name)
    else:
        text = say("whm_obtain" if hint else "whm_no_source").format(item=item.name, hint=hint)
    return Reply([text], text, pages, item)


@dataclass
class Reply:
    lines: list[str]
    body: str
    passages: list[Passage]
    focus: gear.Item | None = None


def answer(index, req, info, slot_names):
    if not req.explicit and (not info or info.main_job != "WHM"):
        return None
    level = req.level if req.level is not None else (job_level(info, "WHM", False)[1] if info else None)
    guide = _guide()
    tip = say("whm_" + req.role)
    source = Passage(Chunk(guide["title"], guide["url"], "Introduction", tip, 2), 1.0)
    tag = say("whm_tag").format(tag=say("base_game_tag"))
    if req.strategy:
        return Reply([tip, tag], tip, [source])
    if not level and not req.item and req.level is None:
        return Reply([say("whm_level")], say("whm_level"), [])
    if level is not None and not 1 <= level <= 75 and not req.item:
        return Reply([say("whm_cap")], say("whm_cap"), [])
    whm = CharacterInfo("", "WHM", level or 1, None, None)
    choices = _options(index, req, whm)
    worn = info.equipment if info and info.main_job == "WHM" else {}
    selected = []
    for slot, picks in choices.items():
        current = next((p for p in picks if p.item.level <= (level or 0)), None)
        after = next((p.item.level for p in picks if p.item.name == req.after), 0)
        later = min((p for p in picks if p.item.level > max(level or 0, after)),
                    key=lambda p: p.item.level, default=None)
        if req.item:
            selected.append((slot, picks[0], None))
        elif req.later:
            if later:
                selected.append((slot, later, None))
        elif current or later:
            selected.append((slot, current or later, later if current else None))
    if not selected:
        if not req.explicit:
            return None
        text = (say("whm_not_listed") if req.item == "?" else
                say("whm_absent").format(item=req.item) if req.item else
                say("whm_no_next" if req.later else "whm_empty"))
        return Reply([text], text, [source])
    selected.sort(key=lambda row: row[1].item.level > (level or 0))
    slot, pick, upcoming = selected[0]
    focus = pick.item
    if not req.explicit and focus.name in worn.values() and not upcoming and req.slot != "all":
        return None  # The wider Horizon catalogue may still have an upgrade.
    details = [f"**White Mage {level or ''} · {_LABEL[req.role]}**", tip, say("whm_source")]
    refs = []
    titles = [p.item.name for _, now, future in selected for p in (now, future) if p]
    hints = gear.acquisition(index, titles, "en")
    if req.obtain:
        return _obtain(index, focus, hints.get(focus.name))
    for group, now, future in selected:
        equipped = [worn[k] for k in gear.members(group) if k in worn]
        label = slot_names.get(group, group).title()
        details.append(f"\n**{label}**" + (" · Wearing " + ", ".join(equipped) if equipped else ""))
        for candidate in (now, future):
            if not candidate:
                continue
            it = candidate.item
            refs.append(Passage(it.chunk, 1.0))
            parts = [f"Level {it.level} · **{it.name}**", it.description]
            if not candidate.verified:
                parts.append(say("gear_unknown_jobs"))
            if "race" in candidate.tags:
                parts.append("Race-specific equipment")
            if "situational" in candidate.tags:
                parts.append("Situational")
            if "optional" in candidate.tags:
                parts.append("Optional in the guide")
            if _note(it.name):
                parts.append(_note(it.name))
            if it.name in hints:
                parts.append(hints[it.name])
            details.append("- " + " · ".join(filter(None, parts)))
    old = next((gear.catalog(index).get(worn[k].casefold()) for k in gear.members(slot) if k in worn), None)
    values = dict(item=focus.name, benefit=pick.benefit, need=focus.level, level=level)
    note = _note(focus.name)
    if req.item and note:
        first = say("whm_named_tip").format(note=note, **values)
    elif req.explain and pick.benefit:
        first = say("whm_why").format(**values) + " " + tip
    elif req.item:
        values.update(role={"party": "party play", "melee": "melee", "either": "shield use"}[pick.role],
                      benefit=f" with {pick.benefit}" if pick.benefit else "")
        first = say("whm_named").format(**values)
    elif focus.level > level:
        first = say("whm_next").format(**values)
    elif focus.name in worn.values():
        first = say("whm_keep").format(**values)
    elif (old and 0 < old.stats.get(pick.metric, 0) < pick.value and not pick.metric.endswith("%")
          and pick.metric != "DMG"):
        first = say("whm_compare").format(worn=old.name, old=old.stats[pick.metric], **values)
        refs.append(Passage(old.chunk, 1.0))
    else:
        first = say("whm_pick").format(**values)
    lines = [first]
    if not pick.verified:
        lines.append(say("whm_unknown").format(**values))
    elif upcoming and upcoming.verified and req.slot != "all" and not req.item:
        lines.append(say("whm_next").format(need=upcoming.item.level, item=upcoming.item.name,
                                             benefit=upcoming.benefit))
    return Reply(lines + [tag], "\n".join(details), refs + [source], focus)
