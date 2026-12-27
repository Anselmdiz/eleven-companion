"""Short source-backed answers that need neither embeddings nor a network request."""
from __future__ import annotations

import re
from dataclasses import dataclass

from jarvis import gear
from jarvis.consistency import _wiki_flags
from jarvis.knowledge.index import Passage
from jarvis.knowledge.refclean import _POST75
from jarvis.router import lore_subject
from jarvis.texts import say


@dataclass
class QuickAnswer:
    title: str
    mode: str
    spoken: str
    passages: list[Passage]
    detail: str


def _key(title):
    return re.sub("[^a-z0-9+]", "", title.casefold())


def _story(index, title, previous):
    from jarvis.card import lore_excerpt
    pages = [p for p in index.page_chunks(title) if p.chunk.rank == 1]
    if not pages:
        return None
    sections = {"", title.lower(), "overview", "description", "history", "culture", "background",
                "geography", "government", "military", "ducal guard"}
    excerpts = []
    for p in pages:
        if p.chunk.section.lower() not in sections:
            continue
        text = lore_excerpt(p.chunk.text, max_sentences=2).removeprefix("Description: ")
        if p.chunk.section.lower() in {"overview", "description"} and not re.search(
                r"\b(?:history|kingdom|war|founded|empire|ruled|once|ancient|years|centuries|past)\b", text, re.I):
            continue
        if (not text or "|" in text or _POST75.search(text) or len(text) > 550
                or not text.endswith((".", "!", "?")) or re.search(r"^(?:Type|Level|Location):", text, re.I)):
            continue
        excerpts.append((text, p))
    if not excerpts:
        return None
    follow = previous and previous.entity == title and previous.mode == "lore"
    previous_text = previous.spoken if follow else ""
    chosen = next((text for text, _ in excerpts if not previous_text or not text.startswith(previous_text[:100])), None)
    return QuickAnswer(title, "lore", chosen or say("lore_repeat").format(subject=title), [p for _, p in excerpts[:3]],
                       "\n\n".join(text for text, _ in excerpts[:3]))


def level_advice(question):
    q = question.replace("’", "'").strip(" .?!")
    return re.fullmatch(r"(?:what (?:should|can|could) i do(?: next)?|what(?:'s|s| is) the best "
                        r"thing (?:for me )?to do|where (?:should|can) i (?:level(?: up)?|get exp)) "
                        r"at my (?:current )?level(?: right now)?", q, re.I)


def party_camp(index, player):
    """Only recommend a regular party camp in the main job's listed range."""
    if not player or not player.main_level or not player.main_job:
        return QuickAnswer("", "plain", say("camp_profile"), [], say("camp_profile"))
    level = player.main_level
    options = []
    camps = index.page_chunks("EXP Camps") if hasattr(index, "page_chunks") else []
    for p in camps:
        if p.chunk.rank != 1 or not re.fullmatch(r"Level \d+[-–]\d+", p.chunk.section):
            continue
        for line in p.chunk.text.splitlines():
            fields = [s.strip() for s in line.split("|", 4)]
            if len(fields) < 4 or _POST75.search(line):
                continue
            span, zone, spot, mobs = fields[:4]
            bounds = re.fullmatch(r"(\d+)[-–](\d+)", span)
            cell = re.fullmatch(r"\(" + re.escape(zone) + r" ([A-P]-\d{1,2})\)", spot)
            if not bounds or not cell or not int(bounds[1]) <= level <= int(bounds[2]) <= 75:
                continue
            if re.search(r"\b(?:required?|requires|need|must|burn|solo|gate|door|pass|req|CoP)\b", line, re.I):
                continue
            target = re.split(r"[;(,]", mobs)[0].strip()
            if not target:
                continue
            score = (mobs.count(";"), abs(int(bounds[1]) + int(bounds[2]) - 2 * level))
            options.append((score, zone, cell[1], target, span, line, p))
    if not options:
        text = say("camp_unknown").format(job=player.main_job, level=level)
        return QuickAnswer("", "plain", text, [], text)
    options.sort(key=lambda row: row[0])
    _, zone, cell, target, span, _, _ = options[0]
    text = say("camp_advice").format(job=player.main_job, level=level, zone=zone,
                                     cell=cell, target=target, span=span)
    return QuickAnswer(zone, "plain", text, [row[-1] for row in options[:3]],
                       "\n\n".join(row[-2] for row in options[:3]))


_TIERS = {"2": "II", "two": "II", "too": "II", "3": "III", "three": "III",
          "4": "IV", "four": "IV", "5": "V", "five": "V", "6": "VI", "six": "VI"}
_TIER = "(" + "|".join(_TIERS) + ")"


def _spoken_title(name):
    prefix = re.fullmatch(r"(?:version|roman(?: numeral)?) " + _TIER + r" of (?:the )?(.+)", name, re.I)
    if prefix:
        return prefix[2] + " " + _TIERS[prefix[1].lower()]
    suffix = re.fullmatch(r"(.+?),? (?:(?:version|roman(?: numeral)?) )?" + _TIER, name, re.I)
    if suffix:
        return suffix[1] + " " + _TIERS[suffix[2].lower()]
    return name


def _festival(index, title, pages):
    """Match the reward side of a documented trade, never the prerequisite side."""
    if not any("Harvest Festival" in p.chunk.text for p in pages) or not hasattr(index, "titles"):
        return None
    guides = sorted((t for t in index.titles() if re.fullmatch(r"Harvest Festival \d{4}[ /]Guide", t)),
                    reverse=True)
    for guide in guides:
        parts = [p for p in index.page_chunks(guide) if p.chunk.rank == 1
                 and p.chunk.section in ("Trick or Treat", "What we know")]
        source = "\n".join(p.chunk.text for p in parts)
        trade = re.search(r"^wear (.+?) -> get " + re.escape(title) + r"[ \t]*$", source, re.I | re.M)
        treat = re.search(r"sweets such as (.+?) and trade it to the special Treat NPC:\s*(Trick [\w]+)", source)
        if not trade or not treat or not re.search(r"wear ONLY", source, re.I):
            continue
        text = say("festival_trade").format(event=guide.removesuffix("Guide").rstrip(" /"), base=trade[1], item=title,
                                            sweet=treat[1], npc=treat[2])
        cooldown = re.search(r"(\d+) minute cooldown inbetween trades", source)
        if cooldown:
            text += " " + say("festival_wait").format(minutes=cooldown[1])
        return QuickAnswer(title, "item", text, parts + pages, text)
    return None


def _obtain(index, title, pages, extended):
    event = _festival(index, title, pages)
    if event:
        return event
    if not any(gear._item(p.chunk) for p in pages):
        return None  # resource locations and job unlocks have their own routes
    hint = gear.acquisition(index, [title], "en").get(title)
    if hint:
        text = say("whm_ah" if hint == "Auction House" else "whm_obtain").format(item=title, hint=hint)
        flags = _wiki_flags("\n".join(p.chunk.text for p in pages))
        extra = []
        for p in pages:
            match = re.search(r"^Name \| Level \| Zone[^\n]*\n([^|\n]+) \| (\d+(?:[-–]\d+)?) \|", p.chunk.text, re.M)
            if match and match[1] in hint:
                extra.append(say("source_level").format(level=match[2]))
                break
        if flags.get("ex"):
            extra.append(say("source_ex"))
        elif flags.get("ah") and hint != "Auction House":
            extra.append(say("source_ah"))
        detail = " ".join([text, *extra])
        return QuickAnswer(title, "item", detail if extended else text, pages, detail)
    return None


def _structured(index, q):
    """Match complete titles before a quest can be shortened to an NPC name."""
    support = re.fullmatch(r"how (?:do|can) i unlock (?:my |a |the )?(?:sub ?job|support job)", q, re.I)
    quest = re.fullmatch(r"where (?:do|can) i (?:start|begin) (?:the quest )?(.+)", q, re.I)
    monsters = re.fullmatch(r"(?:which|what|list)(?: the)? (?:notorious monsters|nms)(?: are)? in (.+)", q, re.I)
    if not (support or quest or monsters):
        return None
    raw = "Support Job" if support else (quest or monsters)[1]
    title = index.match_title(raw, cutoff=95)
    if not title or _key(title) != _key(raw) or _POST75.search(title):
        return None
    pages = [p for p in index.page_chunks(title) if p.chunk.rank == 1]
    names = []
    for p in pages:
        text = p.chunk.text
        if support and p.chunk.section.lower() == "how to obtain" and "Level " in text:
            body = " ".join(text.removeprefix(title + " - " + p.chunk.section).split()).replace(" ,", ",")
            return QuickAnswer(title, "plain", body, [p], body)
        if quest:
            start = re.search(r"^Start: (.+)\nStart Location: (.+)$", text, re.M)
            if start:
                line = say("quest_start").format(title=title, npc=start[1], place=start[2])
                return QuickAnswer(title, "plain", line, [p], line)
        if monsters and p.chunk.section.lower().startswith("notorious monsters"):
            names.extend(re.findall(r"^Name: ([^;\n]+);", text, re.M))
    if names:
        names = list(dict.fromkeys(names))
        line = say("zone_nms").format(title=title, names=", ".join(names[:4]))
        return QuickAnswer(title, "plain", line, pages, "\n".join("- " + n for n in names))


def lookup(index, question, previous, extended=False):
    if not hasattr(index, "chunks_for_titles") or not hasattr(index, "match_title"):
        return None
    q = question.strip(" ?!.").replace("’", "'")
    result = _structured(index, q)
    if result:
        return result
    subject = lore_subject(q)
    if subject:
        title = index.match_title(subject, cutoff=85)
        if title and _key(subject) == _key(title) and not _POST75.search(title):
            return _story(index, title, previous)
        return None
    if (previous and previous.mode == "lore" and previous.entity and
            re.search(r"\b(?:search for (?:the )?lore|more (?:lore|history)|keep going|tell me more|what else)$", q, re.I)):
        return _story(index, previous.entity, previous)
    q = re.sub(r"^and ", "", q, flags=re.I)
    request = re.fullmatch(r"(?:(?:can you |could you )?tell me (?:more )?about|what is|what'?s|describe) "
                           r"(?:the |a |an )?(.+)", q, re.I)
    request = request or re.fullmatch(r"what does (?:the )?(.+) do", q, re.I)
    request = request or re.fullmatch(r"what level do i need to (?:wear|equip|use) (?:the )?(.+)", q, re.I)
    obtain = re.fullmatch(r"(?:(?:how|where) (?:do|can|would) i (?:unlock|obtain|get|acquire)|"
                          r"i (?:wanna|want to) get) (?:the |a |an )?(.+?)(?:,? how do i (?:do|get it))?", q, re.I)
    raw = (request or obtain)[1] if request or obtain else q
    if obtain and raw.lower() in ("it", "that", "this", "one"):
        if not previous or not previous.entity:
            return None
        raw = previous.entity
    name = _spoken_title(raw)
    if not request and not obtain and name == raw and not re.search(r" (?:II|III|IV|V|VI)$", name, re.I):
        return None
    ring = gear.exp_ring(index, [name]) if request else None
    if ring:
        item_name, source = ring
        text = say("exp_summary").format(item=item_name)
        return QuickAnswer(item_name, "item", text, [source], text)
    title = index.match_title(name, cutoff=95)
    if not title or _key(title) != _key(name) or _POST75.search(title):
        if request and re.fullmatch(r"(?:[\w'-]+ ){1,4}key", name, re.I) and not index.page_chunks(name):
            text = say("unknown_key").format(item=name)
            return QuickAnswer("", "plain", text, [], text)
        return None
    pages = [p for p in index.page_chunks(title) if p.chunk.rank == 1]
    if obtain:
        return _obtain(index, title, pages, extended) if pages else None
    for p in pages:
        item = gear._item(p.chunk)
        if not item or not item.description or not item.stats:
            continue
        stats = ", ".join(f"{key} {value:+d}" if key not in ("DMG", "Delay") else f"{key} {value}"
                          for key, value in list(item.stats.items())[:3])
        spoken = say("item_summary").format(item=title, level=item.level, stats=stats)
        effect = re.search(r'Enchantment "([^"\n]+)"', item.description)
        charges = re.search(r"^charges: (\d+)$", p.chunk.text, re.M)
        if effect and charges:
            spoken += " " + say("item_charges").format(effect=effect[1], charges=charges[1])
        hint = gear.acquisition(index, [title], "en").get(title)
        body = f"**{title} · Level {item.level}**\n\n{item.description}"
        if hint:
            body += "\n\n" + hint
        return QuickAnswer(title, "item", spoken, [p], body)
    return None
