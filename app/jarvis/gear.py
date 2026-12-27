"""Profile equipment and strictly sourced, single-stat progression on Horizon."""
from __future__ import annotations

import re
from dataclasses import dataclass

from jarvis.conversation import fold
from jarvis.knowledge.clean import Chunk
from jarvis.texts import say
from jarvis.tools.character import ERA_JOBS, _job_ok, _JOB_FULL
from jarvis.consistency import _wiki_flags


_SLOTS = {
    "ranged": r"ranged?(?: weapon)?|arme a distance|arc|canne(?: a peche)?|fishing rod",
    "sub": r"off ?hand|sub(?: weapon)?|shield|bouclier|main (?:gauche|secondaire)",
    "main": r"main ?hand|main weapon|weapon|arme(?: principale)?|main (?:principale|droite)|main",
    "ammo": r"ammo|ammunition|munitions?|fleches?|appats?|bait",
    "head": r"head|headgear|tete|casque|chapeau|hat|helm|helmet",
    "body": r"body(?: armor)?|chest(?:piece)?|torse|corps|plastron|tunique|robe",
    "hands": r"hands|gloves|mains|gants|moufles",
    "legs": r"legs|jambes|pantalon|pants",
    "feet": r"feet|boots|shoes|pieds|bottes|chaussures",
    "neck": r"neck|necklace|cou|collier|pendentif",
    "waist": r"waist|belt|ceinture|taille",
    "back": r"back|cape|dos|manteau",
    "ear": r"ears?|ear ?rings?|(?:boucles? (?:d )?)?oreilles?",
    "ring": r"rings?|bagues?|anneaux?",
    "all": r"gear|equipment|equipements?|stuff|loadout|armure|armor",
}
_SLOT = re.compile(r"\b(?:" + "|".join(f"(?P<{k}>{v})" for k, v in _SLOTS.items()) + r")\b")
_UPGRADE = re.compile(
    r"\b(?:upgrades?|upgrader|improve|better|replace|progression|amelior\w*|remplac\w*|"
    r"mieux|meilleur\w*|faire evoluer|quoi prendre (?:ensuite|apres)|what(?: s)? next|"
    r"change|changing|swap|switch out|replac\w*|recommend\w*|gearing|keep|worth keeping)\b")
_ASSESS = re.compile(r"\b(?:bien|bons?|bonnes?|adaptes?|adaptees?|correct\w*|utile\w*|vaut le coup|"
                     r"ca va|suffis\w*|avis|t en penses quoi|tu en penses quoi|good|decent|worth|suitable|"
                     r"too weak|outdated|any good|for my level|pour mon (?:niveau|level|lvl))\b")
_PERSONAL = re.compile(r"\b(?:my|mine|i|wearing|equipped|mon|ma|mes|j|je|moi|equipee?|je porte)\b")
_READ = re.compile(r"\b(?:what|which|show|tell|wearing|equipped|quoi|quels?|quelles?|"
                   r"qu est ce|qu ai je|qu y a t il|dis moi|donne moi|montre moi|liste|"
                   r"ce que (?:je porte|j ai)|je porte|j ai|je suis equipe)\b")
_PAIR_NUMBER = re.compile(r"\b(?:numero |number |n )?(1|2|une?|deux|premier|premiere|second|seconde|"
                          r"deuxieme|first|one|two|1er|1ere|2eme)\b")


def _number(q):
    m = _PAIR_NUMBER.search(q)
    if not m:
        return ""
    return "1" if m[1] in ("1", "un", "une", "premier", "premiere", "first", "one", "1er", "1ere") else "2"


def members(slot):
    if slot in ("ear", "ring"):
        return (slot + "1", slot + "2")
    return (slot,)


def assessing(question):
    q = re.sub(r"[^a-z0-9]+", " ", fold(question)).strip()
    return bool(_ASSESS.search(re.sub(r"^(?:(?:bon|ben|alors|bah|ok|jarvis) )+", "", q)))


def comparison_job(question):
    q = fold(question)
    hits = {code for name, code in _JOB_FULL.items()
            if re.search(rf"\b(?:{name}|{code.lower()})\b", q)}
    return next(iter(hits)) if len(hits) == 1 else ""


def context(state, question):
    """A brief job lookup should not discard an explicitly resumed gear topic."""
    if not state:
        return None
    last = state.last()
    if last and last.route in ("job_level", "profile_jobs") and re.search(
            r"\b(?:gear|equipment|rings?|earrings?|weapon|hand|upgrade|replace|gearing)\b", question, re.I):
        return next((t for t in reversed(state.turns()) if t.gear_slot), last)
    return last


def ambiguous_followup(question, previous):
    """Reserve model classification for short, otherwise unresolved references to gear."""
    q = fold(question)
    return bool(previous and previous.gear_slot and len(q.split()) <= 18
                and re.search(r"\b(it|this|that|them|these|those|one|ones)\b", q)
                and not re.search(r"\b(how much|price|where|drop|quest|mission|craft|skill|"
                                  r"obtain|buy|sell|source|coordinates|map|gil|lore|fishing)\b", q))


def budget(question):
    """A spending limit for this comparison only. Never change the saved balance."""
    m = re.search(r"\b(?:under|up to|less than|at most|within|budget(?: of)?|spend|for|i have)"
                  r"\s+([0-9]{1,3}(?:,[0-9]{3})+|[0-9]{1,10})\s*([km]?)\s*gil\b", fold(question))
    if m:
        return int(m[1].replace(",", "")) * {"": 1, "k": 1000, "m": 1000000}[m[2]]
    return None


def exp_ring(index, names):
    """Only use exact names from the Horizon comparison, never the retail trivia table."""
    if hasattr(index, "chunks_for_titles"):
        for p in index.chunks_for_titles(["Exp Rings"]).get("Exp Rings", []):
            if p.chunk.rank != 1 or p.chunk.section.casefold() != "comparison of rings":
                continue
            match = re.search(r"^Attribute\s*\|(.+)\nEXP Bonus\s*\|", p.chunk.text, re.M | re.I)
            if match:
                for name in match[1].split("|"):
                    if name.strip().casefold() in {n.casefold() for n in names}:
                        return name.strip(), p
    return None


def request(question, previous):
    """Recognise equipped items before any wiki, web or conversation routing."""
    q = re.sub(r"[^a-z0-9]+", " ", fold(question)).strip()
    q = re.sub(r"\b(ring|ear|earring|bague|anneau)([12])\b", r"\1 \2", q)
    prior = getattr(previous, "gear_slot", "")
    slots = [m.lastgroup for m in _SLOT.finditer(q)]
    slot = next((s for s in slots if s != "all"), "all" if slots else "")
    if slot in ("main", "sub") and re.search(r"\b(?:main|sub) ?job\b", q):
        return None
    if slot in ("main", "sub") and re.fullmatch(r"(?:what is |quel est |c est quoi )?(?:my|mon) (main|sub)", q):
        return None
    if (slot or prior) and budget(question) is not None and re.search(
            r"\b(?:what about|how about|budget|change|better|upgrade|replace|recommend)\b", q):
        return slot or prior, True
    number = _number(q)
    if prior in ("ring1", "ring2", "ear1", "ear2") and re.search(r"\b(?:l autre|the other one)\b", q):
        return prior[:-1] + ("1" if prior.endswith("2") else "2"), False
    if not slot and prior.rstrip("12") in ("ear", "ring") and number and len(q.split()) <= 6:
        slot = prior.rstrip("12")
    if slot in ("ear", "ring"):
        slot += number
    if re.search(r"\b(?:skills?|competence|technique|reputation|crafting|better than|mieux que|"
                 r"meilleure? que|prix|price|worth in gil|how much|where|acheter|trouver|what level|quel niveau)\b", q):
        return None
    if re.search(r"\b(?:fishing|peche)\b", q) and slot != "ranged":
        return None
    personal = _PERSONAL.search(q)
    follow = prior and re.match(r"^(?:and|et|what about|how about|sinon|aussi|pour)\b", q)
    if (slot or prior) and comparison_job(q) and re.search(
            r"\b(?:for (?:my |a )?|as (?:a )?|what about (?:the |my )?|gearing )", q):
        return slot or prior, True
    if prior and re.fullmatch(r"(?:and |what about |how about |for |more |i want )*(?:mp|mnd|int|mind|mana|healing|damage|accuracy|defense)(?: instead)?", q):
        return prior, True
    if slot and re.search(r"\b(?:which|what|should i|do i|would you|should we)\b", q) and re.search(
            r"\b(?:change|swap|replace|keep|wear instead|recommend)\b", q):
        return slot, True
    if prior and not slot and re.search(r"\b(?:it|them|that|those|these|this|one)\b", q) and _UPGRADE.search(q):
        return prior, True
    if _UPGRADE.search(q) or assessing(q):
        if slot and (personal or follow or prior or "gear progression" in q):
            return slot, True
        if prior and not slot and (assessing(q) or re.search(
                r"\b(?:it|this|that|them|what(?: s)? next|remplacer|mieux|ameliorer|"
                r"improve|upgrades?|progression|quoi prendre (?:ensuite|apres))(?: pour moi| now| ensuite)?$", q)):
            return prior, True
        return None
    if not slot and re.search(r"\b(?:je porte quoi|qu est ce que je porte|what am i wearing)\b", q):
        slot = "all"
    if not slot or re.search(r"\b(?:should|could|need|buy|dois|best|can i (?:wear|equip|use)|"
                             r"je peux (?:porter|equiper|utiliser)|what is a|what is the)\b", q):
        return None
    if (personal and _READ.search(q)) or follow or (prior and len(q.split()) <= 3) or (
            personal and re.fullmatch(r"(?:jarvis )?(?:et |and |what about |sinon )?(?:my|mon|ma|mes) (?:.+ )?(?:" +
                                      _SLOTS[slot.rstrip("12")] + r")(?: [12])?", q)):
        return slot, False
    return None


_FIELDS = re.compile(r"^(type|slot|weapon type|damage|delay|stats|level|jobs?):[ \t]*(.+)$", re.I | re.M)
_STAT = re.compile(r"\b(MND|INT|STR|DEX|AGI|VIT|CHR|MP|HP|DEF|Accuracy|Attack|Evasion|Cure potency)"
                   r"\s*([+-]?\d+)(%?)(?![\d.%])", re.I)
_CONDITION = re.compile(r"\b(?:latent|enchantment|set bonus|daytime|nighttime|full moon|during|garrison|assault|"
                        r"inside|outside|additional effect|while|when|under|vs\.|activated|augments)\b", re.I)
_MELEE = {"club", "staff", "dagger", "sword", "great sword", "hand-to-hand", "polearm",
          "axe", "great axe", "katana", "great katana", "scythe"}


@dataclass
class Item:
    chunk: Chunk
    slot: str
    family: str
    level: int
    stats: dict[str, int]
    description: str

    @property
    def name(self):
        return self.chunk.page_title


def _item(chunk):
    fields = {k.lower(): v.strip() for k, v in _FIELDS.findall(chunk.text)}
    if not re.fullmatch(r"[1-9]\d?", fields.get("level", "")) or int(fields["level"]) > 75:
        return None
    family = fields.get("weapon type", "").lower().rstrip("s")
    slot = fields.get("slot", "").lower()
    if family in _MELEE:
        slot = "main"
    elif family in ("archery", "marksmanship", "wind instrument", "string instrument"):
        slot = "ranged"
    elif slot == "shield":
        slot, family = "sub", "shield"
    elif slot == "range":
        slot = "ranged"
    if not slot:
        return None
    raw = fields.get("stats", "")
    stats = {}
    # Never count a later conditional or hidden effect as a permanent bonus.
    for match in _STAT.finditer(_CONDITION.split(raw, 1)[0]):
        if re.search(r"\b(?:ranged|magic|magical|pet:?|vs\.?)\s+$", raw[:match.start()], re.I):
            continue
        if match.string[match.end():].lstrip().startswith(("~", "–", "to ")):
            continue
        key, value, unit = match.groups()
        stats.setdefault(key.upper() + unit, int(value))
    description = []
    for key, label in (("damage", "DMG"), ("delay", "Delay")):
        if fields.get(key, "").isdigit():
            stats[label] = int(fields[key])
            description.append(f"{label} {fields[key]}")
    if raw:
        description.append(raw)
    return Item(chunk, slot, family, int(fields["level"]), stats, " · ".join(description))


def _priorities(job):
    preferences = {"WHM": ("CURE POTENCY%", "MND", "MP"), "BLM": ("INT", "MP"),
                   "RDM": ("INT", "MND", "MP"), "SMN": ("MP", "MND"), "BRD": ("CHR", "MP"),
                   "PLD": ("DEF", "VIT", "HP"), "RNG": ("AGI", "ACCURACY"),
                   "MNK": ("ACCURACY", "STR", "ATTACK"), "THF": ("DEX", "AGI", "ACCURACY")}
    if job == "BST":
        return ("CHR", "ACCURACY", "STR", "ATTACK")
    if job in ("WAR", "DRK", "SAM", "DRG", "NIN"):
        return ("ACCURACY", "STR", "ATTACK")
    return preferences.get(job, ())


def _metric(item, job):
    keys = _priorities(job) + ("DMG", "ACCURACY", "ATTACK", "STR", "DEX", "DEF",
                                        "MP", "HP", "VIT", "AGI", "EVASION", "INT", "MND", "CHR")
    return next((k for k in keys if k in item.stats and item.stats[k] >= 0), None)


def assess(index, info, equipped, lang):
    """Assess level and listed job independently. Missing stats never imply a bad piece."""
    data = index.chunks_for_titles(equipped.values()) if hasattr(index, "chunks_for_titles") else {}
    verdicts, sources = [], []
    for slot, title in equipped.items():
        candidates = [p for p in data.get(title, []) if p.chunk.rank == 1]
        for p in candidates:
            item = _item(p.chunk)
            if not item or item.slot != slot.rstrip("12"):
                continue
            sources.append(p)
            allowed = _job_ok(info, p.chunk.text)
            key = ("gear_job_mismatch" if allowed is False else
                   "gear_low" if info.main_level < item.level else
                   "gear_fit" if allowed else "gear_level_only")
            text = say(key, lang).format(item=title, job=info.main_job, need=item.level, level=info.main_level)
            detail = item.description
            if allowed is None:
                detail = (detail + " " + say("gear_unknown_jobs", lang)).strip()
            verdicts.append((text, detail))
            break
        else:
            verdicts.append((say("gear_no_stats", lang).format(item=title), ""))
    return verdicts, sources


@dataclass
class Progression:
    slot: str
    current: Item
    metric: str
    steps: list[Item]


def catalog(index):
    """Parse once per wiki revision. Never cache a player's equipment or level."""
    if not hasattr(index, "equipment_headers"):
        return {}
    version = getattr(index, "content_revision", None)
    cached = getattr(index, "_equipment_catalog", None)
    if cached and version is not None and cached[0] == version:
        return cached[1]
    items = {}
    for chunk in index.equipment_headers():
        if chunk.rank == 1 and (item := _item(chunk)):
            items[item.name.casefold()] = item
    if version is not None:
        index._equipment_catalog = version, items
    return items


def goal(question):
    words = {"mind": "MND", "mana": "MP", "defense": "DEF", "intelligence": "INT",
             "healing": "CURE POTENCY%", "damage": "DMG", "cure potency": "CURE POTENCY%"}
    m = re.search(r"\b(?:mp|hp|mnd|dex|str|int|agi|vit|accuracy|attack|mind|mana|defense|"
                  r"intelligence|healing|damage|cure potency)\b", fold(question))
    return words.get(m[0], m[0].upper()) if m else ""


def alternatives(index, info, slot, equipped, priority="", *, different_job=False):
    """Current-level alternatives. Keep unknown job eligibility distinct from verified fits."""
    items = catalog(index)
    current = [items[n.casefold()] for n in equipped.values() if n.casefold() in items]
    family = {item.family for item in current}
    if not current and slot in ("main", "sub", "ranged"):
        return []
    metrics = (priority,) if priority else _priorities(info.main_job)
    if not metrics and current:
        metrics = (_metric(current[0], info.main_job),)
    results = []
    for stat in metrics:
        if not stat:
            continue
        baseline = None if different_job else min((i for i in current if stat in i.stats),
                                                  key=lambda i: i.stats[stat], default=None)
        options = []
        for item in items.values():
            if (item.slot != slot.rstrip("12") or item.level > info.main_level or
                    (family and item.family not in family) or item.name in info.equipment.values()
                    or item.stats.get(stat, 0) <= (baseline.stats[stat] if baseline else 0)):
                continue
            allowed = _job_ok(info, item.chunk.text)
            if allowed is False:
                continue
            options.append((item, allowed is True))
        if options:
            options.sort(key=lambda t: (not t[1], -t[0].stats[stat], -t[0].stats.get("DEF", 0),
                                        t[0].level, t[0].name))
            choice, verified = options[0]
            results.append((stat, baseline, choice, verified))
    return results


def progression(index, info, slot):
    """Pick a strict improvement now, then the earliest two higher breakpoints.

    Only compare a stat printed on both items. Preserve weapon family and require
    explicit job eligibility. A larger minimum level is never itself an upgrade.
    """
    if (not hasattr(index, "equipment_headers") or info.main_job not in ERA_JOBS
            or not info.main_level or not 1 <= info.main_level <= 75):
        return []
    equipped = {k: v for k, v in info.equipment.items() if (slot == "all" or k in members(slot)) and v}
    if not equipped:
        return []
    wanted = {k.rstrip("12") for k in equipped}
    by_name = {k: item for k, item in catalog(index).items() if item.slot in wanted}
    routes = []
    for key, name in equipped.items():
        current = by_name.get(name.casefold())
        if (not current or current.slot != key.rstrip("12") or current.level > info.main_level
                or _job_ok(info, current.chunk.text) is False):
            continue
        metric = _metric(current, info.main_job)
        if not metric:
            continue
        best = {}
        for candidate in by_name.values():
            if (re.search(r"^races?:", candidate.chunk.text, re.I | re.M)
                    or candidate.slot != current.slot or candidate.family != current.family
                    or candidate.name in info.equipment.values()
                    or candidate.stats.get(metric, 0) <= current.stats[metric]
                    or _job_ok(info, candidate.chunk.text) is not True):
                continue
            if metric == "DMG" and (not current.stats.get("Delay") or
                                    not 0 < candidate.stats.get("Delay", 0) <= current.stats["Delay"]):
                continue
            threshold = max(info.main_level, candidate.level)
            if threshold not in best or candidate.stats[metric] > best[threshold].stats[metric]:
                best[threshold] = candidate
        steps = []
        prior = current
        for level in sorted(best):
            item = best[level]
            if metric == "DMG" and item.stats["Delay"] > prior.stats["Delay"]:
                continue
            if item.stats[metric] > prior.stats[metric]:
                steps.append(item)
                prior = item
                if len(steps) == 3:
                    break
        if steps:
            routes.append(Progression(key, current, metric, steps))
    return sorted(routes, key=lambda route: max(route.steps[0].level, info.main_level))


def obtain(index, routes, lang):
    """Include a local acquisition hint only when the item's own page supports it."""
    titles = [item.name for route in routes for item in route.steps]
    return acquisition(index, titles, lang)


def acquisition(index, titles, lang):
    hints = {}
    for title, passages in index.chunks_for_titles(titles).items():
        exclusive = any(_wiki_flags(p.chunk.text).get("ex") for p in passages if p.chunk.rank == 1)
        for passage in passages:
            c = passage.chunk
            if c.rank != 1:
                continue
            if not exclusive and _wiki_flags(c.text).get("ah") is True:
                hints.setdefault(title, "Auction House")
            if c.section.lower() == "bcnm":
                battle = re.search(r"^Name \| Zone \| Level[^\n]*\n([^|\n]+) \| ([^|\n]+) \| Level (\d+)\b",
                                   c.text, re.M)
                if battle:
                    hints[title] = say("gear_battle", lang).format(name=battle[1], zone=battle[2], level=battle[3])
            if c.section.lower().startswith("synthesis"):
                recipe = dict(re.findall(r"^(craft|cap|result|hq result):[ \t]*(.+)$", c.text, re.M))
                if not all(recipe.get(k) for k in ("craft", "cap", "result")):
                    continue
                if recipe.get("hq result") == title:
                    hints[title] = say("gear_hq", lang).format(**recipe)
                elif recipe["result"] == title:
                    hints[title] = say("gear_recipe", lang).format(**recipe)
            for header, key in ((r"Name \| Level \| Zone", "gear_drop"),
                                (r"Name \| Location", "gear_vendor")):
                row = re.search(r"^" + header + r"[^\n]*\n([^\n]+)", c.text, re.M | re.I)
                if row:
                    fields = [s.strip() for s in row[1].split("|")]
                    i = 2 if key == "gear_drop" else 1
                    if len(fields) > i and fields[0] and fields[i]:
                        hints[title] = say(key, lang).format(name=fields[0], zone=fields[i])
    return hints
