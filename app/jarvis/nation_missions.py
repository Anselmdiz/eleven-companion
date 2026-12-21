"""Use the public allegiance and rank only for nation missions, never as a job level."""
from __future__ import annotations

import re
from dataclasses import dataclass

from jarvis.conversation import fold
from jarvis.tools.character import NATIONS


def rank_number(info) -> str:
    m = re.fullmatch(r"(?:(?:rank|rang)\s*)?([1-9]\d?)", str(info.rank).strip(), re.I)
    return m[1] if m else ""


def relevant(question: str) -> bool:
    return bool(re.search(r"\b(?:missions?|(?:rank|rang)\s+\d+)\b", fold(question)))


def context(info) -> str:
    if not info or info.nation not in NATIONS.values():
        return ""
    number = rank_number(info)
    return (f"Nation: {info.nation}" + (f", Rank {number}" if number else "") +
            ". Active and completed missions are unknown. Never infer them from rank.")


def request(question: str, previous=None) -> str | None:
    q = fold(question).strip(" .?!")
    if re.search(r"\b(?:promathia|zilart|aht urhgan|cop|toau|roz|fishing|guild|craft|fame)\b", q):
        return None
    target = re.search(r"\b(?:get to|reach|rank up to|passer(?: au)?|atteindre(?: le)?) (?:rank|rang) (\d+)\b", q)
    if target:
        return "goal:" + target[1]
    follow = previous and previous.route in ("missions", "nation_rank")
    code = re.search(r"\b(\d{1,2})\s*[-–]\s*(\d{1,2})\b", q)
    if code and (follow or "mission" in q):
        if re.search(r"\b(?:i(?:'ve| have)? (?:just )?(?:finished|completed|done)|"
                     r"j'ai (?:deja )?(?:fini|termine|fait)|after|apres)\b", q[:code.start()]):
            return f"after:{code[1]}-{code[2]}"
        return f"{code[1]}-{code[2]}"
    if follow and re.fullmatch(r"(?:and |et )?(?:what now|what next|what's next|la suite|ensuite|mes missions|les missions|missions)", q):
        return "list"
    if re.search(r"\b(?:my (?:next |current |nation |national |rank )*missions?|"
                 r"mes (?:prochaines )?missions|ma (?:prochaine |nouvelle )?mission|"
                 r"(?:which|what) (?:nation )?missions? (?:can|should|do|am) i|"
                 r"quelles? missions? (?:pour|puis|dois|je|a mon)|"
                 r"missions? (?:for my rank|de ma nation|pour mon rang)|"
                 r"^(?:nation missions|missions de nation)(?: please)?$)\b", q):
        return "list"
    return None


@dataclass
class Mission:
    code: str
    name: str
    start: str
    rewards: str
    passages: list


def find(index, info, query: str, question: str) -> list[Mission]:
    if index is None or not context(info):
        return []
    nation = next((n for n in NATIONS.values() if fold(n) in fold(question)), info.nation)
    rank = rank_number(info)
    exact = "-" in query
    if not exact and nation != info.nation:
        return []
    if not rank and not exact:
        return []
    prefix = f"{nation} Mission "
    if query.startswith("after:"):
        previous = find(index, info, query[6:], question)
        if not previous:
            return []
        for page in previous[0].passages:
            nxt = re.search(r"^Next:\s*" + re.escape(prefix) + r"(\d+-\d+)", page.chunk.text, re.M)
            if nxt:
                following = find(index, info, nxt[1], question)
                if following:
                    following[0].passages.append(page)
                return following
        return []
    titles = [prefix + query] if exact else index.titles()
    result = []
    for title in titles:
        if not title.startswith(prefix):
            continue
        code = title[len(prefix):]
        if not exact and not re.fullmatch(rank + r"-\d+", code):
            continue
        pages = [p for p in index.page_chunks(title) if p.chunk.rank == 1 and p.chunk.page_title == title]
        text = "\n".join(p.chunk.text for p in pages)
        fields = dict(re.findall(r"^(Mission Name|Start|Rewards?):[ \t]*(.+)$", text, re.M))
        if not fields.get("Mission Name"):
            continue
        reward = fields.get("Rewards", fields.get("Reward", ""))
        if query.startswith("goal:") and not re.search(r"\bRank\s+" + query[5:] + r"\b", reward, re.I):
            continue
        result.append(Mission(code, fields["Mission Name"], fields.get("Start", ""), reward, pages))
    return sorted(result, key=lambda x: int(x.code.split("-")[1]))
