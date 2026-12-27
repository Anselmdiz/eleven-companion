"""One question → a stream of events (spoken sentences, window detail, map marks, timings).

Threads per turn:
  - worker: route → retrieve (wiki / web / price) → LLM stream → events into a queue;
  - watchdog: relays the caller's cancel to the turn, and at `hard_cap_s` says `too_slow`
    if no answer sentence has been spoken yet, then stops the turn.
`run()` itself only drains the queue, so the caller sees events as soon as they exist.
A single lock guards "has an answer been spoken" vs "the turn is stopped": no Say can
come out after a cancel or after `too_slow`.
"""
from __future__ import annotations

import dataclasses
import queue
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Iterator, Protocol, Union

import httpx
from rapidfuzz import fuzz

from jarvis import conversation as conv
from jarvis import directions, gear, locations, nation_missions
from jarvis.knowledge import advice, quick, whm
from jarvis import craft_answers
from jarvis import graph_answers
from jarvis import understand
from jarvis import agent as agent_loop
from jarvis.agent_tools import ToolBox
from jarvis.llm import ToolsUnsupported
from jarvis.config import Config
from jarvis.consistency import check_item, conflict_warning, precedence_key
from jarvis.knowledge.clean import Chunk
from jarvis.knowledge.index import Passage, WikiIndex
from jarvis.llm import split_sentences
from jarvis.logs import get_logger
from jarvis.prompts import NO_ANSWER, build_messages
from jarvis.router import PRICE_RE, _STRONG_PRICE, Route, price_item, route as default_route
from jarvis.texts import say
from jarvis.router import needs_clarify, own_item, own_job, self_question
from jarvis.tools.character import (CharacterInfo, JobUnlock, LevelComparison,
                                      character_context, compare_level, job_unlock,
                                      job_unlock_question, level_question, job_lookup, job_level,
                                      unlock_verdict)

log = get_logger(__name__)

MAX_SPOKEN_SENTENCES = 3
MAX_SPOKEN_PRACTICAL = 5  # "how do I / fastest way / where can I": place, setup, cap, tip
# global.md precision rule: 1-3 spoken sentences by default, more only when steps or exact
# values need it. Per wiki mode: explain = the practical takeaway (3); lore = 2-3 sentences
# of context; "la suite" of a lore answer = the full story (6).
SPOKEN_LIMITS = {"plain": MAX_SPOKEN_SENTENCES, "practical": MAX_SPOKEN_PRACTICAL,
                 "explain": 3, "lore": 3, "lore_full": 6}
# Settings "short": one sentence less (two for the long modes); a sentence past that cap is
# still spoken (up to the normal cap) when it carries an exact value: precision wins.
SHORT_LIMITS = {"plain": 2, "practical": 3, "explain": 2, "lore": 2, "lore_full": 4}
# Settings "long": up to 5 sentences (more for how-to and the full lore); "full": the whole
# answer is spoken, no sentence cap (the hard cap on generation time still applies).
LONG_LIMITS = {"plain": 5, "practical": 7, "explain": 5, "lore": 5, "lore_full": 8}
FULL_LIMIT = 1000
ANSWER_LENGTHS = ("short", "normal", "long", "full")
_EXACT_VALUE = re.compile(r"\d|\b[A-Q]-\d{1,2}\b")
DETAIL_BULLETS = {"explain": 8, "lore": 6, "lore_full": 6}
FACTS_LATE_WAIT_S = 2.0  # official item facts that miss the LLM start: conflict check after
FILLER_AFTER_S = None  # Stay silent while waiting unless a caller explicitly opts in.
_WATCHDOG_POLL_S = 0.05


# ---- events -----------------------------------------------------------------
@dataclass(frozen=True)
class Say:
    text: str
    lang: str
    turn_id: int = 0


@dataclass(frozen=True)
class Source:
    title: str
    url: str
    rank: int


@dataclass(frozen=True)
class Detail:
    markdown: str
    sources: list[Source] = field(default_factory=list)
    # follow-up turns: the entity Eleven Companion understood ("Moat Carp"), shown in small text
    resolved_entity: str | None = None
    places: list[dict] = field(default_factory=list)


@dataclass(frozen=True)
class MapMarks:
    zone: str
    cells: list[str]
    targets: tuple[str, ...] = field(default=(), kw_only=True)

    def message(self) -> dict:
        event = {"type": "map", "zone": self.zone, "cells": list(self.cells)}
        if self.targets:
            event["targets"] = list(self.targets)
        return event


@dataclass(frozen=True)
class Done:
    timings: dict


Event = Union[Say, Detail, MapMarks, Done]


# ---- injected tools (implemented in Tasks 5, 6, 8) -----------------------------
class PriceInfoLike(Protocol):
    item: str
    median: int | None
    stack_median: int | None
    last_sale_iso: str | None
    url: str


class PriceSource(Protocol):
    def available(self) -> bool: ...
    def lookup(self, item: str, timeout: float) -> PriceInfoLike | None: ...


class WebResultLike(Protocol):
    title: str
    url: str
    snippet: str
    rank: int


class CharacterSource(Protocol):
    """jarvis.tools.character.CharacterClient."""
    name: str
    status: str | None  # "ok" | "not_found" | "down" | None (not fetched yet)

    def peek(self) -> CharacterInfo | None: ...
    def prefetch(self) -> None: ...
    def get(self, timeout: float = 2.0) -> CharacterInfo | None: ...


WebSearch = Callable[[str, float], list[WebResultLike]]
MapLookup = Callable[[str], Union[MapMarks, None]]
# router(question, index) or router(question, index, has_character_context=True): the
# keyword is passed only when a character is loaded, so 2-argument routers still work.
Router = Callable[..., Route]


class ChatModel(Protocol):
    def stream(self, messages: list[dict], cancel: threading.Event) -> Iterator[str]: ...


_END = object()
_MD = re.compile(r"[*_`#>]+|^\s*[-•]\s+|\[(\d+)\]")


def _speakable(s: str) -> str:
    return re.sub(r"\s{2,}", " ", _MD.sub("", s)).strip()


def _dedupe_sources(passages: list[Passage]) -> list[Source]:
    seen, out = set(), []
    for p in passages:
        if p.chunk.url not in seen:
            seen.add(p.chunk.url)
            out.append(Source(p.chunk.page_title, p.chunk.url, p.chunk.rank))
    return out


def spoken_limit(mode: str, question: str, length: str = "normal") -> int:
    """How many sentences are spoken, by wiki mode and intent (precision rule);
    length (Settings): "short" gives the lower cap, "long" a higher one, "full" no cap."""
    if length == "full":
        return FULL_LIMIT
    table = {"short": SHORT_LIMITS, "long": LONG_LIMITS}.get(length, SPOKEN_LIMITS)
    if mode in table and mode not in ("plain", "practical"):
        return table[mode]
    return table["practical"] if conv.practical(question) else table["plain"]


_DATE = re.compile(r"\b(?:\d{1,2} )?(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|"
                   r"june?|july?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|"
                   r"dec(?:ember)?)\.? (?:\d{1,2}, )?(?:19|20)\d{2}\b|\b(?:19|20)\d{2}-\d{2}-\d{2}\b|"
                   r"\b(?:200[2-9]|201\d|202\d)\b", re.I)


def source_date(text: str) -> str | None:
    m = _DATE.search(text or "")
    return m.group(0) if m else None


def provenance(src: Source, lang: str = "en", dated: bool = False) -> str:
    """Horizon / Horizon forum / 75 era / retail, may differ (coherence addendum, 4 tiers:
    Horizon > 75-era evidence > BG-Wiki and retail wikis > forum comments)."""
    u = src.url.lower()
    if dated:
        return say("prov_era75", lang)
    if "api.horizonxi.com" in u or (src.rank == 1 and "reddit.com" not in u and "forum" not in u):
        return say("prov_horizon", lang)
    if src.rank == 1:
        return say("prov_forum", lang)
    return say("prov_retail", lang)


def _detail_md(body: str, sources: list[Source], lang: str = "en",
               dates: dict | None = None, era75: bool = False) -> str:
    """dates: url -> date shown with the source ("FFXIAH comment, 1 Nov 2007"); era75: those
    dates are before a level-cap raise date an indexed source states (75-era evidence)."""
    if not sources:
        return body
    dates = dates or {}
    lines = [body, "", "**Sources**"]
    for s in sources:
        d = dates.get(s.url)
        title = f"{s.title}, {d}" if d else s.title
        lines.append(f"- [{title}]({s.url}) ({provenance(s, lang, dated=bool(d) and era75)})")
    return "\n".join(lines)


def _bullets(sentences: list[str], n: int) -> str:
    return "\n".join(f"- {x.strip()}" for x in sentences[:n] if x.strip())


class _Bg:
    """A value computed on a daemon thread (official item facts, bazaars): never blocks the
    caller; wait(t) gives it, or None when not ready in time."""

    def __init__(self, fn: Callable[[], object], name: str = "bg"):
        self._ev = threading.Event()
        self.value = None

        def work() -> None:
            try:
                self.value = fn()
            except Exception as e:  # noqa: BLE001
                log.warning("%s failed: %s", name, e)
            finally:
                self._ev.set()
        threading.Thread(target=work, daemon=True, name=name).start()

    def ready(self) -> bool:
        return self._ev.is_set()

    def wait(self, timeout: float):
        self._ev.wait(max(0.0, timeout))
        return self.value if self._ev.is_set() else None


def item_db_passage(facts: dict, name: str) -> Passage | None:
    """Official HorizonXI item facts as a rank-1 passage (precedence tier 0)."""
    if not isinstance(facts, dict) or not facts.get("id"):
        return None
    lines = [f"{name}: {str(facts.get('desc') or '').strip()}".rstrip(": ")]
    for k, label in (("rare", "Rare"), ("ex", "Exclusive"), ("ah", "Auction House")):
        if facts.get(k) is not None:
            lines.append(f"{label}: {'yes' if facts.get(k) else 'no'}")
    st = facts.get("stackable")
    if st is not None and not isinstance(st, bool):
        lines.append(f"stack size: {st}")
    from jarvis.tools.horizon_api import item_url
    url = item_url(str(facts.get("name") or name))
    return Passage(Chunk(say("item_db_title", "en"), url, "Item", "\n".join(lines), 1), 1.0, 1.0)


def facts_stack(facts) -> int | None:
    if not isinstance(facts, dict):
        return None
    st = facts.get("stackable")
    if isinstance(st, bool) or st is None:
        return None
    try:
        n = int(st)
    except (TypeError, ValueError):
        return None
    return n if n > 1 else None


def _gil(n: int, lang: str) -> str:
    s = f"{n:,}"
    return s


def price_sentence(info: PriceInfoLike, lang: str) -> str | None:
    """The exact median sale price(s), never "about" (precision rule)."""
    m, st = info.median, info.stack_median
    if m is None and st is None:
        return None
    parts = []
    if m is not None:
        parts.append(f"{info.item}'s median price is {_gil(m, lang)} gil")
    if st is not None:
        parts.append(f"{_gil(st, lang)} gil a stack" if parts
                     else f"A stack of {info.item} has a median price of {_gil(st, lang)} gil")
    return ", ".join(parts) + "."


def _qty_word(n: int, lang: str) -> str:
    return str(n)


def price_extras(info: PriceInfoLike, qty: int | None, lang: str) -> list[str]:
    """Stock (if the source has it), the budget for `qty` (computed here, never by the LLM)
    and the Auction House category as a short tip."""
    out = []
    stock = getattr(info, "stock", None)
    if isinstance(stock, int) and not isinstance(stock, bool):
        out.append(say("price_stock", lang).format(n=stock))
    if qty and qty > 1 and info.median is not None:
        out.append(say("price_budget", lang).format(total=_gil(info.median * qty, lang), qty=qty))
    cat = getattr(info, "category", None)
    if isinstance(cat, str) and cat.strip():
        out.append(say("price_category", lang).format(cat=cat.strip()))
    return out


_REUSABLE = re.compile(r"\b(?:(?:is|are)\s+not\s+(?:consumed|used up|lost|expended)|"
                       r"(?:isn't|aren't)\s+(?:consumed|used up|expended)|not\s+consumed|"
                       r"reusable|can be reused|used indefinitely|never (?:consumed|used up))\b",
                       re.I)
_CONTRAST = re.compile(r"\b(?:unlike|whereas|while|contrairement|alors que|tandis que|"
                       r"a la difference|but not)\b")
_SUBJECT_LEAD = re.compile(r"^[\s*:#-]*(?:(?:the|a|an|le|la|les|l'|un|une|des)\s+)?")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


def reusable_in_sources(index, item: str) -> str | None:
    """The URL of a wiki sentence saying `item` (or its kind: "Lures" for "Fly Lure") is not
    used up: the premise check for "99 Fly Lures", from the sources only, never from the
    model's memory."""
    if index is None or not item:
        return None
    words = conv.fold(item).split()
    kinds = {conv.fold(item)} | ({words[-1], words[-1] + "s"} if len(words[-1]) >= 4 else set())
    found: list = []
    for query in (item, f"{words[-1]}s used indefinitely consumed"):
        try:
            found += index.search(query, k=4)
        except Exception:  # noqa: BLE001
            return None
    for p in found:
        for sent in _SENT_SPLIT.split(p.chunk.text):
            low = _SUBJECT_LEAD.sub("", conv.fold(sent), count=1)
            if _CONTRAST.search(low) or not _REUSABLE.search(sent):
                continue
            # the item (or its kind) must be the sentence's subject: "Lures can be used ..."
            if any(re.match(rf"{re.escape(k)}\b", low) for k in kinds):
                return p.chunk.url
    return None


_STACKABLE = re.compile(r"^\s*stackable\s*[:=]\s*(\d+)", re.I | re.M)


def stack_size(index, item: str) -> int | None:
    """The item page's "stackable: N" (None when unknown: then no stack quantity)."""
    if index is None or not item:
        return None
    try:
        ps = index.search(item, k=4)
    except Exception:  # noqa: BLE001
        return None
    for p in ps:
        if conv.fold(p.chunk.page_title) == conv.fold(item):
            m = _STACKABLE.search(p.chunk.text)
            if m:
                return int(m.group(1))
    return None


def web_passages(results: list[WebResultLike]) -> list[Passage]:
    out = []
    for i, r in enumerate(results):
        text = (getattr(r, "snippet", "") or "").strip()
        if not text:
            continue
        out.append(Passage(Chunk(r.title, r.url, "web", text, int(r.rank)), 1.0 / (i + 1)))
    return out


# ---- questions about the player's own character -----------------------------------
_SLOT_NAMES = {
    "en": {"main": "main hand", "sub": "off hand", "ranged": "ranged", "ammo": "ammo",
           "head": "head", "neck": "neck", "ear1": "ear 1", "ear2": "ear 2", "body": "body",
           "ear": "earrings", "ring": "rings",
           "hands": "hands", "ring1": "ring 1", "ring2": "ring 2", "back": "back",
           "waist": "waist", "legs": "legs", "feet": "feet"},

}


def _gap(n: int, lang: str) -> str:
    return f"{n} level" + ("" if n == 1 else "s")


JUST_BELOW = 3  # "just below" a level range up to this many levels


def comparison_sentence(c: LevelComparison, lang: str) -> str:
    """The spoken answer to "can I wear / go ..." from the comparison alone."""
    v = dict(item=c.title, job=c.job, level=c.level, need=c.need, lo=c.lo, hi=c.hi)
    lv = c.level
    if c.lo is not None:
        if lv < c.lo:
            gap = c.lo - lv
            key = "cmp_range_just_below" if gap <= JUST_BELOW else "cmp_range_below"
        elif lv > c.hi:
            gap, key = lv - c.hi, "cmp_range_above"
        else:
            gap, key = 0, "cmp_range_within"
        return say(key, lang).format(gap=_gap(gap, lang), **v)
    short = lv < c.need
    gap = _gap(c.need - lv, lang)
    if c.kind == "req":  # the whole requirements line, then the level part
        return say("cmp_req_short" if short else "cmp_req_met", lang).format(
            gap=gap, req=c.requirements, **v)
    if c.job_ok is False:  # the job verdict first: the level does not matter
        return say("cmp_job_no_short" if short else "cmp_job_no_meets", lang).format(**v)
    return say("cmp_short" if short else "cmp_meets", lang).format(gap=gap, **v)


def unlock_sentence(u: JobUnlock, player: CharacterInfo | None, lang: str) -> str:
    if player is not None and u.abbr and player.jobs.get(u.abbr, 0) >= 1 and not u.starting:
        return say("job_already", lang).format(job=u.job, abbr=u.abbr,
                                               jlevel=player.jobs[u.abbr])
    if u.starting:
        return say("job_starting", lang).format(job=u.job)
    v = dict(job=u.job, quest=u.quest, req=u.requirements)
    verdict = unlock_verdict(u, player) if player is not None else None
    if verdict is None:  # no single character level in the line: requirements, no verdict
        return say("unlock_req", lang).format(**v)
    vjob, lv, met = verdict
    if lv <= 0:  # the line names a job the player does not have ("Level 30 Ninja")
        return say("unlock_req_job_missing", lang).format(pjob=vjob, **v)
    key = "unlock_req_met" if met else "unlock_req_short"
    return say(key, lang).format(pjob=vjob, level=lv,
                                 gap=_gap(max(0, (u.level_needed or 0) - lv), lang), **v)


def _sq(s: str) -> str:
    return re.sub(r"[^a-z0-9+]", "", s.lower())


def own_sentence(info: CharacterInfo | None, item: str, lang: str) -> str:
    """"Do I own X?": yes only when X is equipped (the one thing the public profile shows)."""
    if info is not None and item:
        for name in info.equipment.values():
            if _sq(name) == _sq(item) or _sq(name.replace("'", "")) == _sq(item):
                return say("own_equipped", lang).format(item=name)
    return say("inventory_unknown", lang)


def self_sentence(info: CharacterInfo, topic: str, lang: str) -> tuple[str, str]:
    """(spoken sentence, window markdown) for "what level am I" / "my jobs" / "my gear"."""
    if topic in ("rank", "nation"):
        rank = nation_missions.rank_number(info)
        if topic == "nation":
            key = "nation_here" if info.nation else "nation_missing"
        else:
            key = ("rank_here" if info.nation else "rank_only") if rank else "rank_missing"
        text = say(key, lang).format(rank=rank, nation=info.nation)
        return text, text
    main = f"{info.main_job} {info.main_level}"
    sub = f"{info.sub_job} {info.sub_level}" if info.sub_job else None
    others = info.other_jobs()
    names = _SLOT_NAMES["en"]
    rows = [f"**{info.name}**: {info.job_string}"]
    rows += [f"- {j} {lv}" for j, lv in others]
    if topic == "name":
        extra = ", ".join(x for x in (info.nation, info.rank) if x)
        text = f"Your character is {info.name}, {main}" + (f" ({extra})." if extra else ".")
        return text, "\n".join(rows)
    if topic == "weapon":
        w = info.equipment.get("main")
        if not w:
            text = "I can't see a weapon on your profile."
        else:
            text = f"Your main weapon is {w}."
        return text, text
    if topic == "equip":
        if not info.equipment:
            text = "I can't see any gear on your profile."
            return text, text
        rows = [f"**{info.name}**"] + [f"- {names.get(s, s)}: {n}" for s, n in info.equipment.items()]
        key = [s for s in ("main", "sub", "body") if s in info.equipment] or \
            list(info.equipment)[:2]
        parts = [info.equipment[s] for s in key]
        items = (", ".join(parts[:-1]) + say("gear_and", lang) if len(parts) > 1 else "") + parts[-1]
        text = say("gear_summary", lang).format(items=items)
        return text, "\n".join(rows)
    if topic == "jobs":
        jobs = [main] + [f"{j} {lv}" for j, lv in others]
        rows = [f"**{info.name}**"] + [f"- {job}" for job in jobs]
        listed = jobs[:4]
        if len(jobs) > 4:
            listed.append(say("jobs_more", lang).format(count=len(jobs) - 4))
        value = (", ".join(listed[:-1]) + say("gear_and", lang) if len(listed) > 1 else "") + listed[-1]
        return say("jobs_list", lang).format(jobs=value), "\n".join(rows)
    text = say("active_jobs" if sub else "active_main", lang).format(main=main, sub=sub)
    return text, "\n".join(rows)


# ---- spoken lists ------------------------------------------------------------------
MAX_LIST_ITEMS = 4
_ITEM_WORDS = 4  # a list item is a short name: "Northern San d'Oria", "Temple of Uggalepih"
_SEP = re.compile(r",\s+")
_CONJ = re.compile(r"^(?:and|or|et|ou)\s+", re.I)
_ARTICLE = re.compile(r"^(?:a|an|the|le|la|les|l'|un|une|des|du)\s*", re.I)
_LAST_SPLIT = re.compile(r"\s+(?:and|or|et|ou)\s+", re.I)
_MORE = {"en": "and {n} more"}
_AND = {"en": "and"}


def _is_item(x: str) -> bool:
    """A short proper name ("Bastok Markets", "a Tiphia Sting", "Zone 12"), not a clause
    ("talk to Isacio", "many more places with bait")."""
    words = x.split()
    if not words or len(words) > _ITEM_WORDS:
        return False
    core = _ARTICLE.sub("", x).strip()
    return bool(core) and (core[0].isupper() or core[0].isdigit())


def _split_items(segs: list[str], ends: bool) -> tuple[list[str], list[str]]:
    """(items, tail): the leading short-name items, and the raw segments from the first
    one that is not a name (spoken as they are)."""
    items: list[str] = []
    for i, raw in enumerate(segs):
        seg = _CONJ.sub("", raw.strip().rstrip(".!?…,").strip())
        parts = [seg]
        if ends and i == len(segs) - 1:
            parts = [x for x in _LAST_SPLIT.split(seg) if x]
        if not parts or not all(_is_item(x) for x in parts):
            return items, segs[i:]
        items.extend(parts)
    return items, []


class ListCapper:
    """Speak at most MAX_LIST_ITEMS items of a long list (6 or more), then "and N more".

    Works on the pieces of split_sentences: whole sentences, or comma-flushed fragments
    (ending with ","). A list is a run of short proper names after the lead ("You can fish
    it in Al Zahbi"); instructions and other clauses are never cut. The items spoken are the
    real items; a single left-over item is spoken rather than counted ("and 1 more" never);
    words after the list (the tail) are spoken too. The model is asked to do this itself
    (prompt rule 6) but does not always obey; the full text still goes to the window."""

    def __init__(self, lang: str):
        self.more = _MORE.get(lang, _MORE["en"])
        self.conj = _AND.get(lang, "and")
        self._reset()

    def _reset(self) -> None:
        self.count = 0       # items seen in the current sentence
        self.held: list[str] = []  # items not spoken (after the cut)
        self.capped = False
        self.plain = False   # not (or no longer) a list: speak as is
        self.started = False

    def _closing(self) -> str:
        if len(self.held) == 1:
            return f"{self.conj} {self.held[0]}"
        return self.more.format(n=len(self.held))

    def feed(self, piece: str) -> list[str]:
        frag = piece.endswith(",")
        first = not self.started
        self.started = True
        out: list[str] = []
        if self.plain:
            out = [piece]
        else:
            segs = [x for x in _SEP.split(piece.rstrip(",")) if x.strip()]
            lead, rest = (segs[0], segs[1:]) if first else ("", segs)
            items, tail = _split_items(rest, ends=not frag)
            tail_txt = ", ".join(tail)
            if frag and tail_txt:
                tail_txt += ","
            if self.capped:
                self.held += items
                if tail or not frag:
                    end = self._closing()
                    out = [f"{end}, {tail_txt}" if tail else f"{end}."]
                    self.capped, self.plain = False, True
            else:
                before = self.count
                self.count += (1 if first else 0) + len(items)
                if self.count <= MAX_LIST_ITEMS + 1:  # 5 items: say them all
                    out = [piece]
                    if tail:
                        self.plain = True
                else:
                    room = max(0, MAX_LIST_ITEMS - before - (1 if first else 0))
                    head = ([lead] if first else []) + items[:room]
                    self.held = items[room:]
                    text = ", ".join(head)
                    if frag and not tail:
                        self.capped = True
                        out = [text + ","] if text else []
                    else:
                        end = self._closing()
                        end = f"{end}, {tail_txt}" if tail else f"{end}."
                        out = [f"{text}, {end}" if text else end]
                        self.plain = True
        if not frag:
            self._reset()
        return out


def cap_lists(pieces: list[str], lang: str) -> list[str]:
    c = ListCapper(lang)
    return [x for p in pieces for x in c.feed(p)]


# ---- conversation helpers -----------------------------------------------------------
# "how much damage / level / HP": not a price question even with a named item
_NOT_PRICE = re.compile(r"\b(?:damage|dmg|stats?|level|lvl|niveau|hp|mp|delay|defense|def|"
                        r"accuracy|acc|attack|degats|vitesse|speed|exp|xp)\b", re.I)
_CAP_SENT = re.compile(r"[^.\n]*level cap[^.\n]*", re.I)
_CAP_UP = re.compile(r"\b(?:raised|increased|went up|lifted)\b", re.I)
_ABOVE_75 = re.compile(r"\b(?:to|until|up to)\s+(?:level\s+)?(?:7[6-9]|[89]\d)\b|"
                       r"\b(?:above|beyond|past|over)\s+(?:level\s+)?75\b", re.I)
_CAP_DATE = re.compile(r"(?:(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\w*\.? "
                       r"(?:\d{1,2}, )?)?(?:19|20)\d{2}", re.I)
_YEAR = re.compile(r"\b((?:19|20)\d{2})\b")


def level_cap_raise(index) -> tuple[str, str] | None:
    """(date, url) of the level-cap raise above 75, only when an indexed source states it;
    else None (never a date from memory)."""
    if index is None:
        return None
    try:
        ps = index.search("level cap raised above 75 update", k=8)
    except Exception:  # noqa: BLE001
        return None
    for p in ps:
        for sent in _CAP_SENT.findall(p.chunk.text):
            if _CAP_UP.search(sent) and _ABOVE_75.search(sent):  # a raise ABOVE 75 only
                m = _CAP_DATE.search(sent)
                if m:
                    return m.group(0), p.chunk.url
    return None


_MAP_NOTICE = re.compile(r"^(?:(?:the )?map(?:'s|s| is|s are)? ready|la carte est prête)"
                         r"(?:, (?:with your pin|avec votre épingle))?[.! ]*$", re.I)


def _facts_summary(f: "conv.PlayerFacts", lang: str) -> str:
    parts = [f"{c} {lv}" for c, lv in f.crafts.items()]
    if f.location:
        parts.append("in " + f.location)
    parts += ["no " + x for x in f.lacks]
    if f.gil is not None:
        parts.append(f"{_gil(f.gil, lang)} gil")
    elif f.low_budget:
        parts.append("low budget")
    parts += ["goal: " + g for g in f.goals]
    return ", ".join(parts)


# ---- the turn ------------------------------------------------------------------
_NOT_ZONE = re.compile(r"(?m)^(?:type|job|family|slot|level|stackable|weapon type):")


class _Turn:
    """Shared state of one run(): the gate between worker, watchdog and the consumer."""

    def __init__(self, lang: str, turn_id: int, external: threading.Event):
        self.lang, self.turn_id, self.external = lang, turn_id, external
        self.q: queue.Queue = queue.Queue()
        self.stop = threading.Event()  # internal cancel, passed to the LLM
        self.lock = threading.Lock()
        self.answered = False  # an answer sentence (not a notice) has been queued
        self.finished = threading.Event()
        self.timings: dict = {"route": None, "retrieve": None, "llm_first_token": None,
                              "first_say": None, "total": None, "route_kind": None}
        self.noticed = False  # a filler / "checking" notice was spoken (one per turn)
        self.spoken: list[str] = []  # answer sentences, for the conversation state
        self.question = ""
        self.entity: str | None = None
        self.zone: str | None = None
        self.cells: list[str] = []
        self.targets: tuple[str, ...] = ()
        self.passages: list[Passage] = []
        self.resolved: str | None = None  # follow-up: the inherited entity
        self.qty: int | None = None  # price: the quantity budgeted
        self.fishing_cap: int | None = None
        self.gear_slot = ""
        self.gear_job = ""
        self.gear_goal = ""
        self.guide_level = None
        self.recorded = False
        self.filler_at: float | None = None  # spoken acknowledgement deadline (armed)
        self.filler_key = "filler_wiki"
        self.record = True
        self.mode = ""  # wiki answer mode, kept for "la suite"
        self.facts: _Bg | None = None  # official item facts, fetched from the transcript
        self.cacheable = False  # answer cache: plain wiki turn, no player data, no follow-up
        self.clean = False  # the wiki answer ended normally (no cap, no barge-in)
        self.cache_events: list = []  # what a cache hit replays (no notices, no Done)
        self.dates: dict = {}  # source url -> date (75-era evidence)
        self.era75 = False  # those dates are before a sourced level-cap raise date

    def stopped(self) -> bool:
        return self.stop.is_set() or self.external.is_set()

    def say(self, text: str, answer: bool = True, t_ms: float | None = None) -> bool:
        with self.lock:
            if self.stopped():
                return False
            if answer:
                self.answered = True
                self.spoken.append(text)
                self.cache_events.append(Say(text, self.lang, self.turn_id))
            else:
                self.noticed = True
            if self.timings["first_say"] is None and t_ms is not None:
                self.timings["first_say"] = t_ms
            self.q.put(Say(text, self.lang, self.turn_id))
            return True

    def put(self, ev) -> None:
        if isinstance(ev, Detail) and self.resolved and ev.resolved_entity is None:
            ev = dataclasses.replace(ev, resolved_entity=self.resolved)
        if isinstance(ev, MapMarks) and (not self.zone or self.zone.lower() == ev.zone.lower()):
            self.zone, self.cells = ev.zone, list(ev.cells)  # cells of the zone asked about only
            self.targets = ev.targets
        with self.lock:
            if not self.stopped():
                self.cache_events.append(ev)
                self.q.put(ev)

    def arm_filler(self, at: float | None, key: str) -> None:
        """Optional acknowledgement while waiting for the LLM, web or prices."""
        with self.lock:
            if at is None or self.answered or self.noticed or self.stopped():
                return
            if self.filler_at is None:
                self.filler_key, self.filler_at = key, at

    def filler(self, text: str) -> None:
        """At most one acknowledgement per turn, never after an answer sentence."""
        with self.lock:
            if self.stopped() or self.answered or self.noticed:
                return
            self.noticed = True
            self.timings["filler"] = True
            self.q.put(Say(text, self.lang, self.turn_id))

    def end_locked(self) -> None:
        """Caller holds self.lock: stop the turn and let run() return."""
        self.stop.set()
        if not self.finished.is_set():
            self.finished.set()
            self.q.put(_END)


class Answerer:
    def __init__(self, index: WikiIndex | None, llm: ChatModel, config: Config | None = None,
                 prices: PriceSource | None = None, web_search: WebSearch | None = None,
                 map_lookup: MapLookup | None = None, router: Router | None = None,
                 character: CharacterSource | None = None,
                 clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep,
                 conversation: "conv.ConversationState | None" = None,
                 notes=None, filler_after_s: float | None = FILLER_AFTER_S,
                 horizon=None, cache=None, wiki_updated: Callable[[], str] | None = None):
        """conversation: the per-session follow-up state (one is created when None);
        notes: PlayerNotes, where stated craft levels persist; filler_after_s: speak a short
        acknowledgement when no answer sentence is out by then (None: never);
        horizon: tools.horizon_api.HorizonApi (bazaars, official item facts);
        cache: cache.AnswerCache; wiki_updated: () -> str, the wiki snapshot id (cache key)."""
        self.horizon, self.cache, self.wiki_updated = horizon, cache, wiki_updated
        self.answer_length = "normal"  # one of ANSWER_LENGTHS (Settings); see set_answer_length
        self.index, self.llm = index, llm
        self.locations = locations.Finder()
        self.directions = directions.Planner()
        self.conversation = conversation or conv.ConversationState(notes=notes)
        self.filler_after_s = filler_after_s
        self.cfg = config or Config()
        self.prices, self.web_search, self.map_lookup = prices, web_search, map_lookup
        self.character = character
        self.graph = None  # graph.query.Graph, set by main once graph.db (current format) is open
        if router is None:  # the real router, with the configured wiki-vs-web gate
            relevance_min = self.cfg.relevance_min

            def router(q, ix, has_character_context=False):
                if has_character_context:
                    return default_route(q, ix, relevance_min=relevance_min,
                                         has_character_context=True)
                return default_route(q, ix, relevance_min=relevance_min)
        self.router, self.clock, self.sleep = router, clock, sleep
        self.ai_understanding = True  # Settings; tier 1 needs an LLM with chat_json too
        self.translator = understand.Translator(llm)
        self._tools_ok: bool | None = None  # None: not tried yet; False: the model has no tools
        self.stats_path = None  # main: data_dir/ai_stats.json (Diagnostic)

    # public ---------------------------------------------------------------------
    def set_answer_length(self, length: str) -> None:
        """Settings: "short" speaks fewer sentences (exact values are still spoken), "long"
        up to 5, "full" the whole answer; anything else is "normal". Next turn."""
        length = str(length).lower()
        self.answer_length = length if length in ANSWER_LENGTHS else "normal"

    def run(self, question: str, lang: str, cancel: threading.Event,
            turn_id: int = 0, started: float | None = None) -> Iterator[Event]:
        """started: self.clock() time of the key release (kept for the API and logs; the
        filler timer now starts after routing, see _Turn.arm_filler)."""
        lang = "en"
        t = _Turn(lang, turn_id, cancel)
        t0 = self.clock()
        threading.Thread(target=self._work, args=(t, question, t0), daemon=True,
                         name=f"answer-{turn_id}").start()
        threading.Thread(target=self._watchdog, args=(t, t0, started), daemon=True,
                         name=f"watchdog-{turn_id}").start()
        try:
            while True:
                ev = t.q.get()
                if ev is _END:
                    break
                if isinstance(ev, Say) and cancel.is_set():
                    continue  # queued just before the press: never speak it
                yield ev
            t.timings["total"] = self._ms(t0)
            self._cache_store(t, cancel)
            # recorded here, not by the worker: after a hard cap the worker may still be
            # running when the next question arrives, and that one must see this turn
            self._record(t)
            log.info("turn %s timings %s", turn_id, t.timings)
            yield Done(dict(t.timings))
        finally:
            t.stop.set()  # consumer gone (close/drop) or done: worker and LLM stream stop too
            self._record(t)  # no-op when already recorded

    # threads ----------------------------------------------------------------------
    def _watchdog(self, t: _Turn, t0: float, started: float | None = None) -> None:
        cap = self.cfg.hard_cap_s
        while not t.finished.is_set():
            if t.external.is_set():  # key press: stop the LLM now and end run() at once
                with t.lock:
                    t.end_locked()
                return
            now = self.clock()
            filler_at = t.filler_at  # armed by the worker once routed, only when it waits
            if filler_at is not None and now >= filler_at:
                t.filler_at = None
                t.filler(say(t.filler_key, t.lang))
                filler_at = None
            left = cap - (now - t0)
            if left <= 0:
                self._hit_cap(t, t0)
                return
            wait = min(left, _WATCHDOG_POLL_S)
            if filler_at is not None:
                wait = max(0.0, min(wait, filler_at - now))
            self.sleep(wait)

    def _hit_cap(self, t: _Turn, t0: float) -> None:
        """Hard cap (watchdog, or worker between tokens): always ends the turn;
        says too_slow only if no answer sentence was spoken."""
        with t.lock:
            if t.finished.is_set():
                return
            if not t.answered and not t.external.is_set():
                t.q.put(Say(say("too_slow", t.lang), t.lang, t.turn_id))
                t.timings["first_say"] = self._ms(t0)
            t.end_locked()
        log.warning("hard cap hit after %.1f s (answered=%s)", self.cfg.hard_cap_s, t.answered)

    def _work(self, t: _Turn, question: str, t0: float) -> None:
        try:
            self._converse(t, question, t0)
        except (httpx.ConnectError, httpx.ConnectTimeout) as e:
            log.error("ollama unreachable: %s", e)
            t.say(say("ollama_down", t.lang), t_ms=self._ms(t0))
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 404:  # /api/chat 404 = model not installed
                log.error("ollama model missing: %s", e)
                t.say(say("ollama_down", t.lang), t_ms=self._ms(t0))
            else:
                log.exception("ollama http error")
                t.say(say("not_found", t.lang), t_ms=self._ms(t0))
        except Exception:  # noqa: BLE001
            log.exception("answer failed")
            t.say(say("not_found", t.lang), t_ms=self._ms(t0))
        finally:
            with t.lock:
                if not t.finished.is_set():
                    t.finished.set()
                    t.q.put(_END)

    # helpers -------------------------------------------------------------------------
    def _filler_deadline(self) -> float | None:
        return None if self.filler_after_s is None else self.clock() + self.filler_after_s

    def _ms(self, t0: float) -> float:
        return round((self.clock() - t0) * 1000, 1)

    def _past_cap(self, t0: float) -> bool:
        return self.clock() - t0 >= self.cfg.hard_cap_s

    # conversation ------------------------------------------------------------------------
    def _say_only(self, t: _Turn, text: str, t0: float) -> None:
        t.say(text, t_ms=self._ms(t0))
        t.put(Detail(text, []))

    def _about_what(self, t: _Turn, t0: float) -> None:
        t.record = False
        t.timings["route_kind"] = "clarify"
        self._say_only(t, say("clarify_about_what", t.lang), t0)

    def _craft_answer(self, t: _Turn, intent: str, t0: float) -> None:
        levels = self.conversation.crafts()
        guide = intent in craft_answers.GUIDE_INTENTS
        craft = "Fishing" if guide else intent
        t.timings["route_kind"] = "craft"
        if craft == "*" and len(levels) == 1:
            craft = next(iter(levels))
        if craft == "*":
            summary = ", ".join(f"{c} {lv}" for c, lv in levels.items())
            text = say("craft_level", t.lang).format(levels=summary) if summary else say("craft_empty", t.lang)
            self._say_only(t, text, t0)
            return
        t.entity = craft
        if craft not in levels:
            self._say_only(t, say("craft_missing", t.lang).format(craft=craft), t0)
            return
        level = levels[craft]
        if not guide:
            self._say_only(t, say("craft_skill", t.lang).format(craft=craft, level=level), t0)
            return
        prev = self.conversation.last()
        plan = craft_answers.fishing_plan(self.cfg.data_dir, level, t.lang, intent,
                                         prev.fishing_cap if prev else None)
        if not plan and intent == "route" and self.graph is not None:
            try:
                plan = craft_answers.graph_fishing_plan(self.graph, level, self._graph_player().level, t.lang)
            except Exception:  # noqa: BLE001 - the guide-missing line below still answers
                log.exception("graph fishing plan failed")
            if plan:
                for line in plan.voice:
                    t.say(line, t_ms=self._ms(t0))
                t.put(Detail(_detail_md(plan.detail, [], t.lang), []))
                return
        if not plan:
            self._say_only(t, say("fish_missing", t.lang).format(level=level), t0)
            return
        t.fishing_cap = plan.cap
        for line in plan.voice:
            t.say(line, t_ms=self._ms(t0))
        title = craft_answers.GUIDE
        src = Source(title, craft_answers.page_url(title), 1)
        body = plan.detail
        t.passages = [Passage(Chunk(title, src.url, craft, body, 1), 1.0, 1.0)]
        t.put(Detail(_detail_md(body, [src], t.lang), [src]))

    def _converse(self, t: _Turn, question: str, t0: float) -> None:
        """Disfluency cleanup, reset phrases, stated facts, follow-ups and source requests;
        then the normal answer."""
        lang, st = t.lang, self.conversation
        st.begin()
        q = conv.clean_disfluency(question)
        t.question = q
        if conv.stop_speech(q):
            t.record = False
            return
        if conv.is_reset(q):
            st.reset()
            q = conv.strip_reset(q)
            t.question = q
            if not q.strip(" ,.?!"):
                t.record = False
                self._say_only(t, say("reset_ack", lang), t0)
                return
        from jarvis import achievements
        if achievements.is_question(q):
            st.clear_pending()
            t.timings["route_kind"] = "achievements"
            t.record = False
            self._say_only(t, achievements.answer(q, getattr(self, "achievements", None)), t0)
            return
        p = st.pending()
        if p is not None:  # Eleven Companion asked something: is this its answer?
            yn = conv.yes_no(q)
            st.clear_pending()
            if p.kind == "pref" and p.key == "style" and conv.style_answer(q) is not None:
                style = conv.style_answer(q)
                t.record = False
                try:
                    st.notes.set_pref("style", style)
                except Exception:  # noqa: BLE001
                    log.warning("play style not saved", exc_info=True)
                words = {"solo": "solo", "group": "in a party"}[style]
                self._say_only(t, say("noted_style", lang).format(style=words), t0)
                return
            if p.kind == "web" and yn is not None:
                t.record = False
                if yn:
                    self._web_resume(t, p, t0)
                else:
                    t.timings["route_kind"] = "web"
                    self._say_only(t, say("web_declined", lang), t0)
                return
        elif conv.yes_no(q) is not None:  # a yes / no to nothing (offer expired): never a search
            t.record = False
            self._say_only(t, say("pending_expired", lang), t0)
            return
        topic = self_question(q)
        recent = st.turns()
        recent_gil = bool(recent and recent[-1].route == "gil")
        wallet = conv.wallet_amount(q, recent_gil=recent_gil)
        if recent_gil and re.fullmatch(r"how (?:many|much) (?:do )?i have(?: left)?[ ?.]*", q, re.I):
            topic = "gil"
        forecast = re.fullmatch(r"(?:what(?:'s| is)|how(?:'s| is)) the weather (?:like )?in (.+?) "
                                r"(?:today|right now|now|tomorrow)[ ?.]*", q, re.I)
        if forecast and not self._place(forecast[1]):
            t.timings["route_kind"] = "wiki"
            self._not_found(t, t0)
            return
        name = getattr(self.character, "name", "") or self.cfg.character_name
        if topic == "gil" or wallet:
            self._wallet_answer(t, name, wallet, t0)
            return
        if topic in ("rank", "nation"):
            self._self_answer(t, topic, t0, q)
            return
        job = job_lookup(q, st.last())
        if job:
            self._self_answer(t, "job_level", t0, q, job=job)
            return
        suggestion = advice.request(q, st.last())
        if suggestion:
            t.mode, t.gear_slot, t.gear_job = suggestion.mode, suggestion.slot, suggestion.job
            t.gear_goal, t.guide_level = suggestion.goal, suggestion.level
            self._self_answer(t, "advice", t0, q)
            return
        guide = whm.request(q, st.last())
        if guide and self._whm_answer(t, guide, t0):
            return
        last_gear = gear.context(st, q)
        equipment = gear.request(q, last_gear)
        if not equipment and not topic and gear.ambiguous_followup(q, last_gear):
            classify = getattr(self.llm, "gear_intent", None)
            if classify:
                action = classify(q, t.stop)
                if action in ("upgrade", "read"):
                    equipment = last_gear.gear_slot, action == "upgrade"
        if equipment or topic in ("weapon", "equip"):
            t.gear_slot, upgrade = equipment or ("main" if topic == "weapon" else "all", False)
            if upgrade:
                target = gear.comparison_job(q)
                same = last_gear and last_gear.gear_slot.rstrip("12") == t.gear_slot.rstrip("12")
                t.gear_job = target or (last_gear.gear_job if same else "")
                t.gear_goal = gear.goal(q) or (last_gear.gear_goal if same and not target else "")
            self._self_answer(t, "upgrade" if upgrade else "equip", t0, q)
            return
        mission = nation_missions.request(q, st.last())
        if mission:
            self._self_answer(t, "missions", t0, q, mission)
            return
        if quick.level_advice(q):
            direct = quick.party_camp(self.index, self._player())
        else:
            direct = quick.lookup(self.index, q, st.last(), self.answer_length in ("long", "full"))
        if direct:
            t.entity, t.mode, t.passages = direct.title, direct.mode, direct.passages
            t.timings["route_kind"] = "wiki"
            t.timings["mode"] = direct.mode
            t.say(direct.spoken, t_ms=self._ms(t0))
            sources = _dedupe_sources(t.passages)
            t.put(Detail(_detail_md(direct.detail, sources, lang), sources))
            return
        trip = self.directions.find(self.index, self.cfg.data_dir / "wiki", q, st.last(), st.facts.location)
        if trip:
            t.lang = lang = trip.reply_language or lang
            t.entity = trip.end
            t.timings["route_kind"] = "directions" if trip.start else "travel_from"
            speech = trip.speech(lang)
            for line in speech:
                t.say(line, t_ms=self._ms(t0))
            if not trip.steps:
                t.put(Detail(speech[0], []))
                return
            t.passages = [step.source for step in trip.steps]
            places = [step.place() for step in trip.steps]
            sources = _dedupe_sources(t.passages)
            body = "\n".join(f"- **{s.start}** · {s.ref} → {s.end}" for s in trip.steps)
            t.put(Detail(_detail_md(body, sources, lang), sources, places=places))
            t.put(MapMarks(places[0]["zone"], places[0]["cells"]))
            return
        result = self.locations.find(self.index, q, st.last())
        if result:
            t.timings["route_kind"] = "locations"
            t.entity = result.name
            unconfirmed = set()
            if self.graph is not None:
                try:
                    unconfirmed = graph_answers.unconfirmed_zones(self.graph, (s.zone for s in result.spots))
                except Exception as e:  # the graph may be getting replaced during a wiki refresh
                    log.debug("zone check skipped: %s", e)
            spoken, body, places, t.passages = result.render(lang, unconfirmed)
            for sentence in spoken:
                t.say(sentence, t_ms=self._ms(t0))
            sources = _dedupe_sources(t.passages)
            t.put(Detail(_detail_md(body, sources, lang), sources, places=places))
            focus = places[0]
            if result.nearby or not result.requested or result.requested == focus["zone"]:
                t.put(MapMarks(focus["zone"], focus["cells"], targets=tuple(focus["targets"])))
            else:
                t.zone = result.requested
            return
        facts = conv.extract_player_facts(q, place=self._place)
        facts.lacks = self._known_items(facts.lacks)  # only real item names reach the prompt
        craft = craft_answers.intent(q, st.last())
        if not facts.empty():
            st.add_facts(facts)
            if conv.is_statement(q) and craft not in craft_answers.GUIDE_INTENTS:
                t.record = len(facts.crafts) == 1
                if t.record:
                    t.entity = next(iter(facts.crafts))
                    t.timings["route_kind"] = "craft"
                self._say_only(t, say("noted", lang).format(facts=_facts_summary(facts, lang)), t0)
                return
        if craft:
            self._craft_answer(t, craft, t0)
            return
        kind, src = conv.followup_kind(q), conv.source_request(q)
        if self_question(q) or job_unlock_question(q) or own_job(q):
            kind = src = None  # about the player's own character: never a follow-up
        titles = conv.named_titles(q, self.index)
        entity, zone = conv.split_entity_zone(q, titles)
        t.entity, t.zone = entity, zone
        self._prefetch_facts(t, entity)  # official facts in parallel, from the transcript
        if src == "era75":
            prev = st.last()
            if prev is None:
                self._about_what(t, t0)
                return
            t.entity = t.resolved = prev.entity
            self._era_answer(t, prev, q, t0)
            return
        if src == "general":
            prev = st.last()
            ent = entity or (prev.entity if prev else None)
            if not ent:
                self._about_what(t, t0)
                return
            if not entity:
                t.entity = t.resolved = ent
            self._general_answer(t, ent, q, t0)
            return
        if entity and _STRONG_PRICE.search(q) and PRICE_RE.search(q) and not _NOT_PRICE.search(q):
            # "how much is gonna cost me for 99 fly lure": the named item, price route
            t.timings["route"] = self._ms(t0)
            t.timings["route_kind"] = "price"
            self._price(t, entity, t0, q)
            return
        if (needs_clarify(q) and (not self.character or "in the game" in q.lower())
                and re.fullmatch(r"(?:what(?:'s| is) |which is )?(?:the )?best "
                                 r"(?:weapon|sword|dagger|staff|wand|armor|bow|axe|shield|gear|equipment)s?"
                                 r"(?: in the game| on horizon(?:xi)?)?[ ?.]*", q, re.I)):
            t.timings["route_kind"] = "clarify"
            self._say_only(t, say("clarify_job_level"), t0)
            return
        if self._graph_answer(t, q, titles, t0):
            return
        if kind == "zone" and entity is not None and zone is None:
            kind = "swap"  # "et pour Cheval Salmon ?": an entity, not a zone
        if kind == "swap" and entity is not None and zone is None and self._place(entity):
            entity, zone = None, entity  # "what about Valkurm Dunes?": a zone page
            t.entity, t.zone = None, zone
        if kind == "swap":
            if entity is None and zone is not None:
                kind = "zone"  # "what about Bastok Mines?": same entity, this zone
            elif entity is not None and zone is None:
                prev = st.last()
                if prev is not None and prev.question and prev.entity != entity:
                    # "what about Cheval Salmon?": the previous question, this entity
                    base = re.sub(re.escape(prev.entity), entity, prev.question, flags=re.I)
                    if base == prev.question:
                        base = f"{prev.question.rstrip(' ?.!')} ({entity})?"
                    log.info("follow-up swap %r -> %r", prev.entity, entity)
                    if prev.route == "graph" and self._graph_answer(t, base, [entity], t0, swap=True):
                        return
                    self._prefetch_facts(t, entity)
                    self._answer(t, base, t0)
                    return
                kind = None
            else:
                kind = None
        if kind == "zone" and entity is None and zone is None:  # "et à Bastok ?" (no title)
            raw = conv.switched_zone(q) or ""
            zone = self._place(raw) or (raw.title() if raw else None)
        if kind in ("zone", "where", "coords") and entity is None and zone is not None:
            # "and in Bastok?" / "where can I find them in Jeuno?": same entity, this zone
            prev = st.last()
            if prev is None:
                self._about_what(t, t0)
                return
            t.entity = t.resolved = prev.entity
            t.zone = zone
            log.info("follow-up %s -> %r in %r", kind, prev.entity, zone)
            if kind == "coords" or prev.route == "map":
                self._coords_answer(t, prev, zone, t0)
                return
            base = prev.question.rstrip(" ?.!") if prev.question else prev.entity
            if prev.entity.lower() not in base.lower():
                base = f"{base} {prev.entity}"
            prep = "in"
            self._answer(t, f"{base} {prep} {zone}?", t0, label=q)
            return
        if kind == "zone":
            kind = None
        if kind and entity is None and zone is None:  # names nothing: a follow-up
            prev = st.last()
            if prev is None:
                # "best weapon for me and where do I get it": no "it" to inherit, maybe not a
                # follow-up at all; the AI's reading decides before asking "about what?"
                if self._understood(t, q, t0, wiki_fallback=False):
                    return
                log.info("follow-up %s with no previous entity: about what", kind)
                self._about_what(t, t0)
                return
            ent = prev.entity
            t.entity = t.resolved = ent
            self._prefetch_facts(t, ent)
            t.zone = zone or prev.zone
            log.info("follow-up %s -> %r (zone %r)", kind, ent, t.zone)
            if kind == "coords":
                self._coords_answer(t, prev, zone, t0)
                return
            if kind == "price":
                t.timings["route"] = self._ms(t0)
                t.timings["route_kind"] = "price"
                self._price(t, ent, t0, q, qty=getattr(prev, "qty", None))
                return
            more = prev.passages if kind == "more" and prev.passages else None
            mode = "lore_full" if more is not None and getattr(prev, "mode", "") == "lore" else None
            self._answer(t, f"{ent} {q}", t0, label=q, more=more, mode=mode)
            return
        if not nation_missions.relevant(q) and self._cache_replay(t, q, t0):
            return
        if self._understood(t, q, t0):
            return
        self._answer(t, q, t0)

    # step 3, tier 1: the AI translates, the code answers ---------------------------------
    def set_ai_understanding(self, on: bool) -> None:
        self.ai_understanding = bool(on)

    def _rule_hit(self, q: str) -> bool:
        """A sure rule answers it at once: no translation call."""
        if self_question(q) or own_job(q) or job_unlock_question(q) or nation_missions.relevant(q):
            return True
        try:
            return self.index is not None and bool(price_item(q, self.index))
        except Exception:  # noqa: BLE001
            return False

    def _route(self, question: str) -> Route:
        if self._player() is not None:
            return self.router(question, self.index, has_character_context=True)
        return self.router(question, self.index)

    def _understood(self, t: _Turn, q: str, t0: float, wiki_fallback: bool = True) -> bool:
        """True when the translated question was answered here. Otherwise _answer runs, with
        the wiki route computed in parallel with the translation (never computed twice)."""
        tr = self.translator
        if not self.ai_understanding or tr is None or not tr.available or self._rule_hit(q):
            return False
        box: dict = {}

        def routing():
            try:
                box["r"] = self._route(q)
            except Exception as e:  # noqa: BLE001 - raised again on use, as _answer would
                box["e"] = e
        th = threading.Thread(target=routing, daemon=True, name="route-prefetch")
        th.start()
        player = self._player()
        prev = self.conversation.last()
        if t.entity and prev and t.entity != prev.entity:
            prev = None
        u = tr.translate(q, t.lang, character_context(player) if player is not None else None,
                         f"{prev.question} (about: {prev.entity})" if prev and prev.entity else None)
        self._save_stats()
        if u is not None:
            t.timings["tier"] = 1
            t.timings["understand_ms"] = round(u.ms)
            if self._dispatch(t, q, u, t0):
                th.join(0)
                return True
        if not wiki_fallback:
            if u is not None and u.intent not in ("unknown", "chat") and not u.followup:
                th.join()
                if "e" not in box:
                    self._answer(t, q, t0, route=box["r"])
                    return True
            return False
        th.join()
        if "e" in box:
            raise box["e"]
        r = box["r"]
        if u is not None and r.kind == "web" and u.search and \
                set(re.findall(r"\w+", u.search.lower())) - set(re.findall(r"\w+", conv.fold(q))):
            r = self._route(f"{q} ({u.search})")  # the AI's wording finds the page the player's did not
        self._answer(t, q, t0, route=r)
        return True

    def tier_stats(self) -> dict:
        """For Diagnostic: is tier 1 / tier 2 usable with this model, and how fast tier 1 is."""
        tr = self.translator
        st = tr.stats() if tr is not None else {"count": 0, "ok": 0, "avg_ms": None}
        return {"on": self.ai_understanding, "json_ok": bool(tr and tr.available) and
                (st["count"] == 0 or st["ok"] > 0), "tools_ok": self._tools_ok,
                "avg_ms": st["avg_ms"], "count": st["count"]}

    def _save_stats(self) -> None:
        if self.stats_path is None:
            return
        try:
            import json
            st = {**self.tier_stats(), "model": str(getattr(self.llm, "model", "") or "")}
            self.stats_path.parent.mkdir(parents=True, exist_ok=True)
            self.stats_path.write_text(json.dumps(st), encoding="utf-8")
        except (OSError, TypeError, ValueError):
            log.debug("ai stats not written", exc_info=True)

    def _sheet(self) -> str | None:
        """The character tool's text: the profile block plus stated crafts and gil."""
        p = self._player()
        gp = self._graph_player()
        lines = [character_context(p)] if p is not None else []
        if gp.crafts:
            lines.append("Crafts: " + ", ".join(f"{k} {v}" for k, v in sorted(gp.crafts.items())))
        if gp.gil is not None:
            lines.append(f"Gil: {gp.gil}")
        return "\n".join(lines) or None

    def _agent_answer(self, t: _Turn, q: str, t0: float) -> bool:
        """Tier 2: the AI chains read-only tools (at most agent.MAX_TOOLS), then answers."""
        if self._tools_ok is False or self.graph is None or not callable(getattr(self.llm, "chat_tools", None)):
            return False
        notes = self.conversation.notes

        def style():
            try:
                return notes.get_pref("style") if notes is not None and hasattr(notes, "get_pref") else None
            except Exception:  # noqa: BLE001
                return None
        box = ToolBox(self.graph, self.index, self._graph_player, self._sheet, style=style)
        player = self._player()
        try:
            r = agent_loop.run_agent(self.llm, q, t.lang,
                                     character_context(player) if player is not None else None, box, t.stop,
                                     timeout_s=lambda: self.cfg.hard_cap_s - (self.clock() - t0),
                                     raise_unsupported=True)
        except ToolsUnsupported:
            log.info("tier 2 off for this session: %s cannot call tools", getattr(self.llm, "model", "?"))
            self._tools_ok = False
            self._save_stats()
            return False
        if r is None or t.stopped():
            return False
        t.cacheable = False  # character data and the moment's tool results
        t.timings["route"] = self._ms(t0)
        t.timings["route_kind"] = "agent"
        t.timings["tier"] = 2
        sentences = [x.strip() for x in split_sentences(iter([r.text])) if x.strip()]
        for line in sentences[:spoken_limit("plain", q, getattr(self, "answer_length", "normal")) + 2]:
            t.say(line, t_ms=self._ms(t0))
        said = r.text.lower()
        for key, values in dict.fromkeys((k, tuple(sorted(v.items())))
                                          for _n, _a, res in r.used for k, v in res.warnings):
            nums = [str(x) for _k, x in values if isinstance(x, (int, float))]
            if nums and all(n in said for n in nums):
                continue  # the model already said it
            t.say(graph_answers._t(key, t.lang, **dict(values)), t_ms=self._ms(t0))
        title = "Tools used"
        rows = []
        for name, args, res in r.used:
            arg = ", ".join(f"{v}" for v in args.values()) if args else ""
            first = res.text.splitlines()[0] if res.text else ""
            rows.append(f"- **{name}**({arg}) : {first}")
        pages = list(dict.fromkeys(p for _n, _a, res in r.used for p in res.pages))
        md = r.text + "\n\n**" + title + "**\n" + "\n".join(rows)
        t.put(Detail(md, [Source(ti, url, 1) for ti, url in pages]))
        notes = self.conversation.notes
        if any(n == "equippable" for n, _a, _r in r.used) and notes is not None and \
                getattr(notes, "get_pref", None) and notes.get_pref("style") is None:
            # the ranking assumed solo: ask once, the answer is kept for this character
            t.say(say("ask_style", t.lang), t_ms=self._ms(t0))
            t.timings["pending"] = "style"
            self.conversation.ask(conv.Pending("pref", q, key="style", choices=("solo", "group")))
        if self._tools_ok is not True:
            self._tools_ok = True
            self._save_stats()
        return True

    def _dispatch(self, t: _Turn, q: str, u: "understand.Understood", t0: float) -> bool:
        lang = t.lang
        if u.intent == "self" and u.self_topic and understand.self_ok(q):
            t.timings["route"] = self._ms(t0)
            name = getattr(self.character, "name", "") or self.cfg.character_name
            if u.self_topic == "gil" and name and self.conversation.notes is not None:
                self._wallet_answer(t, name, None, t0)
                return True
            t.timings["route_kind"] = "self"
            self._self_answer(t, u.self_topic, t0, q)
            return True
        if u.intent == "chat":
            t.record = False
            thanks = re.search(r"\b(merci|thanks?|thank you|cool|super|parfait)\b", conv.fold(q))
            self._say_only(t, say("chat_thanks" if thanks else "chat_ack", lang), t0)
            return True
        if u.intent in understand.GRAPH_INTENTS and self.graph is not None:
            try:
                asked = understand.graph_asked(self.graph, u)
                r = graph_answers.reply(self.graph, asked, self._graph_player(), lang,
                                        getattr(self, "answer_length", "normal")) if asked else None
            except Exception as e:  # noqa: BLE001 - missing or old graph: wiki path
                log.debug("tier 1 graph answer skipped: %s", e)
                r = None
            if r is not None and r.say:
                log.info("tier 1 graph answer %s -> %r", asked.intent, r.entity)
                self._emit_graph(t, r, t0)
                return True
            return False
        if u.intent == "price" and self.index is not None:
            for n in u.names:
                title = self.index.match_title(n, cutoff=90)
                if title:
                    t.timings["route"] = self._ms(t0)
                    t.timings["route_kind"] = "price"
                    t.entity = title
                    self._price(t, title, t0, q)
                    return True
        if u.intent == "multi":
            if self._agent_answer(t, q, t0):
                return True
            return self._past_cap(t0)  # the turn already ended (too_slow): no more work
        return False

    # knowledge graph ---------------------------------------------------------------------------
    def _graph_player(self) -> graph_answers.Player:
        info = self._player()
        crafts = {}
        try:
            crafts = self.conversation.crafts()
        except Exception:  # noqa: BLE001
            pass
        gil = None
        name = getattr(self.character, "name", "") or self.cfg.character_name
        notes = self.conversation.notes
        if name and notes is not None:
            try:
                gil = notes.get_gil(name)
            except Exception:  # noqa: BLE001
                gil = None
        if info is None:
            return graph_answers.Player(None, None, {}, crafts, gil)
        return graph_answers.Player(info.main_level, info.main_job, dict(info.jobs), crafts, gil)

    def _graph_answer(self, t: _Turn, q: str, titles, t0: float, swap: bool = False) -> bool:
        """Questions the graph answers by itself (where to fish / get, list, about, route,
        danger): computed sentences, no LLM, never cached. False: the wiki path answers."""
        g = self.graph
        if g is None:
            return False
        if self_question(q) or job_unlock_question(q) or own_job(q) or nation_missions.relevant(q):
            return False
        try:
            prev = self.conversation.last()
            prev_name = None if swap or prev is None else prev.entity
            asked = graph_answers.understand(q, t.lang, g, list(titles or []), prev_name,
                                             fuzzy=not swap)
            if asked is None:
                return False
            r = graph_answers.reply(g, asked, self._graph_player(), t.lang,
                                    getattr(self, "answer_length", "normal"))
        except Exception as e:  # noqa: BLE001 - missing, closed or old graph: wiki path
            log.debug("graph answer skipped: %s", e)
            return False
        if r is None or not r.say:
            return False
        log.info("graph answer %s -> %r", asked.intent, r.entity)
        inherited = r.entity if prev_name and r.entity == prev_name and not titles else None
        self._emit_graph(t, r, t0, inherited)
        return True

    def _emit_graph(self, t: _Turn, r: "graph_answers.Reply", t0: float,
                    inherited: str | None = None) -> None:
        t.timings["route"] = self._ms(t0)
        t.timings["route_kind"] = "graph"
        t.entity, t.zone, t.cells = r.entity, r.map_zone, list(r.map_cells)
        if inherited:
            t.resolved = inherited
        for line in r.say:
            t.say(line, t_ms=self._ms(t0))
        srcs = [Source(title, url, 1) for title, url in r.sources]
        t.put(Detail(r.detail_md, srcs, resolved_entity=inherited))
        if r.map_zone:
            t.put(MapMarks(r.map_zone, list(r.map_cells), targets=r.map_targets))

    # official data, cache ---------------------------------------------------------------------
    def _prefetch_facts(self, t: _Turn, name: str | None) -> None:
        if self.horizon is None or not name or t.facts is not None or \
                name.endswith((" (BG-Wiki)", " (FF Wiki)")):
            return  # rank-2 reference pages are mechanics / lore, never items
        h = self.horizon
        t.facts = _Bg(lambda: h.item_facts(name, timeout=2.0), name="item-facts")

    def _conflict_lines(self, t: _Turn, facts, lang: str) -> str:
        """Official flags vs the queried item's own wiki page only; facts["name"] is the wiki
        title (the API abbreviates: "Bamboo Fish. Rod")."""
        if not isinstance(facts, dict) or not t.entity or self.index is None:
            return ""
        try:
            chunks = [p.chunk for p in self.index.page_chunks(t.entity)]
            return conflict_warning(check_item({**facts, "name": t.entity}, chunks), lang)
        except Exception:  # noqa: BLE001
            log.exception("consistency check failed")
            return ""

    def _model(self) -> str:
        return str(getattr(self.llm, "model", "") or "")

    def _wiki_stamp(self) -> str | None:
        if self.cache is None or self.wiki_updated is None:
            return None
        try:
            return self.wiki_updated() or None
        except Exception:  # noqa: BLE001
            log.exception("wiki_updated failed")
            return None

    def _self_check(self, t: _Turn, sentences: list[str], passages: list[Passage]) -> list[str]:
        """The same entity and field with another value than an earlier turn: say so (one
        correction). The claims are recorded as said, cache replays included."""
        try:
            tier = min((precedence_key(p.chunk) for p in passages), default=3)
            fixes = self.conversation.check_claims(
                [(self._sentence_entity(x), x) for x in sentences], tier,
                sources=[p.chunk.text for p in passages])
        except Exception:  # noqa: BLE001
            log.exception("self-consistency check failed")
            fixes = []
        if fixes:
            t.cacheable = False  # depends on what was said earlier
        out = []
        for c in fixes[:1]:
            key = "self_correction_keep" if c.keep_old else "self_correction"
            fix = say(key, t.lang).format(field=say(f"field_{c.field}", t.lang), value=c.value,
                                          old=c.old, entity=c.entity)
            t.say(fix)
            out.append(fix)
        return out

    def _cache_model(self) -> str:
        """Model + answer length + character fingerprint: the parts of the cache key that
        change an answer besides the question and the wiki snapshot."""
        p = self._player()
        fp = f"{p.name}|{p.main_job}|{p.main_level}" if p is not None else "-"
        return f"{self._model()}|len={getattr(self, 'answer_length', 'normal')}|char={fp}"

    def _restore_passages(self, sources: list[Source]) -> list[Passage]:
        """A replayed answer's sources, as passages: "la suite", "is that 75 era?" and the
        self-consistency check need them (page chunks when the index has them)."""
        out: list[Passage] = []
        for src in sources:
            got = []
            if self.index is not None:
                try:
                    got = [p for p in self.index.page_chunks(src.title)
                           if p.chunk.url == src.url][:3] or self.index.page_chunks(src.title)[:3]
                except Exception:  # noqa: BLE001
                    got = []
            out += got or [Passage(Chunk(src.title, src.url, "", "", src.rank), 1.0, 1.0)]
        return out

    def _cache_replay(self, t: _Turn, q: str, t0: float) -> bool:
        """A plain question (no follow-up, no stated facts) answered before on the same wiki
        snapshot, model, answer length and character: replay it at once, then check and
        record its claims as if just said. Otherwise mark the turn as cacheable; the answer
        path clears that when it uses anything personal or of the moment."""
        stamp = self._wiki_stamp()
        if stamp is None or self.conversation.player_lines():
            return False
        try:
            hit = self.cache.lookup(q, t.lang, "wiki", cacheable=True, wiki_updated=stamp,
                                    model=self._cache_model(), turn_id=t.turn_id)
        except Exception:  # noqa: BLE001
            log.exception("answer cache lookup failed")
            hit = None
        if not hit:
            t.cacheable = True
            return False
        t.timings["route"] = self._ms(t0)
        t.timings["route_kind"] = "wiki"
        t.timings["cache"] = "hit"
        t.mode = "plain"  # lore turns are never cached (Ruling)
        said, srcs = [], []
        for ev in hit:
            if isinstance(ev, Say):
                t.say(ev.text, t_ms=self._ms(t0))
                said.append(ev.text)
            else:
                if isinstance(ev, Detail):
                    srcs = list(ev.sources)
                t.put(ev)
        t.passages = self._restore_passages(srcs)
        self._self_check(t, said, t.passages)
        return True

    def _cache_store(self, t: _Turn, cancel: threading.Event) -> None:
        """After a clean Done only: wiki route, answer finished, no barge-in."""
        if self.cache is None or not t.cacheable:
            return
        stamp = self._wiki_stamp()
        done = t.clean and not cancel.is_set() and not t.external.is_set()
        try:
            self.cache.store(t.question, t.lang, t.timings.get("route_kind") or "",
                             list(t.cache_events), cacheable=True, completed=done,
                             wiki_updated=stamp or "", model=self._cache_model())
        except Exception:  # noqa: BLE001
            log.exception("answer cache store failed")

    def _place(self, z: str) -> str | None:
        """A zone or city title of the index close to `z` (whole-name ratio >= 85), or None:
        "I'm in Jeuno" keeps "Jeuno"; free text is never a location."""
        ix = self.index
        if ix is None or not z or not z.strip():
            return None
        try:
            tl = ix.match_title(z, cutoff=85)
            if not tl or fuzz.ratio(conv.fold(z), conv.fold(tl)) < 85:
                return None
            ps = ix.page_chunks(tl)
        except Exception:  # noqa: BLE001
            return None
        head = ps[0].chunk.text[:500] if ps else ""
        if ("Description:" in head or "Monster levels:" in head) and not _NOT_ZONE.search(head):
            return tl
        return None

    def _known_items(self, names: list[str]) -> list[str]:
        """"I don't have <x>": kept only when <x> is a wiki title (canonical name)."""
        out = []
        for x in names:
            try:
                tl = self.index.match_title(x, cutoff=85) if self.index is not None else None
            except Exception:  # noqa: BLE001
                tl = None
            if tl and conv.sanitize_fact(tl) and tl not in out:
                out.append(tl)
        return out

    def _record(self, t: _Turn) -> None:
        """Once per turn, interrupted (barge-in) or capped turns included, with whatever was
        spoken: the next follow-up refers to that turn. A turn with no answer still counts
        when it named an entity ("give me the coordinates" after "I couldn't find that
        quickly"); a turn about nothing in particular, interrupted or not, ends the
        inherited context."""
        if t.recorded or not t.record or not t.question:
            return
        t.recorded = True
        try:
            spoken = " ".join(t.spoken[:2])
            self.conversation.record(conv.TurnRecord(
                question=t.question, lang=t.lang, route=t.timings.get("route_kind") or "",
                entity=t.entity, zone=t.zone, cells=list(t.cells),
                spoken=spoken if len(spoken) <= 240 else spoken[:239] + "…",
                passage_ids=[p.chunk.url for p in t.passages],
                ranks=[p.chunk.rank for p in t.passages], passages=list(t.passages),
                qty=t.qty, mode=t.mode, fishing_cap=t.fishing_cap, gear_slot=t.gear_slot,
                targets=t.targets, gear_job=t.gear_job, gear_goal=t.gear_goal, guide_level=t.guide_level))
        except Exception:  # noqa: BLE001
            log.exception("conversation record failed")

    def _map_for(self, query, zone, spoken=None):
        from jarvis.knowledge.extract import _Facts, find_grid_refs
        lookup = self.map_lookup
        if isinstance(getattr(lookup, "__self__", None), _Facts):
            marks = lookup(query, zone=zone, spoken=spoken)
        else:
            marks = lookup(query)
        if not marks or (zone and zone.casefold() != marks.zone.casefold()):
            return None
        refs = find_grid_refs(spoken or "")
        if refs:
            cells = [c for c in marks.cells if c in refs]
            return dataclasses.replace(marks, cells=cells) if cells else None
        return marks

    def _coords_answer(self, t: _Turn, prev, zone_named: str | None, t0: float) -> None:
        """"give me the coordinates": the exact cells from extract / pins, never invented."""
        lang, ent = t.lang, prev.entity
        t.timings["route"] = self._ms(t0)
        t.timings["route_kind"] = "map"
        want = zone_named or prev.zone
        marks = None
        if prev.route == "locations" and prev.zone and want == prev.zone:
            marks = MapMarks(prev.zone, list(prev.cells), targets=prev.targets)
        elif self.map_lookup is not None:
            try:
                marks = self._map_for(ent, want)
            except Exception as e:  # noqa: BLE001
                log.warning("map lookup failed: %s", e)
        if marks is not None and want and marks.zone.lower() != want.lower():
            marks = None  # cells of another zone: not an answer for this one
        if (marks is None or not marks.cells) and prev.cells and prev.zone and (
                not want or prev.zone.lower() == want.lower()):
            marks = MapMarks(prev.zone, list(prev.cells), targets=prev.targets)
        if marks is not None and marks.cells:
            conj = " and "
            cells = list(marks.cells)
            listed = cells[0] if len(cells) == 1 else ", ".join(cells[:-1]) + conj + cells[-1]
            text = say("coords_cells", lang).format(cells=listed, zone=marks.zone)
            t.say(text, t_ms=self._ms(t0))
            t.put(Detail(f"**{ent}**: {text}", []))
            t.put(marks)  # the map shows itself: nothing is said about it
            return
        zone = want or (marks.zone if marks is not None else None)
        if zone:
            text = say("coords_unknown", lang).format(entity=ent, zone=zone)
        else:
            text = say("coords_unknown_nozone", lang).format(entity=ent)
        self._say_only(t, text, t0)

    # web search, only after the player's yes ----------------------------------------------
    def _offer_web(self, t: _Turn, t0: float, action: str, query: str, **data) -> None:
        """Nothing found locally: ask before searching the web (decided 2026-12-21). A yes
        within conversation.PENDING_S runs `action` again with the search allowed."""
        t.cacheable = False
        t.timings["pending"] = "yes_no"
        text = say("web_offer", t.lang)
        t.say(text, t_ms=self._ms(t0))
        t.put(Detail(text, []))
        self.conversation.ask(conv.Pending("web", query, data={"action": action, **data}))

    def _web_resume(self, t: _Turn, p: "conv.Pending", t0: float) -> None:
        action, q = p.data.get("action"), p.query
        log.info("web search allowed by the player: %s %r", action, q)
        if action == "general":
            t.entity = t.resolved = p.data["entity"]
            self._general_answer(t, p.data["entity"], q, t0, web_ok=True)
        elif action == "era":
            self._era_answer(t, p.data["prev"], q, t0, web_ok=True)
        else:
            t.question = q
            self._answer(t, q, t0, route=Route("web", None, []), web_ok=True)

    def _general_answer(self, t: _Turn, ent: str, q: str, t0: float, web_ok: bool = False) -> None:
        """"what does BG-Wiki / the general wiki say": base-game (rank 2) sources only."""
        lang = t.lang
        t.timings["route_kind"] = "general"
        passages: list[Passage] = []
        if self.index is not None:
            t1 = self.clock()
            try:
                passages = [p for p in self.index.search(f"{ent} {q}", k=8) if p.chunk.rank == 2]
            except Exception as e:  # noqa: BLE001
                log.warning("search failed: %s", e)
            t.timings["retrieve"] = round((self.clock() - t1) * 1000, 1)
        t.timings["route"] = self._ms(t0)
        if not passages and self.web_search is not None and not web_ok:
            self._offer_web(t, t0, "general", q, entity=ent)
            return
        if not passages and self.web_search is not None:
            t.arm_filler(self._filler_deadline(), "checking_web")
            try:
                results = self.web_search(f"{ent} FFXI wiki", self.cfg.web_timeout_s)
            except Exception as e:  # noqa: BLE001
                log.warning("web search failed: %s", e)
                results = []
            passages = [p for p in web_passages(results) if p.chunk.rank == 2]
        if t.stopped():
            return
        if not passages:
            self._say_only(t, say("source_general_none", lang).format(entity=ent), t0)
            return
        self._llm_answer(t, q, passages, t0, self._player_block(None), about=ent,
                         previous=self.conversation.previous_block(), map_query="",
                         extra="The player asks what the general FFXI wikis (outside Horizon) "
                               "say: answer from these base-game sources only.")

    def _era_answer(self, t: _Turn, prev, q: str, t0: float, web_ok: bool = False) -> None:
        """"is that 75 era?": from the previous answer's sources; base-game pages carry no
        date, so dated evidence is looked for on the web."""
        lang = t.lang
        t.timings["route"] = self._ms(t0)
        t.timings["route_kind"] = "era75"
        t.record = False
        if prev.ranks and all(r == 1 for r in prev.ranks):
            self._say_only(t, say("era75_horizon", lang), t0)
            return
        if not prev.ranks:
            self._say_only(t, say("era75_no_source", lang), t0)
            return
        dated: list[Passage] = []
        if self.web_search is not None and not web_ok:
            self._offer_web(t, t0, "era", q, prev=prev)
            return
        if self.web_search is not None:
            t.arm_filler(self._filler_deadline(), "checking_web")
            try:
                results = self.web_search(f"{prev.entity} FFXI 75 era", self.cfg.web_timeout_s)
            except Exception as e:  # noqa: BLE001
                log.warning("web search failed: %s", e)
                results = []
            raise_at = level_cap_raise(self.index)
            cutoff = int(_YEAR.search(raise_at[0]).group(1)) if raise_at else None
            for p in web_passages(results):
                d = source_date(p.chunk.text)
                y = _YEAR.search(d or "")
                if d and y and (cutoff is None or int(y.group(1)) < cutoff):
                    dated.append(p)
        if t.stopped():
            return
        if not dated:
            self._say_only(t, say("era75_undated", lang), t0)
            return
        t.dates = {p.chunk.url: source_date(p.chunk.text) for p in dated}
        t.era75 = raise_at is not None
        if raise_at:
            extra = (f"Every source below carries a date before the level-cap raise "
                     f"({raise_at[0]}, as an indexed source states). Say what it reports for "
                     f"the previous answer and give its date. If none of them is about it, "
                     f"reply NO_ANSWER.")
        else:  # no indexed source dates the raise: report the dates, claim nothing about 75
            extra = ("Each source below carries a date. Say what it reports for the previous "
                     "answer and give its date. Do not say whether that date is in the level-75 "
                     "era: no source here gives the level-cap raise date. If none of them is "
                     "about it, reply NO_ANSWER.")
            t.say(say("era75_dated", lang), answer=False, t_ms=self._ms(t0))
        self._llm_answer(t, q, dated, t0, None, about=prev.entity, map_query="",
                         previous=self.conversation.previous_block(), extra=extra)

    def _player_block(self, player: CharacterInfo | None, extra_line: str | None = None,
                      question: str = "") -> str | None:
        lines = []
        if player is not None:
            lines.append(character_context(player))
            if extra_line:
                lines.append(extra_line)
        stated = self.conversation.player_lines(question)
        if stated:
            lines.append(stated)
        return "\n".join(lines) or None

    def _sentence_entity(self, sentence: str) -> str | None:
        """The entity a sentence is about, only when it is its explicit subject."""
        return conv.subject_entity(sentence, conv.named_titles(sentence, self.index))

    def _answer(self, t: _Turn, question: str, t0: float, label: str | None = None,
                more: list[Passage] | None = None, mode: str | None = None,
                route: Route | None = None, web_ok: bool = False) -> None:
        """label: a follow-up's own words (question is then "entity + words", used for
        routing and retrieval); more: "la suite", the previous turn's passages; mode: a
        wiki answer mode forced by the caller ("lore_full")."""
        lang = t.lang
        if label is not None or more is not None:
            t.cacheable = False  # uses the conversation
        player = self._player()  # cached only: never waits for the network
        # "can I do Ninja?" / "do I have Ninja?": from the unlock quest
        job = job_unlock_question(question) or own_job(question)
        if job and self.index is not None:
            u = job_unlock(self.index, job)
            t.timings["route"] = self._ms(t0)
            if u is not None and (u.starting or u.quest):
                t.timings["route_kind"] = "job_unlock"
                self._unlock_answer(t, u, player, t0)
                return
        if more is not None:
            r = Route("wiki", None, list(more))
        elif route is not None:  # computed by tier 1, in parallel with the translation
            r = route
        elif player is not None:  # job + level known: "best X" is answered for this player
            r = self.router(question, self.index, has_character_context=True)
        else:  # custom routers (tests, eval) may take only (question, index)
            r = self.router(question, self.index)
        t.timings["route"] = self._ms(t0)
        t.timings["retrieve"] = r.retrieve_ms
        t.timings["route_kind"] = r.kind
        mode = mode or getattr(r, "mode", "plain") or "plain"
        t.mode = mode
        if mode != "plain":
            t.timings["mode"] = mode
        log.info("route=%s mode=%s item=%s passages=%d", r.kind, mode, r.item, len(r.passages))
        if t.stopped():
            return

        if r.kind == "clarify":  # "best X" with no job / level: ask, no LLM call
            text = say("clarify_job_level", t.lang)
            t.say(text, t_ms=self._ms(t0))
            t.put(Detail(text, []))
            return

        if r.kind == "self":  # "what level am I": from the profile, no LLM
            self._self_answer(t, r.item or "level", t0, question)
            return

        if r.kind == "price":
            t.entity = t.entity or r.item
            self._price(t, r.item or "", t0, question)
            return

        passages = r.passages
        if r.kind == "web" and not web_ok and self.web_search is not None:
            self._offer_web(t, t0, "answer", question)
            return
        if r.kind == "web":
            t.arm_filler(self._filler_deadline(), "checking_web")
            if self.web_search is None:
                t.say(say("web_unavailable", lang), t_ms=self._ms(t0))
                return
            t1 = self.clock()
            try:
                results = self.web_search(question, self.cfg.web_timeout_s)
            except Exception as e:  # noqa: BLE001
                log.warning("web search failed: %s", e)
                results = []
            t.timings["retrieve"] = round((self.clock() - t1) * 1000, 1)
            passages = web_passages(results)
            if t.stopped():
                return

        if not passages:
            self._not_found(t, t0)
            return
        t.passages = list(passages)
        cmp_line = None
        if player is not None and nation_missions.relevant(question):
            cmp_line = nation_missions.context(player)
        elif player is not None:
            cmp = compare_level(player, question, passages)
            # "can I wear X" / "is X good for me": no LLM when the comparison is decisive
            if cmp is not None and cmp.decisive and level_question(question):
                self._comparison_answer(t, cmp, t0)
                return
            # for an unresolved job question, a comparison only when its verdict is certain
            if cmp is not None and (cmp.decisive or not job):
                cmp_line = cmp.line()
        block = self._player_block(player, cmp_line, question)
        if cmp_line is not None or self.conversation.player_lines():
            t.cacheable = False  # character data used, or stated facts in the prompt
        if mode in ("lore", "lore_full"):
            t.cacheable = False  # Ruling: lore turns are not cached ("la suite" needs them)
        if label is not None:  # follow-up: the previous turn(s), and what "it" is
            self._llm_answer(t, label, passages, t0, block, about=t.entity,
                             previous=self.conversation.previous_block(), map_query=question,
                             mode=mode)
        else:
            self._llm_answer(t, question, passages, t0, block, mode=mode)

    def _unlock_answer(self, t: _Turn, u: JobUnlock, player: CharacterInfo | None,
                       t0: float) -> None:
        lang = t.lang
        t.cacheable = False  # character data
        text = unlock_sentence(u, player, lang)
        t.say(text, t_ms=self._ms(t0))
        rank = u.rank
        full = text
        if rank == 2:
            tag = say("base_game_tag", lang)
            t.say(tag + ".")
            full += f" _{tag}._"
        src = [Source(u.job, u.job_url, u.rank)]
        rows = [full]
        if u.quest:
            src.append(Source(u.quest, u.quest_url, u.rank))
            rows += ["", f"**{u.job}**: unlocked by the quest **{u.quest}**",
                     f"- Requirements: {u.requirements}"]
        t.put(Detail(_detail_md("\n".join(rows), src, lang), src))

    def _comparison_answer(self, t: _Turn, cmp: LevelComparison, t0: float) -> None:
        lang = t.lang
        t.cacheable = False  # character data
        text = comparison_sentence(cmp, lang)
        t.say(text, t_ms=self._ms(t0))
        full = text
        if cmp.rank == 2:  # rank-2 only source: the base-game tag, as for any answer
            tag = say("base_game_tag", lang)
            t.say(tag + ".")
            full += f" _{tag}._"
        need = (f"levels {cmp.lo}-{cmp.hi}" if cmp.lo is not None else f"level {cmp.need}")
        rows = [full, "", "**Comparison**", f"- {cmp.title}: {need}",
                f"- You: {cmp.job} {cmp.level} (main job)"]
        if cmp.job_ok is not None:
            rows.append(f"- {cmp.job} in its jobs list: {'yes' if cmp.job_ok else 'no'}")
        src = [Source(cmp.title, cmp.url, cmp.rank)]
        t.put(Detail(_detail_md("\n".join(rows), src, lang), src))

    def _player(self) -> CharacterInfo | None:
        c = self.character
        if c is None or not getattr(c, "name", ""):
            return None
        try:
            c.prefetch()  # no-op when fresh; else refresh in the background for next time
            return c.peek()
        except Exception as e:  # noqa: BLE001
            log.warning("character context unavailable: %s", e)
            return None

    def _wallet_answer(self, t, name, wallet, t0):
        t.cacheable = False
        t.timings["route_kind"] = "gil"
        notes = self.conversation.notes
        amount = 0
        if not name or notes is None:
            key = "character_missing" if not name else "gil_failed"
        else:
            balance = notes.get_gil(name)
            action, value = wallet or ("read", 0)
            if action == "clarify":
                key, amount = "gil_clarify", value
            elif action == "save" or (action == "spend" and balance is not None and balance >= value):
                amount = value if action == "save" else balance - value
                try:
                    notes.set_gil(name, amount)
                    key = "gil_saved"
                except (OSError, ValueError):
                    key = "gil_failed"
            elif balance is None:
                key = "gil_unknown"
            elif action == "estimate" and balance >= value:
                key, amount = "gil_estimate", balance - value
            elif wallet:
                amount = abs(balance - wallet[1])
                key = "gil_enough" if balance >= wallet[1] else "gil_short"
            else:
                key, amount = "gil_balance", balance
        self._say_only(t, say(key, t.lang).format(amount=_gil(amount, t.lang)), t0)

    def _mission_answer(self, t, info, query, question, t0):
        t.timings["route_kind"] = "missions"
        t.entity = info.nation
        lang = t.lang
        entries = nation_missions.find(self.index, info, query, question)
        if not entries:
            self._say_only(t, say("mission_missing", lang), t0)
            return
        t.passages = [m.passages[0] for m in entries]
        if query.startswith("after:"):
            t.passages.append(entries[0].passages[-1])
        items = ", ".join(f"{m.code} {m.name}" for m in entries)
        if query == "list":
            lines = [self_sentence(info, "rank", lang)[0],
                     say("mission_list", lang).format(items=items), say("mission_progress", lang)]
        elif query.startswith("goal:"):
            lines = [say("mission_goal", lang).format(mission=items, rank=query[5:])]
        else:
            lines = [say("mission_next", lang).format(items=items) if query.startswith("after:") else items + "."]
            if entries[0].start:
                lines.append(say("mission_start", lang).format(start=entries[0].start))
        for line in lines:
            t.say(line, t_ms=self._ms(t0))
        sources = _dedupe_sources(t.passages)
        t.put(Detail(_detail_md(" ".join(lines), sources, lang), sources))

    def _whm_answer(self, t, request, t0):
        info = None
        if self.character and getattr(self.character, "name", ""):
            try:
                info = self.character.peek()
                if not info and request.explicit and not request.level and not request.strategy:
                    info = self.character.get(timeout=2.0)
            except Exception:
                info = None
        result = whm.answer(self.index, request, info, _SLOT_NAMES["en"])
        if not result:
            return False
        t.cacheable = False
        t.timings["route_kind"] = "whm_guide"
        t.mode = "whm:" + request.role
        t.gear_slot, t.gear_job = request.slot, "WHM"
        t.guide_level = request.level
        t.entity = result.focus.name if result.focus else "White Mage: Guide to Weapons and Armor"
        t.passages = result.passages
        for line in result.lines:
            t.say(line, t_ms=self._ms(t0))
        if result.focus:
            self._finish_gear(t, [result.body], result.focus, t0)
        else:
            sources = _dedupe_sources(t.passages)
            t.put(Detail(_detail_md(result.body, sources), sources))
        return True

    def _finish_gear(self, t, lines, choice, t0):
        """Check the exact single-item median only after sending the first spoken answer."""
        sources = _dedupe_sources(t.passages)
        limit = gear.budget(t.question)
        if limit is not None and not t.stopped():
            timeout = self.cfg.price_timeout_s

            def lookup():
                if self.prices and self.prices.available():
                    return self.prices.lookup(choice.name, timeout)

            price = _Bg(lookup, name="gear-price").wait(timeout)
            if t.stopped():
                return
            if (price and price.item.casefold() == choice.name.casefold()
                    and isinstance(price.median, int) and price.median > 0):
                delta = price.median - limit
                key = "gear_under" if delta < 0 else "gear_over" if delta > 0 else "gear_even"
                text = say(key).format(item=choice.name, price=_gil(price.median, t.lang),
                                       difference=_gil(abs(delta), t.lang))
                sources.append(Source(price.item, price.url, 1))
            else:
                text = say("gear_no_price").format(item=choice.name)
            lines.append(text)
            t.say(text, t_ms=self._ms(t0))
        elif self.conversation.facts.low_budget or re.search(r"\b(?:budget|cheap|afford|gil|price)\b", t.question, re.I):
            lines.append(say("gear_budget").format(item=choice.name))
        t.put(Detail(_detail_md("\n".join(lines), sources, t.lang), sources))

    def _suggest_gear(self, t, info, equipped, options, other_job, t0):
        lang = t.lang
        metric, baseline, first, verified = options[0]
        t.entity = first.name
        values = dict(item=first.name, job=info.main_job, level=info.main_level, need=first.level,
                      stat=metric, value=first.stats[metric])
        lines = [f"**{info.main_job} {info.main_level} · {_SLOT_NAMES[lang][t.gear_slot].title()}**"]
        if other_job:
            lines.append(say("gear_other_job").format(**values))
        if baseline:
            values.update(old=baseline.stats[metric], worn=baseline.name)
        if baseline and re.search(r"\b(?:until|wait|keep it|keep the|really)\b", t.question, re.I):
            t.say(say("gear_wait").format(**values), t_ms=self._ms(t0))
        t.say(say("gear_compare" if baseline else "gear_consider").format(**values), t_ms=self._ms(t0))
        t.say(say("gear_confirmed" if verified else "gear_uncertain").format(**values), t_ms=self._ms(t0))
        if not other_job:
            verdicts, refs = gear.assess(self.index, info, equipped, lang)
            t.passages.extend(refs)
            lines.extend("- " + text + (" " + stats if stats else "") for text, stats in verdicts)
            exp_ring = gear.exp_ring(self.index, equipped.values())
            if exp_ring:
                name, match = exp_ring
                t.passages.append(match)
                tip = say("exp_ring").format(item=name)
                lines.append(tip)
                if len(t.spoken) < 3 and gear.budget(t.question) is None:
                    t.say(tip, t_ms=self._ms(t0))
        hints = gear.acquisition(self.index, [it.name for _, _, it, _ in options], lang)
        for stat, prior, choice, allowed in options:
            t.passages.append(Passage(choice.chunk, 1.0))
            fit = f"{info.main_job} verified" if allowed else say("gear_unknown_jobs")
            delta = f" (+{choice.stats[stat] - prior.stats[stat]} vs {prior.name})" if prior else ""
            lines.append(f"- **{stat} · {choice.name}** · Level {choice.level}{delta} · {fit}")
            lines.append(f"  {choice.description}")
            if choice.name in hints:
                lines.append("  · " + hints[choice.name])
        self._finish_gear(t, lines, first, t0)

    def _advice_answer(self, t, info, t0):
        t.timings["route_kind"] = "gear"
        job = t.gear_job or info.main_job
        if not job:
            self._say_only(t, say("gear_no_profile"), t0)
            return
        title, trained = job_level(info, job, False)
        level = t.guide_level if t.guide_level is not None else (info.main_level if job == info.main_job else trained)
        if level is None or (not level and t.guide_level is None):
            self._say_only(t, say("gear_unknown_level").format(job=title), t0)
            return
        if not 1 <= level <= 75:
            self._say_only(t, say("guide_limit"), t0)
            return
        if job != info.main_job or level != info.main_level:
            if t.mode == "bargain":
                self._say_only(t, say("gear_live_only"), t0)
                return
            t.mode = "job_guide"
        t.gear_job = job
        guide = t.mode == "job_guide"
        target = dataclasses.replace(info, main_job=job, main_level=level)
        options = advice.candidates(self.index, target, t.gear_slot, t.gear_goal, guide)
        if not options:
            if t.mode == "advisor" and not t.gear_goal and gear.progression(self.index, info, t.gear_slot):
                self._gear_answer(t, info, True, t0)
                return
            self._say_only(t, say("guide_missing" if guide else "gear_no_fit").format(job=job, level=level), t0)
            return
        lines = [f"**{job} {level}**"]
        spoken = []
        if t.mode == "bargain":
            t.say(say("gear_scan").format(job=job, level=level), t_ms=self._ms(t0))
            timeout = self.cfg.price_timeout_s
            priced = _Bg(lambda: advice.market_choices(self.prices, options, timeout), "upgrade-prices").wait(timeout)
            if t.stopped():
                return
            if priced:
                options = priced
                first = priced[0]
                amount = first.price.median
                count = len({p.item.name for p in priced})
                spoken.append(say("gear_lowest" if count > 1 else "gear_one_price").format(
                    item=first.item.name, price=f"{amount:,}", count=count))
                limit = gear.budget(t.question)
                if limit is not None:
                    key = "gear_above" if amount > limit else "gear_below" if amount < limit else "gear_equal"
                    spoken.append(say(key).format(delta=f"{abs(amount - limit):,}"))
                notes = self.conversation.notes
                balance = notes.get_gil(info.name) if notes and info.name else None
                if balance is not None:
                    key = "gear_saved_short" if amount > balance else "gear_saved_left"
                    spoken.append(say(key).format(delta=f"{amount - balance:,}", amount=f"{balance - amount:,}"))
            else:
                spoken.append(say("gear_unpriced"))
        picks = list(advice.per_slot(options))
        t.entity = picks[0].item.name
        hints = gear.acquisition(self.index, [p.item.name for p in picks], t.lang)
        price_sources = []
        for i, pick in enumerate(picks):
            item, old, stat = pick.item, pick.current, pick.metric
            slot = _SLOT_NAMES["en"][pick.slot]
            t.passages.append(Passage(item.chunk, 1.0))
            if pick.guide:
                t.passages.append(pick.guide)
            if old:
                t.passages.append(Passage(old.chunk, 1.0))
                line = say("gear_gain").format(slot=slot, old=old.name, item=item.name, stat=stat,
                                                before=old.stats[stat], after=item.stats[stat])
            else:
                line = say("guide_pick" if i == 0 else "guide_more").format(
                    job=job, level=level, item=item.name, slot=slot, need=item.level)
            if i == 0 or (guide and i < 3):
                spoken.append(line)
            if i == 0 and not guide and pick.guide and t.mode != "bargain":
                spoken.append(say("gear_guide_match").format(guide=pick.guide.chunk.page_title, item=item.name))
            lines.extend(["", f"**{slot.title()} · {item.name} · Level {item.level}**", line])
            if old:
                lines.append(f"- {old.name} · {old.description}")
            lines.append(f"- {item.name} · {item.description}")
            if pick.guide:
                lines.append(f"- {pick.guide.chunk.page_title}")
            if item.name in hints:
                lines.append("- " + hints[item.name])
            if pick.price:
                lines.append(f"- PSXI · {pick.price.median:,} gil (single-item median)")
                price_sources.append(Source(item.name, pick.price.url, 1))
        if not guide and t.gear_slot == "all":
            covered = {p.slot for p in picks}
            omitted = [v for k, v in info.equipment.items() if v and k not in covered]
            if omitted:
                lines.append(say("gear_omitted") + " · " + ", ".join(omitted))
        if any(p.guide and p.guide.chunk.rank == 2 for p in picks):
            spoken.append(say("base_game_tag"))
        elif not picks[0].guide:
            lines.append(say("gear_catalog_only"))
        for sentence in spoken:
            t.say(sentence, t_ms=self._ms(t0))
        sources = _dedupe_sources(t.passages) + price_sources
        summary = [line for line in spoken if line not in lines]
        t.put(Detail(_detail_md("\n".join([*summary, *lines]), sources), sources))

    def _gear_answer(self, t, info, upgrade, t0):
        lang, slot = t.lang, t.gear_slot
        names = _SLOT_NAMES[lang]
        t.timings["route_kind"] = "gear"
        equipped = info.equipment if slot == "all" else {
            k: info.equipment[k] for k in gear.members(slot) if info.equipment.get(k)}
        item = say("gear_all", lang) if slot == "all" else ", ".join(equipped.values())
        t.entity = item or names.get(slot)
        if not equipped:
            self._say_only(t, say("gear_empty", lang).format(slot=names.get(slot, item)), t0)
            return
        if not upgrade:
            if slot == "all":
                text, detail = self_sentence(info, "equip", lang)
                t.say(text, t_ms=self._ms(t0))
                t.put(Detail(detail, []))
            elif slot in ("ear", "ring"):
                if len(equipped) == 2:
                    first, second = equipped.values()
                    text = say("gear_pair", lang).format(first=first, second=second)
                else:
                    text = say("gear_single", lang).format(slot=names[slot], item=item)
                t.say(text, t_ms=self._ms(t0))
                t.put(Detail("\n".join(f"- **{names[k].capitalize()}** · {v}" for k, v in equipped.items()), []))
            else:
                key = "gear_" + slot if slot in ("main", "ear1", "ear2", "ring1", "ring2") else "gear_slot"
                self._say_only(t, say(key, lang).format(item=item, slot=names[slot]), t0)
            return
        other_job = bool(t.gear_job and t.gear_job != info.main_job)
        if other_job:
            title, trained = job_level(info, t.gear_job, False)
            if not trained:
                self._say_only(t, say("gear_unknown_level").format(job=title), t0)
                return
            if slot == "all":
                self._say_only(t, say("gear_other_job").format(job=title, level=trained), t0)
                return
            info = dataclasses.replace(info, main_job=t.gear_job, main_level=trained,
                                       sub_job=None, sub_level=None)
        if not info.main_job or not info.main_level:
            self._say_only(t, say("gear_no_profile", lang), t0)
            return
        if slot != "all" and (other_job or t.gear_goal or (slot.rstrip("12") in ("ear", "ring")
                              and (gear._UPGRADE.search(conv.fold(t.question)) or "instead" in t.question.lower()))):
            choices = gear.alternatives(self.index, info, slot, equipped, t.gear_goal, different_job=other_job)
            if choices:
                self._suggest_gear(t, info, equipped, choices, other_job, t0)
                return
            if t.gear_goal or other_job:
                key = "gear_missing_goal" if t.gear_goal else "gear_other_job"
                self._say_only(t, say(key).format(stat=t.gear_goal, level=info.main_level, job=info.main_job), t0)
                return
        routes = gear.progression(self.index, info, slot)
        if slot.rstrip("12") in ("ear", "ring") and (not routes or routes[0].steps[0].level > info.main_level):
            choices = gear.alternatives(self.index, info, slot, equipped)
            if choices and choices[0][1] and choices[0][1].level <= info.main_level:
                self._suggest_gear(t, info, equipped, choices, False, t0)
                return
        lines = [f"**{info.job_string}**"]
        assess = gear.assessing(t.question)
        if assess:
            verdicts, passages = gear.assess(self.index, info, equipped, lang)
            t.passages.extend(passages)
            for i, (text, stats) in enumerate(verdicts):
                if i < 2:
                    t.say(text, t_ms=self._ms(t0))
                lines.append("- " + text + (" " + stats if stats else ""))
            if not routes:
                sources = _dedupe_sources(t.passages)
                t.put(Detail(_detail_md("\n".join(lines), sources, lang), sources))
                return
        elif not routes:
            self._say_only(t, say("gear_unverified", lang).format(item=item), t0)
            return
        focus = routes[0]
        t.entity = focus.steps[0].name
        if not assess:
            t.say(say("gear_context", lang).format(job=info.main_job, level=info.main_level,
                                                   item=focus.current.name), t_ms=self._ms(t0))
        acquisition = gear.obtain(self.index, routes, lang)
        lines.append(say("gear_basis", lang))
        for route in routes:
            prior = route.current
            metric = route.metric
            stat = metric.rstrip("%")
            unit = "%" if metric.endswith("%") else ""
            lines.extend(["", f"**{names[route.slot].capitalize()} · {prior.name}**", prior.description])
            t.passages.append(Passage(prior.chunk, 1.0, 1.0))
            for i, step in enumerate(route.steps):
                gain = str(step.stats[metric] - prior.stats[metric]) + unit
                now = step.level <= info.main_level
                if route is focus and i < (1 if assess else 2):
                    key = "gear_now" if now else "gear_later"
                    t.say(say(key, lang).format(item=step.name, level=step.level, gain=gain, stat=stat),
                          t_ms=self._ms(t0))
                when = say("gear_available", lang) if now else f"{say('gear_level', lang)} {step.level}"
                lines.append(f"- **{when} · {step.name}** (+{gain} {stat}) — {step.description}")
                if step.name in acquisition:
                    lines.append("  · " + acquisition[step.name])
                t.passages.append(Passage(step.chunk, 1.0, 1.0))
                prior = step
        if len(equipped) > 1:
            covered = {r.slot for r in routes}
            missing = [v for k, v in equipped.items() if k not in covered]
            if missing:
                lines.extend(["", say("gear_skipped", lang) + " · " + ", ".join(missing)])
        self._finish_gear(t, lines, focus.steps[0], t0)

    def _self_answer(self, t: _Turn, topic: str, t0: float, question: str = "",
                     mission_query: str = "", job: tuple[str, bool] | None = None) -> None:
        lang = t.lang
        t.cacheable = False  # character data
        c = self.character
        if topic == "own":  # inventory is not public: only "equipped" can be known
            info = None
            if c is not None and getattr(c, "name", ""):
                try:
                    info = c.peek()
                except Exception:  # noqa: BLE001
                    info = None
            text = own_sentence(info, own_item(question) or "", lang)
            t.say(text, t_ms=self._ms(t0))
            t.put(Detail(text, []))
            return
        if c is None or not getattr(c, "name", ""):
            key = "character_missing"
            info = None
        else:
            try:
                info = c.peek() or c.get(timeout=2.0)
            except Exception:  # noqa: BLE001
                info = None
            key = ("character_not_found" if getattr(c, "status", None) == "not_found"
                   else "character_unavailable")
        if info is None:
            text = say(key, lang).format(name=getattr(c, "name", ""))
            t.say(text, t_ms=self._ms(t0))
            t.put(Detail(text, []))
            return
        if job:
            code, support = job
            code = code or info.sub_job
            t.timings["route_kind"] = "job_level"
            t.entity = code
            title, level = job_level(info, code, support)
            key = "job_support" if support else "job_trained"
            if level is None:
                key = "job_support_missing" if support else "job_level_missing"
            text = say(key, lang).format(job=title, level=level)
            t.say(text, t_ms=self._ms(t0))
            t.put(Detail(text, []))
            return
        if mission_query:
            self._mission_answer(t, info, mission_query, question, t0)
            return
        if topic == "advice":
            self._advice_answer(t, info, t0)
            return
        if t.gear_slot:
            self._gear_answer(t, info, topic == "upgrade", t0)
            return
        if topic in ("rank", "nation"):
            t.timings["route_kind"] = "nation_rank"
            t.entity = info.nation or info.rank
        if topic in ("level", "jobs"):
            t.timings["route_kind"] = "profile_jobs"
            t.entity = info.main_job
            if topic == "jobs" and not re.search(r"\b(?:jobs|metiers)\b", conv.fold(question)):
                topic = "level"
        text, detail = self_sentence(info, topic, lang)
        t.say(text, t_ms=self._ms(t0))
        t.put(Detail(detail, []))

    def _not_found(self, t: _Turn, t0: float) -> None:
        text = say("not_found", t.lang)
        t.say(text, t_ms=self._ms(t0))
        t.put(Detail(text, []))

    def _price(self, t: _Turn, item: str, t0: float, question: str = "",
               qty: int | None = None) -> None:
        """qty: a quantity carried over from the previous turn (no premise check again).
        PSXI (AH median) and the bazaars (HorizonXI API) start at once, in parallel, within
        the price budget; the AH sentence is spoken as soon as it is ready, the bazaar one
        follows. Both are shown as they are, labelled, never reconciled. Item facts are
        waited for only to multiply stacks."""
        lang = t.lang
        h, p = self.horizon, self.prices
        budget = self.cfg.price_timeout_s
        t1 = self.clock()
        try:
            ok = p is not None and p.available()
        except Exception:  # noqa: BLE001
            ok = False
        psxi = _Bg(lambda: p.lookup(item, budget), name="psxi") if ok else None
        bazaar = (_Bg(lambda: h.bazaar_offers(item, timeout=budget), name="bazaar")
                  if h is not None and item else None)
        if psxi is None and bazaar is None:
            text = say("prices_unavailable", lang)
            t.say(text, t_ms=self._ms(t0))
            t.put(Detail(text, []))
            return
        self._prefetch_facts(t, item)
        stack = None
        if re.search(r"\bstacks?\b", conv.fold(question or "")):
            stack = facts_stack(t.facts.wait(min(1.0, budget)) if t.facts else None) or \
                stack_size(self.index, item)
        asked = conv.quantity(question, item, stack) if question else None
        if asked is None and qty:
            asked, check = qty, False
        else:
            check = True
        qty = asked
        if check and qty and qty > 1 and reusable_in_sources(self.index, item):
            # premise check, from the item's own wiki page only: "99 Fly Lures"
            t.say(say("premise_reusable", lang).format(qty=qty, item=item), t_ms=self._ms(t0))
            qty = 2  # one, plus a spare
        t.qty = qty
        t.arm_filler(self._filler_deadline(), "filler_price")
        info = psxi.wait(budget - (self.clock() - t1)) if psxi else None
        if t.stopped():
            return
        sentence = price_sentence(info, lang) if info is not None else None
        extras = price_extras(info, qty, lang) if sentence is not None else []
        for x in [sentence] + extras:  # the AH answer first, without waiting for bazaars
            if x:
                t.say(x, t_ms=self._ms(t0))
        offers = (bazaar.wait(budget - (self.clock() - t1)) or []) if bazaar else []
        t.timings["retrieve"] = round((self.clock() - t1) * 1000, 1)
        if t.stopped():
            return
        best = next((o for o in offers if getattr(o, "online", False)), None)
        bz = (say("bazaar_cheapest", lang).format(price=_gil(best.price, lang), zone=best.zone)
              if best is not None else None)
        if bz:
            t.say(bz, t_ms=self._ms(t0))
        if sentence is None and bz is None:
            key = "price_not_found" if ok or offers else "prices_unavailable"
            text = say(key, lang)
            t.say(text, t_ms=self._ms(t0))
            t.put(Detail(f"**{item}**: {text}", []))
            return
        name = info.item if info is not None else item
        rows = [f"**{name}**"] + [f"- {x}" for x in extras]
        src: list[Source] = []
        if info is not None:
            if info.median is not None:
                rows.append(f"- AH median (PSXI): {_gil(info.median, lang)} gil")
            if info.stack_median is not None:
                rows.append(f"- AH stack median (PSXI): {_gil(info.stack_median, lang)} gil")
            if info.last_sale_iso:
                rows.append(f"- Last sale: {info.last_sale_iso}")
            src.append(Source(info.item, info.url, 1))
        if best is not None:
            rows.append(f"- Cheapest bazaar (online seller): {_gil(best.price, lang)} gil, "
                        f"{best.zone}, {best.quantity} in stock")
            src.append(Source("HorizonXI bazaars", "https://horizonxi.com/", 1))
        t.put(Detail(_detail_md("\n".join(rows), src, lang), src))

    def _llm_answer(self, t: _Turn, question: str, passages: list[Passage], t0: float,
                    player: str | None = None, previous: str | None = None,
                    about: str | None = None, map_query: str | None = None,
                    extra: str | None = None, mode: str = "plain") -> None:
        """previous: the "Previous turn:" block (follow-ups only); about: the inherited
        entity, named on the question line; map_query: what map_lookup gets ("" = none);
        mode: "plain", "explain", "lore" or "lore_full" (prompt shape, spoken / window size)."""
        lang = t.lang
        if previous or extra:
            t.cacheable = False
        facts = t.facts.value if t.facts is not None and t.facts.ready() else None
        db = item_db_passage(facts, t.entity or "") if facts and t.entity else None
        if db is not None:  # official data ready in time: a rank-1 source; never waited for
            passages = [db] + list(passages)
        t.passages = list(passages)
        asked = f"{question} (about: {about})" if about else question
        kept: list = []
        messages = build_messages(asked, lang, passages, extra=extra, player=player,
                                  previous=previous,
                                  mode=mode if mode != "plain" else None,
                                  length=getattr(self, "answer_length", "normal"), kept=kept)
        if passages:  # window sources and the self-check follow what the model really read
            passages = kept
            t.passages = list(kept)
        length = getattr(self, "answer_length", "normal")
        max_spoken = spoken_limit(mode, question, length)
        # short: exact values up to the normal cap; long / full: their own cap
        max_exact = max(max_spoken, spoken_limit(mode, question))
        t.arm_filler(self._filler_deadline(), "filler_wiki")
        first = [True]
        truncated = [False]

        def tokens() -> Iterator[str]:
            stream = self.llm.stream(messages, t.stop)
            try:
                for tok in stream:
                    if first[0]:
                        first[0] = False
                        t.timings["llm_first_token"] = self._ms(t0)
                    if t.stopped():
                        return
                    if self._past_cap(t0):
                        truncated[0] = True
                        return
                    yield tok
            finally:
                close = getattr(stream, "close", None)
                if close:
                    close()  # releases the HTTP response right away

        sentences: list[str] = []
        capper = ListCapper(lang)
        spoken = 0
        tok_gen = tokens()
        sent_gen = split_sentences(tok_gen)
        try:
            for sent in sent_gen:
                if t.stopped():
                    return
                if truncated[0]:
                    break  # the tail is an unfinished fragment: never speak it
                if NO_ANSWER in sent:
                    if not sentences:
                        self._not_found(t, t0)
                        return
                    continue  # late NO_ANSWER after a real sentence: drop it
                if _MAP_NOTICE.fullmatch(sent.strip()):
                    continue
                sentences.append(sent)
                for piece in capper.feed(sent):
                    if spoken >= max_spoken and not (
                            spoken < max_exact and _EXACT_VALUE.search(piece)):
                        break
                    text = _speakable(piece)
                    # every spoken piece counts, comma fragments too (it is audio all the same)
                    if text and t.say(text, t_ms=self._ms(t0)):
                        spoken += 1
        finally:
            sent_gen.close()
            tok_gen.close()
        if truncated[0]:
            if sentences:
                t.put(Detail(_detail_md(" ".join(sentences), _dedupe_sources(passages), lang),
                             _dedupe_sources(passages)))
            self._hit_cap(t, t0)
            return
        if t.stopped():
            return
        if not sentences:
            self._not_found(t, t0)
            return

        full = " ".join(sentences)
        for fix in self._self_check(t, sentences, passages):
            full += f" _{fix}_"
        tag = say("base_game_tag", lang)
        if passages and all(p.chunk.rank == 2 for p in passages) and tag.lower() not in full.lower():
            t.say(tag + ".")
            full += f" _{tag}._"
        if mode in DETAIL_BULLETS:  # a short structured window, never the page
            body = _bullets(sentences, DETAIL_BULLETS[mode])
            tail = full[len(" ".join(sentences)):].strip()
            full = body + (f"\n\n{tail}" if tail else "")
        checked = facts is not None or t.facts is None
        warn = self._conflict_lines(t, facts, lang) if facts else ""
        if db is not None or warn:
            t.cacheable = False  # official data of the moment: never replayed
        srcs = _dedupe_sources(passages)
        t.put(Detail(_detail_md(f"{warn}\n\n{full}" if warn else full, srcs, lang, t.dates,
                                t.era75), srcs))

        if self.map_lookup is not None and map_query != "" and not t.stopped():
            try:
                marks = self._map_for(map_query or question, t.zone, " ".join(t.spoken))
            except Exception as e:  # noqa: BLE001
                log.warning("map lookup failed: %s", e)
                marks = None
            if marks is not None:
                if getattr(marks, "pins", None):
                    t.cacheable = False  # the player's own pins can change any time
                t.put(marks)  # the map shows itself: nothing is said about it
        if not checked and not t.stopped():
            # official facts arrived after the LLM started: check them now, post any
            # conflict to the window afterwards (the spoken answer was never delayed)
            left = self.cfg.hard_cap_s - (self.clock() - t0)
            late = t.facts.wait(min(FACTS_LATE_WAIT_S, max(0.0, left - 0.2)))
            warn = self._conflict_lines(t, late, lang) if late else ""
            if late is not None:
                t.cacheable = False  # official data arrived: not replayed later
            if warn and not t.stopped():
                t.put(Detail(_detail_md(f"{warn}\n\n{full}", srcs, lang, t.dates, t.era75),
                             srcs))
        if not t.stopped():
            t.clean = True
