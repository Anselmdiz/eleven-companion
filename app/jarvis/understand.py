"""Tier 1 of step 3: one short AI call turns any wording into an intent and names.

The AI only translates; it never answers. Every name it gives is checked against the graph
(or the wiki titles) before use, and the computed answers of graph_answers / answer.py say
the facts. Any failure (no JSON support, bad output, timeout) returns None: the caller keeps
the rules-then-wiki path of before.
"""
from __future__ import annotations

import collections
import re
import threading
import time
from dataclasses import dataclass

from rapidfuzz import fuzz

from jarvis import graph_answers
from jarvis.conversation import fold
from jarvis.graph import names
from jarvis.logs import get_logger

log = get_logger(__name__)

INTENTS = ("self", "fish_where", "obtain", "list_places", "danger", "route", "about", "price",
           "craft", "explain", "lore", "multi", "chat", "unknown")
SELF_TOPICS = ("level", "jobs", "equip", "weapon", "name", "gil", "nation", "rank")
_LOCATION = ("fish_where", "obtain", "about", "list_places")
GRAPH_INTENTS = ("fish_where", "obtain", "list_places", "danger", "about", "route")
TIMEOUT_S = 2.5
NUM_PREDICT = 120
NAME_CUTOFF = 85

SCHEMA = {
    "type": "object",
    "properties": {
        "intent": {"type": "string", "enum": list(INTENTS)},
        "self_topic": {"type": ["string", "null"], "enum": list(SELF_TOPICS) + [None]},
        "names": {"type": "array", "items": {"type": "string"}},
        "zone_from": {"type": ["string", "null"]},
        "zone_to": {"type": ["string", "null"]},
        "search": {"type": "string"},
        "followup": {"type": "boolean"},
    },
    "required": ["intent", "names", "search"],
}

PROMPT = """Sort a FFXI player's question. Never answer it. JSON only.
intent:
self: the player's own character (level, jobs, gear, weapon, name, gil, nation, rank); set self_topic
fish_where: where to fish a fish
obtain: how to get an item
list_places: every place of an item, monster, NPC
danger: is a zone dangerous for me
route: go from zone_from to zone_to
about: what or where a monster, zone, item is
price: item cost
craft: crafting, recipes
explain: a mechanic (skillchain, TP)
lore: story, missions
multi: several facts chained (best weapon for me and how to get it)
chat: thanks, hello
unknown: other
names: game names meant (item, fish, monster, NPC, zone) in English, exact, keep +1/-1; translate French words; [] if none; never invent.
A question that is only a name: intent about, names [that name].
search: short English wiki query.
followup: continues the previous turn."""

# the player's own words ("mon niveau", "j'ai", "am I"); bare "moi" / "me" / "je" are not enough:
# "dis-moi le niveau de Bob" is about Bob
_ME = re.compile(r"\b(mon|ma|mes|my|mine|j ai|ai-je|suis-je|je suis|j suis|am i|i am|i m|do i|have i|"
                 r"i have|i ve|did i|can i|je peux|je fais|je porte|j utilise)\b")
_OTHER = re.compile(r"\b(ami|amie|pote|copain|copine|friend|son|sa|ses|his|her|their|leur|leurs|"
                    r"il|elle|he|she|they)\b")
_NAMED = re.compile(r"\b(?:de|d'|of)\s*[A-Z][a-z]+|\b[A-Z][a-z]+'s\b")


@dataclass(frozen=True)
class Understood:
    intent: str
    self_topic: str | None
    names: tuple[str, ...]
    zone_from: str | None
    zone_to: str | None
    search: str
    followup: bool
    ms: float


def self_ok(question: str) -> bool:
    """A question about the player's own character says so ("mon", "my", "j'ai")."""
    if _NAMED.search(question.replace("’", "'")):
        return False  # "le niveau de Bob", "Bob's level"
    q = fold(question).replace("'", " ")
    return bool(_ME.search(q)) and not _OTHER.search(q)


def _parse(d: dict, ms: float) -> Understood | None:
    intent = d.get("intent")
    nm = d.get("names", [])
    if intent not in INTENTS or not isinstance(nm, list):
        return None
    topic = d.get("self_topic")

    def s(x):
        return x.strip() if isinstance(x, str) and x.strip() else None
    return Understood(intent, topic if topic in SELF_TOPICS else None,
                      tuple(x.strip() for x in nm if isinstance(x, str) and x.strip())[:4],
                      s(d.get("zone_from")), s(d.get("zone_to")), s(d.get("search")) or "",
                      bool(d.get("followup")), ms)


class Translator:
    def __init__(self, llm, cache_size: int = 200, clock=time.monotonic):
        self.llm, self.cache_size, self.clock = llm, cache_size, clock
        self._cache: collections.OrderedDict = collections.OrderedDict()
        self._lock = threading.Lock()
        self.calls = self.ok = 0
        self.total_ms = 0.0

    @property
    def available(self) -> bool:
        return callable(getattr(self.llm, "chat_json", None))

    def translate(self, question: str, lang: str, player_line: str | None,
                  previous_line: str | None) -> Understood | None:
        if not self.available:
            return None
        key = (" ".join(re.findall(r"[\w'-]+", fold(question))), lang, previous_line or "",
               str(getattr(self.llm, "model", "")))
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
        user = []
        if player_line:
            user.append(player_line)
        if previous_line:
            user.append(f"Previous turn: {previous_line}")
        user += ["Language: English", f"Question: {question.strip()}"]
        msgs = [{"role": "system", "content": PROMPT}, {"role": "user", "content": "\n".join(user)}]
        t0 = self.clock()
        try:
            out = self.llm.chat_json(msgs, SCHEMA, timeout_s=TIMEOUT_S, num_predict=NUM_PREDICT)
        except Exception as e:  # noqa: BLE001 - any failure: the usual path
            log.info("translation failed: %s", e)
            out = None
        ms = (self.clock() - t0) * 1000
        got = _parse(out, ms) if isinstance(out, dict) else None
        with self._lock:
            self.calls += 1
            if got is not None:
                self.ok += 1
                self.total_ms += ms
                self._cache[key] = got
                while len(self._cache) > self.cache_size:
                    self._cache.popitem(last=False)
        log.info("understood intent=%s names=%s ms=%d", got and got.intent, got and list(got.names), ms)
        return got

    def stats(self) -> dict:
        with self._lock:
            return {"count": self.calls, "ok": self.ok,
                    "avg_ms": round(self.total_ms / self.ok) if self.ok else None}


def verified_ids(g, wanted: tuple[str, ...]) -> list[str]:
    """Graph ids of the names, best first. A name counts only when it is (nearly) a whole entity
    name: "Golden Moat Carp Deluxe" is not "Moat Carp"."""
    out: list[str] = []
    for n in wanted:
        key = " ".join(names.words(n))
        if not key:
            continue
        exact, _ = names._pool(g)
        hits = list(exact.get(key) or exact.get(key.replace(" ", ""), ()))
        if not hits:
            hits = [i for i, _s in names.match(n, g)
                    if fuzz.ratio(key, " ".join(names.words(g._name(i)))) >= NAME_CUTOFF]
        out += [i for i in hits if i not in out]
    return out


def graph_asked(g, u: Understood) -> graph_answers.Asked | None:
    if u.intent == "route":
        a = graph_answers._zone(g, u.zone_from or "")
        b = graph_answers._zone(g, u.zone_to or "")
        return graph_answers.Asked("route", "zone:" + names.norm(b), b, "zone", a, b) if a and b else None
    if u.intent not in GRAPH_INTENTS:
        return None
    ids = verified_ids(g, u.names)
    for eid_ in ids:
        a = graph_answers.asked_for(g, u.intent, eid_)
        if a is not None:
            return a
    if u.intent in _LOCATION:  # "where" intents mixed up (fish_where for a monster): the entity decides
        for eid_ in ids:
            a = graph_answers._where(g, [(eid_, 100)], False, None)
            if a is not None:
                return a
    return None
