"""The player's own character, from the public HorizonXI API (no login, no key).

Routes used (public, read only): ``chars/{name}`` (jobString, jobs, nation, rank) and
``chars/{name}/equip`` (one snake_case item name per slot). ``crafts``, ``ah`` and
``auction-detail`` need a login (401): never called, and no credential is ever asked for
or stored.

Latency: the app calls ``prefetch()`` at the hotkey press (in parallel with recording)
and the answer only ``peek()``s the cache, so the fetch never delays the first spoken
sentence. ``get(timeout)`` waits at most ``timeout`` seconds (used for "what level am I",
which needs no LLM). Nothing here raises.

Self-contained on purpose (own httpx client): jarvis/tools/horizon_api.py may later
share one client with it.
"""
from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass, field
from typing import Callable

import httpx

from jarvis.logs import get_logger

log = get_logger(__name__)

API_BASE = "https://api.horizonxi.com/api/v1/"
USER_AGENT = "JarvisHorizonLocal/0.1"
TTL_S = 300.0         # a profile is fresh for 5 minutes
FAIL_RETRY_S = 30.0   # after a failure, do not retry before this
NATIONS = {0: "San d'Oria", 1: "Bastok", 2: "Windurst"}
# FFXI character names: letters only, 3 to 15 characters (also keeps the URL path safe)
_NAME = re.compile(r"^[A-Za-z]{3,15}$")
_JOB = re.compile(r"([A-Z]{3})\s*(\d{1,2})")
_LOWER_WORDS = {"of", "the", "and", "in", "on", "to", "a", "an"}
SLOTS = ["main", "sub", "ranged", "ammo", "head", "neck", "ear1", "ear2", "body", "hands",
         "ring1", "ring2", "back", "waist", "legs", "feet"]  # linkpearls left out
CONTEXT_SLOTS = ["main", "sub", "ranged", "body"]

TitleMatch = Callable[[str], "str | None"]


@dataclass(frozen=True)
class CharacterInfo:
    name: str
    main_job: str
    main_level: int
    sub_job: str | None
    sub_level: int | None
    jobs: dict[str, int] = field(default_factory=dict)  # only jobs at level >= 1
    nation: str = ""
    rank: str = ""
    equipment: dict[str, str] = field(default_factory=dict)  # slot -> item title
    linkshell: str = ""  # profile "lsname"
    equipment_ids: dict[str, int] = field(default_factory=dict)  # slot -> itemid (equip API)
    online: bool | None = None
    mentor: bool | None = None
    search_comment: str = ""
    linkshell_color: str = ""
    avatar: str = ""

    @property
    def job_string(self) -> str:
        s = f"{self.main_job} {self.main_level}"
        if self.sub_job:
            s += f"/{self.sub_job} {self.sub_level}"
        return s

    def other_jobs(self) -> list[tuple[str, int]]:
        """Jobs above level 1 other than the main one, highest first (level 1 = never played)."""
        out = [(j, lv) for j, lv in self.jobs.items() if lv > 1 and j != self.main_job]
        return sorted(out, key=lambda x: -x[1])


# ---- parsing -----------------------------------------------------------------------
def _squash(s: str) -> str:
    return re.sub(r"[^a-z0-9+]", "", s.lower())


def equipment_name(snake: str, title_match: TitleMatch | None = None) -> str:
    """``barons_saio`` -> "Baron's Saio" when the wiki index has that title (same letters,
    apostrophes and dots aside), else plain Title Case "Barons Saio"."""
    words = [w for w in snake.strip().split("_") if w]
    plain = " ".join(w if (i and w in _LOWER_WORDS) else (w[:1].upper() + w[1:])
                     for i, w in enumerate(words))
    if title_match is not None and plain:
        try:
            t = title_match(plain)
        except Exception:  # noqa: BLE001
            t = None
        if t and _squash(t) == _squash(plain):
            return t
    return plain


def _rank(raw) -> str:
    if raw is None or raw == "":
        return ""
    if isinstance(raw, (int, float)):
        return f"Rank {int(raw)}"
    return str(raw).strip()


def parse_character(profile: dict, equip: dict | None,
                    title_match: TitleMatch | None = None) -> CharacterInfo | None:
    if not isinstance(profile, dict):
        return None
    jobs_raw = profile.get("jobs") if isinstance(profile.get("jobs"), dict) else {}
    jobs = {str(k).upper(): int(v) for k, v in jobs_raw.items()
            if isinstance(v, (int, float)) and v >= 1}
    found = _JOB.findall(str(profile.get("jobString") or ""))
    if found:
        main_job, main_level = found[0][0], int(found[0][1])
    elif jobs:  # no jobString: highest job as a fallback
        main_job, main_level = max(jobs.items(), key=lambda x: x[1])
    else:
        return None  # not a character profile (unknown name, error body)
    sub_job, sub_level = (found[1][0], int(found[1][1])) if len(found) > 1 else (None, None)
    equipment: dict[str, str] = {}
    equipment_ids: dict[str, int] = {}
    slots = equip.get("equip") if isinstance(equip, dict) else None
    if isinstance(slots, dict):
        for slot in SLOTS:
            item = slots.get(slot)
            if isinstance(item, dict) and item.get("name"):
                equipment[slot] = equipment_name(str(item["name"]), title_match)
                iid = item.get("itemid")
                if isinstance(iid, int) and not isinstance(iid, bool) and iid > 0:
                    equipment_ids[slot] = iid
    nation = profile.get("nation")
    return CharacterInfo(
        name=str(profile.get("name") or ""), main_job=main_job, main_level=main_level,
        sub_job=sub_job, sub_level=sub_level, jobs=jobs,
        nation=NATIONS.get(nation, "") if isinstance(nation, int) else "",
        rank=_rank(profile.get("rank")), equipment=equipment,
        online=bool(profile["online"]) if profile.get("online") in (0, 1) else None,
        mentor=bool(profile["mentor"]) if profile.get("mentor") in (0, 1) else None,
        search_comment=str(profile.get("seacom_message") or "").strip(),
        linkshell_color=str(profile.get("lscolor") or ""),
        avatar=str(profile.get("avatar") or "").strip(),
        linkshell=str(profile.get("lsname") or "").strip(), equipment_ids=equipment_ids)


def character_context(info: CharacterInfo) -> str:
    """The Player context line for the LLM: jobs and levels only. Gear and nation stay out
    (the model attributed source stats to the player's gear); the self route uses them."""
    sub = f" / {info.sub_job} {info.sub_level}" if info.sub_job else ""
    others = info.other_jobs()
    line = f"Player: {info.main_job} {info.main_level}{sub}"
    if sub:
        line += " (support level only)"
        others.sort(key=lambda pair: pair[0] != info.sub_job)
    if others:
        line += ". Trained levels: " + ", ".join(f"{j} {lv}" for j, lv in others[:10])
    return (line + ".")[:200]


# ---- level comparison (computed here, so the model only repeats it) ------------------
_ABOUT_PLAYER = re.compile(r"\b(?:i|me|my|i'm|im|je|j|moi|mon|ma|mes|puis-je|peux)\b")
# Page-level statements only, best first. A generic "Level: 50-52" is a row of a monster
# table (one mob), never the page's level: it is not matched.
_LEVEL_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("range", re.compile(r"\bmonster levels\s*:\s*(\d{1,2})\s*(?:-|–|to)\s*(\d{1,2})\b", re.I)),
    ("range", re.compile(r"\b(?:recommended\s+)?level range\s*(?:of\s+|:\s*)?(\d{1,2})\s*"
                         r"(?:-|–|to)\s*(\d{1,2})\b", re.I)),
    ("item", re.compile(r"^\s*level\s*:\s*(\d{1,2})\s*$", re.I | re.M)),  # item / ability infobox
    # quest / unlock header: the whole line is kept and spoken (Precision over brevity)
    ("req", None),  # _REQ below
]
_REQ = re.compile(r"^\s*requirements\s*:\s*(?P<req>[^\n]*\blevel\b[^\n]*)$", re.I | re.M)
# words that make "level N" something other than the character's level
_QUALIFIERS = (r"(?:fame|skill|rank|mission|craft|crafting|guild|reputation|synergy|fishing|"
               r"woodworking|smithing|goldsmithing|clothcraft|leathercraft|bonecraft|alchemy|"
               r"cooking|merit|ilvl|item)")
_NOT_CHAR_LEVEL = re.compile(r"\b" + _QUALIFIERS + r"\W+(?:\w+\W+)?$", re.I)
# a qualifier right after the number, same phrase: "Level 3 Bastok Fame", "Level 40 Fishing"
# (a comma or semicolon ends the phrase: "Level 20, Rank 2" keeps 20)
_NOT_CHAR_AFTER = re.compile(r"^[ \t]+(?:[A-Za-z'’]+[ \t]+)?" + _QUALIFIERS + r"\b", re.I)
_LEVEL_N = re.compile(r"\blevel\]*\s*(\d{1,2})\b", re.I)


def bare_level(line: str) -> int | None:
    """The character level in a requirements line: "Level 30" -> 30. A level qualified by
    fame, skill, rank, mission, craft or guild words is not it ("Bastok Fame Level 3",
    "Fishing skill level 40"). None when there is none, or several different ones."""
    found = set()
    for m in _LEVEL_N.finditer(line):
        if _NOT_CHAR_LEVEL.search(line[max(0, m.start() - 30):m.start()]):
            continue
        if _NOT_CHAR_AFTER.search(line[m.end():m.end() + 40]):
            continue
        found.add(int(m.group(1)))
    return found.pop() if len(found) == 1 else None


_ANY_JOB = re.compile(r"\b(?:any|one|a single) job\b", re.I)
_MAIN_JOB = re.compile(r"\bmain job\b", re.I)
_LEVEL_PATTERNS[-1] = ("req", _REQ)
# Running text ("learned at Lv.20", "Lv.10/WAR 05 Provoke") is never read: it is not the
# page's own level (round 3: Ninja's Yonin note gave "Ninja needs level 20").
_JOBS_LINE = re.compile(r"^\s*jobs?\s*:\s*(.+)$", re.I | re.M)  # "jobs: WHM / BLM", "job: Ninja"
_ALL_JOBS = re.compile(r"\ball jobs\b", re.I)
_JOB_FULL = {"warrior": "WAR", "monk": "MNK", "white mage": "WHM", "black mage": "BLM",
             "red mage": "RDM", "thief": "THF", "paladin": "PLD", "dark knight": "DRK",
             "beastmaster": "BST", "bard": "BRD", "ranger": "RNG", "samurai": "SAM",
             "ninja": "NIN", "dragoon": "DRG", "summoner": "SMN", "blue mage": "BLU",
             "corsair": "COR", "puppetmaster": "PUP", "dancer": "DNC", "scholar": "SCH"}


def _fold_q(s: str) -> str:
    import unicodedata
    s = unicodedata.normalize("NFKD", s.lower().replace("’", "'"))
    return "".join(ch for ch in s if not unicodedata.combining(ch))


ERA_JOBS = {"WAR", "MNK", "WHM", "BLM", "RDM", "THF", "PLD", "DRK", "BST", "BRD", "RNG",
            "SAM", "NIN", "DRG", "SMN", "BLU", "COR", "PUP", "DNC", "SCH"}
# an item / ability / spell page: its jobs line says who can use it (the jobs line itself is
# not a marker: a mob infobox has one too)
_ITEM_MARKERS = re.compile(r"^\s*(?:slot|type|weapon ?type|skill|recast|mp cost|"
                           r"ability type|spell type|element|duration|stats)\s*:", re.I | re.M)
# a monster / NPC page: a "jobs:" line there is the mob's job, not who can use something
_MOB_MARKERS = re.compile(r"^\s*(?:race|zone|location|family|spawn|respawn|drops?|"
                          r"notorious monster|nm|npc|ecosystem|aggressive|links)\s*:", re.I | re.M)


def _job_ok(info: CharacterInfo, text: str) -> bool | None:
    """Main job in the page's "jobs:" / "job:" line (abbreviations or full names; "All Jobs"
    = True), trusted only on an item / ability / spell page. None when the job is unknown:
    no such line, no item markers, monster / NPC markers, or no real job named."""
    if _MOB_MARKERS.search(text) or not _ITEM_MARKERS.search(text):
        return None
    m = _JOBS_LINE.search(text)
    if not m:
        return None
    line = m.group(1)
    if _ALL_JOBS.search(line):
        return True
    jobs = set(re.findall(r"\b[A-Z]{3}\b", line)) & ERA_JOBS
    low = line.lower()
    jobs |= {abbr for name, abbr in _JOB_FULL.items() if re.search(rf"\b{name}\b", low)}
    return (info.main_job in jobs) if jobs else None


def req_job(info: CharacterInfo, line: str) -> tuple[str, int]:
    """Which of the player's jobs a requirements line is about, and its level: the job the
    line names ("Level 30 Ninja"), the main job ("main job"), else the highest one ("any
    job", or the line does not say)."""
    low = _fold_q(line)
    for name, abbr in sorted(_JOB_FULL.items(), key=lambda x: -len(x[0])):
        if re.search(rf"\b{name}\b", low):
            return abbr, info.jobs.get(abbr, 0)
    for abbr in sorted(set(re.findall(r"\b[A-Z]{3}\b", line)) & ERA_JOBS):
        return abbr, info.jobs.get(abbr, 0)
    if _MAIN_JOB.search(line) and not _ANY_JOB.search(line):
        return info.main_job, info.main_level
    best = (info.main_job, info.main_level)
    for j, lv in info.jobs.items():
        if lv > best[1]:
            best = (j, lv)
    return best


def _plural(n: int) -> str:
    return f"{n} level" + ("" if n == 1 else "s")


@dataclass(frozen=True)
class LevelComparison:
    title: str
    url: str
    rank: int
    job: str
    level: int
    need: int | None = None      # one required level (item, quest)
    lo: int | None = None        # a level range (zone, camp)
    hi: int | None = None
    job_ok: bool | None = None   # main job in the item's jobs list (None: no list)
    kind: str = "item"           # "range" (zone) | "item" (level: N) | "req" (quest header)
    requirements: str = ""       # the full "Requirements:" line, for kind "req"
    certain: bool = True         # False: the level read is ambiguous, let the LLM answer

    @property
    def decisive(self) -> bool:
        """True when a verdict can be spoken without the LLM: a zone range, an item whose
        job fit is known, or a quest whose full requirements are spoken."""
        if not self.certain:
            return False
        return self.kind in ("range", "req") or self.job_ok is not None

    def line(self) -> str:
        """The "Comparison: ..." line of the LLM's Player context block."""
        who = f"your main job {self.job} {self.level}"
        lv = self.level
        if self.lo is not None:
            if lv < self.lo:
                where = f"is {_plural(self.lo - lv)} below it, so it is above your level"
            elif lv > self.hi:
                where = f"is {_plural(lv - self.hi)} above it, so it is below your level"
            else:
                where = "is within it, so it matches your level"
            return f"Comparison: {self.title} level range {self.lo}-{self.hi}; {who} {where}."
        if self.job_ok is False:  # the job decides; "not yet" would be wrong
            return (f"Comparison: {self.job} cannot use {self.title} at all: {self.job} is not "
                    f"among the jobs that can equip it (it also requires level {self.need}; "
                    f"your main job is {self.job} {lv}).")
        verdict = (f"is {_plural(self.need - lv)} short, so you cannot wear it yet."
                   if lv < self.need else "meets the level.")
        out = f"Comparison: {self.title} requires level {self.need}; {who} {verdict}"
        if self.job_ok is True:
            out += f" {self.job} is in its jobs list."
        elif self.job_ok is False:
            out += f" {self.job} is not in its jobs list, so you cannot wear it as {self.job}."
        return out


def _words(s: str) -> list[str]:
    """Normalised words: folded, apostrophes dropped ("Crawler's" = "Crawlers'"), "+1" kept."""
    return re.findall(r"\+\d+|[a-z0-9]+", _fold_q(s).replace("'", ""))


def named_title(question: str, titles) -> str | None:
    """The page title the question names, as a whole-word sequence that is not followed by
    a variant suffix ("Scorpion Harness" is not named by "... Scorpion Harness +1").
    Longest match wins ("Scorpion Harness +1" over "Scorpion Harness")."""
    qw = _words(question)
    best: tuple[int, str] | None = None
    for t in titles:
        if t.startswith("Category:"):
            continue
        tw = _words(t)
        n = len(tw)
        if not n:
            continue
        for i in range(len(qw) - n + 1):
            if qw[i:i + n] != tw:
                continue
            nxt = qw[i + n] if i + n < len(qw) else ""
            if re.fullmatch(r"\+\d+|\d+", nxt):
                continue
            if best is None or n > best[0]:
                best = (n, t)
            break
    return best[1] if best else None


def compare_level(info: CharacterInfo, question: str, passages) -> LevelComparison | None:
    """The player's main job level against the level the named page states ("level: 57",
    "Lv.57", "Monster levels: 40-63", "level range 40-55", "Requirements: Level 30"); a
    monster table row ("Level: 50-52") is never used. Only for a question about the
    player that names exactly one page title of the passages; levels found on any other
    page are ignored. passages: objects with .chunk.page_title/.text/.url/.rank."""
    if not _ABOUT_PLAYER.search(_fold_q(question)):
        return None
    title = named_title(question, list(dict.fromkeys(p.chunk.page_title for p in passages)))
    if title is None:
        return None
    base = dict(title=title, job=info.main_job, level=info.main_level)
    named = [p for p in passages if p.chunk.page_title == title]
    for kind, rx in _LEVEL_PATTERNS:  # best statement first, across all chunks of the page
        for p in named:
            m = rx.search(p.chunk.text)
            if not m:
                continue
            extra = dict(url=p.chunk.url, rank=p.chunk.rank)
            if kind == "range":
                lo, hi = sorted((int(m.group(1)), int(m.group(2))))
                return LevelComparison(**base, **extra, lo=lo, hi=hi, kind="range")
            if kind == "req":
                raw = m.group("req")
                need = bare_level(raw)
                if need is None:
                    levels = {int(x) for x in _LEVEL_N.findall(raw)}
                    if len(levels) < 2:
                        continue  # no character level here (fame, skill, rank...): no verdict
                    need, certain = min(levels), False  # ambiguous: the LLM answers
                else:
                    certain = True
                job, lv = req_job(info, raw)
                return LevelComparison(**{**base, "job": job, "level": lv}, **extra, need=need,
                                       kind="req", requirements=clean_requirements(raw),
                                       certain=certain)
            job_ok = _job_ok(info, "\n".join(x.chunk.text for x in named))
            return LevelComparison(**base, **extra, need=int(m.group(1)), job_ok=job_ok)
    return None


def level_comparison(info: CharacterInfo, question: str, passages) -> str | None:
    """compare_level() as the "Comparison: ..." line for the LLM (None when not computable)."""
    c = compare_level(info, question, passages)
    return c.line() if c else None


# "can I wear / use / go / fight X": answered from compare_level() alone, no LLM
_CAN = re.compile(
    r"^(?:(?:hey |ok |dis )?jarvis,? )?(?:"
    r"(?:can|could|may) i (?:wear|use|equip|go|enter|fight|hunt|solo|camp|do|level|exp|xp)\b"
    r"|(?:est-ce que |est ce que )?(?:je peux|je pourrais|puis-je) (?:m'equiper|porter|"
    r"utiliser|equiper|aller|entrer|combattre|affronter|chasser|faire|xp|monter|solo)\b)")


def can_question(question: str) -> bool:
    return bool(_CAN.match(_fold_q(question).strip()))


# "is X good for me / for my level", "do I have the level for X", FR equivalents: the 8B
# model reversed the verdict 3/3 (EN) and 2/3 (FR) with the Comparison line in its prompt
_FIT = re.compile(
    r"\bis .+ (?:good|ok|okay|right|fine|suitable|safe) for (?:me|my level)\b"
    r"|\bis .+ for my level\b"
    r"|\bdo i have (?:the|enough) level (?:for|to)\b|\bdo i have the level\b"
    r"|\bam i (?:high enough|strong enough|the right level) (?:for|to)\b"
    r"|\badapte(?:e|s|es)? (?:a|pour) mon niveau\b|\bc'est pour mon niveau\b"
    r"|\bpour mon niveau\s*$"
    r"|\b(?:est-ce que |est ce que )?j'ai (?:le|assez de) niveau\b"
    r"|\bai-je (?:le|assez de) niveau\b|\bbon pour moi\b")


def level_question(question: str) -> bool:
    """A question whose answer is the level comparison itself ("can I wear X", "is X good
    for me", "j'ai le niveau pour X"): answered without the LLM when it is decisive."""
    q = re.sub(r"[?!.…\s]+$", "", _fold_q(question).strip())
    return can_question(q) or bool(_FIT.search(q))


# ---- client ------------------------------------------------------------------------
def _http_client() -> httpx.Client:
    return httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=httpx.Timeout(5.0),
                        follow_redirects=False)


class _Down(Exception):
    """The API answered with an error status (not "unknown character")."""


def _get_json(c: httpx.Client, path: str):
    """JSON body, or None for "no such character" (404, or HTTP 200 with an empty body:
    what the real API sends for an unknown name, probed 2026-12-20). Raises _Down / httpx
    errors when the API itself is unavailable."""
    r = c.get(API_BASE + path, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    if r.status_code == 404:
        return None
    if r.status_code != 200:
        raise _Down(f"HTTP {r.status_code}")
    if not r.content.strip():
        return None
    try:
        return r.json()
    except ValueError:
        return None


class CharacterClient:
    """Cached profile of one character. ``peek()`` never blocks; ``prefetch()`` starts a
    background refresh when the cache is stale; ``get(timeout)`` waits at most timeout."""

    def __init__(self, name: str, client: httpx.Client | None = None,
                 title_match: TitleMatch | None = None, ttl_s: float = TTL_S,
                 clock: Callable[[], float] = time.monotonic):
        self.name = (name or "").strip().capitalize()  # FFXI names: "Testaroo"
        self._client = client
        # None (not fetched yet) | "ok" | "not_found" (unknown or invalid name) | "down"
        self.status: str | None = None if self._valid_name() else "not_found"
        self.title_match, self.ttl_s, self.clock = title_match, ttl_s, clock
        self._lock = threading.Lock()
        self._info: CharacterInfo | None = None
        self._at: float | None = None        # when _info was fetched
        self._failed_at: float | None = None
        self._thread: threading.Thread | None = None

    # public ----------------------------------------------------------------------
    def peek(self) -> CharacterInfo | None:
        """Last profile fetched (even if a bit old), no network."""
        with self._lock:
            return self._info

    def prefetch(self) -> None:
        """Start a background refresh if the cache is stale (call at the hotkey press)."""
        self._start()

    def refresh(self) -> None:
        """Force a new fetch now (settings / Personnage tab "refresh" button): the cache
        and the failure back-off are dropped and a background refresh starts. The last
        known profile stays readable through peek() until the new one arrives."""
        with self._lock:
            self._at = self._failed_at = None
        self._start()

    def get(self, timeout: float = 2.0) -> CharacterInfo | None:
        try:
            if not self._valid_name():
                return None
            t = self._start()
            if t is not None:
                t.join(timeout)
            with self._lock:  # fresh, just refreshed, or the last known one (may be None)
                return self._info
        except Exception:  # noqa: BLE001
            log.exception("character get failed")
            return None

    # internals -------------------------------------------------------------------
    def _valid_name(self) -> bool:
        return bool(_NAME.fullmatch(self.name))

    def _stale(self) -> bool:
        now = self.clock()
        if self._at is not None and now - self._at < self.ttl_s:
            return False
        if self._failed_at is not None and now - self._failed_at < FAIL_RETRY_S:
            return False
        return True

    def _start(self) -> threading.Thread | None:
        """The running refresh thread (started if needed), or None when the cache is fresh."""
        if not self._valid_name():
            return None
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return self._thread
            if not self._stale():
                return None
            self._thread = threading.Thread(target=self._refresh, daemon=True,
                                            name=f"character-{self.name}")
            self._thread.start()
            return self._thread

    def _refresh(self) -> None:
        info, status = None, "not_found"
        try:
            c = self._client or _http_client()
            try:
                profile = _get_json(c, f"chars/{self.name}")
                if isinstance(profile, dict):
                    try:
                        equip = _get_json(c, f"chars/{self.name}/equip")
                    except (httpx.HTTPError, _Down) as e:
                        log.info("character equip unavailable: %s", e)
                        equip = None
                    info = parse_character(profile, equip, self.title_match)
            finally:
                if self._client is None:
                    c.close()
            if info is not None:
                status = "ok"
        except Exception as e:  # noqa: BLE001
            status = "down"
            log.info("character %s unavailable: %s", self.name, e)
        with self._lock:
            self.status = status
            if info is not None:
                self._info, self._at, self._failed_at = info, self.clock(), None
            else:
                self._failed_at = self.clock()
        log.info("character %s: %s", self.name, info.job_string if info else status)


def check_character(name: str, client: httpx.Client | None = None,
                    timeout: float = 5.0) -> str | None:
    """For the settings "Check" button (UiHooks.check_character): the jobString, or None
    when the name is invalid/unknown or the API is unreachable."""
    info = CharacterClient(name, client=client).get(timeout=timeout)
    return info.job_string if info else None


# ---- requirements text ---------------------------------------------------------------
_DROP_TEMPLATES = {"changes", "ref", "note", "citation needed", "cn", "efn", "anchor"}


def _template(m: re.Match) -> str:
    parts = [x.strip() for x in m.group(1).split("|")]
    name, args = parts[0].lower(), [a for a in parts[1:] if a]
    if name in _DROP_TEMPLATES or not args:
        return ""  # Horizon-change notes, references: not spoken
    if name == "item" and len(args) > 1 and args[1].isdigit():
        return f"{args[1]} {args[0]}"  # {{item|Moat Carp|2}} -> "2 Moat Carp"
    if name == "link" and len(args) > 1:
        return args[-1]  # {{link|Page|shown text}}
    return args[0]  # {{KI|Kazham}}, {{item|Foo}}, unknown templates: their first argument


def clean_requirements(text: str) -> str:
    """A "Requirements:" line made speakable: wiki links and inline templates reduced to
    their text, other templates, tags and bold marks dropped, "•" and ";" turned into
    commas, whitespace collapsed. Parentheses are kept (they carry facts)."""
    s = text
    for _ in range(3):  # nested templates
        s2 = re.sub(r"\{\{([^{}]*)\}\}", _template, s)
        if s2 == s:
            break
        s = s2
    s = re.sub(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]", r"\1", s)   # [[Page|text]] / [[Page]]
    s = re.sub(r"<[^>]+>", " ", s)                              # <br/>, <span ...>
    s = re.sub(r"'{3}(.+?)'{3}", r"\1", s)                        # bold (paired marks only)
    s = re.sub(r"'{2}(.+?)'{2}", r"\1", s)                        # italic
    s = re.sub(r"[\[\]{}]", "", s)                              # leftover brackets
    s = re.sub(r"\s*[;•·]\s*", ", ", s)
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"(?:\s*,\s*){2,}", ", ", s)                     # ", ," -> ","
    return s.strip(" ,.;")


# ---- jobs: "can I do Ninja?" / "how do I unlock Ninja?" -------------------------------
_JOB_TITLE = {abbr: name.title() for name, abbr in _JOB_FULL.items()}  # NIN -> "Ninja"
_JOB_FR = {"guerrier": "WAR", "moine": "MNK", "mage blanc": "WHM", "mage noir": "BLM",
           "mage rouge": "RDM", "voleur": "THF", "paladin": "PLD", "chevalier noir": "DRK",
           "dresseur": "BST", "barde": "BRD", "chasseur": "RNG", "rodeur": "RNG",
           "samourai": "SAM", "ninja": "NIN", "chevalier dragon": "DRG", "invocateur": "SMN",
           "mage bleu": "BLU", "corsaire": "COR", "marionnettiste": "PUP", "danseur": "DNC",
           "danseuse": "DNC", "erudit": "SCH"}
_JOB_WORDS = {**_JOB_FULL, **_JOB_FR, **{a.lower(): a for a in _JOB_TITLE}}
STARTING_JOBS = {"WAR", "MNK", "WHM", "BLM", "RDM", "THF"}
_JOB_ALT = "|".join(re.escape(w) for w in sorted(_JOB_WORDS, key=len, reverse=True))
_SUPPORT = r"(?:sub(?: ?job)?|support job|job de soutien|job secondaire)"
_LEVEL_LOOKUP = re.compile(
    r"(?:(?:what is|what's|whats|quel est|c'est quoi|c est quoi|rappelle moi|dis moi) )?"
    r"(?:my|mon) (?:(?:true |actual |vrai |real )?level (?:(?:de|en|sur|in|on|as|for) )?JOB"
    r"|JOB(?:'s)? (?:(?:true |actual |real )?level|est (?:a quel level|quel level|level combien)|il est level combien))"
    r"|(?:(?:c'est quoi|quel est) )?le (?:vrai )?level de mon JOB"
    r"|(?:what level (?:is my|am i (?:on|as|in)(?: a)?)|how high is my) JOB"
    r"|(?:je suis (?:quel level|level combien|a quel level|combien)|quel level (?:je suis|suis-je)) (?:en|sur|avec) JOB"
    r"|(?:il est |c'est )?(?:quel level|level combien|a quel level)(?: il est)? mon JOB"
    r"|mon JOB (?:c'est quoi|c'est|il est) (?:comme )?(?:level|quel level|level combien)"
)


def job_lookup(question: str, previous=None) -> tuple[str, bool] | None:
    """Return a job code and whether the player explicitly wants its active support level."""
    q = re.sub(r"[,?!.…]+", " ", _fold_q(question))
    q = re.sub(r"\b(?:niveau|lvl|lv|niv)\b", "level", " ".join(q.split()))
    q = re.split(r"\b(?:i mean|actually i mean|sorry i meant)\b", q)[-1].strip()
    q = re.sub(r"\b(?:job|class) level\b", "level", q)
    q = re.sub(r"\bmy (?:real|actual|trained|true) ", "my ", q)
    q = re.sub(r"\b(?:level am i as) (?:a |an )?", "level am i on ", q)
    q = re.sub(r"\b[a-z] [a-z] [a-z]\b", lambda m: m[0].replace(" ", ""), q)
    q = re.sub(r"^(?:(?:hey |ok |dis )?jarvis |dis-moi |tell me |alors |du coup )+", "", q)
    q = re.sub(r" (?:please|s'il te plait|actuellement|right now|par exemple)$", "", q)
    q = re.sub(r"^(?:and |et pour |et |what about |how about )", "", q)
    follow = previous and previous.route in ("job_level", "profile_jobs")
    if follow:
        if q in ("son vrai level", "son level", "en main", "as main", "its actual level"):
            return previous.entity, False
        if re.fullmatch(rf"(?:(?:en|as a|as) )?{_SUPPORT}", q):
            return (previous.entity if previous.route == "job_level" else ""), True
    if re.fullmatch(rf"(?:(?:what is|what's|quel est|c'est quoi) )?(?:my|mon) "
                    rf"(?:level (?:de |en )?)?{_SUPPORT}(?: level)?", q):
        return "", True
    support = re.search(rf" (?:en|as a|as|comme) {_SUPPORT}$", q)
    if support:
        q = q[:support.start()]
    match = re.search(rf"\b({_JOB_ALT})\b", q)
    if not match:
        return None
    form = q[:match.start()] + "JOB" + q[match.end():]
    if (_LEVEL_LOOKUP.fullmatch(form) or re.fullmatch(
            r"(?:(?:the|my) )?(?:(?:job|class) )?JOB (?:is )?what level", form) or
            ((follow or support) and form in ("my JOB", "mon JOB", "JOB", "le JOB", "en JOB"))):
        return _JOB_WORDS[match[0]], bool(support)
    return None


def job_level(info: CharacterInfo, code: str | None, support: bool) -> tuple[str, int | None]:
    if not code:
        return "", None
    title = _JOB_TITLE.get(code, code)
    if support:
        return title, info.sub_level if code == info.sub_job else None
    return title, info.jobs.get(code, info.main_level if code == info.main_job else None)


_JOB_Q = re.compile(
    r"^(?:(?:hey |ok |dis )?jarvis,? )?(?:"
    r"(?:can|could|may) i (?:do|be|play|unlock|get|become|level)"
    r"|how (?:do|can|could) i (?:unlock|get|obtain|become|start)"
    r"|(?:est-ce que |est ce que )?(?:je peux|je pourrais|puis-je) (?:faire|jouer|debloquer|"
    r"devenir|monter|avoir)"
    r"|comment (?:on )?(?:debloquer|avoir|obtenir|devenir|faire pour avoir|"
    r"faire pour debloquer))"
    rf" (?:a |an |the |le |la |l'|un |une |du )?(?P<job>{_JOB_ALT})(?: job| \(job\))?$")


def job_unlock_question(question: str) -> str | None:
    """The job page title ("Ninja") when the question asks whether / how the player can get
    that job; None otherwise."""
    q = re.sub(r"[?!.…\s]+$", "", _fold_q(question).strip())
    m = _JOB_Q.match(q)
    if not m:
        return None
    return _JOB_TITLE.get(_JOB_WORDS[m.group("job")])


@dataclass(frozen=True)
class JobUnlock:
    job: str                 # page title, "Ninja"
    abbr: str                # "NIN"
    job_url: str
    rank: int
    starting: bool = False   # the job page says it is a starting job
    quest: str = ""          # the unlock quest's page title
    quest_url: str = ""
    requirements: str = ""   # its full, cleaned Requirements line
    # The level Answerer compares with the MAIN job. Set only when the line says the main
    # job counts; otherwise None (requirements spoken without a verdict), because a main-job
    # verdict could be false ("short" while another job is high enough). Use
    # unlock_verdict(u, info) for a verdict against the right job.
    need: int | None = None
    level_needed: int | None = None  # the character level in the line, whatever job counts
    raw_requirements: str = ""


_UNLOCK_PATTERNS = [
    re.compile(r"^\s*(?:job )?unlock\s*:\s*(?P<t>[^\n]+?)\s*$", re.I | re.M),       # infobox
    re.compile(r"\b(?:available after|obtained by|unlocked by|unlock(?:ed)? after) completing "
               r"(?:the )?(?:quest )?(?P<t>[^.,;\n]+)", re.I),
    re.compile(r"\bjob unlock\b[^\n]*?\bquest\s*:?\s*(?P<t>[^.,;\n]+)", re.I),
]
_STARTING = re.compile(r"\b(?:starting jobs?|starter jobs?|available (?:from the start|at "
                       r"character creation|to (?:all|every) new characters?))\b", re.I)


def _says_starting(text: str) -> bool:
    for m in _STARTING.finditer(text):
        before = text[max(0, m.start() - 40):m.start()]
        before = re.split(r"[.!?\n]", before)[-1]  # same sentence only
        if not re.search(r"\b(?:not|never|no longer|isn't|is not|n't)\b", before, re.I):
            return True
    return False


def _page_chunks(index, title: str, k: int = 12) -> list:
    """Chunks of one page from the index: a title-led search, kept only when the page title
    is exactly that title (the page need not be among the router's passages)."""
    try:
        hits = index.search(title, k=k)
    except Exception:  # noqa: BLE001
        return []
    return [p for p in hits if _words(p.chunk.page_title) == _words(title)]


def _resolve_title(index, name: str) -> str | None:
    name = clean_requirements(name).strip(" '\"")
    if not name:
        return None
    try:
        t = index.match_title(name, cutoff=90)
    except Exception:  # noqa: BLE001
        return None
    return t if t and _words(t) == _words(name) else None


def job_unlock(index, job: str) -> JobUnlock | None:
    """The job's unlock quest and its requirements, read from the sources (job page, then
    the quest page fetched through the index). None when they cannot be resolved."""
    abbr = next((a for a, n in _JOB_TITLE.items() if n == job), "")
    chunks = _page_chunks(index, job)
    if not chunks:
        return None
    base = dict(job=job, abbr=abbr, job_url=chunks[0].chunk.url, rank=chunks[0].chunk.rank)
    text = "\n".join(p.chunk.text for p in chunks)
    if abbr in STARTING_JOBS and _says_starting(text):
        return JobUnlock(**base, starting=True)
    for rx in _UNLOCK_PATTERNS:
        for m in rx.finditer(text):
            quest = _resolve_title(index, m.group("t"))
            if not quest:
                continue
            for p in _page_chunks(index, quest):
                r = _REQ.search(p.chunk.text)
                if r:
                    raw = r.group("req")
                    lvl = bare_level(raw)
                    main_only = bool(_MAIN_JOB.search(raw)) and not _ANY_JOB.search(raw)
                    return JobUnlock(**base, quest=quest, quest_url=p.chunk.url,
                                     requirements=clean_requirements(raw),
                                     need=lvl if main_only else None, level_needed=lvl,
                                     raw_requirements=raw)
    return None


def unlock_verdict(u: JobUnlock, info: CharacterInfo) -> tuple[str, int, bool] | None:
    """(job, its level, met) for an unlock's requirements, against the job the line is about
    (named job, main job, else the highest): for the Answerer to say "Your BLM is 40: the
    level part is met." None when the line has no single character level."""
    if u.level_needed is None:
        return None
    job, lv = req_job(info, u.raw_requirements)
    return job, lv, lv >= u.level_needed
