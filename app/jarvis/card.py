"""Recherche tab: title suggestions and instant cards, assembled from the local index only.

No LLM and no network here: the card is read from the cleaned chunks already in the
WikiIndex (the same text clean.py produces). Network parts (item facts, bazaar, AH prices)
are served by a separate endpoint and never block the card (see `prices_block`).

Rules:
- unknown or missing data is omitted, never guessed: a key is present only with a value;
- game names stay in English, labels are English (the window renders them escape-first);
- rank-2 pages ("<Title> (BG-Wiki)", "(FF Wiki)", lore pages) come after Horizon pages.

Index access goes through `CardSource`, using titles, guide headers and chunks by title.
The card itself never calls `search()` (which may embed through
Ollama): "Used in" is served by its own request (`used_in`).
"""
from __future__ import annotations

import re
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Iterable

from rapidfuzz import fuzz, process

from jarvis.consistency import check_item, conflict_warning
from jarvis.knowledge.clean import Chunk
from jarvis.knowledge.extract import find_grid_refs
from jarvis.knowledge.index import normalize_text
from jarvis.logs import get_logger
from jarvis.tools.character import JobUnlock, bare_level, clean_requirements, unlock_verdict

log = get_logger(__name__)

MAX_SUGGEST = 8
MAX_USED_IN = 8
SUGGEST_SCAN = 400  # candidates looked at, at most, to fill the Horizon part
FUZZY_CUTOFF = 70
BASE_GAME_NOTE = "Base game info, may differ on Horizon"
_REF_SUFFIX = re.compile(r"\s*\((BG-Wiki|FF Wiki|Final Fantasy XI)\)\s*$")
_WORD = re.compile(r"\w+", re.UNICODE)
_KIND_CACHE_MAX = 4096


def _key(title: str) -> str:
    return " ".join(_WORD.findall(normalize_text(title or "")))


def _bare(title: str) -> str:
    return _REF_SUFFIX.sub("", title or "").strip()


def ref_badge(title: str, url: str = "", tag: str = "") -> str | None:
    """Badge of a rank-2 page: "BG-Wiki" or "Lore"; None for a Horizon page."""
    u = (url or "").lower()
    if title.endswith("(BG-Wiki)") or "bg-wiki.com" in u:
        return "BG-Wiki"
    if title.endswith("(FF Wiki)") or tag == "lore" or "fandom.com" in u or "ffxiclopedia" in u:
        return "Lore"
    return None


# ---- index adapter ----------------------------------------------------------------------
@dataclass
class _Snap:
    revision: int
    titles: list
    by_key: dict        # normalised key -> [titles]
    lower: list         # lower-cased titles, same order
    words: list         # lower-cased word lists
    quests: dict[str, str]  # canonical page -> in-game name
    zones: list[str]


class CardSource:
    """Read-only view of a WikiIndex for the cards (fast exact-title lookups)."""

    def __init__(self, index):
        self.index = index
        self._snap: _Snap | None = None
        self._lock = threading.Lock()
        self._meta: OrderedDict[str, tuple] = OrderedDict()  # title -> (rank, kind, badge)

    def snap(self) -> _Snap:
        revision = getattr(self.index, "content_revision", 0)
        titles = self.index.titles()
        with self._lock:
            s = self._snap
            if s is not None and s.revision == revision and s.titles == titles:
                return s
        by_key: dict[str, list] = {}
        for t in titles:
            by_key.setdefault(_key(t), []).append(t)
        lower = [t.lower() for t in titles]
        headers = getattr(self.index, "guide_headers", None)
        groups: dict[str, list[Chunk]] = {}
        for c in headers() if headers else self.chunks(titles):
            if c.rank == 1:
                groups.setdefault(c.page_title, []).append(c)
        quests, zones = {}, []
        for title, chunks in groups.items():
            kind = detect_kind(chunks)
            if kind == "quest":
                text = "\n".join(c.text for c in chunks)
                quests[title] = _line(text, "(?:Mission|Quest) Name") or ""
            elif kind == "zone":
                zones.append(title)
        s = _Snap(revision, titles, by_key, lower, [re.findall(r"[\w'+-]+", t) for t in lower], quests, zones)
        with self._lock:
            self._snap = s
            self._meta.clear()
        return s

    def resolve(self, title: str) -> list[str]:
        """Exact titles whose normalised key equals that of `title` (exact spelling first)."""
        snap = self.snap()
        key = _key(title)
        names = snap.by_key.get(key, [])
        if not names and key:
            aliases = [t for t, name in snap.quests.items() if name and _key(name) == key]
            if len(aliases) == 1:
                return aliases
        return sorted(names, key=lambda t: t != title)

    def chunks(self, titles: Iterable[str]) -> list[Chunk]:
        titles = list(dict.fromkeys(t for t in titles if t))
        if not titles:
            return []
        return [p.chunk for ps in self.index.chunks_for_titles(titles).values() for p in ps]

    def meta(self, titles: list[str]) -> dict[str, tuple]:
        """title -> (rank, kind, badge or None), cached; one chunk query for the missing ones."""
        out, missing = {}, []
        with self._lock:
            for t in titles:
                if t in self._meta:
                    out[t] = self._meta[t]
                else:
                    missing.append(t)
        if missing:
            by: dict[str, list[Chunk]] = {}
            for c in self.chunks(missing):
                by.setdefault(c.page_title, []).append(c)
            with self._lock:
                for t in missing:
                    cs = by.get(t, [])
                    badge = ref_badge(t, cs[0].url if cs else "", cs[0].tag if cs else "")
                    rank = min((c.rank for c in cs), default=2 if badge else 1)
                    if rank != 1 and badge is None:
                        badge = "BG-Wiki"  # a rank-2 page of unknown origin: base game
                    out[t] = self._meta[t] = (rank if badge is None else max(rank, 2), detect_kind(cs), badge)
                    while len(self._meta) > _KIND_CACHE_MAX:
                        self._meta.popitem(last=False)
        return out

    def search(self, query: str, k: int = 12) -> list:
        try:
            fn = getattr(self.index, "mentions", None)  # FTS-only: never waits on Ollama
            if callable(fn):
                return fn(query, k=k)
            return self.index.search(query, k=k, cap=k)
        except Exception as e:  # noqa: BLE001 - "used in" is optional, the card is not
            log.warning("card search failed: %s", e)
            return []


# ---- suggestions -------------------------------------------------------------------------
def _candidates(s: _Snap, q: str) -> list[tuple[int, float, str]]:
    """(tier, -score, title): tier 0 exact prefix, 1 word-prefix, 2 fuzzy."""
    ql = q.lower().strip()
    qw = re.findall(r"[\w'+-]+", ql)
    found: dict[str, tuple[int, float]] = {}
    for t, low, words in zip(s.titles, s.lower, s.words):
        if t.startswith("Category:"):
            continue
        if low.startswith(ql):
            found[t] = (0, len(t))
        elif qw and all(any(w.startswith(x) for w in words) for x in qw):
            found[t] = (1, len(t))
    if len(found) < MAX_SUGGEST * 3 and len(ql) >= 3:
        def scorer(a, b, **kw):
            r = fuzz.ratio(a, b)
            if len(a) >= 4 and len(b) >= len(a):  # a typed prefix of a longer title
                r = max(r, 0.9 * fuzz.partial_ratio(a, b))
            return r
        for t, score, _ in process.extract(ql, s.lower, scorer=scorer, limit=MAX_SUGGEST * 3,
                                           score_cutoff=FUZZY_CUTOFF):
            idx = _
            title = s.titles[idx]
            if title not in found and not title.startswith("Category:"):
                found[title] = (2, -score)
    return sorted(((tier, sc, t) for t, (tier, sc) in found.items()), key=lambda x: (x[0], x[1], x[2]))


def _quest_key(text: str) -> str:
    key = _key(text)
    key = re.sub(r"\bsan\s*dorian?\b", "sandoria", key)
    return re.sub(r"\bmissions?\b", "mission", key)


def _guide_matches(s: _Snap, q: str, *, aliases_only=False) -> list[str]:
    needle = _quest_key(q)
    code = re.search(r"\b(\d+)\s*[-–]\s*(\d+)\b", q)
    rank = re.search(r"\b(?:sandoria|bastok|windurst|mission) (\d+)$", needle) if not code else None
    if not needle:
        return []
    hits = []
    for title, name in s.quests.items():
        if aliases_only and not name:
            continue
        if code and not re.search(rf"\b{code[1]}-{code[2]}\b", title):
            continue
        if rank and not re.search(rf"\bMission {rank[1]}(?:-|\b)", title):
            continue
        canonical, alias = _quest_key(title), _quest_key(name)
        if needle == "mission" and "mission" not in canonical.split():
            continue
        words = (canonical + " " + alias).split()
        if needle in (canonical, alias):
            tier = 0
        elif canonical.startswith(needle) or alias.startswith(needle):
            tier = 1
        elif all(any(w.startswith(part) for w in words) for part in needle.split()):
            tier = 2
        elif len(needle) >= 5 and max(fuzz.ratio(needle, alias), fuzz.ratio(needle, canonical)) >= 83:
            tier = 3
        else:
            continue
        natural = re.sub(r"\d+", lambda m: m[0].zfill(5), canonical)
        hits.append((tier, natural, title))
    return [t for _, _, t in sorted(hits)]


def suggest(src: CardSource, q: str, limit: int = MAX_SUGGEST, kind: str = "") -> list[dict]:
    """Up to `limit` titles for the typed text: exact prefix, then word-prefix, then fuzzy;
    every Horizon page before any rank-2 page (badge "BG-Wiki" / "Lore"). Rank is split
    before the cut, so a long run of rank-2 matches never hides a Horizon page."""
    q = (q or "").strip()[:100]
    if not q:
        return []
    s = src.snap()
    if kind == "quest":
        cands = _guide_matches(s, q)
    else:
        ranked = _candidates(s, q)
        direct = [t for tier, _, t in ranked if tier < 2]
        extra = _guide_matches(s, q, aliases_only=True) if len(direct) < limit else []
        cands = list(dict.fromkeys(direct + extra + [t for _, _, t in ranked]))[:SUGGEST_SCAN]
    rank1: list[dict] = []
    rank2: list[dict] = []
    for i in range(0, len(cands), 32):
        batch = cands[i:i + 32]
        meta = src.meta(batch)
        for t in batch:
            rank, page_kind, badge = meta[t]
            d = {"title": t, "kind": page_kind, "rank": rank}
            if s.quests.get(t):
                d["name"] = s.quests[t]
            if badge:
                d["badge"] = badge
            (rank1 if rank == 1 else rank2).append(d)
        if len(rank1) >= limit:
            break
    return (rank1 + rank2)[:limit]


def best_title(src: CardSource, text: str) -> str | None:
    """The title for free text: the exact (normalised) title, else the best suggestion
    that is a fuzzy match good enough to open."""
    names = src.resolve(text)
    if names:
        return names[0]
    out = suggest(src, text, limit=1)
    return out[0]["title"] if out else None


# ---- kind detection -----------------------------------------------------------------------
def _has(text: str, *keys: str) -> bool:
    return any(re.search(rf"^\s*{k}\s*:", text, re.I | re.M) for k in keys)


def detect_kind(chunks: list[Chunk]) -> str:
    rank1 = [c for c in chunks if c.rank == 1] or chunks
    text = "\n".join(c.text for c in rank1)
    if not text:
        return "other"
    if re.search(r"^Monster levels:", text, re.M) or (_has(text, "Connections") and _has(text, "Region")):
        return "zone"
    if _has(text, "Mission Name", "Quest Name") or (
            _has(text, "Start", "Start Location") and _has(text, "Rewards?", "Requirements", "Items Needed", "Repeatable")):
        return "quest"
    if _has(text, "family") and (re.search(r"^Zone \| Level", text, re.M) or _has(text, "crystal")):
        return "monster"
    if any(c.section == "Statistics" for c in rank1) or (_has(text, "type") and _has(
            text, "slot", "stackable", "description", "level")) or "Sold on the Auction House" in text:
        return "item"
    return "other"


# ---- text helpers --------------------------------------------------------------------------
def _body(c: Chunk) -> str:
    """Chunk text without its "Title" / "Title - Section" header line."""
    head, _, rest = c.text.partition("\n")
    return rest if head.startswith(c.page_title) else c.text


def _line(text: str, key: str) -> str | None:
    m = re.search(rf"^[ \t]*{key}[ \t]*:[ \t]*(.+?)[ \t]*$", text, re.I | re.M)
    return m.group(1).strip() if m and m.group(1).strip() else None


def _split(v: str) -> list[str]:
    return [x.strip(" ,") for x in re.split(r"\s*;\s*", v) if x.strip(" ,")]


def _zone_cells(s: str) -> tuple[str, list[str]]:
    """"Port Windurst C-8" -> ("Port Windurst", ["C-8"]); "Mhaura Mhaura G-10" -> ("Mhaura", ...)."""
    cells = find_grid_refs(s)
    m = re.search(r"(?<![\w-])[A-P]-(?:1[0-6]|[1-9])(?![\w-])", s)
    zone = (s[:m.start()] if m else s).strip(" ,;:-")
    d = re.fullmatch(r"(.+?)\s+\1", zone)
    if d:
        zone = d.group(1)
    return zone, cells


def _table(body: str, header_re: str) -> tuple[list[str], list[list[str]]]:
    """Rows of the first pipe table whose header matches; stops at the first non-row line."""
    lines = body.split("\n")
    for i, l in enumerate(lines):
        if re.match(header_re, l.strip(), re.I):
            head = [h.strip() for h in l.split("|")]
            rows = []
            for r in lines[i + 1:]:
                if "|" not in r:
                    break
                rows.append([x.strip() for x in r.split("|")])
            return head, rows
    return [], []


_SPOILER = re.compile(r"\b(?:dies|died|death|dead|killed|kills|murder\w*|betray\w*|sacrific\w*|ending|"
                      r"final battle|defeat\w*|true identity|revealed to be|turns out)\b", re.I)


def lore_excerpt(text: str, max_sentences: int = 3) -> str:
    """First paragraph of a lore page, at most 3 sentences, spoiler sentences left out."""
    lines = [l.strip() for l in text.split("\n")]
    if len(lines) > 1 and not re.search(r"[.!?]$", lines[0]):
        lines = lines[1:]  # the "Title" header line
    para = next((l for l in lines if len(l) > 40), "")
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", para) if s.strip()]
    keep = [s for s in sents if not _SPOILER.search(s)][:max_sentences]
    return " ".join(keep)


# ---- per-kind sections ---------------------------------------------------------------------
_CRAFTS = ("Woodworking|Smithing|Goldsmithing|Clothcraft|Leathercraft|Bonecraft|Alchemy|Cooking|"
           "Fishing|Synergy")
_JOBS = {"WAR", "MNK", "WHM", "BLM", "RDM", "THF", "PLD", "DRK", "BST", "BRD", "RNG", "SAM", "NIN",
         "DRG", "SMN", "BLU", "COR", "PUP", "DNC", "SCH", "GEO", "RUN"}


def _item(src: CardSource, title: str, chunks: list[Chunk]) -> dict:
    text = "\n".join(_body(c) for c in chunks)
    out: dict[str, Any] = {}
    for k, key in (("type", "type"), ("slot", "slot"), ("description", "description"),
                   ("stackable", "stackable")):
        v = _line(text, key)
        if v:
            out[k] = v.replace("; ", " ") if k == "description" else v
    lv = _line(text, "level")
    if lv and re.fullmatch(r"\d{1,2}", lv):
        out["level"] = int(lv)
    jobs = _line(text, "jobs")
    if jobs:
        if re.search(r"\ball jobs\b", jobs, re.I):
            out["jobs"] = ["All Jobs"]
        else:
            js = [j for j in re.findall(r"\b[A-Z]{3}\b", jobs) if j in _JOBS]
            if js:
                out["jobs"] = list(dict.fromkeys(js))
    stats = _line(text, "stats")
    if stats:
        out["stats"] = _split(stats)
    obtain = _obtain(src, chunks)
    if obtain:
        out["obtain"] = obtain
    return out


def _obtain(src: CardSource, chunks: list[Chunk]) -> list[dict]:
    groups: list[dict] = []
    by_section: dict[str, str] = {}
    for c in chunks:
        by_section[c.section] = by_section.get(c.section, "") + "\n" + _body(c)
    # fishing: "location: Zone; Zone F-8; ..." + skill cap and bait
    fish = "\n".join(t for s, t in by_section.items() if "fishing" in s.lower())
    loc = _line(fish, "location")
    if loc:
        places = []
        for z in _split(loc):
            zone, cells = _zone_cells(z)
            if zone:
                places.append({"zone": zone, "cells": cells})
        g: dict[str, Any] = {"how": "fishing", "label": "Fishing", "places": places}
        detail = []
        if _line(fish, "skill cap"):
            detail.append("skill cap " + _line(fish, "skill cap"))
        if _line(fish, "bait"):
            detail.append("bait : " + ", ".join(_split(_line(fish, "bait"))))
        if detail:
            g["detail"] = " · ".join(detail)
        groups.append(g)
    # merchants: any "Name | Location | Type" table
    for sec, body in by_section.items():
        head, rows = _table(body, r"^Name \| Location")
        if not rows:
            continue
        places = []
        for r in rows:
            if len(r) < 2:
                continue
            zone, cells = _zone_cells(r[1])
            if not zone:
                continue
            note = r[0] + (f" ({r[2]})" if len(r) > 2 and r[2] else "")
            places.append({"zone": zone, "cells": cells, "note": note})
        if places:
            g = {"how": "shop", "label": sec, "places": places}
            price = _line(body, "Price")
            if price:
                g["detail"] = "Prix : " + price
            groups.append(g)
    # drops: "Dropped By/From" -> "Name | Level | Zone" tables, grouped by zone
    for sec, body in by_section.items():
        head, rows = _table(body, r"^Name \| Level \| Zone")
        if not rows:
            continue
        zones: dict[str, list[str]] = {}
        for r in rows:
            if len(r) < 3 or re.fullmatch(r"[\d\s-]+", r[0]):
                continue
            zones.setdefault(r[2], []).append(f"{r[0]} ({r[1]})")
        if zones:
            groups.append({"how": "drop", "label": "Monster drops",
                           "places": [{"zone": z, "cells": [], "note": ", ".join(m[:6]) +
                                       (f" +{len(m) - 6}" if len(m) > 6 else "")} for z, m in zones.items()]})
    # crafts: "craft: Bonecraft\ncap: 69" or "recipe 1: craft: Cooking; cap: 17; ..."
    recipes = []
    for sec, body in by_section.items():
        if "synthesis" not in sec.lower():
            continue
        for block in re.split(r"\n(?=recipe \d+:)", body):
            m = re.search(r"craft:\s*(\w+)\s*[;\n]\s*cap:\s*(\d+)", block)
            if not m:
                continue
            res = re.search(r"\bresult:\s*([^;\n]+)", block)
            if res and res.group(1).strip().lower() not in ("this",) and not _same(res.group(1), chunks[0].page_title):
                continue  # a recipe that makes something else
            label = f"{m.group(1)} {m.group(2)}"
            sub = re.search(r"subcraft:\s*(\w+)\s*[;\n]\s*subcraft cap:\s*(\d+)", block)
            if sub:
                label += f" ({sub.group(1)} {sub.group(2)})"
            ings = []
            for im in re.finditer(r"ingredient(?: (\d+))?:\s*([^;\n]+)", block):
                q = re.search(rf"ingredient {im.group(1)} quantity:\s*(\d+)", block) if im.group(1) else None
                ings.append(im.group(2).strip() + (f" x{q.group(1)}" if q else ""))
            r = {"label": label}
            if ings:
                r["ingredients"] = ings
            cr = re.search(r"crystal:\s*([^;\n]+)", block)
            if cr:
                r["crystal"] = cr.group(1).strip()
            recipes.append(r)
    if recipes:
        groups.append({"how": "craft", "label": "Crafting", "recipes": recipes})
    return groups


def _same(a: str, b: str) -> bool:
    return _key(a) == _key(b)


def _mentions(text: str, title: str) -> bool:
    return re.search(rf"(?<![\w'])" + re.escape(title) + r"(?![\w'])", text, re.I) is not None


def used_in(src: CardSource, title: str) -> list[dict] | None:
    """"Used in" (own request, never inside the card): recipes and quests that use the
    item, from the page's own lists, then other Horizon pages whose text mentions the exact
    title (index search), max MAX_USED_IN. None when the title is not in the index."""
    names = src.resolve(title)
    if not names:
        return None
    title = _bare(names[0])
    chunks = [c for c in src.chunks(names) if c.rank == 1] or src.chunks(names)
    out: dict[str, dict] = {}
    text = "\n".join(_body(c) for c in chunks)
    m = re.search(r"^Used in Recipes:\s*\n((?:.+\n?)+?)(?=^[A-Z][^:\n]*:\s*$|\Z)", text, re.M)
    if m:
        for line in m.group(1).split("\n"):
            r = re.match(rf"^(.+?)\s+({_CRAFTS})\s+(\d+)\s*$", line.strip())
            if r:
                out.setdefault(r.group(1), {"title": r.group(1), "kind": "recipe",
                                            "detail": f"{r.group(2)} {r.group(3)}"})
    for qm in re.finditer(r"^\s*quest(?: \d+)?\s*:\s*(.+?)\s*$", text, re.I | re.M):
        q = qm.group(1)
        if q and not re.fullmatch(r"(?i)none|yes|no", q):
            out.setdefault(q, {"title": q, "kind": "quest"})
    own = {_key(title), _key(_bare(title))}
    for p in src.search(title, k=12):
        c = p.chunk
        if _key(_bare(c.page_title)) in own or c.page_title in out or c.rank != 1:
            continue
        body = _body(c)
        if not _mentions(body, title):
            continue
        if re.search(rf"ingredient(?: \d+)?:\s*{re.escape(title)}\b", body, re.I):
            out.setdefault(c.page_title, {"title": c.page_title, "kind": "recipe"})
        elif detect_kind([c]) == "quest" or _has(body, "Items Needed"):
            out.setdefault(c.page_title, {"title": c.page_title, "kind": "quest"})
    items = list(out.values())[:MAX_USED_IN]
    known = src.snap().by_key
    for it in items:
        it["known"] = _key(it["title"]) in known
    return items


def _zone(src: CardSource, title: str, chunks: list[Chunk]) -> dict:
    text = "\n".join(_body(c) for c in chunks)
    out: dict[str, Any] = {"map": {"zone": title, "cells": []}}
    m = re.search(r"^Monster levels:\s*(\d+(?:-\d+)?)(?:\s*\(notorious monsters\s*(\d+(?:-\d+)?)\))?", text, re.M)
    if m:
        out["level_range"] = m.group(1)
        if m.group(2):
            out["nm_levels"] = m.group(2)
    else:
        m = re.search(r"^Notorious monsters\s*(\d+(?:-\d+)?)", text, re.M)
        if m:
            out["nm_levels"] = m.group(1)
    conn = _line(text, "Connections")
    if conn:
        conns: dict[str, dict] = {}
        known = src.snap().by_key
        for part in _split(conn):
            name = re.sub(r"\s*:\s*,?\s*$", "", part).strip(" :,")
            name = re.sub(r":\s*", " ", name).strip()
            note = re.search(r"\(([^)]*)\)\s*$", name)
            name = re.sub(r"\s*\([^)]*\)\s*$", "", name).strip()
            if name and name not in conns:
                conns[name] = {"name": name, "known": _key(name) in known}
                if note:
                    conns[name]["note"] = note.group(1)
        if conns:
            out["connections"] = list(conns.values())
    for key, label in (("Region", "region"), ("Type", "type")):
        v = _line(text, key)
        if v:
            out[label] = v
    mobs = []
    for c in chunks:
        if "notorious monsters" not in c.section.lower():
            continue
        for line in _body(c).split("\n"):
            n = re.match(r"^Name:\s*([^;]+);", line)
            if n:
                lv = re.search(r"Level:\s*([^;]+)", line)
                mob = {"name": n.group(1).strip()}
                if lv and lv.group(1).strip() not in ("???", ""):
                    mob["level"] = lv.group(1).strip()
                mob["known"] = _key(mob["name"]) in src.snap().by_key
                mobs.append(mob)
    if mobs:
        out["monsters"] = mobs[:8]
    lore = _lore(src, title, out.get("region"))
    if lore:
        out["lore"] = lore
    return out


# region -> nation lore page (75-era starting regions); a zone's own lore page wins
_REGION_NATION = {"ronfaure": "Kingdom of San d'Oria", "gustaberg": "Republic of Bastok",
                  "sarutabaruta": "Federation of Windurst"}


def _lore(src: CardSource, zone: str, region: str | None) -> dict | None:
    names = [zone]
    if region:
        names.append(region)
        nation = _REGION_NATION.get(region.strip().lower())
        if nation:
            names.append(nation)
    snap = src.snap()
    for name in names:
        cands = []
        for suffix in ("", " (FF Wiki)", " (Final Fantasy XI)"):
            cands += snap.by_key.get(_key(name + suffix), [])
        if not cands:
            continue
        lore = [c for c in src.chunks(cands) if c.tag == "lore" or ref_badge(c.page_title, c.url, c.tag) == "Lore"]
        if not lore:
            continue
        text = lore_excerpt(lore[0].text)
        if text:
            return {"title": lore[0].page_title, "url": lore[0].url, "text": text}
    return None


_NOTE_FLAGS = {"A": "aggro", "L": "links"}
_DETECT = {"S": "Vue", "H": "Ouïe", "Sc": "Odorat", "M": "Magie", "HP": "PV bas", "T": "Vrai vue"}


def _monster(src: CardSource, title: str, chunks: list[Chunk]) -> dict:
    text = "\n".join(_body(c) for c in chunks)
    out: dict[str, Any] = {}
    head, rows = _table(text, r"^Zone \| Level")
    zones, drops, notes = [], {}, set()
    known = src.snap().by_key
    for r in rows:
        if len(r) < 2 or not r[0]:
            continue
        zone = r[0]
        z: dict[str, Any] = {"zone": zone}
        if re.fullmatch(r"\d+(?:\s*-\s*\d+)?", r[1]):
            z["level"] = r[1]
        cells = []
        for m in re.finditer(re.escape(zone) + r"\s+([A-P]-(?:1[0-6]|[1-9]))(?![\w-])", text):
            cells.append(m.group(1))
        z["cells"] = list(dict.fromkeys(cells))
        zones.append(z)
        for cell in r[2:]:
            if re.search(r"\(\d+(?:\.\d+)?%\)", cell):
                for d in _split(cell):
                    name = re.split(r"\s+(?:up to\b|\(|x\d)", d)[0].strip()
                    if not name:
                        continue
                    rate = re.search(r"\((\d+(?:\.\d+)?%)\)", d)
                    e = drops.setdefault(name, {"title": name, "known": _key(name) in known})
                    if rate and "rate" not in e:
                        e["rate"] = rate.group(1)
        last = r[-1].split(";")[0]
        if re.fullmatch(r"\s*(?:(?:A|L|S|H|Sc|M|HP|T)\s*,?\s*)+", last):
            notes |= set(re.findall(r"\b(?:Sc|HP|A|L|S|H|M|T)\b", last))
    if zones:
        out["zones"] = zones
    if drops:
        out["drops"] = list(drops.values())
    if "A" in notes:
        out["aggro"] = True
    if "L" in notes:
        out["links"] = True
    det = [v for k, v in _DETECT.items() if k in notes]
    if det:
        out["detection"] = det
    for key, label in (("family", "family"), ("job", "job")):
        v = _line(text, key)
        if v:
            out[label] = v
    return out


_QUEST_HEADER = re.compile(
    r"^(?:Mission Name|Quest Name|Start|Start Location|Requirements|Items? Needed|Rewards?|"
    r"Description|Repeatable|Fame|Level|Title|Expansion|Previous|Next|HAAP):", re.I)


def _guide_sections(title: str, chunks: list[Chunk]) -> list[dict]:
    """Rejoin consecutive wiki chunks and keep route branches and notes in page order."""
    guide = []
    for c in chunks:
        heading = "" if c.section == title else c.section
        for line in _body(c).splitlines():
            line = line.strip()
            if not line or line.lower().startswith("category:") or line.lower() == "underline: none":
                continue
            if not heading and _QUEST_HEADER.match(line):
                continue
            if line.lower() in ("walkthrough:", "notes:", "strategy:", "finishing the mission:"):
                heading = line[:-1]
                continue
            if not guide or guide[-1]["heading"] != heading:
                guide.append({"heading": heading, "lines": []})
            guide[-1]["lines"].append(line)
    return guide


def _quest(src: CardSource, title: str, chunks: list[Chunk], info=None, shared=None) -> dict:
    text = "\n".join(_body(c) for c in chunks if c.rank == 1) or "\n".join(_body(c) for c in chunks)
    out: dict[str, Any] = {}
    snap = src.snap()
    out["name"] = _line(text, "(?:Mission|Quest) Name")
    out["mission"] = bool(_line(text, "Mission Name"))
    for key in ("Description", "Repeatable", "Level", "Fame", "Title", "Expansion", "HAAP"):
        value = _line(text, key)
        if value and value.lower() not in ("none", "-"):
            out[key.lower()] = value
    for key in ("Previous", "Next"):
        value = _line(text, key)
        if value and value.lower() not in ("none", "-"):
            # The wiki sometimes joins the page title and label, e.g. "1-2Bat Hunt".
            link = next((t for t, name in snap.quests.items()
                         if value in (t, t + name, t + " " + name)), None)
            if not link:
                code = re.match(r"^(.+? Mission \d+-\d+)", value)
                if code and code[1] in snap.quests:
                    link = code[1]
            out[key.lower()] = ({"title": link, "name": snap.quests[link]} if link
                                 else {"title": value, "known": False})
    guide = _guide_sections(title, chunks)
    if shared:
        # Nation-specific introductions and hand-ins surround a common walkthrough.
        common = _guide_sections(shared[0].page_title, shared)
        end = next((i for i, g in enumerate(guide) if g["heading"].lower() in
                    ("finishing the mission", "finish")), len(guide))
        if shared[0].page_title == "Nation Mission 5-1":
            # The common 5-1 intro lists all three nations' NPCs. Keep the specific
            # instructions when the nation's own page already covers those steps.
            if end and [g["heading"] for g in common[:2]] == ["Walkthrough", "Preparations"]:
                common = common[1:]
            if end < len(guide) and common and common[-1]["heading"] == "Finishing the Mission":
                common.pop()
        guide[end:end] = common
    out["guide"] = guide
    route = "\n".join([out.get("description", "")] + [line for group in out["guide"] for line in group["lines"]])
    zones = []
    for zone in snap.zones:
        match = re.search(r"(?<!\w)" + re.escape(zone) + r"(?!\w)", route)
        if match:
            zones.append((match.start(), zone))
    out["zones"] = [zone for _, zone in sorted(zones)]
    raw = _line(text, "Requirements")
    if raw:
        req = clean_requirements(raw)
        if req and req.lower() not in ("none", "-"):
            out["requirements"] = req
    start = _line(text, "Start")
    if start:
        npc, _, rest = start.partition(" - ")
        npc_name, npc_cells = _zone_cells(npc)
        s: dict[str, Any] = {"npc": npc_name}
        zone, cells = _zone_cells(rest) if rest else ("", [])
        if not zone:
            loc = _line(text, "Start Location")
            if loc:
                zone, cells = _zone_cells(loc)
        if zone:
            s["zone"] = zone
        cells = cells or npc_cells
        if cells:
            s["cells"] = cells
        if npc_name:
            out["start"] = s
    v = _line(text, "Rewards?")
    if v:
        out["rewards"] = _split(v)
    v = _line(text, "Items? Needed")
    if v:
        known = src.snap().by_key
        out["items_needed"] = [{"title": x, "known": _key(x) in known} for x in _split(v)]
    if info is not None and raw:
        lvl = bare_level(raw)
        if lvl is not None:
            u = JobUnlock(job=title, abbr="", job_url="", rank=1, quest=title, requirements=out.get("requirements", ""),
                          level_needed=lvl, raw_requirements=raw)
            v = unlock_verdict(u, info)
            if v is not None:
                job, level, met = v
                out["verdict"] = {"job": job, "level": level, "need": lvl, "met": met}
    return out


def _other(chunks: list[Chunk]) -> dict:
    parts = [_body(c).strip() for c in chunks[:2]]
    text = "\n".join(p for p in parts if p)
    return {"text": text[:1600]} if text else {}


def _prune(o):
    """Drop None / "" / empty containers, recursively (unknown data is never shown)."""
    if isinstance(o, dict):
        d = {k: _prune(v) for k, v in o.items()}
        return {k: v for k, v in d.items() if v is not None and v != "" and v != [] and v != {}}
    if isinstance(o, list):
        lst = [_prune(v) for v in o]
        return [v for v in lst if v is not None and v != "" and v != [] and v != {}]
    return o


# ---- the card ------------------------------------------------------------------------------
def build_card(src: CardSource, title: str, info=None, pins=None) -> dict | None:
    """The local part of a card, or None when the index has no such page.
    info: a CharacterInfo (quest verdict); pins: a PinStore (the player's own pins)."""
    names = src.resolve(title)
    if not names:
        return None
    main = names[0]
    bare = _bare(main)
    snap = src.snap()
    ref_titles = [t for suf in (" (BG-Wiki)", " (FF Wiki)") for t in snap.by_key.get(_key(bare + suf), [])]
    same = names if main == bare else names + snap.by_key.get(_key(bare), [])
    all_chunks = src.chunks(list(dict.fromkeys(same + ref_titles + ([bare] if bare != main else []))))
    own = [c for c in all_chunks if c.page_title in names]
    rank1 = [c for c in all_chunks if c.rank == 1 and _key(_bare(c.page_title)) == _key(bare)]
    body = rank1 or own
    if not body:
        return None
    kind = detect_kind(body)
    first = body[0]
    card: dict[str, Any] = {"title": bare if rank1 else main, "kind": kind, "url": first.url,
                            "rank": 1 if rank1 else 2}
    sources = [{"label": "Horizon" if first.rank == 1 else (ref_badge(first.page_title, first.url, first.tag)
                                                           or "BG-Wiki"), "url": first.url, "title": first.page_title}]
    seen = {first.url}
    for c in all_chunks:
        if c.url in seen or c.rank == 1:
            continue
        seen.add(c.url)
        b = ref_badge(c.page_title, c.url, c.tag) or "BG-Wiki"
        sources.append({"label": "FF Wiki" if b == "Lore" else b, "url": c.url, "title": c.page_title})
    card["sources"] = sources
    if not rank1:
        card["note"] = BASE_GAME_NOTE
        if ref_badge(main, first.url, first.tag):
            card["badge"] = ref_badge(main, first.url, first.tag)
    name = card["title"]
    if kind == "item":
        card["item"] = _item(src, name, body)
    elif kind == "zone":
        card["zone"] = _zone(src, name, body)
    elif kind == "monster":
        card["monster"] = _monster(src, name, body)
    elif kind == "quest":
        shared = []
        nation = re.fullmatch(r"(?:San d'Oria|Windurst|Bastok) Mission (\d+-\d+)", name)
        if nation and rank1:
            common = "Nation Mission " + nation[1]
            if _key(common) in snap.by_key:
                shared = [c for c in src.chunks([common]) if c.rank == 1]
                if shared:
                    sources.append({"label": "Shared guide", "url": shared[0].url, "title": common})
        card["quest"] = _quest(src, name, body, info, shared)
    else:
        card["other"] = _other(body)
    if pins is not None:
        try:
            mine = pins.search(name)
        except Exception:  # noqa: BLE001
            mine = []
        card["pins"] = [{"zone": p.zone, "label": p.label, "cells": [p.cell] if p.cell else []} for p in mine[:8]]
    card["ask"] = {"en": f"Tell me about {name}"}
    return _prune(card)


# ---- network part (separate request) -----------------------------------------------------------
FACT_KEYS = ("id", "name", "rare", "ex", "ah", "stackable")


def prices_block(src: CardSource | None, title: str, horizon_api=None, price_client=None,
                 timeout: float = 2.5) -> dict:
    """{ah, bazaar, facts, conflict}: official item facts and the cheapest bazaar right now
    (HorizonXI public routes items/{name} and items/bazaar only), AH from PSXI when a token
    is set. Never raises; the PSXI token never appears in the result."""
    from concurrent.futures import ThreadPoolExecutor

    def facts_job():
        if horizon_api is None:
            return None
        raw = horizon_api.item_facts(title, timeout=timeout)
        if not isinstance(raw, dict):
            return None
        f = {k: raw[k] for k in FACT_KEYS if k in raw and raw[k] is not None}
        if "stackable" not in f and isinstance(raw.get("stack"), int):
            f["stackable"] = raw["stack"] > 1
        return f or None

    def bazaar_job():
        if horizon_api is None or not hasattr(horizon_api, "bazaar_offers"):
            return None
        offers = horizon_api.bazaar_offers(title, timeout=timeout) or []
        online = [o for o in offers if o.online]
        if not offers:
            return None
        best = min(online or offers, key=lambda o: o.price)
        return {"price": best.price, "quantity": best.quantity, "zone": best.zone, "online": bool(best.online),
                "online_count": len(online), "count": len(offers)}

    def ah_job():
        if price_client is None or not price_client.available():
            return {"status": "no_token"}
        info = price_client.lookup(title, timeout=timeout)
        if info is None:
            return {"status": "none"}
        d = {"status": "ok", "median": info.median, "stack_median": info.stack_median,
             "last_sale": info.last_sale_iso, "url": info.url}
        return {k: v for k, v in d.items() if v is not None}

    def safe(fn, default):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 - the window shows "unavailable"
            log.warning("card prices part failed: %s", type(e).__name__)
            return default

    with ThreadPoolExecutor(max_workers=3) as ex:
        ff, fb, fa = ex.submit(safe, facts_job, None), ex.submit(safe, bazaar_job, None), \
            ex.submit(safe, ah_job, {"status": "error"})
        facts, bazaar, ah = ff.result(), fb.result(), fa.result()
    conflict: list[str] = []
    if facts and src is not None:
        chunks = [c for c in src.chunks(src.resolve(title)) if c.rank == 1]
        found = check_item({**facts, "name": title}, chunks)
        if found:
            conflict = conflict_warning(found, "en").split("\n")
    return {"ah": ah, "bazaar": bazaar, "facts": facts, "conflict": conflict}


def canonical(src: CardSource, title: str) -> str | None:
    """The page name a card is about (rank-2 suffix dropped), None when not in the index."""
    names = src.resolve(title)
    return _bare(names[0]) if names else None
