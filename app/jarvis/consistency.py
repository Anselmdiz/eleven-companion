"""Cross-source consistency: pure, deterministic, no I/O (milliseconds).

Precedence: official HorizonXI API > Horizon wiki > Horizon forums/Reddit > base game.
Prices are never reconciled here.

check_item(facts, wiki_chunks) compares official item flags with the wiki text.
Expected `facts` keys (all optional; a missing/None key is skipped):
    rare: bool, ex: bool, ah: bool,
    stackable: bool | int  (int = stack size; > 1 means stackable)
`name` (optional): when present, chunks whose page title differs (index normalisation)
are ignored; callers should pass only chunks of the queried item anyway.
Only rank-1 (Horizon) chunks are compared, and only when the wiki states a flag
explicitly: silence is not a conflict.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Iterable, TypeVar

from jarvis.knowledge.clean import Chunk

T = TypeVar("T")


@dataclass(frozen=True)
class Conflict:
    field: str
    official: object
    other: object
    other_source_url: str


_TAGS_LINE = re.compile(r"^\s*tags\s*:(.*)$", re.I | re.M)
_STACK = re.compile(r"^\s*(?:stackable|stack(?:\s*size)?)\s*[:=]\s*(.+)$", re.I | re.M)
_AH_SOLD = re.compile(r"Sold on the Auction House(\s*\(\s*Undeliverable)?", re.I)
_AH_NO = re.compile(r"\b(?:not\s+auctionable|non-?auctionable|auction house\s*[:=]\s*no)\b", re.I)


def _wiki_flags(text: str) -> dict[str, bool]:
    """Flags the wiki states, in the shapes clean.py really emits:
    "tags: RareExclusive", "stackable: 12" / "stackable: Not Stackable",
    "Sold on the Auction House (...)" ("(Undeliverable ...)" means not auctionable).
    Ex is read from the tags line only (never from the AH text)."""
    out: dict[str, bool] = {}
    m = _TAGS_LINE.search(text)
    if m:
        tags = m.group(1).lower()
        out["rare"] = "rare" in tags
        out["ex"] = "exclusive" in tags or bool(re.search(r"\bex\b", tags))
    m = _STACK.search(text)
    if m:
        v = m.group(1).strip()
        n = re.match(r"\d+", v)
        if n:
            out["stackable"] = int(n.group(0)) > 1
        elif re.match(r"not\b|no\b|false\b", v, re.I):
            out["stackable"] = False
        elif re.match(r"yes\b|true\b", v, re.I):
            out["stackable"] = True
    m = _AH_SOLD.search(text)
    if _AH_NO.search(text) or (m and m.group(1)) or re.search(r"Sold on the Auction House\s*\(Exclusive\)", text, re.I):
        out["ah"] = False
    elif m:
        out["ah"] = True
    return out


def _norm_name(s: str) -> str:
    try:
        from jarvis.knowledge.index import normalize_text
        return normalize_text(s).strip()
    except Exception:  # pragma: no cover
        return s.casefold().strip()


def _official_flag(facts: dict, field: str) -> bool | None:
    v = facts.get(field)
    if v is None:
        return None
    if field == "stackable" and not isinstance(v, bool):
        return int(v) > 1
    return bool(v)


def check_item(facts: dict, wiki_chunks: list[Chunk]) -> list[Conflict]:
    """Conflicts where the wiki contradicts the official flags (official wins)."""
    found: dict[str, Conflict] = {}
    name = facts.get("name")
    want = _norm_name(name) if name else None
    for chunk in wiki_chunks:
        if chunk.rank != 1:
            continue
        if want is not None and _norm_name(chunk.page_title) != want:
            continue
        for field, wiki_val in _wiki_flags(chunk.text).items():
            if field in found:
                continue
            off = _official_flag(facts, field)
            if off is not None and off != wiki_val:
                found[field] = Conflict(field, off, wiki_val, chunk.url)
    order = ("rare", "ex", "stackable", "ah")
    return [found[f] for f in order if f in found]


_LABEL = {"rare": "Rare", "ex": "Exclusive", "stackable": "stackable", "ah": "sold on the Auction House"}
def _phrase(field: str, val: object) -> str:
    name = _LABEL[field]
    return name if val else f"not {name}"


def conflict_warning(conflicts: list[Conflict], lang: str = "en") -> str:
    """Line(s) for the Detail pane; '' when there is no conflict."""
    lines = []
    for c in conflicts:
        o, w = _phrase(c.field, c.official), _phrase(c.field, c.other)
        lines.append(f"⚠ Sources disagree: the wiki says {w}, the official HorizonXI data says {o}.")
    return "\n".join(lines)


# --- precedence of passages -------------------------------------------------

def _tier(chunk: Chunk) -> int:
    url = chunk.url.lower()
    if "api.horizonxi.com" in url:
        return 0
    if chunk.rank != 1 or "bg-wiki.com" in url or "ffxiclopedia" in url:
        return 3
    if "reddit.com" in url or "forum" in url:
        return 2
    return 1


_TAGS = ["[official]", "[Horizon wiki]", "[Horizon forum]", "[base game]"]


def source_tag(chunk: Chunk) -> str:
    return _TAGS[_tier(chunk)]


def precedence_key(chunk: Chunk) -> int:
    return _tier(chunk)


def sort_by_precedence(items: Iterable[T], key: Callable[[T], Chunk],
                       score: Callable[[T], float]) -> list[T]:
    """Stable: by precedence tier, then by descending score."""
    return sorted(items, key=lambda p: (_tier(key(p)), -score(p)))
