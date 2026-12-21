"""Names the player said, matched against every graph entity: exact first, then a misheard
multi-word name with the same word shape ("mouhatt carpe" ~ "moat carp"). Same rule as
knowledge/index.py _title_hits; WRatio is not used (a short name inside the phrase scores 90)."""
from __future__ import annotations

import collections
import re

from rapidfuzz import fuzz, process

from jarvis.graph.store import norm

MULTI_CUTOFF = 75
WORD_CUTOFF = 50
SINGLE_CUTOFF = 90
SINGLE_MIN = 5
MAX_N = 5
_WORD = re.compile(r"[^\W_]+", re.UNICODE)
STOP = {
    # en
    "the", "a", "an", "of", "in", "on", "at", "to", "for", "is", "are", "do", "does", "i", "me",
    "my", "can", "where", "what", "how", "who", "which", "and", "or", "it", "get", "find", "buy",
    "fish", "tell", "about", "list", "all", "every", "places", "else",
    # fr
    "le", "la", "les", "l", "un", "une", "des", "de", "du", "d", "et", "ou", "où", "est", "ce",
    "que", "qu", "qui", "quoi", "je", "j", "tu", "il", "on", "moi", "mon", "ma", "mes", "peux",
    "peut", "pour", "dans", "sur", "a", "à", "au", "aux", "en", "comment", "trouver", "obtenir",
    "acheter", "avoir", "pecher", "pêcher", "parle", "liste", "lister", "tous", "toutes",
    "endroits", "c", "s", "y", "se", "ne", "pas", "coin",
}
_STOP = {norm(w) for w in STOP}


_ELISION = re.compile(r"\b(l|d|j|c|s|n|m|t|qu)'", re.UNICODE)


_NUM = {"un": "1", "une": "1", "one": "1", "deux": "2", "two": "2", "trois": "3", "three": "3"}
_SPOKEN_SIGN = re.compile(r"\b(plus|moins|minus)\s+(\d+|un|une|one|deux|two|trois|three)\b")
_SIGN = re.compile(r"(?<!\w)([+-])\s?(\d+)\b")


def _signs(s: str) -> str:
    """"+1" / "plus un" -> plus1, "-1" / "minus one" -> minus1: the sign is part of the name
    (Commodore Frac +1 and -1 are two items)."""
    s = _SPOKEN_SIGN.sub(lambda m: " %s%s " % ("plus" if m.group(1) == "plus" else "minus",
                                                 _NUM.get(m.group(2), m.group(2))), s)
    return _SIGN.sub(lambda m: " %s%s " % ("plus" if m.group(1) == "+" else "minus", m.group(2)), s)


def words(text: str) -> list[str]:
    """Normalised words minus stopwords. French elisions (l', d', qu'...) are split off; any
    other apostrophe is dropped, so "Ru'Aun" and a spoken "ruaun" give the same word."""
    s = _ELISION.sub(r"\1 ", norm(text).replace("’", "'")).replace("'", "")
    s = _signs(s)
    return [w for w in _WORD.findall(s) if w not in _STOP]


def _pool(g):
    pool = getattr(g, "_name_pool", None)
    if pool is None:
        exact: dict[str, list[str]] = collections.defaultdict(list)
        by_len: dict[int, dict[str, str]] = collections.defaultdict(dict)
        for i, name in g._q("SELECT id, name FROM entity"):
            key = " ".join(words(name))
            if key:
                exact[key].append(i)
                by_len[len(key.split())].setdefault(key, i)
                if " " in key:  # "Choco-delight" said as one word: "chocodelight"
                    exact.setdefault(key.replace(" ", ""), []).append(i)
        lists = {n: (list(d), d) for n, d in by_len.items()}
        pool = g._name_pool = (exact, lists)
    return pool


def match(text: str, g) -> list[tuple[str, int]]:
    """(entity_id, score) best first; the longest n-grams are tried first and consume words."""
    exact, by_len = _pool(g)
    ws = words(text)
    used = [False] * len(ws)
    hits: dict[str, int] = {}
    for n in range(min(MAX_N, len(ws)), 0, -1):
        for i in range(len(ws) - n + 1):
            if any(used[i:i + n]):
                continue
            gram = " ".join(ws[i:i + n])
            found = [(e, 100) for e in exact.get(gram) or exact.get(gram.replace(" ", ""), ())]
            if found and n == 1 and len(ws) > 1 and len(gram) < SINGLE_MIN:
                found = []  # "good fishing rod": a short name inside a phrase is not named
            if not found:
                found = _fuzzy(gram, n, *by_len.get(n, ([], {})))
            if found:
                for e, s in found:
                    hits[e] = max(hits.get(e, 0), s)
                used[i:i + n] = [True] * n
    return sorted(hits.items(), key=lambda kv: (-kv[1], kv[0]))


def _fuzzy(gram: str, n: int, keys: list[str], names: dict[str, str]) -> list[tuple[str, int]]:
    if n == 1:
        if len(gram) < SINGLE_MIN:
            return []
        cutoff = SINGLE_CUTOFF
    else:
        cutoff = MULTI_CUTOFF
    gw = gram.split()
    out = []
    for name, score, _ in process.extract(gram, keys, scorer=fuzz.ratio,
                                          score_cutoff=cutoff, limit=5):
        if all(fuzz.ratio(a, b) >= WORD_CUTOFF for a, b in zip(gw, name.split())):
            out.append((names[name], int(score)))
    return out
