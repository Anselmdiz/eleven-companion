"""Query expansion: add the wiki's own words to what the player says.

Players say "subjob", "unlock", "nin", "lvl" or speak French; the wiki writes "Support Job",
"How To Obtain", "Ninja", "level". `expand()` appends the wiki terms (it never removes
words), so both BM25 and the embedding see them.
"""
from __future__ import annotations

import re
import unicodedata

# 75-era jobs (original 6, the 9 advanced jobs, and the Aht Urhgan / Wings of the Goddess ones).
JOBS = {
    "war": "Warrior", "mnk": "Monk", "whm": "White Mage", "blm": "Black Mage", "rdm": "Red Mage",
    "thf": "Thief", "pld": "Paladin", "drk": "Dark Knight", "bst": "Beastmaster", "brd": "Bard",
    "rng": "Ranger", "sam": "Samurai", "nin": "Ninja", "drg": "Dragoon", "smn": "Summoner",
    "blu": "Blue Mage", "cor": "Corsair", "pup": "Puppetmaster", "dnc": "Dancer", "sch": "Scholar",
}

# (pattern on the accent-free lower-case query, terms to add)
_RULES: list[tuple[str, str]] = [
    (r"\bsub\s?jobs?\b|\bsupport\s+jobs?\b", "Support Job subjob"),
    (r"\bunlock\w*\b", "obtain How To Obtain quest"),
    (r"\bobtain\w*\b", "unlock"),
    (r"\blvls?\b", "level"),
    (r"\blevels?\b", "lvl"),
    # French
    (r"\bdebloqu\w*\b", "unlock obtain How To Obtain quest"),
    (r"\bobteni\w*\b|\bobtien\w*\b", "obtain How To Obtain"),
    (r"\bpech\w*\b|\bpeche\b", "fish fishing"),
    (r"\bniveaux?\b", "level lvl"),
    (r"\bou\b", "where"),  # "où" once accents are folded
    (r"\bquetes?\b", "quest"),
    (r"\bacheter\b|\bachete\w*\b", "buy merchant"),
    (r"\bdrop\w*\b|\blach\w*\b", "dropped from drops"),
]
_RULES += [(rf"\b{abbr}\b", name) for abbr, name in JOBS.items()]
_RULES += [(rf"\b{re.escape(name.lower())}\b", abbr.upper()) for abbr, name in JOBS.items()]
_COMPILED = [(re.compile(p), add) for p, add in _RULES]


def fold(s: str) -> str:
    """Lower-case and strip accents ("où" -> "ou", "débloquer" -> "debloquer")."""
    s = unicodedata.normalize("NFKD", s.lower())
    return "".join(ch for ch in s if not unicodedata.combining(ch))


def expand(query: str) -> str:
    q = fold(query)
    extra: list[str] = []
    for rx, add in _COMPILED:
        if rx.search(q) and add not in extra:
            extra.append(add)
    # "où" folds to "ou", which is also French for "or": only treat it as "where" when the
    # original really had the accent.
    if "where" in extra and "où" not in query.lower():
        extra.remove("where")
    return f"{query} {' '.join(extra)}" if extra else query
