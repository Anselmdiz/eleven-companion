"""What Whisper heard, put back in the game's own spelling before Eleven Companion answers.

Whisper writes a game name the way it sounds in French or English ("West RondFort",
"Bastoque"). Every graph name gets a sound key (French and English spellings of the same sound
meet: au/eau -> o, ou -> u, qu/c/k -> k, w -> v, silent endings dropped...), and the heard
words are compared on those keys, longest names first. A lone word is only changed when
Whisper wrote it as a proper noun (capital letter, not the sentence's first word), so ordinary
words ("poisson", "bas") never turn into item names.

The player's own list ("rondfort = Ronfaure ; la mouette = Moat Carp", Settings) is applied
first, whole words only."""
from __future__ import annotations

import re
import threading
import unicodedata
from typing import Callable, Iterable

from rapidfuzz import fuzz, process

from jarvis.logs import get_logger

log = get_logger(__name__)

MULTI_CUTOFF = 86   # two words or more, on sound keys
SINGLE_CUTOFF = 88  # one word, written as a proper noun
MIN_KEY = 4
MAX_N = 4
_TOKEN = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*", re.UNICODE)
# never the edge of a name, never a name by themselves
COMMON = set("""
le la les l un une des de du d et ou où est ce que qu qui quoi je j tu il elle on nous vous ils
moi mon ma mes ton ta tes son sa ses peux peut pour dans sur a à au aux en comment trouver
obtenir acheter avoir pêcher pecher parle liste tous toutes endroit endroits c s y se ne pas
coin niveau niveaux poisson poissons pêche peche arme armes job métier metier aller vais va
bon bien merci bonjour salut oui non jarvis porte bas haut nord sud est ouest grand petit
the a an of in on at to for is are do does i me my can where what how who which and or it get
find buy fish tell about list all every places else level levels weapon go going good thanks
hello yes no near blanc blanche noir noire rouge bleu bleue vert verte jaune mage
""".split())


def _fold(s: str) -> str:
    s = unicodedata.normalize("NFKD", s.lower().replace("’", "'"))
    return "".join(c for c in s if not unicodedata.combining(c))


_RULES = [(re.compile(a), b) for a, b in (
    (r"[^a-z]", ""), (r"ph", "f"), (r"th", "t"), (r"sch", "ch"), (r"ck", "k"), (r"sh", "ch"), (r"qu", "k"),
    (r"gu(?=[eiy])", "g"), (r"c(?=[eiy])", "s"), (r"c(?!h)", "k"), (r"q", "k"), (r"x", "ks"),
    (r"z", "s"), (r"w", "v"), (r"y", "i"), (r"eau", "o"), (r"au", "o"), (r"aw", "o"),
    (r"ou", "u"), (r"oo", "u"), (r"oa", "o"), (r"ai|ei", "e"), (r"(?<!c)h", ""),
    (r"([mn])[dt](?=[bcdfgjklmnpqrstvz])", r"\1"), (r"(.)\1+", r"\1"),
)]


def _word_key(w: str) -> str:
    w = _fold(w)
    for rx, sub in _RULES:
        w = rx.sub(sub, w)
    if len(w) > 3:
        w = re.sub(r"e$", "", w)
        w = re.sub(r"(?<=[^aeiou])[stdx]$|(?<=[aeiou])[stdx]$", "", w) if len(w) > 3 else w
    return w


def phonetic(text: str) -> str:
    """Sound key of a name: words keyed then joined ("San d'Oria" and "Sandoria" meet)."""
    return "".join(_word_key(w) for w in re.split(r"[\s'’-]+", text) if w)


def parse_user(text: str) -> list[tuple[str, str]]:
    """"heard = game ; heard = game" (Settings) -> [(folded heard, game)], longest first."""
    out = []
    for part in re.split(r"[;\n]", text or ""):
        heard, sep, game = part.partition("=")
        heard, game = " ".join(_fold(heard).split()), game.strip()
        if sep and heard and game:
            out.append((heard, game))
    return sorted(out, key=lambda x: -len(x[0]))


class Respeller:
    def __init__(self, names: Callable[[], Iterable[tuple[str, str]]], user: str = ""):
        """names: () -> [(name, kind)] (the graph's entities), read once on first use."""
        self._names = names
        self.user = parse_user(user)
        self._keys: dict[int, dict[str, str]] | None = None
        self._lock = threading.Lock()

    def reset(self) -> None:
        """The graph was rebuilt: read the names again."""
        with self._lock:
            self._keys = None

    def _pool(self) -> dict[int, dict[str, str]]:
        """{len(key): {sound key: name}}: a window is compared with keys of about its length."""
        with self._lock:
            if self._keys is None:
                pool: dict[int, dict[str, str]] = {}
                try:
                    rows = list(self._names())
                except Exception:  # noqa: BLE001 - no graph yet: nothing to respell against
                    log.debug("respell names unavailable", exc_info=True)
                    rows = []
                for name, _kind in rows:
                    key = phonetic(name)
                    if len(_TOKEN.findall(name)) <= MAX_N and len(key) >= MIN_KEY:
                        pool.setdefault(len(key), {}).setdefault(key, name)
                self._keys = pool
            return self._keys

    def _lookup(self, key: str, cut: float) -> str | None:
        pool = self._pool()
        exact = pool.get(len(key), {}).get(key)
        if exact is not None:
            return exact
        best = None
        for ln in range(len(key) - 2, len(key) + 3):
            keys = pool.get(ln)
            if not keys:
                continue
            got = process.extractOne(key, list(keys), scorer=fuzz.ratio, score_cutoff=cut)
            if got and (best is None or got[1] > best[1]):
                best = (keys[got[0]], got[1])
        return best[0] if best else None

    def _apply_user(self, text: str) -> str:
        for heard, game in self.user:
            words = [re.escape(w) for w in heard.split()]
            rx = re.compile(r"(?<![\w'])" + r"\s+".join(words) + r"(?![\w'])", re.IGNORECASE)
            folded = _fold(text)  # match on accents-free text, replace in the original
            spans = [m.span() for m in rx.finditer(folded)] if len(folded) == len(text) else \
                [m.span() for m in rx.finditer(text)]
            for a, b in reversed(spans):
                text = text[:a] + game + text[b:]
        return text

    def fix(self, text: str) -> str:
        try:
            return self._fix(text)
        except Exception:  # noqa: BLE001 - a hint, never a reason to lose the question
            log.exception("respell failed")
            return text

    def _fix(self, text: str) -> str:
        text = self._apply_user(text)
        pool = self._pool()
        if not pool:
            return text
        toks = list(_TOKEN.finditer(text))
        used = [False] * len(toks)
        repl: list[tuple[int, int, str]] = []
        for n in range(min(MAX_N, len(toks)), 0, -1):
            for i in range(len(toks) - n + 1):
                win = toks[i:i + n]
                if any(used[i:i + n]):
                    continue
                words = [_fold(t.group()) for t in win]
                if _common(words[0]) or _common(words[-1]):
                    continue
                if n == 1:
                    w = win[0].group()
                    proper = w[:1].isupper() and i > 0 and not _sentence_start(text, win[0].start())
                    if not proper:
                        continue
                key = "".join(_word_key(t.group()) for t in win)
                if len(key) < MIN_KEY:
                    continue
                hit = self._lookup(key, SINGLE_CUTOFF if n == 1 else MULTI_CUTOFF)
                if hit is None:
                    continue
                a, b = win[0].start(), win[-1].end()
                for j in range(i, i + n):
                    used[j] = True
                said = _fold(text[a:b])
                if said != _fold(hit) and not _part_of(said, _fold(hit)):  # whole words of the name: kept
                    repl.append((a, b, hit))
        for a, b, name in sorted(repl, reverse=True):
            log.info("respelled %r -> %r", text[a:b], name)
            text = text[:a] + name + text[b:]
        return text


def _part_of(said: str, name: str) -> bool:
    """"rescue drill" is whole words of "the rescue drill"; "valkurm dune" is not of "... dunes"."""
    return f" {' '.join(said.split())} " in f" {' '.join(re.split(r'[^a-z0-9]+', name))} "


def _common(word: str) -> bool:
    """An ordinary word, elided ones too ("c'est", "qu'il", "l'eau")."""
    return word in COMMON or ("'" in word and word.split("'", 1)[0] in COMMON)


def _sentence_start(text: str, pos: int) -> bool:
    before = text[:pos].rstrip()
    return not before or before[-1] in ".!?"
