"""Route a question to the price tool, the local wiki, or the web.

Safety: titles are never fuzzy-matched against a whole sentence at the default cutoff.
For a price question the item name is first cut out of the sentence ("price of X",
"how much is X", "combien coûte X", "prix du X"...), articles are stripped, then an exact
(case-insensitive) title match is tried before a fuzzy one. Only when no name can be cut
out, and the sentence has a strong price word, is an n-gram scan done at a strict cutoff.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Literal

from rapidfuzz import fuzz

from jarvis.knowledge.index import Passage, WikiIndex
from jarvis.logs import get_logger

log = get_logger(__name__)

# Default of Config.relevance_min: web when the best wiki passage is this unlike the
# question (cosine, nomic-embed-text; 1.0 when the player names a page). Tuned with
# eval/run_eval.py, see .sdd/task-4b-report.md. The app passes Config.relevance_min.
RELEVANCE_MIN = 0.60
SCAN_CUTOFF = 85
MIN_FUZZY_TITLE = 4
SEARCH_K = 4

PRICE_RE = re.compile(r"(price|cost|how much|prix|combien|coûte|vaut)", re.I)
# "how much" alone is too vague (damage, HP, exp): no sentence scan without one of these
_STRONG_PRICE = re.compile(r"\b(price|prices|cost|costs|worth|gil|prix|co[uû]te\w*|vaut|valent)\b", re.I)

_EXTRACT = [
    re.compile(r"\b(?:price|prices|cost|value)\s+(?:of|for)\s+(?P<n>.+)$", re.I),
    re.compile(r"\bhow much\s+(?:is|are|does|do|for|would|will|was)\s+(?P<n>.+?)"
               r"(?:\s+(?:cost|costs|sell|sells|selling|go|goes|going|be|worth)\b.*)?$", re.I),
    re.compile(r"\bcombien\s+(?:co[uû]tent|co[uû]te|valent|vaut|pour|se\s+vendent|se\s+vend)\s+(?P<n>.+)$", re.I),
    re.compile(r"\bprix\s+(?:de\s+la|de\s+l['’]|du|des|de|d['’])\s*(?P<n>.+)$", re.I),
    re.compile(r"\bwhat(?:'s|’s| is| does| do)\s+(?:a\s+|an\s+|the\s+)?(?P<n>.+?)\s+"
               r"(?:cost|costs|worth|sell\s+for|selling\s+for|going\s+for|go\s+for)\b", re.I),
    re.compile(r"^(?P<n>.+?)\s+(?:price|prices|prix)$", re.I),
]
_TRAILING = re.compile(
    r"\s+(?:(?:on|at|in|sur|à|a|au|dans)\s+(?:the\s+|l['’]\s*|le\s+|la\s+)?"
    r"(?:ah|auction\s+house|market|hv|hôtel\s+des\s+ventes|horizon\w*)\b.*"
    r"|right\s+now|now|currently|today|en\s+ce\s+moment|maintenant|actuellement)$", re.I)
_LEADING = re.compile(r"^(?:(?:a|an|the|one|un|une|le|la|les|du|des|de)\s+|[ld]['’]\s*)", re.I)
_STACK = re.compile(r"^(?:a\s+|un\s+)?stack\s+(?:of|de|d['’])\s*", re.I)
_WORD = re.compile(r"[\w'’-]+", re.UNICODE)
_STOP = {"price", "prices", "cost", "costs", "how", "much", "prix", "combien", "coûte", "coute",
         "vaut", "what", "the", "does", "is", "are", "of", "for", "de", "du", "des", "la", "le",
         "les", "une", "un", "a", "an", "gil", "worth"}


@dataclass
class Route:
    kind: Literal["price", "wiki", "web", "clarify", "self"]
    item: str | None
    passages: list[Passage] = field(default_factory=list)
    retrieve_ms: float | None = None
    mode: str = "plain"  # wiki route: "plain", "explain" (mechanics) or "lore"


def _clean_candidate(name: str) -> str:
    n = name.strip().strip("?!.,;:\"'“”« »").strip()
    for _ in range(3):
        n2 = _TRAILING.sub("", n).strip()
        n2 = _STACK.sub("", n2).strip()
        n2 = _LEADING.sub("", n2).strip()
        if n2 == n:
            break
        n = n2
    return n


def extract_item_name(question: str) -> str | None:
    q = question.strip().rstrip("?!. ").strip()
    for rx in _EXTRACT:
        m = rx.search(q)
        if m:
            cand = _clean_candidate(m.group("n"))
            if cand:
                return cand
    return None


def _resolve(name: str, index: WikiIndex) -> str | None:
    exact = index.match_title(name, cutoff=100)
    if exact:
        return exact
    fuzzy = index.match_title(name)
    if fuzzy and len(fuzzy) >= MIN_FUZZY_TITLE:
        return fuzzy
    return None


def _scan(question: str, index: WikiIndex) -> str | None:
    words = [w for w in _WORD.findall(question)]
    for n in (3, 2, 1):
        for i in range(len(words) - n + 1):
            gram = words[i:i + n]
            if all(w.lower() in _STOP for w in gram) or (n == 1 and len(gram[0]) < 4):
                continue
            text = " ".join(gram)
            t = index.match_title(text, cutoff=SCAN_CUTOFF)
            # WRatio rewards partial overlap; also require the whole n-gram to look like the title
            if t and len(t) >= MIN_FUZZY_TITLE and fuzz.ratio(t.lower(), text.lower()) >= SCAN_CUTOFF:
                return t
    return None


_REF_TITLE_ENDS = (" (BG-Wiki)", " (FF Wiki)")


def _horizon_ready(index: WikiIndex | None) -> bool:
    """True once at least one Horizon (rank-1) page is indexed; rank-2 reference pages
    (BG-Wiki / FF Wiki) alone don't count."""
    if index is None:
        return False
    titles = index.titles() if hasattr(index, "titles") else []
    return any(not t.endswith(_REF_TITLE_ENDS) for t in titles)


def _title_case(name: str) -> str:
    return " ".join(w if w.isupper() else w[:1].upper() + w[1:] for w in name.split())


def price_item(question: str, index: WikiIndex) -> str | None:
    if not PRICE_RE.search(question):
        return None
    name = extract_item_name(question)
    if name:
        found = _resolve(name, index)
        if found is None and not _horizon_ready(index):
            # First launch: the Horizon wiki is still downloading, so titles can't be
            # resolved yet. Prices don't need the wiki: look the name up as said.
            return _title_case(name)
        return found
    if _STRONG_PRICE.search(question):
        return _scan(question, index)
    return None


# ---- subjective questions with no context ("best sword"): ask, never let the LLM pick ----
_SUPERLATIVE = re.compile(r"\b(best|strongest|better|optimal|ideal)\b|\bmeilleur(e|s|es)?\b"
                          r"|\bmieux\b|\ble plus (fort|puissant)e?s?\b", re.I)
_METHOD = {"way", "ways", "method", "methods", "place", "places", "spot", "spots", "moyen",
           "moyens", "façon", "facon", "façons", "endroit", "endroits", "coin", "coins"}
_JOB_ABBR = ("WAR MNK WHM BLM RDM THF PLD DRK BST BRD RNG SAM NIN DRG SMN BLU COR PUP DNC SCH").split()
_JOB_NAMES = ["warrior", "monk", "white mage", "black mage", "red mage", "thief", "paladin",
              "dark knight", "beastmaster", "bard", "ranger", "samurai", "ninja", "dragoon",
              "summoner", "blue mage", "corsair", "puppetmaster", "dancer", "scholar",
              # French
              "guerrier", "moine", "mage blanc", "mage noir", "mage rouge", "voleur",
              "chevalier noir", "dresseur", "barde", "chasseur", "samourai", "chevalier dragon",
              "invocateur", "mage bleu", "corsaire", "marionnettiste", "danseur", "danseuse",
              "erudit", "rodeur"]
_JOB = re.compile(r"\b(?:" + "|".join(a.lower() for a in _JOB_ABBR) + "|"
                  + "|".join(re.escape(n) for n in _JOB_NAMES) + r")s?\b", re.I)
_LEVEL = re.compile(r"\b(level|lvl|lv|niveau|niv)\.?\s*\d{1,2}\b", re.I)


def _fold(s: str) -> str:
    import unicodedata
    s = unicodedata.normalize("NFKD", s.lower())
    return "".join(ch for ch in s if not unicodedata.combining(ch))


def needs_clarify(question: str) -> bool:
    """A superlative ("best", "meilleure", "le plus fort") with no job and no level: the
    answer depends on who asks. "best way/place/spot to ..." is a method question: no."""
    m = _SUPERLATIVE.search(question)
    if not m:
        return False
    after = re.findall(r"[\wçéèà']+", question[m.end():].lower())[:2]
    if any(w in _METHOD for w in after):
        return False
    folded = _fold(question)
    return not (_JOB.search(folded) or _LEVEL.search(folded))


# ---- questions about the player themselves: answered from CharacterInfo, no LLM ----
# Whole-sentence patterns only ("what can I fight at my level" is advice, not a lookup).
_SELF_LEAD = r"(?:(?:hey |ok |dis )?jarvis,? |tell me |dis-moi |dis moi )?"
_SELF_TAIL = r"(?: (?:right now|now|currently|on horizon|maintenant|actuellement|en ce moment))?"
# after _self_norm: "what's"/"whats" -> "what is", "which" -> "what", "lvl" -> "level"
_MY_JOB = (r"(?:character|main job|sub ?job|support job|"
           + "|".join(a.lower() for a in _JOB_ABBR) + "|"
           + "|".join(re.escape(n) for n in _JOB_NAMES) + ")")
_FR_LV = r"(?:niveau|level)"
_FR_JOB = r"(?:job|metier|sub|subjob|job de soutien)(?: principal)?"
_SELF = {
    "rank": [r"(?:what is |show |remind me of |do you know )?my (?:character's |current )?(?:nation(?:al)? |mission |home nation )?rank(?: level| number)?",
             r"what (?:nation |mission )?rank (?:am i|do i have)(?: at)?",
             r"what rank is my character", r"(?:quel est |c'est quoi |tu connais |donne-moi )?mon (?:rang|rank)(?: de nation| de mission| actuel)?",
             r"(?:je suis|j'ai) (?:au )?(?:rang|rank) combien",
             r"(?:je suis|j'ai) (?:au )?quel (?:rang|rank)", r"quel (?:rang|rank) (?:suis-je|ai-je)"],
    "nation": [r"(?:what is )?my (?:home )?nation", r"what nation am i (?:in|from)",
               r"(?:quelle est |c'est quoi )?ma nation"],
    "gil": [r"how (?:much|many) (?:gils?|money) (?:(?:do )?i have|have i got)(?: left)?",
            r"(?:what is |show )?my (?:gil(?:s| balance| count)?|money|balance)",
            r"(?:combien (?:de (?:gils?|guildes?)|d'argent) (?:j'ai|ai-je)|j'ai combien de (?:gils?|guildes?))",
            r"(?:quel est |c'est quoi )?mon solde(?: (?:de|en) gils?)?", r"mes gils?"],
    "level": [rf"what is my (?:current )?(?:{_MY_JOB} |character'?s? )?level",
              r"what (?:is|are) my (?:current )?(?:main )?job(?: level)? and (?:also )?"
              r"(?:(?:the|my) )?(?:sub ?job|support job)(?: levels?)?",
              r"what level am i(?: at)?", rf"what level is my {_MY_JOB}",
              r"(?:my|how high is my) level", rf"(?:quel est|c'est quoi) mon {_FR_LV}",
              rf"mon {_FR_LV}", rf"quel {_FR_LV} (?:suis-je|je suis|ai-je|j'ai)",
              rf"je suis (?:a )?quel {_FR_LV}", rf"j'ai quel {_FR_LV}"],
    "jobs": [r"what (?:is|are) my (?:jobs?|main job|sub ?job|support job)",
             r"what jobs? (?:am i|do i have)", r"(?:list )?my jobs",
             r"(?:quels sont|c'est quoi) mes (?:jobs|metiers)",
             rf"(?:quel est|c'est quoi) mon {_FR_JOB}", rf"mon {_FR_JOB}",
             r"mes (?:jobs|metiers)", r"quels (?:jobs|metiers) (?:j'ai|ai-je)"],
    "equip": [r"what am i (?:wearing|equipped with)",
              r"what is my (?:current )?(?:gear|equipment)",
              r"what do i have (?:on|equipped)", r"my (?:gear|equipment)",
              r"(?:quel est|c'est quoi) mon (?:equipement|stuff)", r"mon (?:equipement|stuff)",
              r"qu'est-ce que je porte", r"qu'est ce que je porte", r"je porte quoi"],
    "name": [r"what is my (?:character'?s? )?name", r"who am i", r"what is my character called",
             r"(?:quel est|c'est quoi) mon (?:nom|pseudo)(?: de personnage)?",
             r"(?:quel est|c'est quoi) le nom de mon (?:personnage|perso)",
             r"comment (?:je m'appelle|s'appelle mon (?:personnage|perso))", r"mon (?:nom|pseudo)"],
    "weapon": [r"what weapon am i (?:using|holding|wielding)", r"what is my (?:current )?weapon",
               r"(?:quelle est|c'est quoi) mon arme", r"mon arme"],
}
_SELF_RE = {k: re.compile(_SELF_LEAD + "(?:" + "|".join(v) + ")" + _SELF_TAIL)
            for k, v in _SELF.items()}


def _self_norm(question: str) -> str:
    q = _fold(question).replace("’", "'").strip()
    q = re.sub(r"\s+", " ", re.sub(r"[?!.…]+$", "", q).strip())
    q = re.sub(r"^(?:hello|hi|hey|bonjour|salut),? ", "", q)
    q = re.sub(r",? (?:please|s'il te plait|s'il vous plait)$", "", q)
    q = re.sub(r"\bwhat'?s\b", "what is", q)
    q = re.sub(r"\bwhich\b", "what", q)
    return re.sub(r"\blvl\b", "level", q)


_ART = r"(?:a |an |the |any |my |un |une |le |la |les |des |du |l')?"
_OWN_RE = [re.compile(_SELF_LEAD + x + r"(?P<item>.+)") for x in (
    r"do i (?:already |still )?own " + _ART,
    r"do i (?:already |still )?have (?!to\b|enough\b|time\b)" + _ART,
    r"(?:est-ce que |est ce que )(?:j'ai|je possede) (?:deja |encore )?" + _ART,
    r"(?:j'ai|je possede) deja " + _ART,
    r"(?:ai-je|possede-je) (?:deja |encore )?" + _ART)]


# "do I have the level / enough / access / a chance / the subjob / the right ...": not owning
_NOT_AN_ITEM = re.compile(r"\b(?:level|niveau|lvl|assez|enough|access|acces|chance|subjob|"
                          r"sub job|right|time|temps)\b")


def _own_span(question: str) -> str | None:
    q = _self_norm(question)
    for rx in _OWN_RE:
        m = rx.fullmatch(q)
        if m:
            item = m.group("item").strip()
            if not item or _NOT_AN_ITEM.search(item) or _NOT_AN_ITEM.search(q[:m.start("item")]):
                return None
            return item
    return None


def _job_title(words: str) -> str | None:
    """"ninja" / "nin" / "mage rouge" (folded, optional " job") -> "Ninja"; else None."""
    from jarvis.tools.character import _JOB_TITLE, _JOB_WORDS  # read-only tables
    w = re.sub(r"\s+(?:job|\(job\))$", "", words.strip().rstrip("?!. ").strip())
    abbr = _JOB_WORDS.get(w) or _JOB_WORDS.get(w.rstrip("s"))
    return _JOB_TITLE.get(abbr) if abbr else None


def own_job(question: str) -> str | None:
    """"Do I have Ninja?" / "J'ai déjà Ninja ?" -> "Ninja": a job, answered by the job
    answer (unlocked or not, and how), never by the inventory answer."""
    span = _own_span(question)
    return _job_title(span) if span else None


def own_item(question: str) -> str | None:
    """"Do I already own a Scorpion Harness?" -> "scorpion harness" (folded): the inventory
    is not public, so this is never left to the LLM. A job name is not an item."""
    span = _own_span(question)
    if span is None or _job_title(span):
        return None
    return span


# A question about the character said any other way: every word is filler, a topic word, or
# "my"/"I", and one topic is named (a level word wins: "le niveau de mon job" is the level).
# Any other word (fishing, fame, 39, Kuftal, bon, pour...) means it is advice, not this question.
_TOPIC_WORDS = {
    "level": {"niveau", "niveaux", "level", "levels", "niv"},
    "jobs": {"job", "jobs", "metier", "metiers", "sub", "subjob", "sub-job", "soutien", "support",
             "principal", "principale", "main"},
    "equip": {"equipement", "equipements", "stuff", "gear", "equipment", "porte", "wearing",
              "equipped", "wear"},
    "weapon": {"arme", "armes", "weapon", "weapons"},
    "name": {"nom", "pseudo", "name", "called", "m'appelle", "appelle"},
    "gil": {"gil", "gils", "argent", "d'argent", "money", "solde", "balance"},
    "nation": {"nation"},
    "rank": {"rang", "rank"},
}
_ME_WORDS = {"mon", "ma", "mes", "my", "je", "j'ai", "ai-je", "suis", "am", "i", "moi", "m'appelle"}
_FILLER = set("""quel quelle quels quelles est sont c'est c quoi qu'est-ce que qu'est ce mon ma mes
actuel actuelle actuels actuellement maintenant en ce moment dis dis-moi moi tu peux pourrais me
dire rappeler rappelle combien je suis j'ai ai a au le la les de du d' personnage perso jarvis
s'il te plait vous svp donc alors ok hey et comme comment the my what which is are current
currently can could you tell me please remind of character am i now right how high much many
do have on at sur horizon uniquement seulement juste only just ai-je enregistre enregistres
enregistree enregistrees note notes noted saved stored total""".split())


def _loose_self(q: str) -> str | None:
    ws = re.findall(r"[a-z'-]+|\d+", q)
    if not ws or not any(w in _ME_WORDS for w in ws):
        return None
    named = {t for t, kw in _TOPIC_WORDS.items() for w in ws if w in kw}
    if not named or not all(w in _FILLER or any(w in kw for kw in _TOPIC_WORDS.values())
                            for w in ws):
        return None
    if "level" in named:
        return "level"
    return named.pop() if len(named) == 1 else None


def self_question(question: str) -> str | None:
    """"level" / "jobs" / "equip" / "weapon" / "name" / "own" when the question asks about the player's own
    character (whole sentence only)."""
    q = _self_norm(question)
    # A spoken self-correction often ends in the actual question after a long preamble.
    if re.search(r"\b(?:what is my|quel est mon|c'est quoi mon) "
                 r"(?:(?:current |nation |mission )?(?:rank|rang)(?: level| number)?)(?: again)?$", q):
        return "rank"
    for topic, rx in _SELF_RE.items():
        if rx.fullmatch(q):
            return topic
    topic = _loose_self(q)
    if topic:
        return topic
    if own_item(question):
        return "own"
    return None


# ---- answer modes (Task 4d) ---------------------------------------------------------------
EXPLAIN_K = 8
LORE_K = 8
MAX_PER_PAGE = 2
# strong lore cues name the story itself; weak ones ("who are the", "what happened to") are
# lore only when their subject is a lore subject (a lore page, or a known people / nation)
_LORE = re.compile(
    r"\b(?:lore|backstory|back story|history of|story of|what happened (?:in|at)|"
    r"histoire (?:de|du|des|d')|l'histoire|que s'est-il passe|le passe (?:de|du|des))")
_LORE_WEAK = re.compile(r"\b(?:who (?:are|were) the|qui (?:sont|etaient) les|what happened to|"
                        r"qu'est-il arrive (?:a|aux))\b")
_EXPLAIN = re.compile(
    r"\b(?:how (?:does|do|is) .{1,40}? \bwork(?:s)?\b|\bhow .{1,30}? \bworks?\b|explain\w*|"
    r"explique[rz]?|why do i|why does my|why am i|pourquoi|what does .{1,40}? do\b|"
    r"what is the point of|a quoi sert|ca sert a quoi|comment (?:marche|fonctionne)|"
    r"c'est quoi (?:le|la|les|l')|what happens (?:if|when)|que se passe-t-il (?:si|quand)|"
    r"how do i skill ?up|comment (?:skill ?up|monter)\b)")
LORE_NAMES = (
    "quadav", "orc", "yagudo", "goblin", "sahagin", "mamool ja", "troll", "lamia", "tonberry",
    "antica", "gigas", "moblin", "bugbear", "beastmen", "shadow lord", "zilart", "kindred",
    "tavnazia", "tavnazian", "promathia", "altana", "bastok", "san d'oria", "windurst", "jeuno",
    "aht urhgan", "crystal war", "galka", "elvaan", "mithra", "tarutaru", "hume", "republic of bastok",
    "kingdom of san d'oria", "federation of windurst", "grand duchy of jeuno", "empire of aht urhgan",
    "dynamis", "vana'diel", "kuluu", "antican", "orcs", "pixies", "mithras", "galkas", "elvaans")
_REF_SUFFIX = re.compile(r"\s*\((?:BG-Wiki|FF Wiki|Final Fantasy XI)\)", re.I)


def _lore_key(x: str) -> str:
    k = _fold(_REF_SUFFIX.sub("", x)).strip(" ?!.'")
    k = re.sub(r"^(?:the|les?|la|l')\s+", "", k)
    return k[:-1] if k.endswith("s") and len(k) > 4 else k


def is_lore_subject(subject: str | None, index=None) -> bool:
    if not subject:
        return False
    k = _lore_key(subject)
    if any(_lore_key(n) == k for n in LORE_NAMES):
        return True
    if index is not None:
        try:
            titles = index.titles_with_tag(("lore",))
        except Exception:  # noqa: BLE001
            titles = []
        if any(fuzz.ratio(_lore_key(t), k) >= 90 for t in titles):
            return True
    return False


def answer_mode(question: str, index=None) -> str | None:
    """"lore" ("what's the lore of X", "c'est quoi l'histoire de Jeuno", "who are the
    Quadav"), "explain" ("how does X work", "comment marche X", "why do I", "à quoi sert
    X"), or None. "who are the / qui sont les / what happened to" count as lore only for a
    lore subject: "who are the NPCs that sell Fly Lures?" is a plain question."""
    q = _fold(question).replace("’", "'")
    if _LORE.search(q):
        return "lore"
    if _LORE_WEAK.search(q) and is_lore_subject(lore_subject(question), index):
        return "lore"
    if _EXPLAIN.search(q):
        return "explain"
    return None


_LORE_SUBJECT = re.compile(r"(?:lore|history|story|histoire|passe)\s+(?:of|de|du|des|d')\s*(?:the |la |le |les |l')?"
                           r"(?P<s>[^?!.]+)|who (?:are|were) the (?P<s2>[^?!.]+)|qui (?:sont|etaient) les "
                           r"(?P<s3>[^?!.]+)|what happened (?:in|at|to) (?:the )?(?P<s4>[^?!.]+)|"
                           r"qu'est-il arrive (?:a|aux) (?P<s5>[^?!.]+)")


def lore_subject(question: str) -> str | None:
    m = _LORE_SUBJECT.search(_fold(question.replace("’", "'")))
    if not m:
        return None
    return next(g for g in m.groups() if g).strip()


def per_page(passages: list[Passage], n: int = MAX_PER_PAGE) -> list[Passage]:
    """At most n chunks of the same page, in order (a huge page must not swamp the rest)."""
    seen: dict[str, int] = {}
    out = []
    for p in passages:
        k = p.chunk.page_title
        if seen.get(k, 0) < n:
            seen[k] = seen.get(k, 0) + 1
            out.append(p)
    return out


def _mode_search(question: str, index: WikiIndex, mode: str) -> list[Passage]:
    if mode == "lore":
        subj = lore_subject(question)
        title = index.match_title(subj, cutoff=85) if subj else None
        got = index.search(question, k=2 * LORE_K, cap=2 * LORE_K, tags=("lore",),
                           include_titles=(title,) if title else ())
        return per_page(got)[:LORE_K]
    return per_page(index.search(question, k=2 * EXPLAIN_K, cap=2 * EXPLAIN_K))[:EXPLAIN_K]


CATEGORY_DISCOUNT = 0.9  # "Category:" hubs are navigation lists, rarely the answer


def gate_relevance(passages: list[Passage]) -> float:
    """Relevance used by the wiki-vs-web gate: content pages count in full, Category: hub
    pages at x0.9, so a hub alone ("weather in Paris" -> Category:Weather) rarely passes."""
    content = [p.relevance for p in passages if not p.chunk.page_title.startswith("Category:")]
    hubs = [p.relevance * CATEGORY_DISCOUNT for p in passages
            if p.chunk.page_title.startswith("Category:")]
    return max(content + hubs, default=-1.0)


def route(question: str, index: WikiIndex, relevance_min: float | None = None,
          has_character_context: bool = False) -> Route:
    """has_character_context: the player's job and level are known (Task 4c injects them),
    so a "best ..." question can be answered without asking."""
    gate = RELEVANCE_MIN if relevance_min is None else relevance_min
    topic = self_question(question)
    if topic == "own" and index is not None:  # "do I own X": X must be a known title
        item = own_item(question) or ""
        t = index.match_title(item, cutoff=90)
        if not t or re.sub(r"[^a-z0-9+]", "", t.lower()) != re.sub(r"[^a-z0-9+]", "", item):
            topic = None
    if topic:
        log.info("route self (%s)", topic)
        return Route("self", topic, [])
    item = price_item(question, index)
    if item:
        return Route("price", item, [])
    if not has_character_context and needs_clarify(question):
        log.info("route clarify (superlative, no job/level)")
        return Route("clarify", None, [])
    t0 = time.perf_counter()
    mode = answer_mode(question, index) or "plain"
    passages = _mode_search(question, index, mode) if mode != "plain" else []
    if mode == "lore" and not passages:
        mode = "plain"  # no lore page about it: a normal wiki answer
    if mode == "plain":
        passages = index.search(question, k=SEARCH_K)
        if passages and getattr(passages[0].chunk, "tag", "") == "mechanics":
            mode = "explain"  # the best match is a mechanics page: explain it
            passages = _mode_search(question, index, mode)
    ms = (time.perf_counter() - t0) * 1000
    top = gate_relevance(passages)
    if top < gate:
        log.info("route web (relevance=%.3f)", top)
        return Route("web", None, passages, ms)
    # passages unlike the question only invite the model to use them (and cost prompt time)
    passages = [p for p in passages if p.relevance >= gate]
    return Route("wiki", None, passages, ms, mode=mode)
