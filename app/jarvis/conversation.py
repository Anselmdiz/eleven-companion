"""Conversation follow-ups (Task 4e): what Eleven Companion remembers between two questions.

Everything here is deterministic text work (no LLM, no I/O except PlayerNotes), so the
follow-up decision costs well under 1 ms:

- ``clean_disfluency``: "can you can you give me the che- th- chevol salmon" -> one copy of
  each repeated word run, fragments ("che-") and fillers ("uh", "euh") dropped;
- ``followup_kind``: is this an elliptic / pronoun question ("give me the coordinates",
  "c'est quel niveau ?", "and where is it?") and which kind;
- ``source_request``: the player directs the source ("what does BG-Wiki say",
  "is that 75 era?");
- ``extract_player_facts``: what the player says about themselves (craft levels, location,
  items they lack, budget, goals);
- ``extract_claims``: the values Eleven Companion has said (cap, level, price) so a later answer that
  contradicts them is caught (``ConversationState.check_claims``);
- ``ConversationState``: the last 3 turns + the player's stated facts, thread-safe, expiring
  after 180 s without a question.
"""
from __future__ import annotations

import re
import threading
import time
import unicodedata
from collections import deque
from dataclasses import dataclass, field
from typing import Callable

MAX_TURNS = 3
TTL_S = 180.0
PREVIOUS_TURNS = 2
PREVIOUS_MAX_CHARS = 480  # ~120 tokens for the "Previous turn:" block
CHECKED_FIELDS = ("cap",)


def fold(s: str) -> str:
    s = unicodedata.normalize("NFKD", s.lower().replace("’", "'"))
    return "".join(ch for ch in s if not unicodedata.combining(ch))


# ---- disfluent speech --------------------------------------------------------------
_FILLERS = re.compile(r"(?<![\w'-])(?:u+h+|u+m+|e+u+h+|h+u+m+|m+-?h+m+|m+h+|e+r+m+|hmm+|tsk)"
                      r"(?![\w'-])[\s,.…]*", re.I)
_FRAGMENT = re.compile(r"(?<![\w'])([^\W\d]{1,4})-(?=\s|$)")  # "che-", "th-" (not "F-8", "là-bas")
# real doubled words: never collapsed
_KEEP_DOUBLE = {"vous", "nous", "taru", "tutu", "bye", "very", "so", "no", "non", "oui", "yes"}
_TOKEN = re.compile(r"\S+")


def _key(tok: str) -> str:
    return re.sub(r"[^\w']", "", fold(tok))


def _fragments(s: str) -> str:
    """"Ru- Lude" (two capitalised parts) -> "Ru-Lude"; a 1-2 letter fragment ("th-") is
    dropped; a longer one ("che-") only when a word of the next three starts with it."""
    toks = s.split(" ")
    out: list[str] = []
    for i, tok in enumerate(toks):
        m = _FRAGMENT.fullmatch(tok)
        if not m:
            out.append(tok)
            continue
        frag = m.group(1)
        nxt = [x for x in toks[i + 1:i + 4] if x]
        if frag[0].isupper() and nxt and nxt[0][:1].isupper():
            toks[i + 1] = f"{frag}-{toks[i + 1]}"
            continue
        if len(frag) <= 2 or any(fold(x).startswith(fold(frag)) for x in nxt):
            continue
        out.append(tok)
    return " ".join(out)


def clean_disfluency(text: str) -> str:
    """One copy of each immediately repeated word run (1 to 6 words), fragments and
    fillers dropped. Punctuation is kept on the words that stay."""
    s = _FILLERS.sub(" ", text)
    s = _fragments(s)
    s = re.sub(r"\s+([,.…])", r"\1", s)  # " ?" stays: French typography
    toks = _TOKEN.findall(s)
    keys = [_key(t) for t in toks]
    changed = True
    while changed:
        changed = False
        for n in range(6, 0, -1):
            i = 0
            while i + 2 * n <= len(toks):
                a, b = keys[i:i + n], keys[i + n:i + 2 * n]
                if all(a) and a == b and not (n == 1 and (a[0] in _KEEP_DOUBLE
                                                          or a[0].isdigit())):
                    # keep the second copy (it carries the final punctuation, if any)
                    del toks[i:i + n]
                    del keys[i:i + n]
                    changed = True
                else:
                    i += 1
    out = " ".join(toks)
    out = re.sub(r"\s+([,.…])", r"\1", out)
    out = re.sub(r"([,.?!])[,.]+", r"\1", out)
    out = re.sub(r"^[\s,.…]+", "", out)
    if re.search(r"\b(?:to|from|in|route|travel|lore|lorewise|about)\b", out, re.I):
        out = re.sub(r"\b(?:sandoria|san dryad)\b", "San d'Oria", out, flags=re.I)
        out = re.sub(r"\bjuno\b", "Jeuno", out, flags=re.I)
    return out.strip() or text.strip()


# ---- follow-up detection -------------------------------------------------------------
_RESET = re.compile(r"^\s*(?:new question|another question|new topic|change of subject|"
                    r"autre question|nouvelle question|nouveau sujet|changeons de sujet)\b[\s,.:!?]*",
                    re.I)

# Strong elliptic cues: the question only makes sense about what was just said.
_KINDS: list[tuple[str, re.Pattern]] = [
    ("coords", re.compile(
        r"\b(?:coordinates?|coords?|coordonn\w*|where exactly|ou exactement|exact (?:spot|location|"
        r"position|place|cell)|which cell|quelle case|on the map|sur la carte|position exacte|"
        r"endroit exact)\b")),
    ("level", re.compile(r"\b(?:which level|what level (?:is it|is that|are they|is this|do i "
                         r"need)|(?:c'est|c est|il est|ils sont) (?:de |pour )?quel niveau|"
                         r"quel niveau (?:pour|faut|il faut|c'est)|quel lvl)\b")),
    ("who_drops", re.compile(r"\b(?:who drops (?:it|them|that|those)|what drops (?:it|them|that)|"
                             r"qui (?:le|la|les|l') ?(?:drop\w*|lache\w*))\b")),
    ("more", re.compile(r"\b(?:more details?|tell me more|the rest|go on|continue|"
                        r"plus de details?|la suite|et apres|dis[- ]m'en plus|"
                        r"en savoir plus)\b")),
    ("where", re.compile(r"\b(?:where is it|where's it|where is that|where are they|where are "
                         r"those|where (?:can|do) i (?:find|get|buy) (?:it|them)|"
                         r"(?:et )?c'est ou|ou (?:est|sont|se trouve|se trouvent)[- ]"
                         r"(?:il|elle|ils|elles|ca)|ou (?:le|la|les|l') ?(?:trouver|pecher|"
                         r"acheter))\b")),
]
# A price cue counts only as the whole question, after an opening like "and" / "can you
# check", with nothing but filler after it: "and the price?", "combien ?", "the price of it?".
# "How much for a stack of fire crystals?" or "Combien ça coûte de monter en pêche ?" are not.
_PRICE_LEAD = (r"^\s*(?:(?:and|et|so|alors|ok|okay|also|aussi|but|mais)\s*,?\s+)*"
               r"(?:(?:can|could) you (?:check|give me|tell me|look up)\s+|what(?:'s| is| are)\s+|"
               r"tell me\s+|give me\s+|check\s+|(?:tu peux|vous pouvez|peux-tu|pouvez-vous) "
               r"(?:me donner |verifier |regarder |me dire )?|c'est quoi\s+|quel est\s+|donne-moi\s+|"
               r"dis-moi\s+)?")
_PRICE_CUE = (r"(?:how much(?: (?:is it|are they|is that|are those|does it cost|do they cost|does "
              r"that cost|for (?:it|them|one|two|a stack|\d+)))?|(?:the |its |their )?prices?"
              r"(?: of (?:it|them|that|those))?|what does it cost|combien(?: (?:ca|ce|il|elle|ils|"
              r"elles) (?:coute|coutent|vaut|valent))?|(?:ca|il|elle) (?:coute|vaut) combien|"
              r"(?:le |son |leur )?prix(?: (?:de ca|du coup))?|combien pour (?:un|une|deux|\d+))")
_PRICE_TAIL = (r"(?:\s*,?\s*(?:then|now|again|exactly|please|right now|today|on the ah|at the ah|"
               r"alors|donc|du coup|stp|svp|s'il (?:te|vous) plait|maintenant|en ce moment|"
               r"aujourd'hui|a l'hv|bro|mec))*\s*[?.!]*\s*$")
_PRICE_ONLY = re.compile(_PRICE_LEAD + _PRICE_CUE + _PRICE_TAIL)
# "and in Bastok?" / "et à Bastok ?": same thing, another zone
_ZONE_SWITCH = re.compile(r"^\s*(?:and|et|what about|and what about|et pour|how about)\s+"
                          r"(?:in|at|around|near|a|au|aux|en|dans|vers|pour)\s+(?P<z>[^?!.]+?)"
                          r"\s*[?.!]*\s*$")
# "what about Cheval Salmon?" / "et pour Bastok ?": the previous question, about another
# entity (or zone); the caller requires a named entity or zone
_SWAP = re.compile(r"^\s*(?:(?:and|et|ok|okay|alors)\s*,?\s+)?(?:what about|how about|and for|"
                   r"et pour|et pour le|et pour la|et les?|et la|et l')\s+(?P<x>[^?!.]+?)"
                   r"\s*[?.!]*\s*$")
SHORT_FOLLOWUP_WORDS = 4  # a pronoun question this short, with no name in it, is a follow-up
_PRONOUN_EN = re.compile(r"\b(?:it|its|them|they|that|this one|that one|those|these|the same|"
                         r"there(?! is| are| a | an )|he|she|him|her)\b")
_PRONOUN_FR = re.compile(
    # a clitic pronoun before a verb ("on la peche ou", "je l'achete"), not an article
    # before a noun ("ai-je le niveau")
    r"(?:(?<!-)\b(?:je|j'|tu|on|il|elle|nous|vous|ils|elles|qu'on|que je|ne|n')\s*"
    r"(?:(?:le|la|les|y|en|lui)\s+|l')\w*(?:e|es|ent|er|ez|ons|ais|ait|is|it|ut|ds|t|p|op|rm)"
    r"\b|-(?:le|la|les|y|en)\b|\b(?:ca|cela|celui-la|celle-la|"
    r"ceux-la|la-bas|il y en a|y en a|le meme|la meme|les memes)\b)")
_AND_START = re.compile(r"^\s*(?:and|et|what about|and what about)\b", re.I)


def stop_speech(question: str) -> bool:
    return bool(re.fullmatch(r"(?:please,? )?(?:stop talking|stop speaking|be quiet|shut up)"
                             r"(?:,? please)?", fold(question).strip(" .!?")))


def is_reset(question: str) -> bool:
    return bool(_RESET.match(fold(question)))


def strip_reset(question: str) -> str:
    q = question.replace("’", "'")
    m = _RESET.match(fold(q))
    return q[m.end():].strip() if m else q.strip()


def followup_kind(question: str) -> str | None:
    """The kind of follow-up ("coords", "price", "level", "who_drops", "more", "where",
    "zone", "generic"), or None. A strong elliptic cue anywhere ("give me the coordinates",
    "c'est quel niveau", "la suite"); a price cue only as the whole question ("and the
    price?", "combien ?"); "and in Bastok?" (zone: same entity, another zone; the caller
    requires a zone and no entity); or a short question (<= 4 words) with a pronoun
    ("is it hard?", "je le trouve où ?"). The caller still requires that the question names
    no entity and no zone. Pure text, well under 1 ms."""
    q = fold(question)
    if re.fullmatch(r"(?:and )?how (?:do|can|would) i (?:unlock|obtain|get|acquire) (?:it|that|this|one)"
                    r"(?: on horizon(?:xi)?)?[ .?!]*", q):
        return "generic"
    if _PRICE_ONLY.match(q):
        return "price"
    for kind, rx in _KINDS:
        if rx.search(q):
            return kind
    if _ZONE_SWITCH.match(q) and len(q.split()) <= 7:
        return "zone"
    if _SWAP.match(q) and len(q.split()) <= 7:
        return "swap"
    words = re.findall(r"[\w'-]+", q)
    if len(words) <= SHORT_FOLLOWUP_WORDS and (_PRONOUN_EN.search(q) or _PRONOUN_FR.search(q)):
        return "generic"
    return None


def switched_zone(question: str) -> str | None:
    """"and in Bastok?" -> "bastok" (folded raw words; the caller maps them to a title)."""
    m = _ZONE_SWITCH.match(fold(question))
    return m.group("z").strip() if m else None


def starts_with_and(question: str) -> bool:
    return bool(_AND_START.match(fold(question)))


_SRC_GENERAL = re.compile(
    r"(?:bg-?wiki|ffxiclopedia|general wiki|wiki general|outside (?:of )?horizon|"
    r"base game|retail|original (?:ffxi )?wiki|que dit le wiki|wiki generaliste|"
    r"hors (?:de )?horizon|jeu de base|wiki d'origine)")
_SRC_ERA = re.compile(r"(?:75[- ]?era|era 75|ere 75|seventy[- ]five era|level[- ]?75 era|"
                      r"epoque 75|ere du 75|75 cap)")


def source_request(question: str) -> str | None:
    """"general" (base-game wikis only) / "era75" (is the last answer 75-era evidence?)."""
    q = fold(question)
    if _SRC_ERA.search(q):
        return "era75"
    if _SRC_GENERAL.search(q):
        return "general"
    return None


# words of follow-up questions that must never count as a named entity
_FOLLOWUP_WORDS = {
    "coordinates", "coordinate", "coords", "coordonnees", "coordonnee", "price", "prix",
    "level", "niveau", "map", "carte", "details", "detail", "rest", "suite", "exactly",
    "exactement", "wiki", "bg-wiki", "bgwiki", "era", "ere", "horizon", "general", "same",
    "grid", "cell", "case", "position", "spot", "drops", "drop", "show", "more",
}


def named_titles(question: str, index) -> list[str]:
    """Page titles the question names (index title matcher; fuzzy for misheard names).
    A single common word only counts when it is a long word (>= 5 letters)."""
    if index is None:
        return []
    hits_fn = getattr(index, "_title_hits", None)
    if hits_fn is None:
        return []
    try:
        hits = hits_fn(question)
    except Exception:  # noqa: BLE001
        return []
    out = []
    for title, sure in hits.items():
        t = fold(title)
        if t in _FOLLOWUP_WORDS or (not sure and len(t) < 5):
            continue
        out.append(title)
    return out


_ZONE_PREP = r"(?:in|at|near|from|a|au|aux|dans|en|vers)"
_EN_ARTICLE_A = re.compile(r"(?<![\w'])a(?=\s)")  # English "a" (not "à") before folding


def split_entity_zone(question: str, titles: list[str]) -> tuple[str | None, str | None]:
    """(entity, zone) among the named titles: a title right after in/à/dans/en is a zone
    (the English article "a" is not "à": "the price of a Fly Lure")."""
    q = fold(_EN_ARTICLE_A.sub("an", question.lower().replace("’", "'")))
    zone = entity = None
    for t in sorted(titles, key=len, reverse=True):
        first = re.escape(fold(t).split()[0])
        if re.search(rf"\b{_ZONE_PREP}\s+(?:the\s+|la\s+|le\s+|l')?{first}", q):
            zone = zone or t
        else:
            entity = entity or t
    return entity, zone


# ---- player facts ----------------------------------------------------------------------
CRAFT_WORDS = {
    "fishing": "Fishing", "peche": "Fishing",
    "woodworking": "Woodworking", "menuiserie": "Woodworking", "ebenisterie": "Woodworking",
    "smithing": "Smithing", "forge": "Smithing", "ferronnerie": "Smithing",
    "goldsmithing": "Goldsmithing", "orfevrerie": "Goldsmithing",
    "clothcraft": "Clothcraft", "couture": "Clothcraft",
    "leathercraft": "Leathercraft", "tannerie": "Leathercraft",
    "bonecraft": "Bonecraft", "alchemy": "Alchemy", "alchimie": "Alchemy",
    "cooking": "Cooking", "cuisine": "Cooking",
}
_NUM_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
    "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
    "seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100,
    "deux": 2, "trois": 3, "quatre": 4, "cinq": 5, "sept": 7,
    "huit": 8, "neuf": 9, "dix": 10, "onze": 11, "douze": 12, "treize": 13, "quatorze": 14,
    "quinze": 15, "seize": 16, "vingt": 20, "trente": 30, "quarante": 40, "cinquante": 50,
    "soixante": 60, "cent": 100, "couple": 2, "pair": 2, "dozen": 12, "douzaine": 12,
}
_NUM = r"(\d{1,3}|" + "|".join(sorted(_NUM_WORDS, key=len, reverse=True)) + r")"
_CRAFT = r"(" + "|".join(sorted(CRAFT_WORDS, key=len, reverse=True)) + r")"
# Craft levels: first-person DECLARATIVE statements only (never questions, hypotheticals
# or "I have 2 fishing rods"); persisted to player_notes.json, so the bar is high.
_LV = r"(?:\s+(?:skill|level|lvl|niveau))?"
_CRAFT_RES = [
    re.compile(r"^(?:change|set|update) my " + _CRAFT + r" level to (?:level )?" + _NUM + r"$"),
    re.compile(r"^my " + _CRAFT + r" (?:craft level is at|level is craft|level got to) level " + _NUM + r"$"),
    # "my fishing is 30", "my fishing skill is at 30", "my fishing level's 30"
    re.compile(r"\bmy " + _CRAFT + _LV + r"(?:\s+is|'s|\s*=|\s*:)(?:\s+at)?(?:\s+level)?\s+"
               + _NUM + r"\b"),
    # "I'm at fishing 30", "I'm fishing level 10", "I'm level cooking zero"
    re.compile(r"\b(?:i'?m|i am|im)(?:\s+at)?(?:\s+level)?\s+" + _CRAFT + _LV + r"\s+" + _NUM
               + r"\b"),
    # "I'm 30 in fishing", "I'm level 30 at fishing"
    re.compile(r"\b(?:i'?m|i am|im)(?:\s+at)?(?:\s+level)?\s+" + _NUM + r"\s+(?:in|at)\s+"
               + _CRAFT + r"\b"),
    # "j'ai 30 en peche", "je suis 30 en peche", "je suis niveau 30 en peche"
    re.compile(r"\b(?:j'ai|je suis|j'suis|chui)(?:\s+(?:a|au|niveau))*\s+" + _NUM + r"\s+en\s+"
               + _CRAFT + r"\b"),
    # "mon niveau de peche est 30", "mon niveau en cuisine est de 12"
    re.compile(r"\bmon (?:niveau|skill) (?:de|d'|en) ?" + _CRAFT + r" est (?:de |a |au niveau )?"
               + _NUM + r"\b"),
    # "ma peche est a 12", "ma cuisine est niveau 3"
    re.compile(r"\bma " + _CRAFT + r" est (?:a |de |au niveau |niveau )?" + _NUM + r"\b"),
]
_HYPOTHETICAL = re.compile(r"\b(?:if|when|once|whenever|until|unless|would|could|should|si|"
                           r"quand|lorsque|une fois|jusqu'a|serais|serait|aurais|aurait|"
                           r"pretend\w*|imagine|imagining|suppose|supposing|let'?s say|say|"
                           r"supposons|imaginons|imagine|disons|fais comme si|faisons comme si|"
                           r"admettons)\b")
# a joke or a guess is not a fact to keep
_UNSURE = re.compile(r"\b(?:lol|jk|mdr|apparently|je crois|j'crois|maybe|probably|i think|"
                     r"peut-etre|je pense|or so|ou plus|ou moins)\b|\b\d+\s+(?:or|ou)\s+\d+\b")
_SENTENCE = re.compile(r"[^.?!;\n]+[.?!;\n]*")


def declarative_sentences(text: str) -> list[str]:
    """Folded sentences that are plain statements: no "?", no interrogative word, no
    hypothetical ("if / when / si / quand")."""
    out = []
    for m in _SENTENCE.finditer(fold(text)):
        sent = m.group(0)
        if "?" in sent or _QUESTION_WORDS.search(sent) or _HYPOTHETICAL.search(sent):
            continue
        out.append(sent.strip(" .!;\n"))
    return out


_LOC_RE = re.compile(r"\b(?:i'?m|i am|je suis|j'suis|chui|we'?re)\s+(?:currently\s+|now\s+|"
                     r"actuellement\s+|en ce moment\s+|still\s+|encore\s+)?(?:in|at|à|a|au|aux|"
                     r"dans|en)\s+(?P<z>[^,.;!?\n\r]+)", re.I)
_LOC_STOP = re.compile(r"\s+(?:and|et|with|avec|but|mais|like|so|donc|right now|now|"
                       r"maintenant|currently|actuellement|fishing|level|niveau|at|à)\b.*$", re.I)
_LOWER_PLACES = {"jeuno", "bastok", "windurst", "selbina", "mhaura", "norg", "rabao", "kazham",
                 "san d'oria", "sandy", "lower jeuno", "upper jeuno", "port jeuno",
                 "ru'lude gardens", "windurst waters", "bastok markets", "bastok mines"}
_LACK_RE = re.compile(
    r"\b(?:i (?:don'?t|do not|dont) (?:have|own|got) (?:any |a |an |the )?|"
    r"i have no |i've got no |i got no |"
    r"(?:je n'ai|j'ai) pas (?:de |d'|du |la |le |les )?|je n'ai aucun\w* )"
    r"(?P<x>[^,.;!?\n\r]+)", re.I)
_LACK_STOP = re.compile(r"\s+(?:like|so|how|and|but|yet|et|mais|donc|comment|alors|combien|"
                        r"bro|man|mec)\b.*$", re.I)
_LACK_NOT_ITEMS = re.compile(r"(?i)^(?:a lot|lot|lots|much|enough|money|gil|time|beaucoup|argent|temps|"
                             r"any idea|idea|clue|the exact|exact|un|une)\b")
_LOW_BUDGET = re.compile(r"(?:(?:don'?t|do not) have (?:a lot of|much|enough|any) (?:money|gil)|"
                         r"low on (?:money|gil)|\bbroke\b|tight budget|not (?:a lot of|much) "
                         r"(?:money|gil)|(?:pas|peu) (?:beaucoup )?d'(?:argent|gil)|fauche)", re.I)
_WALLET = re.compile(r"(?P<verb>i have|i've got|j'ai|set my gil to|mon solde est de|"
                     r"can i afford|can i pay|(?:est-ce que )?je peux payer|puis-je payer) "
                     r"(?P<number>.+?) (?:gils?|guildes?|(?P<misheard>kill))(?:,? bro)?")
_PURCHASE = re.compile(
    r"(?:i had (?P<start>.+?) gil,? (?:but |and )?(?:then )?)?"
    r"i (?:just )?(?:spent |paid |bought [\w' +\-]{1,60}? for )"
    r"(?P<approx>like |about |around |roughly )?(?P<price>.+?)(?P<unit> gil)?")


def _money(text: str) -> int | None:
    digits = re.fullmatch(r"(\d{1,16}|\d{1,3}(?:[ ,]\d{3}){1,4})\s*([km]?)", text)
    if digits:
        return int(re.sub("[ ,]", "", digits[1])) * {"": 1, "k": 1000, "m": 1000000}[digits[2]]
    if not re.fullmatch(r"[a-z]+(?:[ -][a-z]+)*", text):
        return None
    words = text.replace("-", " ").split()
    if not words or len(words) > 18:
        return None
    if words == ["zero"]:
        return 0
    # Accept only complete number groups. Never merge unrelated numbers into a balance.
    total, group, last_scale = 0, 0, 10**9
    for i, word in enumerate(words):
        if word == "and" and 0 < i < len(words) - 1 and words[i - 1] in ("hundred", "thousand", "million"):
            continue
        if word in ("million", "thousand"):
            scale = 1000000 if word == "million" else 1000
            if not group or scale >= last_scale:
                return None
            total, group, last_scale = total + group * scale, 0, scale
        elif word == "hundred" and 1 <= group <= 9:
            group *= 100
        else:
            n = _NUM_WORDS.get(word)
            if word == "a" and i + 1 < len(words) and words[i + 1] in ("hundred", "thousand", "million"):
                n = 1
            if not n or n >= 100 or word in ("pair", "couple", "dozen", "douzaine"):
                return None
            tail = group % 100
            if tail and not (tail >= 20 and tail % 10 == 0 and n < 10):
                return None
            group += n
    return total + group


def wallet_amount(question: str, recent_gil: bool = False) -> tuple[str, int] | None:
    """Only an unambiguous standalone declaration can overwrite the saved balance."""
    q = " ".join(fold(question).split()).strip(" .!")
    q = re.sub(r"^(?:(?:ok(?:ay)?|hey|jarvis)[, ]+)+", "", q)
    q = re.sub(r",? (?:do the math|update my balance|please)$", "", q)
    m = _WALLET.fullmatch(q.rstrip("?").strip())
    if not m:
        buy = _PURCHASE.fullmatch(q)
        if not buy or not (buy["unit"] or recent_gil or buy["start"]):
            return None
        price = _money(buy["price"])
        if price is None:
            return None
        if buy["start"]:
            start = _money(buy["start"])
            if start is None or buy["approx"] or price > start:
                return None
            return "save", start - price
        return ("estimate" if buy["approx"] or not buy["unit"] else "spend"), price
    cost = m["verb"].startswith(("can ", "est-ce", "je peux", "puis-je"))
    if not cost and q.endswith("?"):
        return None
    n = _money(m["number"])
    if n is None:
        return None
    if m["misheard"]:
        return ("clarify", n) if recent_gil else None
    return ("cost" if cost else "save", n)


_GIL_RE = re.compile(r"\b(?:i have|i've got|i got|j'ai)\s+(?:about\s+|environ\s+)?"
                     r"(\d[\d,. ]*)\s*(k|m)?\s*gil\b", re.I)
_GOAL_RE = re.compile(r"\b(?:i (?:want|wanna|would like|'d like) to (?:get (?:in)?to |level |"
                      r"start |do |skill up |learn )?|i want |je (?:veux|voudrais) (?:monter |"
                      r"faire |commencer |me mettre a |apprendre )?(?:la |le )?)" + _CRAFT + r"\b")


MAX_FACT_CHARS = 40
MAX_FACT_ITEMS = 5
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029]+")
_INJECTION = re.compile(r"sources\s*:|system|ignore|instruction|disregard|forget|obey|"
                        r"<\||\|>|```|\brules?\b|regles?|oubliez|ignorez", re.I)


def sanitize_fact(x: str | None) -> str | None:
    """Player words that will reach the prompt: one line, no control characters, at most
    40 characters, and nothing that reads like an instruction to the model."""
    if not x:
        return None
    x = _clean_text(x)
    x = re.sub(r"\s+", " ", _CONTROL.sub(" ", x)).strip(" \"'`[]{}<>")
    if not x or _INJECTION.search(x):
        return None
    return x[:MAX_FACT_CHARS].rstrip()


def _num(s: str) -> int | None:
    s = s.lower()
    if s.isdigit():
        return int(s)
    return _NUM_WORDS.get(s)


@dataclass
class PlayerFacts:
    crafts: dict = field(default_factory=dict)
    location: str | None = None
    lacks: list = field(default_factory=list)
    gil: int | None = None
    low_budget: bool = False
    goals: list = field(default_factory=list)

    def empty(self) -> bool:
        return not (self.crafts or self.location or self.lacks or self.gil is not None
                    or self.low_budget or self.goals)


_CLAUSE = re.compile(r"[^,.;!?\n\r\u2028\u2029]+[?]?")
_CITIES = ("Jeuno", "Lower Jeuno", "Upper Jeuno", "Port Jeuno", "Ru'Lude Gardens", "Bastok",
           "Bastok Markets", "Bastok Mines", "Port Bastok", "Metalworks", "Windurst",
           "Windurst Waters", "Windurst Walls", "Windurst Woods", "Port Windurst", "San d'Oria",
           "Northern San d'Oria", "Southern San d'Oria", "Port San d'Oria", "Selbina", "Mhaura",
           "Norg", "Rabao", "Kazham", "Tavnazian Safehold", "Aht Urhgan Whitegate")
_CITY_ALIASES = {"sandy": "San d'Oria", "san doria": "San d'Oria", "whitegate": "Aht Urhgan Whitegate"}


def _clean_text(x: str) -> str:
    """NFKC (full-width letters become plain ones) and no format characters (zero-width,
    bidi controls)."""
    x = unicodedata.normalize("NFKC", x)
    return "".join(ch for ch in x if unicodedata.category(ch) != "Cf")


def known_place(z: str, place=None) -> str | None:
    """The canonical zone / city title for `z`, or None. `place` (from the answerer) maps a
    name to an index zone title (cutoff 85); the main cities are always known. Nothing else
    is ever stored as a location: free text never reaches the prompt."""
    z = re.sub(r"\s+", " ", _CONTROL.sub(" ", _clean_text(z))).strip(" \"'`")
    if not z or len(z) > MAX_FACT_CHARS:
        return None
    key = fold(z)
    key = _CITY_ALIASES.get(key, key)
    for c in _CITIES:
        if fold(c) == fold(key):
            return c
    if place is not None:
        try:
            t = place(z)
        except Exception:  # noqa: BLE001
            t = None
        if t and sanitize_fact(t) == t:
            return t
    return None


def extract_player_facts(question: str, place=None) -> PlayerFacts:
    """Deterministic: "my fishing is 10", "I'm in Jeuno", "j'ai pas de Fly Lure",
    "I have 5k gil", "I don't have a lot of money", "I want to get to cooking"."""
    raw = question.replace("’", "'")
    q = fold(raw)
    f = PlayerFacts()
    for sent in declarative_sentences(raw):
        if _UNSURE.search(sent):
            continue
        for rx in _CRAFT_RES:
            for m in rx.finditer(sent):
                a, b = m.group(1), m.group(2)
                craft_w, num_w = (a, b) if a in CRAFT_WORDS else (b, a)
                n = _num(num_w)
                if craft_w in CRAFT_WORDS and n is not None and 0 <= n <= 100:
                    f.crafts.setdefault(CRAFT_WORDS[craft_w], n)
    for clause in _CLAUSE.findall(_clean_text(raw)):
        if "?" in clause or _QUESTION_WORDS.search(fold(clause)) or \
                _HYPOTHETICAL.search(fold(clause)) or _UNSURE.search(fold(clause)):
            continue  # "what should I do if I'm in Jeuno?": not where the player is
        m = _LOC_RE.search(clause)
        if not m:
            continue
        z = _LOC_STOP.sub("", m.group("z")).strip(" \"'`")
        if z and len(z.split()) <= 4:
            f.location = known_place(z, place)
        break
    for m in _LACK_RE.finditer(raw):
        x = _LACK_STOP.sub("", m.group("x")).strip()
        x = sanitize_fact(x)
        if x and len(x.split()) <= 4 and not _LACK_NOT_ITEMS.match(x) and \
                len(f.lacks) < MAX_FACT_ITEMS:
            f.lacks.append(x)
    if _LOW_BUDGET.search(raw):
        f.low_budget = True
    m = _GIL_RE.search(raw)
    if m:
        try:
            n = float(m.group(1).replace(",", "").replace(" ", ""))
            f.gil = int(n * {"k": 1000, "m": 1_000_000}.get((m.group(2) or "").lower(), 1))
        except ValueError:
            pass
    for m in _GOAL_RE.finditer(q):
        c = CRAFT_WORDS.get(m.group(1))
        if c and c not in f.goals:
            f.goals.append(c)
    return f


_QUESTION_WORDS = re.compile(
    r"\?|\b(?:what|where|how|which|who|when|why|tell|give|show|find|ou|comment|quel|quelle|"
    r"quels|quelles|qui|combien|est-ce|pourquoi|donne|montre|trouve|dis)\b|"
    r"(?:^|[,.;!]\s*)(?:can|could|should|is|are|do|does|did|will|would|peux|peut|dois|faut)\b")


def is_statement(question: str) -> bool:
    """No question at all: "my fishing is 10." (the player only tells Eleven Companion something)."""
    return not _QUESTION_WORDS.search(fold(question))


# ---- what Eleven Companion said (self-consistency) -------------------------------------------------
_RANGE = r"(\d{1,3}(?:\s*(?:-|–|to|a)\s*\d{1,3})?)"
_CLAIMS = [
    ("cap", re.compile(r"\bcap(?:ped)?\s+(?:is\s+|of\s+|at\s+|around\s+|about\s+|de\s+|"
                       r"est\s+de\s+|est\s+|a\s+|:\s*)*" + _RANGE)),
    ("cap", re.compile(r"\b" + _RANGE + r"\s+cap\b")),
    ("level", re.compile(r"\b(?:level|niveau|lv\.?)\s+" + _RANGE + r"\b")),
    ("price", re.compile(r"\b(\d[\d,]*\d|\d)\s*gil\b")),
]


def _norm_value(v: str) -> str:
    v = fold(v).strip()
    v = re.sub(r"\s*(?:-|–|\bto\b|\ba\b)\s*", "-", v)
    return v.replace(",", "").replace(" ", "")


def extract_claims(text: str) -> list[tuple[str, str, str]]:
    """[(field, normalised value, value as said)] for cap / level / price in `text`."""
    out = []
    t = fold(text)
    for fld, rx in _CLAIMS:
        for m in rx.finditer(t):
            raw = m.group(1).strip()
            out.append((fld, _norm_value(raw), raw))
    seen, uniq = set(), []
    for c in out:
        if c[0] not in seen:  # first value said per field
            seen.add(c[0])
            uniq.append(c)
    return uniq


@dataclass(frozen=True)
class Correction:
    entity: str
    field: str
    value: str  # value as said, the one that stands
    old: str    # value as said, the one that is dropped
    keep_old: bool  # the earlier value came from a better source: it stands


# ---- quantity / register / intent ---------------------------------------------------------
_QTY = re.compile(r"\b" + _NUM + r"\s+(?!gil\b|k\b|level|niveau|lvl|percent)([a-z][\w']+)")
_STACKS = re.compile(r"\b(?:(?:a|one|un|une)\s+stack|" + _NUM + r"\s+stacks?)\b")


def quantity(question: str, item: str | None = None, stack_size: int | None = None) -> int | None:
    """The number of items asked for ("99 fly lure", "two lures", "2 stacks of ..."), or
    None. A stack counts only when its size is known (item facts or "stackable: N")."""
    q = fold(question)
    m = _STACKS.search(q)
    if m:
        n = _num(m.group(1)) if m.group(1) else 1
        return n * stack_size if (n and stack_size and stack_size > 1) else None
    item_words = [w for w in fold(item or "").split() if len(w) >= 3]
    for m in _QTY.finditer(q):
        n = _num(m.group(1))
        word = m.group(2)
        if n is None or n < 2:
            continue
        if item_words and not any(word[:4] == w[:4] for w in item_words):
            continue
        return n
    return None


_PRACTICAL = re.compile(
    r"\b(?:how (?:do|can|should|would) i|how to|fastest|quickest|best way|best route|"
    r"where (?:can|should|do) i|what (?:should|do) i need|milestones?|route for|"
    r"comment (?:je|on|faire|puis-je)|le plus rapide|meilleur moyen|ou (?:je peux|puis-je|"
    r"est-ce que je peux|on peut)|par ou)\b")


def practical(question: str) -> bool:
    """"how do I / fastest way / where can I": place, setup, cap, then the tip (up to 5
    spoken sentences instead of 3)."""
    return bool(_PRACTICAL.search(fold(question)))


# ---- state ----------------------------------------------------------------------------------
@dataclass
class TurnRecord:
    question: str
    lang: str
    route: str
    entity: str | None = None
    zone: str | None = None
    cells: list = field(default_factory=list)
    spoken: str = ""
    passage_ids: list = field(default_factory=list)  # source urls
    ranks: list = field(default_factory=list)        # rank of each source (1 Horizon, 2 base)
    passages: list = field(default_factory=list)     # kept for "la suite" (in memory only)
    qty: int | None = None                           # price turns: the quantity budgeted
    fishing_cap: int | None = None                   # guide step in focus, never a player level
    mode: str = ""                                   # wiki answer mode ("lore": "la suite")
    gear_slot: str = ""                              # last inspected slot or full loadout
    gear_job: str = ""                               # explicit comparison job, not an equipped job
    gear_goal: str = ""
    guide_level: int | None = None  # optional hypothetical WHM level, never saved to the sheet
    targets: tuple[str, ...] = ()                    # selected atlas landmark or named spawns


@dataclass
class _Given:
    value: str
    said: str
    tier: int  # lower is better (jarvis.consistency.precedence_key)


PENDING_S = 30.0  # a question Eleven Companion asked waits this long for its answer
_YES = {"oui", "ouais", "ouai", "yes", "yeah", "yep", "ok", "okay", "vas-y", "vas y", "go", "go ahead",
        "d'accord", "dac", "sure", "please", "volontiers", "bien sur", "carrement", "allez", "cherche",
        "do it", "oui oui", "stp", "s'il te plait", "s'il vous plait"}
_NO = {"non", "nan", "no", "nope", "pas la peine", "laisse tomber", "laisse", "tant pis", "never mind",
       "nevermind", "no thanks", "c'est bon", "annule", "cancel", "stop"}


def yes_no(text: str) -> bool | None:
    """A short spoken yes / no (1 to 4 words), else None: "oui mais où est X" is a question."""
    words = re.findall(r"[a-z'-]+", fold(text))
    if not words or len(words) > 4:
        return None
    phrase = " ".join(words)
    if set(words) <= {"merci", "thanks", "thank", "you", "please", "beaucoup"}:
        return None  # "merci" alone: thanks, not an answer

    def only(vocab):
        i = 0
        while i < len(words):
            for n in (3, 2, 1):
                if " ".join(words[i:i + n]) in vocab:
                    i += n
                    break
            else:
                return False
        return True
    if words[0] in {"non", "nan", "no", "nope"} or phrase in _NO:
        return False if only(_NO | {"merci", "thanks", "thank", "you"}) or phrase in _NO else None
    if only(_YES | {"please", "merci", "thanks"}):
        return True
    if only(_NO | {"merci", "thanks", "thank", "you"}):
        return False
    return None


_SOLO = re.compile(r"\b(solo|seul|seule|alone|by myself|on my own)\b")
_GROUP = re.compile(r"\b(groupe|group|party|pt|en equipe|with friends|avec des amis|a plusieurs)\b")


def style_answer(text: str) -> str | None:
    """"solo" / "group" from a short answer to "solo or group?", else None."""
    t = fold(text)
    if len(re.findall(r"[a-z'-]+", t)) > 6:
        return None
    solo, group = bool(_SOLO.search(t)), bool(_GROUP.search(t))
    return "solo" if solo and not group else "group" if group and not solo else None


@dataclass
class Pending:
    """A question Eleven Companion asked: "web" (search the forums?) or "pref" (a play preference)."""
    kind: str
    query: str
    key: str = ""
    choices: tuple = ()
    data: dict = field(default_factory=dict)
    at: float = 0.0


class ConversationState:
    """The last MAX_TURNS turns and what the player said about themselves. Thread-safe.

    Expires after TTL_S without a question; ``reset()`` on "new question" / "nouveau sujet",
    on Pause too. Expiry and reset clear the turns, the values already said and the
    session facts (location, missing items, budget, goals). Craft levels stated in a plain
    statement are persisted to PlayerNotes (``notes``) and survive; the PlayerNotes values
    (Settings) win over session values."""

    def __init__(self, notes=None, clock: Callable[[], float] = time.monotonic,
                 ttl_s: float = TTL_S):
        self.notes, self.clock, self.ttl_s = notes, clock, ttl_s
        self._lock = threading.RLock()
        self._turns: deque[TurnRecord] = deque(maxlen=MAX_TURNS)
        self._last_q: float | None = None
        self._given: dict[tuple[str, str], _Given] = {}
        self.facts = PlayerFacts()
        self._pending: Pending | None = None

    # a question Eleven Companion asked ---------------------------------------------------------------
    def ask(self, p: Pending) -> None:
        with self._lock:
            p.at = self.clock()
            self._pending = p

    def pending(self) -> Pending | None:
        """The open question, or None (none, or older than PENDING_S)."""
        with self._lock:
            p = self._pending
            if p is not None and self.clock() - p.at > PENDING_S:
                self._pending = p = None
            return p

    def clear_pending(self) -> None:
        with self._lock:
            self._pending = None

    # lifecycle ---------------------------------------------------------------------------
    def begin(self) -> None:
        """A question arrives: expire the state if the last one is older than TTL."""
        now = self.clock()
        with self._lock:
            if self._last_q is not None and now - self._last_q > self.ttl_s:
                self._clear_locked()
            self._last_q = now

    def _clear_locked(self) -> None:
        self._pending = None
        crafts = dict(self.facts.crafts)
        self._turns.clear()
        self._given.clear()
        self.facts = PlayerFacts(crafts=crafts)

    def reset(self, full: bool = False) -> None:
        """full (Pause): the session craft copy too (persisted values stay in the notes)."""
        with self._lock:
            self._clear_locked()
            if full:
                self.facts = PlayerFacts()
                self._last_q = None

    def record(self, turn: TurnRecord) -> None:
        with self._lock:
            self._turns.append(turn)

    def last(self) -> TurnRecord | None:
        """The last recorded turn, if it had an entity: a turn about nothing in particular
        ("how do I make gil?") ends the inherited context."""
        with self._lock:
            if self._turns and self._turns[-1].entity:
                return self._turns[-1]
            return None

    def turns(self) -> list[TurnRecord]:
        with self._lock:
            return list(self._turns)

    # player facts ----------------------------------------------------------------------------
    def add_facts(self, f: PlayerFacts) -> None:
        with self._lock:
            self.facts.crafts.update(f.crafts)
            if f.location and sanitize_fact(f.location) == f.location:
                self.facts.location = f.location  # a canonical place title (known_place)
            for x in map(sanitize_fact, f.lacks):
                if x and x.lower() not in (y.lower() for y in self.facts.lacks):
                    self.facts.lacks.append(x)
            del self.facts.lacks[:-MAX_FACT_ITEMS]
            if f.gil is not None:
                self.facts.gil = f.gil
            self.facts.low_budget = self.facts.low_budget or f.low_budget
            for g in f.goals:
                if g not in self.facts.goals:
                    self.facts.goals.append(g)
            del self.facts.goals[:-MAX_FACT_ITEMS]
        if self.notes is not None:
            for craft, lv in f.crafts.items():
                try:
                    self.notes.set_craft(craft, lv)
                except Exception:  # noqa: BLE001
                    pass

    def crafts(self) -> dict:
        with self._lock:
            out: dict = dict(self.facts.crafts)
        if self.notes is not None:  # Settings / persisted values win
            try:
                # The UI can also delete a value. Never resurrect it from an old turn.
                return self.notes.get_crafts()
            except Exception:  # noqa: BLE001
                pass
        return out

    def player_lines(self, question: str = "") -> str | None:
        """The line for the "Player context:" block: what the player has said, marked so."""
        crafts = self.crafts()
        if question and not re.search(r"\b(?:craft\w*|synth\w*|recipe\w*|make)\b", fold(question)):
            words = set(re.findall(r"[a-z]+", fold(question)))
            relevant = {CRAFT_WORDS[w] for w in words if w in CRAFT_WORDS}
            if words.intersection({"fish", "catch", "bait", "rod", "lure", "fished"}):
                relevant.add("Fishing")
            crafts = {name: lv for name, lv in crafts.items() if name in relevant}
        with self._lock:
            f = self.facts
            parts = []
            if crafts:
                parts.append("crafts " + ", ".join(f"{c} {lv}" for c, lv in sorted(crafts.items())))
            if f.location:
                parts.append(f"currently in {f.location}")
            if f.lacks:
                parts.append("does not have " + ", ".join(f.lacks))
            if f.gil is not None:
                parts.append(f"has about {f.gil:,} gil")
            elif f.low_budget:
                parts.append("low budget")
            if f.goals:
                parts.append("wants to level " + ", ".join(f.goals))
        if not parts:
            return None
        return "Stated by the player: " + "; ".join(parts) + "."

    # previous turns ---------------------------------------------------------------------------
    def previous_block(self) -> str | None:
        """The last PREVIOUS_TURNS turns (question + short spoken answer), <= ~120 tokens."""
        with self._lock:
            turns = list(self._turns)[-PREVIOUS_TURNS:]
        # Older turns about a different subject should not steer the next pronoun.
        while len(turns) > 1 and turns[0].entity != turns[-1].entity:
            turns.pop(0)
        if not turns:
            return None

        def fmt(ts):
            return "\n".join(f"Q: {t.question.strip()}\nA: {t.spoken.strip()}" for t in ts)

        text = fmt(turns)
        while len(text) > PREVIOUS_MAX_CHARS and len(turns) > 1:
            turns = turns[1:]
            text = fmt(turns)
        if len(text) > PREVIOUS_MAX_CHARS:
            text = text[:PREVIOUS_MAX_CHARS - 1].rstrip() + "…"
        return text

    # self-consistency ---------------------------------------------------------------------------
    def check_claims(self, said: list[tuple[str | None, str]], tier: int,
                     sources: list[str] | None = None) -> list[Correction]:
        """`said`: [(entity, sentence)] of one answer, where entity is the sentence's own
        subject (see ``subject_entity``; pronoun subjects are never passed). A value counts
        only when a source text states it next to the field word (never from the model's
        words alone). Each (entity, field) value is compared with what Eleven Companion said in
        EARLIER turns only. The better source (lower tier) wins; a tie goes to the newer
        answer. Only CHECKED_FIELDS are compared (prices and levels are too ambiguous)."""
        first: dict[tuple[str, str], tuple[str, str, str]] = {}
        for entity, text in said:
            if not entity:
                continue
            for fld, val, raw in extract_claims(text):
                if fld in CHECKED_FIELDS and supported(fld, raw, sources or []):
                    first.setdefault((fold(entity), fld), (entity, val, raw))
        out = []
        with self._lock:
            for key, (entity, val, raw) in first.items():
                old = self._given.get(key)
                if old is None:
                    self._given[key] = _Given(val, raw, tier)
                elif old.value == val:
                    old.tier = min(old.tier, tier)
                elif tier <= old.tier:  # an equal or better source: the new value stands
                    out.append(Correction(entity, key[1], raw, old.said, False))
                    self._given[key] = _Given(val, raw, tier)
                else:  # the earlier value came from a better source: it stands
                    out.append(Correction(entity, key[1], old.said, raw, True))
        return out


_FIELD_WORDS = {"cap": r"cap", "level": r"(?:level|niveau|lv)", "price": r"gil"}


def supported(fld: str, raw: str, sources: list[str]) -> bool:
    """A source text has the value's first number within 40 characters of the field word."""
    nums = re.findall(r"\d+", raw)
    if not nums:
        return False
    word = _FIELD_WORDS.get(fld, fld)
    rx = re.compile(rf"{word}\W[^\n]{{0,40}}?(?<!\d){nums[0]}(?!\d)|(?<!\d){nums[0]}(?!\d)"
                    rf"[^\n]{{0,40}}?\b{word}", re.I)
    return any(rx.search(fold(t)) for t in sources)


_PRONOUN_SUBJECT = re.compile(r"^\s*(?:it|its|it's|they|their|them|this|that|these|those|he|she|"
                              r"his|her|il|elle|ils|elles|leur|leurs|son|sa|ses|ce|cela|ca)\b")
_LEAD_ART = re.compile(r"^\s*(?:the|a|an|le|la|les|l'|un|une|des|du)\s*")


def subject_entity(sentence: str, titles: list[str]) -> str | None:
    """The title the sentence starts with (its subject), or None (pronoun subject, or the
    entity only appears later in the sentence)."""
    s = fold(sentence)
    if _PRONOUN_SUBJECT.match(s):
        return None
    s = _LEAD_ART.sub("", s, count=1)
    for t in sorted(titles, key=len, reverse=True):
        if s.startswith(fold(t)):
            return t
    return None
