"""Wikitext -> plain-text chunks.

Real API URL (verified 2026-12-20): https://horizonffxi.wiki/w/api.php
(NOT /api.php, which answers "No such action"). MediaWiki 1.43.
Page URLs: https://horizonffxi.wiki/<Title_With_Underscores>

Templates found on the HorizonXI wiki:
- Fishing (item pages, section ===Fishing===): {{Fishing | guild NPC = | skill cap =
  | size = | location = <ul><li>[[Zone]]</li>...</ul> | ... }}
- Drops (monster pages): table `{| class="mobs horizon-table table-xl"` with columns
  Zone / Level / Drops / Steal / Spawns / Notes; drop lines are
  `*[[Item]] (up to x2) {{Hxi Drop Rate|asb=150/1000|0|0}}` (rate = n/1000).
  Monster header: {{Infobox Monster | job | family | crystal | weaknesses ...}}.
- NPC: {{NPC|nd | name | race | type | location = {{Location|Zone|C-8}} | notes ...}}
  and merchant tables `{| class="npc-table horizon-table"` with
  {{Location|Zone|Grid}} and {{Merchant|Guild|Fishing|...}}; {{Price|a|b}} for prices.
- Items: {{Item Statistics}}, {{Used In}}, {{rl|Item|Craft|skill}} (recipe links).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import mwparserfromhell as mwp

MAX_CHUNK = 800


@dataclass
class Page:
    title: str
    url: str
    text_wiki: str
    source: str  # "wiki" | "site" | "dump"
    rank: int
    updated: str
    tag: str = ""  # "" (wiki), "mechanics", "lore"


@dataclass
class Chunk:
    page_title: str
    url: str
    section: str
    text: str
    rank: int
    tag: str = ""


_TABLE_ROW = re.compile(r"^\|-+.*$")


def _cells_from_row(row_text: str) -> list[str]:
    return [c.strip() for c in row_text if c.strip()]


# named parameters that never carry an answer (layout, images, maps)
_JUNK_KEYS = {"toc", "image", "image2", "maps", "map", "icon id", "bgm", "monstrosity", "stats-",
              "quote", "dialogue", "spawns", "numspawns", "historicalbackground",
              "historical background", "cutscenes", "fame level", "quest name", "name2"}
# one-line table rows: {{TableMobLine-Regular | Name= ... | Lvl= ... }}
_LINE_TEMPLATES = ("tablemobline", "tablequestline", "tablenpcline", "tablebcnmline")
_KEYED_TEMPLATES = ("fishing", "item statistics", "used in", "npc", "infobox", "quest header",
                    "job infobox", "zone infobox", "synthesis recipe", "mission header",
                    "bcnm", "monster")
_WORD_TEMPLATES = {"rare": "Rare", "exclusive": "Exclusive", "crafted only": "Crafted only",
                   "keyitem": "", "information needed": "", "question": ""}


_ELEMENTS = {"fire", "ice", "wind", "earth", "lightning", "thunder", "water", "light", "dark"}
_KEY_NAMES = {"lvl": "Level"}  # spelled out: the model and the query say "level"


def _named(tpl) -> list[tuple[str, str]]:
    out = []
    for p in tpl.params:
        key = str(p.name).strip()
        key = _KEY_NAMES.get(key.lower(), key)
        if not p.showkey or key.isdigit() or key.lower() in _JUNK_KEYS:
            continue
        val = _strip(str(p.value)).replace("\n", "; ").strip(" ;")
        if val:
            out.append((key, val))
    return out


def _price_range(args: list[str]) -> str:
    """{{Resale Price|min|max}} -> "min to max gil". In the corpus the template takes one
    price, or two numbers that are always close and ordered (401|408, 116|123, 7085|7103:
    a min and a max), or `||max|exact max` (only the maximum known, exact). Never two bare
    numbers side by side: "11 150" reads as "11,150"."""
    nums = [a.strip().replace(",", "") for a in args]
    if len(args) >= 3 and not nums[0] and nums[1].isdigit() and "max" in args[2].lower():
        return f"up to {args[1].strip()} gil (exact maximum)"
    vals = [a for a in nums if a.isdigit()]
    if len(vals) >= 2 and int(vals[1]) >= int(vals[0]):
        return f"{args[0].strip()} to {args[1].strip()} gil" if vals == nums[:2] else (
            f"{vals[0]} to {vals[1]} gil")
    return f"{vals[0]} gil" if vals else ""


def _clean(code: mwp.wikicode.Wikicode) -> str:
    """Strip markup of a wikicode fragment (no tables) to plain text.

    Templates that carry facts are rendered as text: infoboxes / headers as "key: value"
    lines, table-row templates (monsters, quests, NPCs of a zone) as one line each, item
    stats, and Horizon change notes ({{Changes|...}}, {{HorizonChangesBox|...}})."""
    for tpl in list(code.filter_templates(recursive=False)):
        name = str(tpl.name).strip().lower()
        args = [str(p.value).strip() for p in tpl.params if not p.showkey]
        if name == "location":
            rep = " ".join(a for a in args if a)
        elif name == "location tooltip":
            rep = " ".join(str(tpl.get(k).value).strip() for k in ("area", "pos") if tpl.has(k))
        elif name in ("price",):
            rep = "-".join(a for a in args if a)
        elif name == "hxi drop rate":
            asb = str(tpl.get("asb").value).strip() if tpl.has("asb") else ""
            try:
                n, d = asb.split("/")
                rep = f"({float(n) / float(d) * 100:g}%)"
            except (ValueError, ZeroDivisionError):
                rep = ""
        elif name in ("resale price", "guild resale price"):
            rep = _price_range(args)
        elif name == "guild points value":
            rep = " ".join(a for a in args if a)
        elif name in ("merchant", "rl", "effect"):
            rep = " ".join(a for a in args if a)
        elif name in ("stat", "resist"):
            parts = [_strip(a) for a in args if a]
            if parts:
                label = parts[0].capitalize()
                if name == "resist" or parts[0].lower() in _ELEMENTS:
                    label += " resistance"  # elemental stats on gear are resistances
                rep = " " + " ".join([label] + parts[1:]) + " "
            else:
                rep = ""
        elif name in ("changes", "horizonchangesbox"):
            note = " ".join(_strip(a) for a in args if a.strip())
            rep = f" (Horizon change: {note}) " if note and name == "changes" else (
                f"Horizon change: {note}" if note else "")
        elif name in _WORD_TEMPLATES:
            rep = _WORD_TEMPLATES[name]
        elif name == "ah":
            rep = "Sold on the Auction House" + (f" ({' / '.join(a for a in args if a)})" if args else "")
        elif name.startswith(_LINE_TEMPLATES):
            rep = "\n" + "; ".join(f"{k}: {v}" for k, v in _named(tpl)) + "\n"
        elif tpl.params and (name.startswith(_KEYED_TEMPLATES)
                             or sum(1 for p in tpl.params if p.showkey) >= 3):
            rep = "\n" + "\n".join(f"{k}: {v}" for k, v in _named(tpl)) + "\n"
        else:
            rep = ""
        try:
            code.replace(tpl, rep)
        except ValueError:
            pass
    return _finish(str(code))


def _strip(s: str) -> str:
    s = re.sub(r"<br\s*/?>", "; ", s, flags=re.I)
    return _clean(mwp.parse(s))


def _finish(s: str) -> str:
    s = mwp.parse(s).strip_code(normalize=True, collapse=True)
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"\{\{[^{}]*\}\}", "", s)
    s = re.sub(r"[ \t]+", " ", s)
    return re.sub(r"\n\s*\n+", "\n", s).strip()


def _table_to_lines(table: str) -> list[str]:
    lines: list[str] = []
    cur: list[str] = []
    header_pending = False

    def flush():
        if cur:
            cells = [_strip(c) for c in cur]
            cells = [c.replace("\n", "; ") for c in cells if c]
            if cells:
                lines.append(" | ".join(cells))
        cur.clear()

    body = table.strip()
    for raw in body.splitlines():
        line = raw.rstrip()
        if line.startswith("{|") or line.startswith("|}"):
            continue
        if _TABLE_ROW.match(line):
            flush()
            continue
        if line.startswith("|") and not line.startswith("|}"):
            # new cell(s); `||` separates cells on one line
            for part in line[1:].split("||"):
                part = re.sub(r"^[^|\[{]*\|(?!\|)", "", part) if re.match(
                    r"^\s*(align|style|colspan|width|class)\b[^|]*\|", part) else part
                cur.append(part)
        elif line.startswith("!"):
            for part in re.split(r"!!|\|\|", line[1:]):
                part = re.sub(r"^\s*(colspan|width|style)[^|]*\|", "", part)
                cur.append(part)
        elif cur:
            cur[-1] += "\n" + line
    flush()
    return lines


_LAYOUT_TAG = re.compile(r"</?(?:div|span|center|section)\b[^>]*>", re.I)
_MEDIA = re.compile(r"\[\[(?:File|Image):[^\[\]]*(?:\[\[[^\]]*\]\][^\[\]]*)*\]\]", re.I)
_MAGIC = re.compile(r"__[A-Z]+__")


def _prepare(body: str) -> str:
    """Drop layout wrappers (an infobox inside a <div> is otherwise invisible to the
    template pass), images with their captions, and magic words."""
    body = _MEDIA.sub("", body)
    body = _LAYOUT_TAG.sub("\n", body)
    return _MAGIC.sub("", body)


def _body_to_text(body: str) -> str:
    """Convert one section body (no headings) to plain text, tables as pipe lines."""
    body = _prepare(body)
    out: list[str] = []
    pos = 0
    for m in re.finditer(r"^\{\|.*?^\|\}", body, flags=re.S | re.M):
        out.append(_clean(mwp.parse(body[pos:m.start()])))
        out.extend(_table_to_lines(m.group(0)))
        pos = m.end()
    out.append(_clean(mwp.parse(body[pos:])))
    return "\n".join(x for x in out if x.strip())


_HEADING = re.compile(r"^(={2,6})\s*(.+?)\s*\1\s*$", re.M)


def _sections(text: str, title: str) -> list[tuple[str, str]]:
    # Keep heading-looking lines inside tables from splitting: tables rarely have them.
    parts: list[tuple[str, str]] = []
    last = 0
    name = title
    for m in _HEADING.finditer(text):
        parts.append((name, text[last:m.start()]))
        name = _strip(m.group(2)) or title
        last = m.end()
    parts.append((name, text[last:]))
    return parts


def _split_long(text: str, limit: int) -> list[str]:
    if len(text) <= limit:
        return [text]
    pieces, cur = [], ""
    for line in text.split("\n"):
        while len(line) > limit:  # very long single line
            cut = line.rfind(" ", 0, limit)
            cut = cut if cut > 0 else limit
            if cur:
                pieces.append(cur)
                cur = ""
            pieces.append(line[:cut])
            line = line[cut:].lstrip()
        if cur and len(cur) + 1 + len(line) > limit:
            pieces.append(cur)
            cur = line
        else:
            cur = f"{cur}\n{line}" if cur else line
    if cur:
        pieces.append(cur)
    return pieces


MIN_SECTION = 80  # a section with less body text than this is merged into a neighbour


_LVL = re.compile(r"\|\s*Lvl\s*=([^|]*)", re.I)


def _level_range(levels: list[int]) -> str:
    return f"{min(levels)}-{max(levels)}" if min(levels) != max(levels) else str(levels[0])


def monster_levels(wikitext: str) -> str | None:
    """"Monster levels: 40-63 (notorious monsters 50-68)" from a zone's monster tables:
    the answer to "what level is this zone for", which no single row says."""
    if not re.search(r"\{\{\s*Zone Infobox", wikitext, re.I):
        return None  # only zone pages: a guide's spawn table is not the zone's level
    found: dict[str, list[int]] = {"regular": [], "nm": []}
    text = re.sub(r"<!--.*?-->", "", wikitext, flags=re.S)
    for line in text.splitlines():
        m = re.match(r"\s*\{\{\s*TableMobLine-(Regular|NM)\b", line, re.I)
        if not m:
            continue
        lv = _LVL.search(line)
        if lv:
            nums = [int(n) for n in re.findall(r"\d+", re.sub(r"\{\{.*?\}\}", "", lv.group(1)))]
            found["nm" if m.group(1).upper() == "NM" else "regular"] += [n for n in nums if 0 < n < 100]
    if not found["regular"] and not found["nm"]:
        return None
    parts = []
    if found["regular"]:
        parts.append(f"Monster levels: {_level_range(found['regular'])}")
    if found["nm"]:
        nm = f"notorious monsters {_level_range(found['nm'])}"
        parts.append(f"({nm})" if parts else nm.capitalize())
    return " ".join(parts)


def to_chunks(page: Page) -> list[Chunk]:
    """Split a page into chunks of at most MAX_CHUNK characters of body, one section at a
    time. Small sections (an item's "Dropped From" table, a one-line stat block) are merged
    into the previous chunk of the page, or carried into the next one, so they are not lost
    when the index skips tiny chunks."""
    pieces: list[list[str]] = []  # [section, body]
    carry = ""
    for section, body in _sections(page.text_wiki, page.title):
        text = _body_to_text(body).strip()
        if not text:
            continue
        labelled = text if section == page.title else f"{section}:\n{text}"
        if len(text) < MIN_SECTION:
            if pieces and len(pieces[-1][1]) + 1 + len(labelled) <= MAX_CHUNK:
                pieces[-1][1] += "\n" + labelled
            else:
                carry = f"{carry}\n{labelled}" if carry else labelled
            continue
        if carry:
            text = f"{carry}\n{text}"
            carry = ""
        for piece in _split_long(text, MAX_CHUNK):
            pieces.append([section, piece])
    levels = monster_levels(page.text_wiki)
    if levels:  # a zone page: put the level range in its first chunk
        if pieces:
            pieces[0][1] = f"{levels}\n{pieces[0][1]}"
        else:
            carry = f"{levels}\n{carry}" if carry else levels
    if carry:
        if pieces and len(pieces[-1][1]) + 1 + len(carry) <= MAX_CHUNK:
            pieces[-1][1] += "\n" + carry
        else:
            pieces.append([page.title, carry])
    chunks: list[Chunk] = []
    for section, piece in pieces:
        # Prefix the title so the page name is always searchable.
        full = f"{page.title} - {section}\n{piece}" if section != page.title else (
            f"{page.title}\n{piece}")
        chunks.append(Chunk(page.title, page.url, section, full, page.rank, page.tag))
    return chunks
