"""Post-clean pass for rank-2 reference chunks (mechanics, lore).

BG-Wiki tables leave attribute residue (BGCOLOR="#CEE0F2" | ...), and the pages still talk
about content after the 75 era. This pass, applied to the chunks of tagged pages only:
- strips table residue and empty cells, drops a chunk that is mostly residue;
- drops the table rows and the sentences that mention post-75 content (level 99, Adoulin,
  job points, Abyssea, augments, ...); a chunk with too little left is dropped.
"""
from __future__ import annotations

import re
from dataclasses import replace

from jarvis.knowledge.clean import Chunk
from jarvis.logs import get_logger

log = get_logger(__name__)

MIN_BODY = 80
MAX_RESIDUE = 0.4  # share of a chunk made of residue above which it is dropped

_ATTR = re.compile(
    r"""\b(?:bgcolor|align|valign|style|width|height|colspan|rowspan|class|nowrap|scope)"""
    r"""\s*=\s*(?:"[^"]*"|'[^']*'|[^\s|]+)\s*\|?""", re.I)
_POST75 = re.compile(
    r"level\s*99|lv\.?\s*99|\brhapsod(?:y|ies)\b|seekers of adoulin|adoulin|\bjob points?\b"
    r"|\bjps?\b|abyssea|item level|\bi?lvl\b|\baugment(?:s|ed|ation|ing)?\b|master levels?"
    r"|\bunity\b|geas fete|\breives?\b|domain invasion|ambuscade|odyssey|\bsortie\b"
    r"|voidwatch|vagary|ultimate skillchains?"
    r"|\blevel\s*:?\s*(?:7[6-9]|[89]\d|1[01]\d)\b|\blvl?\.?\s*:?\s*(?:7[6-9]|[89]\d|1[01]\d)\b"
    r"|\b[A-Z]{3}(?:7[6-9]|[89]\d|1[01]\d)\b", re.I)
# sentence end, but not after the abbreviations "Lv." / "Lvl."
_SENT = re.compile(r"(?<=[.!?])(?<![Ll][Vv]\.)(?<![Ll][Vv][Ll]\.)\s+")
_JUNK = re.compile(r"\{\{|\}\}|\bTable Flex\b|\b\w*tier\s*=\s*\S*|\bblu\s*[=:]\s*yes\b|:?\bCategory:\S*", re.I)
_CATEGORY = re.compile(r"^\s*:?Category:", re.I)
_LEVEL_HEADER = re.compile(r"^(?:req\.?\s*)?(?:lv|lvl|level)\.?$", re.I)
_LEVEL_ABOVE_CAP = re.compile(r"^(?:7[6-9]|[89]\d|1[01]\d)$")
_TABLE = re.compile(r"^\{\|(?:(?!^\{\|).)*?^\|\}", re.S | re.M)
_CELL_ATTRS = re.compile(r"^([^|\[\]{}]*=[^|\[\]{}]*)\|(?!\|)(.*)$", re.S)


def _cell(part: str) -> str:
    part = re.sub(r"(?<=[a-z])<br\s*/?>(?=[a-z])", "", part.strip(), flags=re.I)  # "Gravi<br>tation"
    m = _CELL_ATTRS.match(part)
    if m:
        part = m.group(2).strip()
    return re.sub(r"\s+", " ", part)


def _table_rows(table: str) -> str:
    """One wikitext table -> plain rows, cells joined by " | ", attributes dropped. A row
    whose column headed Lv / Level / Lvl holds a level above 75 is dropped."""
    rows: list[list[str]] = []
    out: list[str] = []
    cur: list[str] = []
    level_col: int | None = None

    def flush():
        nonlocal level_col
        cells = [c for c in cur if c]
        cur.clear()
        if not cells:
            return
        for i, c in enumerate(cells):
            if _LEVEL_HEADER.match(c):
                level_col = i
        if (level_col is not None and level_col < len(cells)
                and _LEVEL_ABOVE_CAP.match(cells[level_col])):
            return
        out.append(" | ".join(cells))

    for raw in table.splitlines():
        line = raw.rstrip()
        if line.startswith("{|") or line.startswith("|}"):
            continue
        if line.startswith("|-"):
            flush()
        elif line.startswith("|+"):
            flush()
            cap = _cell(line[2:])
            if cap:
                out.append(cap)
        elif line.startswith("!"):
            cur.extend(_cell(p) for p in re.split(r"!!|\|\|", line[1:]))
        elif line.startswith("|"):
            cur.extend(_cell(p) for p in line[1:].split("||"))
        elif cur:
            cur[-1] = f"{cur[-1]} {line.strip()}".strip()
        elif line.strip():
            out.append(line.strip())
    flush()
    return "\n" + "\n".join(out) + "\n"


def flatten_tables(wikitext: str) -> str:
    """Wikitext tables (also the `{{{!}}` / `{{!}}` idiom of BG-Wiki) -> plain pipe rows,
    before the generic cleaner sees them (it leaves BGCOLOR= and loses `{{!}}` cells)."""
    t = (wikitext.replace("{{{!}}", "{|").replace("{{!}}}", "|}")
         .replace("{{!!}}", "||").replace("{{!}}", "|"))
    # a name split over two cells ("Gravi" | "tation", both linking to the same category)
    t = re.sub(r"(\'*)\[\[:Category:(\w+)\|[^\]|]*\]\]\1 \| \1\[\[:Category:\2\|[^\]|]*\]\]\1",
               r"\1\2\1", t)
    t = re.sub(r"\{\{x\}\}", "-", t)  # an empty cell of a combination grid
    sections = re.split(r"(?m)^(?==={2,6}[^=\n]+=={2,6}\s*$)", t)
    done: list[str] = []
    for sec in sections:
        hoisted: list[str] = []

        def repl(m, sec_ref=None):
            rows = _table_rows(m.group(0))
            prefix = cur[: m.start()]
            if prefix.count("{{") > prefix.count("}}"):  # inside a template parameter
                hoisted.append(rows)  # the generic cleaner would fold it into "name: value"
                return ""
            return rows

        cur, prev = sec, None
        while prev != cur:  # innermost tables first
            prev, cur = cur, _TABLE.sub(repl, cur)
        done.append(cur + "".join(hoisted))
    t = "".join(done)
    return t


def _strip_residue(line: str) -> tuple[str, int]:
    """Cleaned line and the number of residue characters removed."""
    before = len(line)
    out = _ATTR.sub("", line)
    cells = [c.strip() for c in out.split("|")]
    out = " | ".join(c for c in cells if c) if "|" in out else out.strip()
    return out, before - len(out)


def clean_chunk(c: Chunk) -> Chunk | None:
    head, _, body = c.text.partition("\n")
    if not body:
        head, body = "", c.text
    total = max(len(body), 1)
    residue = 0
    kept: list[str] = []
    for line in body.split("\n"):
        line, r = _strip_residue(line)
        residue += r
        if _CATEGORY.match(line):
            continue
        line = _JUNK.sub("", line).strip(" |")
        if not line:
            continue
        if "|" in line:  # table row
            if _POST75.search(line):
                continue
        elif _POST75.search(line):
            sents = [x for x in _SENT.split(line) if not _POST75.search(x)]
            if not sents:
                continue
            line = " ".join(sents)
        kept.append(line)
    text = "\n".join(kept).strip()
    if residue / total > MAX_RESIDUE or len(text) < MIN_BODY:
        return None
    return replace(c, text=f"{head}\n{text}" if head else text)


def clean_chunks(chunks: list[Chunk]) -> list[Chunk]:
    out = [x for x in (clean_chunk(c) for c in chunks) if x is not None]
    if len(out) != len(chunks):
        log.info("reference clean: %d chunks kept of %d", len(out), len(chunks))
    return out
