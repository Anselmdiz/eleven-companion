"""Small wikitext helpers shared by the graph parsers (no dependency on jarvis.answer)."""
from __future__ import annotations

import re

import mwparserfromhell as mwp

GRID = re.compile(r"(?<![\w-])([A-P])-(1[0-6]|[1-9])(?![\w-])")
_LINK = re.compile(r"\[\[([^\]|#]+)(?:#[^\]|]*)?(?:\|[^\]]*)?\]\]")
_POST75 = ("soa", "rov", "wotg", "abyssea")
_POST75_EL = re.compile(
    r'<(span|li|div)\b[^>]*class="(?:[^"]*\s)?(?:' + "|".join(_POST75) + r')(?:\s[^"]*)?"[^>]*>.*?</\1>',
    re.S | re.I)
_COMMENT = re.compile(r"<!--.*?-->", re.S)
_ROWSPAN = re.compile(r'rowspan\s*=\s*"?(\d+)"?', re.I)
_CLASS = re.compile(r'class\s*=\s*"([^"]*)"', re.I)


def grid_refs(text: str) -> list[str]:
    out: list[str] = []
    for m in GRID.finditer(text or ""):
        ref = f"{m.group(1)}-{m.group(2)}"
        if ref not in out:
            out.append(ref)
    return out


def links(text: str) -> list[str]:
    return [m.strip() for m in _LINK.findall(text or "")
            if not m.strip().lower().startswith(("file:", "category:", "image:"))]


def strip_comments(text: str) -> str:
    return _COMMENT.sub("", text or "")


def drop_post75(text: str) -> str:
    """Removes <span>/<li>/<div> elements marked with a post-75 expansion class."""
    return _POST75_EL.sub("", text or "")


def templates(code, *prefixes):
    for t in code.filter_templates(recursive=True):
        n = str(t.name).strip().lower()
        if any(n.startswith(p.lower()) for p in prefixes):
            yield t


def tname(tpl) -> str:
    return str(tpl.name).strip().lower()


def param(tpl, key: str) -> str:
    """The value of a NAMED parameter (case-insensitive); positional params are ignored."""
    key = key.lower()
    for p in tpl.params:
        if p.showkey and str(p.name).strip().lower() == key:
            return str(p.value).strip()
    return ""


def positional(tpl) -> list[str]:
    return [str(p.value).strip() for p in tpl.params if not p.showkey]


def plain(text: str) -> str:
    """Wikitext to plain text: links resolved, templates and tags removed."""
    try:
        s = mwp.parse(text or "").strip_code()
    except Exception:  # noqa: BLE001
        s = text or ""
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", s)).strip()


def _cell_text(cell: str) -> tuple[str, int]:
    """'| rowspan="3" |[[X]]' cell body -> (content, rowspan)."""
    span = 1
    # attribute part: text before a single '|' that is not part of a link or template
    depth, cut = 0, -1
    i = 0
    while i < len(cell):
        two = cell[i:i + 2]
        if two in ("[[", "{{"):
            depth += 1
            i += 2
            continue
        if two in ("]]", "}}"):
            depth -= 1
            i += 2
            continue
        if cell[i] == "|" and depth == 0:
            cut = i
            break
        i += 1
    if cut >= 0 and "=" in cell[:cut]:
        m = _ROWSPAN.search(cell[:cut])
        if m:
            span = int(m.group(1))
        cell = cell[cut + 1:]
    return cell, span


def table_rows(block: str, with_class: bool = False):
    """Rows of a wiki table as lists of cell strings; header rows are skipped and
    ``rowspan`` cells are repeated on the following rows. With ``with_class``, yields
    (row_class, cells) pairs."""
    rows: list = []
    pending: dict[int, list] = {}   # column -> [content, remaining rows]
    parts = re.split(r"\n\|-([^\n]*)", "\n" + block)
    first = True
    for idx in range(0, len(parts), 2):
        body = parts[idx]
        attrs = parts[idx - 1] if idx > 0 else ""
        if first:
            first = False
            continue  # table start and header lines
        cells: list[str] = []
        for line in body.split("\n"):
            if not line or line.startswith("!") or line.startswith("|}") or line.startswith("{|"):
                continue
            if line.startswith("|"):
                for c in re.split(r"\|\|", line[1:]):
                    cells.append(c)
            elif cells:
                cells[-1] += "\n" + line
        if not cells:
            continue
        out: list[str] = []
        col = 0
        it = iter(cells)
        while True:
            if col in pending and pending[col][1] > 0:
                out.append(pending[col][0])
                pending[col][1] -= 1
                col += 1
                continue
            try:
                raw = next(it)
            except StopIteration:
                break
            content, span = _cell_text(raw)
            if span > 1:
                pending[col] = [content, span - 1]
            out.append(content)
            col += 1
        cm = _CLASS.search(attrs or "")
        cls = cm.group(1).strip() if cm else ""
        rows.append((cls, out) if with_class else out)
    return rows


_RATE = re.compile(r"\{\{\s*hxi drop rate\s*\|[^}]*?asb\s*=\s*(\d+)\s*/\s*(\d+)", re.I)


def drop_rate(text: str) -> float | None:
    """{{Hxi Drop Rate|asb=50/1000|...}} -> 5.0 (percent, one decimal)."""
    m = _RATE.search(text or "")
    if not m or int(m.group(2)) == 0:
        return None
    return round(100 * int(m.group(1)) / int(m.group(2)), 1)


def aggro(notes: str) -> bool:
    """'A, H, M' mob notes: A = aggressive."""
    flags = re.sub(r"\{\{.*?\}\}", " ", notes or "", flags=re.S).split("<br")[0]
    return "A" in {f.strip() for f in flags.split(",")}
