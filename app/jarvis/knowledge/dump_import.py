"""Import a MediaWiki XML dump (archive.org fallback), streaming."""
from __future__ import annotations

from pathlib import Path
from xml.etree import ElementTree as ET

from jarvis.knowledge.wiki_fetch import save_page
from jarvis.logs import get_logger

log = get_logger(__name__)


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def import_dump(xml_path: Path, out_dir: Path) -> int:
    n = 0
    for _, el in ET.iterparse(str(xml_path), events=("end",)):
        if _local(el.tag) != "page":
            continue
        try:
            title, ts, text, ns = "", "", "", "0"
            for ch in el.iter():
                t = _local(ch.tag)
                if t == "title" and not title:
                    title = ch.text or ""
                elif t == "ns":
                    ns = ch.text or "0"
                elif t == "timestamp":
                    ts = ch.text or ""
                elif t == "text":
                    text = ch.text or ""
            if title and ns == "0" and not text.lstrip().lower().startswith("#redirect"):
                save_page(Path(out_dir), title, text, "dump", ts)
                n += 1
        except Exception as e:
            log.warning("bad dump page: %s", e)
        el.clear()
    return n
