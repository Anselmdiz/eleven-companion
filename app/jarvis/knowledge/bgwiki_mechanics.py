"""BG-Wiki mechanics pages (75 era) for the explain mode: curated list, post-75 sections
dropped, imported as rank 2 with the `mechanics` tag.

API: https://www.bg-wiki.com/api.php. robots.txt of bg-wiki.com asks for `Crawl-Delay: 30`
for every agent (checked 2026-12-20), so the default delay between requests is 30 s: the
whole list is two or three batched requests (existence check and content together).
"""
from __future__ import annotations

import re
import tomllib
from pathlib import Path
from urllib.parse import quote

import httpx

from jarvis.knowledge import mw_pages
from jarvis.knowledge.refclean import flatten_tables
from jarvis.knowledge.mw_pages import BATCH, FetchResult  # noqa: F401 - re-exported
from jarvis.logs import get_logger

log = get_logger(__name__)

API_URL = "https://www.bg-wiki.com/api.php"
BASE_URL = "https://www.bg-wiki.com/ffxi/"
TAG = "mechanics"
CRAWL_DELAY = 30.0  # seconds, from bg-wiki.com/robots.txt
DEFAULT_LIST = Path(__file__).resolve().parents[2] / "data" / "mechanics_pages.toml"
STATE_NAME = "_mechanics_state.json"
TITLE_SUFFIX = "(BG-Wiki)"

# Headings clearly about content after the 75 era or systems not on Horizon.
_POST75 = re.compile(
    r"seekers of adoulin|adoulin|rhapsod(?:y|ies)|ultimate skillchains?|master levels?|job points?|\bunity\b|\breives?\b"
    r"|ambuscade|odyssey|\bsortie\b|\bgifts?\b|level 99|\bi?lvl\b|item level|abyssea"
    r"|voidwatch|vagary|\bmeritorious\b.*\bjp\b|\bmaster\b.*\blevel",
    re.I)
_HEADING = re.compile(r"^(={2,6})\s*(.*?)\s*\1\s*$")


def is_post75_heading(heading: str) -> bool:
    return bool(_POST75.search(heading))


def filter_post75(wikitext: str, page: str = "") -> tuple[str, list[str]]:
    """Drop every section whose heading is post-75 (and its sub-sections). Returns the kept
    wikitext and the dropped headings, in page order; each one is logged."""
    kept: list[str] = []
    dropped: list[str] = []
    drop_level = 0  # level of the dropped section being skipped, 0 = not dropping
    for line in wikitext.split("\n"):
        m = _HEADING.match(line)
        if m:
            level, heading = len(m.group(1)), m.group(2)
            if drop_level and level <= drop_level:
                drop_level = 0
            if not drop_level and is_post75_heading(heading):
                drop_level = level
            if drop_level:
                dropped.append(heading)
                continue
        elif drop_level:
            continue
        kept.append(line)
    for h in dropped:
        log.info("post-75 section dropped from %r: %s", page or "?", h)
    return "\n".join(kept), dropped


def load_titles(path: Path | None = None) -> list[str]:
    cfg = tomllib.loads(Path(path or DEFAULT_LIST).read_text(encoding="utf-8"))
    return list(dict.fromkeys(cfg["pages"]))


def page_url(title: str) -> str:
    return BASE_URL + quote(title.replace(" ", "_"), safe="/:()!',-._~")


def fetch_mechanics(titles: list[str] | None, out_dir: Path, client: httpx.Client | None = None,
                    delay: float = CRAWL_DELAY, sleep=None, force: bool = False) -> FetchResult:
    """Fetch the curated list (default: data/mechanics_pages.toml) into `out_dir` (the same
    folder as the Horizon pages, files `bgwiki_*.json`)."""
    import time
    return mw_pages.fetch_curated(
        titles if titles is not None else load_titles(), out_dir, api_url=API_URL,
        url_for=page_url, source="bgwiki", tag=TAG, prefix="bgwiki", state_name=STATE_NAME,
        title_suffix=TITLE_SUFFIX,
        transform=lambda title, text: filter_post75(flatten_tables(text), title)[0],
        client=client, delay=delay, sleep=sleep or time.sleep, force=force)


def import_into_index(ix, pages_dir: Path, tags: tuple[str, ...] = (TAG,)) -> int:
    """Upsert the saved pages carrying one of `tags` into an open WikiIndex (no full
    rebuild). Returns the number of chunks indexed."""
    from jarvis.knowledge.clean import to_chunks
    from jarvis.knowledge.refclean import clean_chunks
    from jarvis.knowledge.index import load_pages
    by_title: dict[str, list] = {}
    for page in load_pages(pages_dir):
        if page.tag in tags:
            try:
                by_title[page.title] = clean_chunks(to_chunks(page))
            except Exception as e:  # noqa: BLE001
                log.warning("chunking failed for %s: %s", page.title, e)
    ix.upsert_pages(by_title)
    stale = [t for t in ix.titles_with_tag(tags) if t not in by_title]  # old titles
    if stale:
        ix.upsert_pages({t: [] for t in stale})
    return sum(len(ix.page_chunks(t)) for t in by_title)
