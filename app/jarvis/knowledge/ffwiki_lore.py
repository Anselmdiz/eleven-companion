"""Lore pages (locations, nations, beastmen tribes, factions) from the Final Fantasy Wiki
(finalfantasy.fandom.com, CC-BY-SA), imported as rank 2 with the `lore` tag.

MediaWiki API at https://finalfantasy.fandom.com/api.php. Only story-like sections are kept
(lead, History, Story, Lore, Description...); gameplay, trivia and music sections are not.
robots.txt of the site is behind a Cloudflare challenge for plain clients (checked
2026-12-20), so the API terms are respected conservatively: 1 request per second at most,
batched titles, a fixed User-Agent, no personal data.
"""
from __future__ import annotations

import re
import tomllib
from pathlib import Path
from urllib.parse import quote

import httpx

from jarvis.knowledge import mw_pages
from jarvis.knowledge.bgwiki_mechanics import import_into_index as _import
from jarvis.knowledge.mw_pages import FetchResult
from jarvis.logs import get_logger

log = get_logger(__name__)

API_URL = "https://finalfantasy.fandom.com/api.php"
BASE_URL = "https://finalfantasy.fandom.com/wiki/"
TAG = "lore"
DELAY = 1.0
DEFAULT_LIST = Path(__file__).resolve().parents[2] / "data" / "lore_pages.toml"
STATE_NAME = "_lore_state.json"
TITLE_SUFFIX = "(FF Wiki)"

_KEEP = re.compile(
    r"history|story|lore|descriptions?|overview|background|geography|politics|government"
    r"|society|culture|religion|economy|inhabitants|residents", re.I)
# FFXI itself (and its expansions) is always kept, even under an "Appearances" section
_FFXI = re.compile(r"final fantasy xi\b|rise of the zilart|chains of promathia"
                   r"|treasures of aht urhgan|wings of the goddess|seekers of adoulin", re.I)
# any other game: "Final Fantasy V", "Final Fantasy Tactics", "Dissidia ...", "Mobius ..."
_OTHER_GAME = re.compile(
    r"final fantasy(?!\s+xi\b)|dissidia|mobius|exvius|record keeper|theatrhythm|pictlogica"
    r"|chocobo|crisis core|dirge of cerberus|vagrant story|bravely|itadaki|square enix legend"
    r"|world of ff|\bffxiv\b", re.I)
_HEADING = re.compile(r"^(={2,6})\s*(.*?)\s*\1\s*$")
_DISAMBIG = re.compile(r"\{\{\s*(disambig|surname|given name)", re.I)


def keep_lore_sections(wikitext: str) -> str:
    """Keep the lead and the story-like sections of FFXI (with their sub-sections). Sections
    about the other games (Final Fantasy V, XIV, Tactics...) are dropped."""
    out: list[str] = []
    keep, keep_level = True, 0  # the lead is kept
    drop_level = 0  # level of an other-game section being skipped
    for line in wikitext.split("\n"):
        m = _HEADING.match(line)
        if m:
            level, heading = len(m.group(1)), m.group(2)
            if drop_level and level <= drop_level:
                drop_level = 0
            if not drop_level and _OTHER_GAME.search(heading) and not _FFXI.search(heading):
                drop_level = level
            if drop_level:
                keep, keep_level = False, 0
                continue
            if keep_level and level > keep_level:
                pass  # sub-section of a kept section
            else:
                keep = bool(_KEEP.search(heading) or _FFXI.search(heading))
                keep_level = level if keep else 0
        elif drop_level:
            continue
        if keep:
            out.append(line)
    return "\n".join(out)


def is_disambiguation(text: str) -> bool:
    return bool(_DISAMBIG.search(text))


def load_titles(path: Path | None = None) -> list[str]:
    cfg = tomllib.loads(Path(path or DEFAULT_LIST).read_text(encoding="utf-8"))
    return list(dict.fromkeys(cfg["pages"]))


def page_url(title: str) -> str:
    return BASE_URL + quote(title.replace(" ", "_"), safe="/:()!',-._~")


def fetch_lore(titles: list[str] | None, out_dir: Path, client: httpx.Client | None = None,
               delay: float = DELAY, sleep=None, force: bool = False) -> FetchResult:
    import time
    return mw_pages.fetch_curated(
        titles if titles is not None else load_titles(), out_dir, api_url=API_URL,
        url_for=page_url, source="ffwiki", tag=TAG, prefix="lore", state_name=STATE_NAME,
        title_suffix=TITLE_SUFFIX, transform=lambda title, text: keep_lore_sections(text),
        is_bad=is_disambiguation, client=client, delay=delay, sleep=sleep or time.sleep,
        force=force)


def import_into_index(ix, pages_dir: Path) -> int:
    return _import(ix, pages_dir, tags=(TAG,))
