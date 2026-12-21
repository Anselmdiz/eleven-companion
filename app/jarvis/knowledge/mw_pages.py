"""Shared polite fetch of a curated page list through a MediaWiki API (BG-Wiki mechanics,
Final Fantasy Wiki lore).

Politeness: fixed User-Agent, one request at a time, `delay` seconds between requests, up to
BATCH titles per request (existence check, redirects and content come in the same request),
retries with the same backoff as wiki_fetch. Pages are saved as the JSON files `load_pages`
reads, rank 2, with a `tag`. A page whose title is already a Horizon page (same file in the
folder) gets a distinct title so an upsert by title can never replace the Horizon page.
Incremental: nothing is requested within 24 h of the last update; after that only revision
ids are fetched, and the content of the pages whose revision changed.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

import httpx

from jarvis.knowledge.wiki_fetch import BACKOFF, USER_AGENT, FetchError, slug
from jarvis.logs import get_logger

log = get_logger(__name__)

BATCH = 25
MAX_AGE_H = 24


@dataclass
class FetchResult:
    fetched: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    skipped: bool = False  # last update under 24 h ago: nothing requested


_REF = re.compile(r"<ref\b[^>/]*?/>|<ref\b[^>]*>.*?</ref>|<!--.*?-->", re.S | re.I)


def strip_refs(text: str) -> str:
    """Footnotes (<ref>...</ref>) and comments: their text would leak into the sentences."""
    return _REF.sub("", text)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(d: datetime) -> str:
    return d.strftime("%Y-%m-%dT%H:%M:%SZ")


class _Requester:
    def __init__(self, client: httpx.Client, api_url: str, delay: float, sleep: Callable):
        self.client, self.api_url, self.delay, self.sleep = client, api_url, delay, sleep
        self.n = 0

    def get(self, params: dict) -> dict:
        for i in range(len(BACKOFF) + 1):
            if self.n:
                self.sleep(self.delay)
            self.n += 1
            try:
                r = self.client.get(self.api_url, headers={"User-Agent": USER_AGENT},
                                    params={**params, "format": "json", "formatversion": "2",
                                            "redirects": "1"})
                r.raise_for_status()
                return r.json()
            except Exception as e:  # noqa: BLE001
                if i == len(BACKOFF):
                    raise FetchError(f"request failed after retries: {e}") from e
                log.warning("request failed (%s), retry in %ss", e, BACKOFF[i])
                self.sleep(BACKOFF[i])
        raise AssertionError("unreachable")


def _resolve(data: dict, requested: list[str]) -> dict[str, dict | None]:
    """requested title -> page dict (None when it does not exist), following the API's
    `normalized` and `redirects` maps."""
    q = data.get("query", {})
    hop = {m["from"]: m["to"] for m in q.get("normalized", [])}
    redir = {m["from"]: m["to"] for m in q.get("redirects", [])}
    by_title = {p.get("title"): p for p in q.get("pages", [])}
    out: dict[str, dict | None] = {}
    for t in requested:
        name = hop.get(t, t)
        name = redir.get(name, name)
        p = by_title.get(name)
        out[t] = None if p is None or p.get("missing") or p.get("invalid") or not p.get("revisions") else p
    return out


def migrate_titles(pages_dir: Path, prefix: str, title_suffix: str) -> int:
    """Rename already saved `<prefix>_*.json` pages to "<Title> <suffix>" (no refetch)."""
    n = 0
    for f in Path(pages_dir).glob(f"{prefix}_*.json"):
        d = json.loads(f.read_text(encoding="utf-8"))
        if not d["title"].endswith(title_suffix):
            d["title"] = f"{d['title']} {title_suffix}"
            f.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
            n += 1
    return n


def _state_path(out_dir: Path, state_name: str) -> Path:
    return out_dir / state_name


def _load_state(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def fetch_curated(titles: list[str], out_dir: Path, *, api_url: str,
                  url_for: Callable[[str], str], source: str, tag: str, prefix: str,
                  state_name: str, title_suffix: str,
                  transform: Callable[[str, str], str],
                  is_bad: Callable[[str], bool] = lambda text: False,
                  client: httpx.Client | None = None, delay: float = 1.0,
                  sleep: Callable = time.sleep, force: bool = False) -> FetchResult:
    if client is None:
        with httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=30,
                          follow_redirects=True) as c:
            return fetch_curated(titles, out_dir, api_url=api_url, url_for=url_for, source=source,
                                 tag=tag, prefix=prefix, state_name=state_name,
                                 title_suffix=title_suffix, transform=transform,
                                 is_bad=is_bad, client=c, delay=delay, sleep=sleep, force=force)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    titles = list(dict.fromkeys(titles))
    spath = _state_path(out_dir, state_name)
    state = _load_state(spath)
    revids: dict[str, int] = dict(state.get("revids", {}))
    result = FetchResult()
    if not force and state.get("last_update"):
        try:
            last = datetime.strptime(state["last_update"], "%Y-%m-%dT%H:%M:%SZ").replace(
                tzinfo=timezone.utc)
        except ValueError:
            last = None
        if last and _now() - last < timedelta(hours=MAX_AGE_H) and all(t in revids or t in state.get('missing', []) for t in titles):
            result.skipped = True
            return result
    started = _iso(_now())
    req = _Requester(client, api_url, delay, sleep)
    todo = titles
    if revids and not force:  # a later update: which revisions changed?
        todo = []
        for i in range(0, len(titles), BATCH):
            batch = titles[i:i + BATCH]
            res = _resolve(req.get({"action": "query", "prop": "revisions", "rvprop": "ids",
                                    "rvslots": "main", "titles": "|".join(batch)}), batch)
            for t in batch:
                p = res[t]
                if p is None:
                    result.missing.append(t)
                elif revids.get(t) != p["revisions"][0].get("revid"):
                    todo.append(t)
                else:
                    result.unchanged.append(t)
    for i in range(0, len(todo), BATCH):
        batch = todo[i:i + BATCH]
        res = _resolve(req.get({"action": "query", "prop": "revisions",
                                "rvprop": "content|ids|timestamp", "rvslots": "main",
                                "titles": "|".join(batch)}), batch)
        for t in batch:
            p = res[t]
            text = p["revisions"][0]["slots"]["main"]["content"] if p else ""
            if p is None or is_bad(text):
                log.warning("%s: page %r missing or unusable, skipped", source, t)
                result.missing.append(t)
                continue
            rev = p["revisions"][0]
            kept = transform(t, strip_refs(text))
            title = f"{t} {title_suffix}"  # never a Horizon title: an upsert cannot delete it
            data = {"title": title, "url": url_for(t), "text_wiki": kept, "source": source,
                    "rank": 2, "updated": rev.get("timestamp", ""), "tag": tag}
            (out_dir / f"{prefix}_{slug(t)}.json").write_text(
                json.dumps(data, ensure_ascii=False), encoding="utf-8")
            revids[t] = rev.get("revid", 0)
            result.fetched.append(t)
    spath.write_text(json.dumps({"last_update": started, "revids": revids,
                                       "missing": sorted(set(result.missing))}), encoding="utf-8")
    log.info("%s: %d fetched, %d missing, %d unchanged", source, len(result.fetched),
             len(result.missing), len(result.unchanged))
    return result
