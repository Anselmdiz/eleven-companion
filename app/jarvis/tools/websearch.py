"""Web search, Horizon-first: HorizonXI sources, then bg-wiki only as a fallback.

`web_search` never raises and never exceeds `timeout` (hard overall deadline):
it returns whatever is ready, or [] when offline. The fetched page text goes in
`snippet` (cut to 1,500 chars), which is what answer.py turns into Passages.
"""
from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass

import httpx
from bs4 import BeautifulSoup

from jarvis.logs import get_logger

log = get_logger(__name__)

USER_AGENT = "JarvisHorizonLocal/0.1"
BACKEND = "bing"
MAX_CHARS = 1500
TOP_FETCH = 3
HORIZON_SITES = "site:horizonxi.com OR site:reddit.com/r/horizonxi OR site:horizonffxi.wiki"
BGWIKI_SITE = "site:bg-wiki.com"
MIN_HORIZON_RESULTS = 2


@dataclass(frozen=True)
class WebResult:
    title: str
    url: str
    snippet: str
    rank: int  # 1 = Horizon source, 2 = bg-wiki fallback


def _ddgs_text(query: str, max_results: int) -> list[dict]:
    # Checked live (ddgs 9.16): "auto" often picks brave/google, which return relative
    # "/go/v1/..." redirect links, or finds nothing; "bing" gives clean absolute URLs.
    from ddgs import DDGS
    # Fall back to "auto" on error AND on an empty list (the bing backend may find nothing).
    try:
        hits = list(DDGS().text(query, max_results=max_results, backend=BACKEND) or [])
    except Exception:
        hits = []
    if not hits:
        hits = list(DDGS().text(query, max_results=max_results) or [])
    return hits


def extract_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "header", "footer", "aside", "noscript"]):
        tag.decompose()
    root = soup.select_one("#mw-content-text") or soup.find("main") or soup.find("article") or soup.body or soup
    return re.sub(r"\s+", " ", root.get_text(" ")).strip()


def _fetch_text(url: str, timeout: float) -> str:
    r = httpx.get(url, timeout=timeout, follow_redirects=True,
                  headers={"User-Agent": USER_AGENT})
    r.raise_for_status()
    return extract_text(r.text)


def _search(query: str, rank: int) -> list[WebResult]:
    try:
        hits = _ddgs_text(query, 6)
    except Exception as e:  # offline, rate limit, API change
        log.warning("web search failed: %s", e)
        return []
    out = []
    for h in hits:
        url = h.get("href") or h.get("url") or ""
        if url.startswith("http"):
            out.append(WebResult(h.get("title") or url, url, (h.get("body") or "").strip(), rank))
    return out


def _run(query: str, timeout: float, state: dict, lock: threading.Lock) -> None:
    results = _search(f"{query} HorizonXI ({HORIZON_SITES})", 1)
    if len(results) < MIN_HORIZON_RESULTS:
        seen = {r.url for r in results}
        results += [r for r in _search(f"{query} HorizonXI {BGWIKI_SITE}", 2) if r.url not in seen]
    results = results[:TOP_FETCH]
    with lock:
        state["results"] = list(results)  # snippets are already usable

    def fetch(i: int, r: WebResult) -> None:
        try:
            text = _fetch_text(r.url, timeout / 3)[:MAX_CHARS]
        except Exception as e:
            log.info("fetch failed %s: %s", r.url, e)
            return
        if text:
            with lock:
                if not state["closed"]:
                    state["results"][i] = WebResult(r.title, r.url, text, r.rank)

    threads = [threading.Thread(target=fetch, args=(i, r), daemon=True) for i, r in enumerate(results)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    with lock:
        state["done"] = True


def web_search(query: str, timeout: float) -> list[WebResult]:
    state = {"results": [], "closed": False, "done": False}
    lock = threading.Lock()
    deadline = time.monotonic() + timeout

    def guarded():
        try:
            _run(query, timeout, state, lock)
        except Exception as e:
            log.warning("web search worker crashed: %s", e)

    worker = threading.Thread(target=guarded, daemon=True)
    worker.start()
    worker.join(max(0.0, deadline - time.monotonic()))
    with lock:
        state["closed"] = True
        return list(state["results"])
