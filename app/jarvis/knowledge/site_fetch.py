"""horizonxi.com pages (rules / news / patch notes).

Finding (2026-12-20): horizonxi.com is a client-side JS app (TanStack). Every route
returns the same 5 KB HTML shell with no server-rendered news/rules text, so there is
nothing readable to fetch with plain HTTP. fetch_site logs a WARN and returns 0 in that
case. News/patch notes should come from the wiki and from web search instead.
"""
from __future__ import annotations

import re
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin, urlparse

import httpx
from bs4 import BeautifulSoup

from jarvis.knowledge.wiki_fetch import USER_AGENT, save_page
from jarvis.logs import get_logger

log = get_logger(__name__)

KEYWORDS = ("rules", "news", "patch", "notes", "changelog", "announcement")
MIN_WORDS = 80  # below this a page is considered an empty JS shell


def _text(html: str) -> tuple[str, str]:
    soup = BeautifulSoup(html, "html.parser")
    for t in soup(["script", "style", "nav", "header", "footer", "noscript"]):
        t.decompose()
    title = soup.title.get_text(strip=True) if soup.title else ""
    return title, re.sub(r"\n\s*\n+", "\n", soup.get_text("\n", strip=True))


def fetch_site(base_url: str, out_dir: Path, client: httpx.Client | None = None,
               delay: float = 1.0, max_pages: int = 30) -> int:
    client = client or httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=30,
                                    follow_redirects=True)
    host = urlparse(base_url).netloc
    try:
        home = client.get(base_url, headers={"User-Agent": USER_AGENT})
        home.raise_for_status()
    except Exception as e:
        log.warning("site unreachable: %s", e)
        return 0
    soup = BeautifulSoup(home.text, "html.parser")
    urls: dict[str, None] = {}
    for a in soup.find_all("a", href=True):
        u = urljoin(base_url, a["href"]).split("#")[0]
        p = urlparse(u)
        if p.netloc != host:
            continue
        if any(k in (p.path + " " + a.get_text()).lower() for k in KEYWORDS):
            urls.setdefault(u, None)
    n = 0
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    for u in list(urls)[:max_pages]:
        try:
            time.sleep(delay)
            r = client.get(u, headers={"User-Agent": USER_AGENT})
            r.raise_for_status()
            title, text = _text(r.text)
            if len(text.split()) < MIN_WORDS:
                continue
            save_page(Path(out_dir), title or u, text, "site", now, url=u)
            n += 1
        except Exception as e:
            log.warning("site page %s failed: %s", u, e)
    if n == 0:
        log.warning("WARN horizonxi.com has no server-rendered text (JS app); 0 pages saved")
    return n
