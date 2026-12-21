"""MediaWiki API download: full + incremental. Polite: 1 req/s, fixed User-Agent."""
from __future__ import annotations

import hashlib
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

import httpx

from jarvis.logs import get_logger

log = get_logger(__name__)

WIKI_API = "https://horizonffxi.wiki/w/api.php"
WIKI_BASE = "https://horizonffxi.wiki/"
USER_AGENT = "JarvisHorizonLocal/0.1"
BATCH = 50


def _client() -> httpx.Client:
    return httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=30, follow_redirects=True)


class FetchError(RuntimeError):
    """A wiki batch kept failing after retries; the local copy is incomplete."""


def slug(title: str) -> str:
    """Readable prefix + sha1 of the exact title: unique even for case variants."""
    s = re.sub(r"[^\w\-.]+", "_", title, flags=re.UNICODE).strip("._") or "page"
    h = hashlib.sha1(title.encode("utf-8")).hexdigest()[:8]
    return f"{s[:100]}_{h}"


def page_url(title: str) -> str:
    return WIKI_BASE + quote(title.replace(" ", "_"), safe="/:()!',-._~")


def save_page(out_dir: Path, title: str, text: str, source: str, updated: str, url: str | None = None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    data = {"title": title, "url": url or page_url(title), "text_wiki": text,
            "source": source, "rank": 1, "updated": updated}
    (out_dir / f"{slug(title)}.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


RETRY_CODES = ("maxlag", "ratelimited")  # API errors worth waiting for


class _Retryable(RuntimeError):
    def __init__(self, msg: str, retry_after: float = 0.0):
        super().__init__(msg)
        self.retry_after = retry_after


def _retry_after(r: httpx.Response) -> float:
    try:
        return max(0.0, float(r.headers.get("Retry-After", 0)))
    except ValueError:
        return 0.0


def _get(client: httpx.Client, api_url: str, params: dict, delay: float) -> dict:
    """One API call. A 200 carrying {"error": ...} is an error too: maxlag / ratelimited
    are retried (honouring Retry-After), any other code raises FetchError at once."""
    time.sleep(delay)
    r = client.get(api_url, params={**params, "format": "json", "formatversion": "2"},
                   headers={"User-Agent": USER_AGENT})
    if r.status_code in (429, 503):
        raise _Retryable(f"HTTP {r.status_code}", _retry_after(r))
    r.raise_for_status()
    data = r.json()
    if not isinstance(data, dict):
        raise FetchError(f"unexpected API answer: {type(data).__name__}")
    err = data.get("error")
    if err:
        code = err.get("code", "") if isinstance(err, dict) else str(err)
        info = err.get("info", "") if isinstance(err, dict) else ""
        if code in RETRY_CODES:
            raise _Retryable(f"API {code}: {info}", _retry_after(r))
        raise FetchError(f"API error {code}: {info}")
    return data


def _store_pages(data: dict, out_dir: Path) -> int:
    n = 0
    for p in data.get("query", {}).get("pages", []):
        try:
            revs = p.get("revisions")
            if not revs:
                continue
            rev = revs[0]
            save_page(out_dir, p["title"], rev["slots"]["main"]["content"], "wiki",
                      rev.get("timestamp", ""))
            n += 1
        except Exception as e:  # one bad page must not abort the run
            log.warning("bad page %r: %s", p.get("title"), e)
    return n


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_state(out_dir: Path, when: str | None = None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "_state.json").write_text(json.dumps({"last_update": when or _now()}),
                                         encoding="utf-8")


BACKOFF = (1, 3, 9)  # initial attempt + 3 retries


def _get_retry(client, api_url, params, delay, sleep=time.sleep) -> dict:
    for i in range(len(BACKOFF) + 1):
        try:
            return _get(client, api_url, params, delay)
        except FetchError:
            raise  # the API said no: retrying will not change it
        except Exception as e:
            if i == len(BACKOFF):
                raise FetchError(f"request failed after retries: {e}") from e
            wait = max(BACKOFF[i], getattr(e, "retry_after", 0))
            log.warning("request failed (%s), retry in %ss", e, wait)
            sleep(wait)


def fetch_all(api_url: str, out_dir: Path, client: httpx.Client | None = None,
              delay: float = 1.0, sleep=time.sleep, save_state: bool = True) -> int:
    """save_state=False: the caller writes _state.json itself, once the pages are indexed."""
    if client is None:
        with _client() as c:
            return fetch_all(api_url, out_dir, c, delay, sleep, save_state)
    out_dir = Path(out_dir)
    started = _now()
    total, cont = 0, {}
    while True:
        params = {"action": "query", "generator": "allpages", "gapnamespace": 0,
                  "gaplimit": BATCH, "gapfilterredir": "nonredirects",
                  "prop": "revisions", "rvprop": "content|timestamp", "rvslots": "main", **cont}
        data = _get_retry(client, api_url, params, delay, sleep)  # FetchError: no state written
        total += _store_pages(data, out_dir)
        cont = data.get("continue")
        if not cont:
            break
        log.info("fetched %d pages", total)
    if save_state:
        write_state(out_dir, started)
    return total


def _changed_titles(client, api_url, since_iso, delay, sleep) -> list[str]:
    titles: dict[str, None] = {}
    cont: dict = {}
    while True:
        data = _get_retry(client, api_url, {
            "action": "query", "list": "recentchanges", "rcnamespace": 0,
            "rcprop": "title|timestamp", "rctype": "edit|new", "rclimit": 500,
            "rcend": since_iso, **cont}, delay, sleep)
        for rc in data.get("query", {}).get("recentchanges", []):
            titles.setdefault(rc["title"], None)
        cont = data.get("continue")
        if not cont:
            return list(titles)


def fetch_changed(api_url: str, out_dir: Path, since_iso: str,
                  client: httpx.Client | None = None, delay: float = 1.0,
                  sleep=time.sleep, save_state: bool = True) -> list[str]:
    """save_state=False: last_update is NOT advanced here; the caller writes _state.json only
    after the changed pages are indexed (a failed re-index then retries next run)."""
    if client is None:
        with _client() as c:
            return fetch_changed(api_url, out_dir, since_iso, c, delay, sleep, save_state)
    out_dir = Path(out_dir)
    started = _now()
    titles = _changed_titles(client, api_url, since_iso, delay, sleep)
    done: list[str] = []
    failed: Exception | None = None
    for i in range(0, len(titles), BATCH):
        batch = titles[i:i + BATCH]
        try:
            data = _get_retry(client, api_url, {
                "action": "query", "prop": "revisions", "rvprop": "content|timestamp",
                "rvslots": "main", "titles": "|".join(batch)}, delay, sleep)
        except FetchError as e:
            failed = e
            continue
        _store_pages(data, out_dir)
        done.extend(batch)
    if failed:
        raise FetchError(f"{len(titles) - len(done)} changed pages not fetched; "
                         f"last_update kept") from failed
    if save_state:
        write_state(out_dir, started)
    return done
