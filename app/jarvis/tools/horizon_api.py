"""Official HorizonXI public data: live bazaars and item facts.

Public, undocumented API (the one horizonxi.com uses), no key, no login:
  GET https://api.horizonxi.com/api/v1/items/bazaar  -> list of
      {quantity, charname, name (snake_case), bazaar (gil), itemid, zone, online_flag}
  GET https://api.horizonxi.com/api/v1/items/{Name_With_Underscores} -> {id, name, desc, ...}
Other routes (crafts, ah, auction-detail) answer 401: NEVER called here, and no
account credential is ever handled. Seller names are not kept in BazaarOffer.
Both methods never raise; they return [] / None on any failure or timeout.
"""
from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable
from urllib.parse import quote

import httpx
from rapidfuzz import fuzz, process

from jarvis.logs import get_logger

log = get_logger(__name__)

BASE_URL = "https://api.horizonxi.com/api/v1/"
USER_AGENT = "JarvisHorizonLocal/0.1"
BAZAAR_TTL_S = 120
ITEM_TTL_S = 24 * 3600
FUZZY_MIN = 90


@dataclass(frozen=True)
class BazaarOffer:
    price: int
    quantity: int
    zone: str
    online: bool


class HorizonApi:
    def __init__(self, client: httpx.Client | None = None):
        self._client = client
        self._own = client is None
        self._lock = threading.Lock()
        self._cache: dict[str, tuple[float, Any]] = {}
        self._inflight: dict[str, tuple[threading.Event, list]] = {}

    def close(self) -> None:
        if self._own and self._client is not None:
            self._client.close()
            self._client = None

    def _http(self) -> httpx.Client:
        with self._lock:
            if self._client is None:
                self._client = httpx.Client()
            return self._client

    def _get_json(self, path: str, timeout: float) -> Any | None:
        try:
            r = self._http().get(
                BASE_URL + path,
                headers={"User-Agent": USER_AGENT, "Accept-Encoding": "gzip"},
                timeout=timeout,
            )
            if r.status_code != 200:
                log.warning("horizon_api_http_%s", r.status_code)
                return None
            return r.json()
        except (httpx.HTTPError, ValueError) as e:
            log.warning("horizon_api_failed: %s", e)
            return None

    def _cached(self, key: str, ttl: float, path: str, timeout: float,
                accept: Callable[[Any], bool]) -> Any | None:
        """Cached fetch with one in-flight request per key (single-flight)."""
        with self._lock:
            hit = self._cache.get(key)
            if hit and time.monotonic() - hit[0] < ttl:
                return hit[1]
            flight = self._inflight.get(key)
            leader = flight is None
            if leader:
                flight = (threading.Event(), [None])
                self._inflight[key] = flight
        event, holder = flight

        if leader:
            def work() -> None:
                try:
                    data = self._get_json(path, timeout)
                    if data is not None and accept(data):
                        with self._lock:
                            self._cache[key] = (time.monotonic(), data)
                        holder[0] = data
                except Exception as e:  # never let the worker die silently
                    log.warning("horizon_api_worker: %s", e)
                finally:
                    with self._lock:
                        self._inflight.pop(key, None)
                    event.set()

            threading.Thread(target=work, daemon=True).start()
        if not event.wait(timeout):
            log.warning("horizon_api_timeout")
            return None
        return holder[0]

    @staticmethod
    def _same_item(a: str, b: str) -> bool:
        """Reject fuzzy hits that are a different item: other +N/digits, or plural-only."""
        a, b = a.lower(), b.lower()
        if re.sub(r"[^\d+]", "", a) != re.sub(r"[^\d+]", "", b):
            return False
        return not (a == b + "s" or b == a + "s")

    @staticmethod
    def _pretty(name: str) -> str:
        return name.replace("_", " ").title()

    def bazaar_offers(self, item: str, timeout: float = 2.0) -> list[BazaarOffer]:
        data = self._cached("bazaar", BAZAAR_TTL_S, "items/bazaar", timeout,
                            lambda d: isinstance(d, list))
        if not data:
            return []
        q = item.strip().title()
        if not q:
            return []
        rows = [e for e in data if isinstance(e, dict) and e.get("name")]
        picked = [e for e in rows if self._pretty(e["name"]) == q]
        if not picked:
            names = list({e["name"] for e in rows})
            pretty = [self._pretty(n) for n in names]
            best = None
            for _, _, idx in process.extract(
                    q, pretty, scorer=fuzz.ratio, score_cutoff=FUZZY_MIN, limit=None):
                if self._same_item(q, pretty[idx]):
                    best = names[idx]
                    break
            if best is None:
                return []
            picked = [e for e in rows if e["name"] == best]
        offers = []
        for e in picked:
            try:
                offers.append(BazaarOffer(
                    price=int(e["bazaar"]),
                    quantity=int(e.get("quantity") or 1),
                    zone=str(e.get("zone") or "").replace("_", " "),
                    online=bool(e.get("online_flag")),
                ))
            except (KeyError, TypeError, ValueError):
                continue
        offers.sort(key=lambda o: (not o.online, o.price))
        return offers

    def item_facts(self, name: str, timeout: float = 2.0) -> dict | None:
        slug = _item_slug(name)
        if not slug:
            return None
        data = self._cached(f"item:{slug.lower()}", ITEM_TTL_S,
                            _item_path(slug), timeout,
                            lambda d: isinstance(d, dict) and bool(d.get("id")))
        return data if isinstance(data, dict) else None


def _item_slug(name: str) -> str:
    return name.strip().replace(" ", "_")


def _item_path(slug: str) -> str:
    return f"items/{quote(slug, safe='_')}"


def item_url(name: str) -> str:
    """The item route item_facts() reads (by name; the API serves no route by id that we
    have seen), used as the source link of the official item data."""
    return BASE_URL + _item_path(_item_slug(name))
