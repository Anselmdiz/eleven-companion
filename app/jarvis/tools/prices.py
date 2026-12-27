"""Auction-house prices from the PSXI public API (psxi.gg).

Checked live on 2026-12-20 (User-Agent JarvisHorizonLocal/0.1, no token):
  - GET https://www.psxi.gg/api/v1/market/horizonxi -> HTTP 401
    {"error":{"code":"token_missing",...}}. The keyless read was deprecated and
    ended on 2026-11-01. A free API token is REQUIRED (Authorization: Bearer ...),
    created by logging in on the site (Settings > Account). We never create one.
  - So `available()` is True only when a token is configured (env PSXI_TOKEN or
    the `token` argument); otherwise Eleven Companion says prices are unavailable.
  - There is no per-item query on the market endpoint: it returns the whole
    hourly snapshot of the server (large; send gzip; fetch at most once an hour).
    We cache it in memory for 10 minutes.
  - Response shape (from https://www.psxi.gg/api-schema.json, not seen live):
    {"meta": {...}, "data": [{"itemId", "itemName", "categorySlug", "asOf",
      "ah": {"currentStock", "currentStackStock",
             "single": {"lastSale", "lastSaleDate", "avg", "median", "volume", "min", "max"},
             "stack":  {same}} | null, "bazaar": ... | null}]}
"""
from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass

import httpx
from rapidfuzz import fuzz

from jarvis.logs import get_logger

log = get_logger(__name__)

MARKET_URL = "https://www.psxi.gg/api/v1/market/horizonxi"
ITEM_URL = "https://www.psxi.gg/items/{id}"
USER_AGENT = "JarvisHorizonLocal/0.1"
CACHE_TTL_S = 600
FETCH_TIMEOUT_S = 30.0  # the download itself; callers wait less (see _market)
FUZZY_MIN = 90


@dataclass(frozen=True)
class PriceInfo:
    item: str
    median: int | None
    stack_median: int | None
    last_sale_iso: str | None
    url: str
    stock: int | None = None  # ah.currentStock: singles on the AH right now
    category: str | None = None  # categorySlug, made readable ("Food / Ingredients")


class PriceClient:
    def __init__(self, token: str | None = None, client: httpx.Client | None = None):
        self._token = token if token is not None else os.environ.get("PSXI_TOKEN")
        self._client = client
        self._own = client is None
        self._cache: list[dict] | None = None
        self._cache_t = 0.0
        self._lock = threading.Lock()
        self._flight: tuple[threading.Event, list] | None = None

    def available(self) -> bool:
        return bool(self._token)

    def close(self) -> None:
        if self._own and self._client is not None:
            self._client.close()
            self._client = None

    def _http(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client()
        return self._client

    def _fetch(self, timeout: float) -> list[dict] | None:
        try:
            r = self._http().get(
                MARKET_URL,
                headers={
                    "Authorization": f"Bearer {self._token}",
                    "User-Agent": USER_AGENT,
                    "Accept-Encoding": "gzip",
                },
                timeout=timeout,
            )
            if r.status_code != 200:
                log.warning("prices_http_%s", r.status_code)
                return None
            body = r.json()
            data = body.get("data") if isinstance(body, dict) else None
            if data is None and isinstance(body, dict):
                return []
            if not isinstance(data, list):
                log.warning("prices_bad_shape: %s", type(body).__name__)
                return None
            return [e for e in data if isinstance(e, dict)]
        except (httpx.HTTPError, ValueError) as e:
            log.warning("prices_fetch_failed: %s", e)
            return None

    def _start_fetch(self):
        """Single-flight: at most one snapshot download at a time. The worker fills the
        cache itself, so a download that outlives the caller's wait still serves the next
        question. Returns the (event, holder) of the flight."""
        with self._lock:
            if self._flight is not None:
                return self._flight
            flight = self._flight = (threading.Event(), [None])
        event, holder = flight

        def work() -> None:
            try:
                data = self._fetch(FETCH_TIMEOUT_S)
                if data is not None:
                    with self._lock:
                        self._cache, self._cache_t = data, time.monotonic()
                holder[0] = data
            except Exception as e:  # noqa: BLE001  never let the worker die silently
                log.warning("prices_worker: %s", e)
            finally:
                with self._lock:
                    self._flight = None
                event.set()

        threading.Thread(target=work, daemon=True, name="psxi-fetch").start()
        return flight

    def warm(self) -> None:
        """Start the snapshot download in the background (startup), never waits."""
        if not self.available():
            return
        with self._lock:
            if self._cache is not None and time.monotonic() - self._cache_t < CACHE_TTL_S:
                return
        self._start_fetch()

    def _market(self, timeout: float) -> list[dict] | None:
        with self._lock:
            if self._cache is not None and time.monotonic() - self._cache_t < CACHE_TTL_S:
                return self._cache
        event, holder = self._start_fetch()
        if not event.wait(timeout):
            log.warning("prices_timeout")
            return None
        return holder[0]

    @staticmethod
    def _match(item: str, data: list[dict]) -> dict | None:
        q = item.strip().lower()
        for e in data:
            if (e.get("itemName") or "").lower() == q:
                return e
        best, score = None, 0.0
        for e in data:
            s = fuzz.ratio(q, (e.get("itemName") or "").lower())
            if s > score:
                best, score = e, s
        return best if score >= FUZZY_MIN else None

    def lookup(self, item: str, timeout: float) -> PriceInfo | None:
        if not self.available():
            return None
        data = self._market(timeout)
        if not data:
            return None
        e = self._match(item, data)
        if e is None:
            return None
        return self._info(e)

    def exact_prices(self, names, timeout: float) -> dict[str, PriceInfo]:
        """One snapshot, no fuzzy matching or item names sent to the server."""
        if not self.available():
            return {}
        wanted = {name.casefold() for name in names}
        return {row["itemName"].casefold(): self._info(row)
                for row in self._market(timeout) or ()
                if (row.get("itemName") or "").casefold() in wanted}

    @staticmethod
    def _info(e):
        ah = e.get("ah") or {}
        single, stack = ah.get("single") or {}, ah.get("stack") or {}
        return PriceInfo(
            item=e["itemName"],
            median=single.get("median"),
            stack_median=stack.get("median"),
            last_sale_iso=single.get("lastSaleDate") or stack.get("lastSaleDate"),
            url=ITEM_URL.format(id=e.get("itemId")),
            stock=_int_or_none(ah.get("currentStock")),
            category=_category(e.get("categorySlug")),
        )


def _int_or_none(v) -> int | None:
    if isinstance(v, bool):
        return None
    try:
        return int(v) if v is not None else None
    except (TypeError, ValueError):
        return None


def _category(slug) -> str | None:
    """"food-ingredients" / "food/ingredients" -> "Food / Ingredients"."""
    if not isinstance(slug, str) or not slug.strip():
        return None
    parts = [p for p in slug.replace("_", "-").replace("/", " / ").split(" / ") if p.strip()]
    return " / ".join(p.strip().replace("-", " ").title() for p in parts)[:60] or None
