"""The player's own bazaar, from the public HorizonXI API.

Only ``chars/{name}/bazaar`` (public, no login). The other per-character routes
(inventory, ah, crafts, currencies, delivery box...) answer 401 and are never called.
Cached 2 minutes; on failure the last rows are kept and the status says "down".
"""
from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass, field
from typing import Callable

import httpx

from jarvis.logs import get_logger

log = get_logger(__name__)

API_BASE = "https://api.horizonxi.com/api/v1/"
USER_AGENT = "JarvisHorizonLocal/0.1"
TTL_S = 120.0
_NAME = re.compile(r"^[A-Za-z]{3,15}$")


@dataclass(frozen=True)
class BazaarRow:
    name: str
    itemid: int | None
    quantity: int
    price: int


@dataclass(frozen=True)
class BazaarResult:
    status: str  # "ok" | "not_found" | "down"
    rows: list = field(default_factory=list)
    at: float | None = None  # clock() when the rows were fetched


def _title(snake: str) -> str:
    return " ".join(w[:1].upper() + w[1:] for w in snake.split("_") if w)


def _parse(body) -> list[BazaarRow] | None:
    if not isinstance(body, dict) or not isinstance(body.get("rows"), list):
        return None
    names = body.get("itemNames") if isinstance(body.get("itemNames"), dict) else {}
    rows = []
    for r in body["rows"]:
        if not isinstance(r, dict):
            continue
        iid = r.get("itemid", r.get("itemId"))
        iid = iid if isinstance(iid, int) and not isinstance(iid, bool) and iid >= 0 else None
        name = names.get(str(iid)) if iid is not None else None
        name = str(name) if name else _title(str(r.get("name") or ""))
        try:
            qty, price = int(r.get("quantity", 1)), int(r.get("bazaar", r.get("price", 0)))
        except (TypeError, ValueError):
            continue
        if name:
            rows.append(BazaarRow(name, iid, qty, price))
    return rows


class CharBazaar:
    def __init__(self, client: httpx.Client | None = None, ttl_s: float = TTL_S,
                 clock: Callable[[], float] = time.monotonic):
        self._client, self.ttl_s, self.clock = client, ttl_s, clock
        self._cache: dict[str, BazaarResult] = {}
        self._lock = threading.Lock()

    def get(self, name: str, force: bool = False, timeout: float = 5.0) -> BazaarResult:
        name = (name or "").strip().capitalize()
        if not _NAME.fullmatch(name):
            return BazaarResult("not_found")
        with self._lock:
            hit = self._cache.get(name)
            if hit and hit.status == "ok" and not force and self.clock() - (hit.at or 0) < self.ttl_s:
                return hit
        res = self._fetch(name, timeout, hit)
        with self._lock:
            self._cache[name] = res
        return res

    def _fetch(self, name: str, timeout: float, previous: BazaarResult | None) -> BazaarResult:
        c = self._client or httpx.Client(headers={"User-Agent": USER_AGENT},
                                         timeout=httpx.Timeout(timeout), follow_redirects=False)
        try:
            r = c.get(f"{API_BASE}chars/{name}/bazaar",
                      headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
            if r.status_code == 404 or (r.status_code == 200 and not r.content.strip()):
                return BazaarResult("not_found")
            if r.status_code != 200:
                raise httpx.HTTPError(f"HTTP {r.status_code}")
            rows = _parse(r.json())
            if rows is None:
                return BazaarResult("not_found")
            return BazaarResult("ok", rows, self.clock())
        except (httpx.HTTPError, ValueError) as e:
            log.info("bazaar %s unavailable: %s", name, e)
            return BazaarResult("down", previous.rows if previous else [],
                                previous.at if previous else None)
        finally:
            if self._client is None:
                c.close()
