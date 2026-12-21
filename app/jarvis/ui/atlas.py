"""Read only the JSON resources from HorizonXI Wiki's public FFXIMap module."""
from __future__ import annotations

import hashlib
import json
import math
import re
import threading
import time
from pathlib import Path
from urllib.parse import quote

import httpx

from jarvis.settings import _atomic_write

ROOT = "https://horizonffxi.wiki"
MODULE = "/w/load.php?lang=en&modules=ext.FFXIMap&only=scripts&skin=timeless"
RESOURCE = re.compile(r'"mapdata/json/maps/(\d+)\.json"\s*:\s*')
WEEK = 7 * 86400


def parse_maps(source: str) -> dict:
    decoder = json.JSONDecoder()
    maps = {}
    for match in RESOURCE.finditer(source):
        page, _ = decoder.raw_decode(source, match.end())
        key = match[1]
        if not isinstance(page, dict) or not isinstance(page.get("name"), str):
            continue
        image = page.get("filename", "")
        if key != "0" and not re.fullmatch(r"[\w-]+\.(?:png|jpg)", image, re.ASCII):
            continue
        # Map bounds are x,y whereas Leaflet takes y,x. Exit polygons already use y,x.
        bounds = page.get("bounds", [[0, 0], [256, 256]])
        (west, south), (east, north) = bounds
        points = []
        for field in ("entities", "mobSpawns"):
            for row in page.get(field, []):
                if (len(row) >= 5 and isinstance(row[0], list) and row[0] and isinstance(row[1], str)
                        and min(west, east) <= row[2] <= max(west, east)
                        and min(south, north) <= row[4] <= max(south, north)):
                    points.append([row[0], row[1], row[4], row[2], *row[5:7]])
        links = {}
        for dest, link in page.get("connections", {}).items():
            if "multiple" in link:
                dest, link = "multiple", link["multiple"]
            if (dest.isdecimal() or dest == "multiple") and link.get("hover"):
                links[dest] = link
        maps[key] = dict(name=page["name"], filename=image, points=points, connections=links,
                         bounds=[[y, x] for x, y in bounds])
    if "0" not in maps or len(maps) < 2:
        raise ValueError("Missing world or zone maps")
    return maps


class RetryLater(Exception):
    """Keep waiting network requests out of the web server's worker pool."""


class Atlas:
    def __init__(self, directory: Path, client=None):
        self.directory = directory
        self.client = client
        self._catalog = None
        self._lock = threading.Lock()
        self._catalog_lock = threading.Lock()
        self._next = 0.0
        self._missing = set()
        self.last_view = float("-inf")  # monotonic time of the player's last map request

    def _fetch(self, path, limit):
        with self._lock:
            wait = self._next - time.monotonic()
            if wait > 0:
                raise RetryLater(math.ceil(wait))
            self._next = time.monotonic() + 10  # Wiki robots.txt
        stream = self.client.stream if self.client else httpx.stream
        with stream("GET", ROOT + path, timeout=15, headers={"User-Agent": "JarvisHorizonLocal/0.1"}) as r:
            r.raise_for_status()
            data = bytearray()
            for chunk in r.iter_bytes():
                if len(data) + len(chunk) > limit:
                    raise ValueError("Oversized atlas resource")
                data.extend(chunk)
            return bytes(data)

    def maps(self):
        with self._catalog_lock:
            if self._catalog is not None:
                return self._catalog
            self.directory.mkdir(parents=True, exist_ok=True)
            path = self.directory / "catalog-v1.json"
            try:
                cached = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(cached, dict) or "0" not in cached:
                    cached = None
            except (OSError, ValueError):
                cached = None
            if not cached or time.time() - path.stat().st_mtime > WEEK:
                try:
                    fresh = parse_maps(self._fetch(MODULE, 8 << 20).decode("utf-8"))
                    _atomic_write(path, json.dumps(fresh, allow_nan=False))
                    cached = fresh
                except (httpx.HTTPError, OSError, ValueError, RetryLater):
                    if not cached:
                        raise
            self._catalog = cached
            return cached

    def prefetch_world(self, max_zoom=3, sleep=time.sleep, stopped=lambda: False) -> int:
        """Downloads the world map tiles up to max_zoom once (1 + 4 + 16 + 64 at zoom 3), at the
        wiki's crawl delay, so the first Atlas view is sharp. Steps aside while the player uses
        the Atlas. Returns the number of tiles downloaded (0 when all are already cached)."""
        todo = [f"tiles/{z}/{x}/{y}.jpeg" for z in range(max_zoom + 1)
                for x in range(2 ** z) for y in range(2 ** z)]
        fetched = 0
        while todo and not stopped():
            if time.monotonic() - self.last_view < 60:
                sleep(15)
                continue
            path = todo[0]
            file = self.directory / hashlib.sha256(
                ("/w/extensions/FFXIMap/maps/" + path).encode()).hexdigest()
            if file.is_file():
                todo.pop(0)
                continue
            try:
                self.image(path, user=False)
                fetched += 1
                todo.pop(0)
            except RetryLater as wait:
                sleep(int(str(wait) or 10))
            except (OSError, ValueError, httpx.HTTPError):
                todo.pop(0)  # missing or refused: the live view will try again
        return fetched

    def image(self, path, user=True):
        if user:
            self.last_view = time.monotonic()
        tile = re.fullmatch(r"tiles/([0-6])/(\d{1,2})/(\d{1,2})\.jpeg", path)
        zone = re.fullmatch(r"zones/([\w-]+\.(?:png|jpg))", path, re.ASCII)
        photo = re.fullmatch(r"photo/(\d+)/(\d+)\.(jpg|png)", path)
        url = "/w/extensions/FFXIMap/maps/" + path
        if tile and max(int(tile[2]), int(tile[3])) < 2 ** int(tile[1]):
            pass
        elif zone and (zone[1] == "grid_overlay.png" or
                       any(zone[1] == m["filename"] for m in self.maps().values())):
            pass
        elif photo and photo[1] in self.maps():
            points = self.maps()[photo[1]]["points"]
            if int(photo[2]) >= len(points):
                raise ValueError("Unknown marker")
            name = points[int(photo[2])][1].replace(" ", "_") + "." + photo[3]
            if not re.fullmatch(r"[\w'().,!&+-]+", name):
                raise ValueError("Unsupported file title")
            # MediaWiki's public file directory convention.
            digest = hashlib.md5(name.encode(), usedforsecurity=False).hexdigest()
            url = f"/w/images/{digest[0]}/{digest[:2]}/{quote(name)}"
        else:
            raise ValueError("Unknown atlas resource")
        if url in self._missing:
            raise ValueError("Missing resource")
        self.directory.mkdir(parents=True, exist_ok=True)
        file = self.directory / hashlib.sha256(url.encode()).hexdigest()
        if file.is_file():
            return file.read_bytes()
        try:
            data = self._fetch(url, 20 << 20)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 404:
                self._missing.add(url)
                raise ValueError("Missing resource") from exc
            raise
        if not data.startswith((b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff")):
            raise ValueError("Not a map image")
        tmp = file.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(file)
        return data
