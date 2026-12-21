"""Item icons for the Personnage tab, served from 127.0.0.1 (never hotlinked).

The official site draws icons from sprite sheets: an index (public API
``items/sprites``: cols, iconSize, cellSize, gutter, sprites[itemid] = [sheet, col, row])
and one PNG per sheet (``horizonxi.com/sprites/<sheet>.png``). Both are cached in
data_dir/icons/ and refetched at most once every 7 days (a failure backs off for an hour
and the stale cache keeps serving). Each icon is cropped from its sheet on demand.
"""
from __future__ import annotations

import io
import json
import re
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Callable

import httpx
from PIL import Image

from jarvis.logs import get_logger
from jarvis.settings import _atomic_write

log = get_logger(__name__)

INDEX_URL = "https://api.horizonxi.com/api/v1/items/sprites"
SHEET_URL = "https://horizonxi.com/sprites/{sheet}.png"
USER_AGENT = "JarvisHorizonLocal/0.1"
TTL_S = 7 * 86400.0
RETRY_S = 3600.0
HOST_BACKOFF_S = 300.0      # after one sheet failure, no sheet fetch for 5 minutes
INDEX_MAX_BYTES = 5 * 1024 * 1024
SHEET_MAX_BYTES = 8 * 1024 * 1024
MAX_SHEET_W, MAX_SHEET_H = 2048, 8192
CROP_LRU, SHEET_LRU = 512, 2
_SHEET = re.compile(r"^[A-Za-z0-9_-]{1,40}$")


def placeholder_png(size: int = 32) -> bytes:
    """A neutral dark empty slot."""
    im = Image.new("RGBA", (size, size), (34, 41, 51, 255))
    px = im.load()
    for i in range(size):
        for j in (0, size - 1):
            px[i, j] = px[j, i] = (58, 68, 82, 255)
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


class _TooBig(Exception):
    pass


class IconStore:
    """Locks: ``_state`` only guards in-memory dicts (never held during I/O); ``_index_lock``
    serialises the index refresh; one lock per sheet serialises that sheet's download, so a
    slow download never blocks icons served from another (cached) sheet."""

    def __init__(self, directory: Path, client: httpx.Client | None = None,
                 clock: Callable[[], float] = time.time):
        self.dir = Path(directory)
        self._client, self.clock = client, clock
        self._state = threading.Lock()
        self._index_lock = threading.Lock()
        self._meta_lock = threading.Lock()
        self._sheet_locks: dict[str, threading.Lock] = {}
        self._index: dict | None = None
        self._sheets: OrderedDict[str, Image.Image] = OrderedDict()
        self._crops: OrderedDict[int, bytes] = OrderedDict()
        self._fail_until: dict[str, float] = {}
        self._meta_cache: dict | None = None
        self._placeholder = placeholder_png()

    def placeholder_png(self) -> bytes:
        return self._placeholder

    # ---- cache plumbing -----------------------------------------------------
    def _meta(self) -> dict:
        with self._meta_lock:
            if self._meta_cache is None:
                try:
                    self._meta_cache = json.loads((self.dir / "meta.json").read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    self._meta_cache = {}
            return self._meta_cache

    def _set_meta(self, key: str, value: float) -> None:
        meta = self._meta()
        with self._meta_lock:
            meta[key] = value
            snapshot = json.dumps(meta)
        self.dir.mkdir(parents=True, exist_ok=True)
        _atomic_write(self.dir / "meta.json", snapshot)

    def _http(self) -> httpx.Client:
        return self._client or httpx.Client(
            headers={"User-Agent": USER_AGENT},
            timeout=httpx.Timeout(20.0, connect=4.0), follow_redirects=False)

    def _fetch(self, url: str, max_bytes: int) -> bytes | None:
        """Body (streamed, aborted past max_bytes), or None on any failure."""
        c = self._http()
        try:
            with c.stream("GET", url, headers={"User-Agent": USER_AGENT}) as r:
                if r.status_code != 200:
                    return None
                declared = r.headers.get("content-length")
                if declared and declared.isdigit() and int(declared) > max_bytes:
                    raise _TooBig
                buf = bytearray()
                for chunk in r.iter_bytes():
                    buf += chunk
                    if len(buf) > max_bytes:
                        raise _TooBig
                return bytes(buf) or None
        except _TooBig:
            log.warning("icon download over %d bytes refused: %s", max_bytes, url)
            return None
        except httpx.HTTPError as e:
            log.info("icon fetch failed: %s", e)
            return None
        finally:
            if self._client is None:
                c.close()

    def _stale(self, key: str, path: Path) -> bool:
        at = self._meta().get(key)
        return not path.exists() or at is None or self.clock() - at >= TTL_S

    def _backed_off(self, key: str) -> bool:
        with self._state:
            return self.clock() < self._fail_until.get(key, 0)

    def _back_off(self, key: str, seconds: float) -> None:
        with self._state:
            self._fail_until[key] = self.clock() + seconds

    def _load_index(self) -> dict | None:
        path = self.dir / "sprites.json"
        with self._state:
            idx = self._index
        if idx is not None and not self._stale("index_at", path):
            return idx
        with self._index_lock:
            with self._state:
                idx = self._index
            if idx is not None and not self._stale("index_at", path):
                return idx
            if self._stale("index_at", path) and not self._backed_off("index"):
                data = self._fetch(INDEX_URL, INDEX_MAX_BYTES)
                try:
                    parsed = json.loads(data) if data else None
                except ValueError:
                    parsed = None
                if isinstance(parsed, dict) and isinstance(parsed.get("sprites"), dict):
                    self.dir.mkdir(parents=True, exist_ok=True)
                    _atomic_write(path, data.decode("utf-8"))
                    self._set_meta("index_at", self.clock())
                    with self._state:  # sheets and crops are refetched / recut with the index
                        self._index = parsed
                        self._sheets.clear()
                        self._crops.clear()
                    return parsed
                self._back_off("index", RETRY_S)
            if idx is None and path.exists():  # stale or offline: keep serving the cache
                try:
                    idx = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    idx = None
                with self._state:
                    self._index = idx
            return idx

    def _decode(self, path: Path) -> Image.Image | None:
        try:
            im = Image.open(path)
            if im.width > MAX_SHEET_W or im.height > MAX_SHEET_H:
                log.warning("sprite sheet %s too large: %s", path.name, im.size)
                return None
            im = im.convert("RGBA")
            im.load()
            return im
        except (Image.DecompressionBombError, OSError, ValueError) as e:
            log.info("sprite sheet %s unreadable: %s", path.name, e)
            return None

    def _load_sheet(self, sheet: str) -> Image.Image | None:
        if not _SHEET.fullmatch(sheet):
            return None
        with self._state:
            im = self._sheets.get(sheet)
            if im is not None:
                self._sheets.move_to_end(sheet)
                return im
            lock = self._sheet_locks.setdefault(sheet, threading.Lock())
        with lock:  # network and decoding happen under this sheet's lock only
            with self._state:
                im = self._sheets.get(sheet)
            if im is not None:
                return im
            suffix = ".webp" if sheet.startswith("faces-") else ".png"
            key, path = f"sheet:{sheet}", self.dir / (sheet + suffix)
            if self._stale(key, path) and not self._backed_off("sheets") and not self._backed_off(key):
                url = SHEET_URL.format(sheet=sheet).removesuffix(".png") + suffix
                data = self._fetch(url, SHEET_MAX_BYTES)
                ok = False
                if data:
                    try:
                        probe = Image.open(io.BytesIO(data))
                        if probe.width <= MAX_SHEET_W and probe.height <= MAX_SHEET_H:
                            probe.verify()
                            ok = True
                        else:
                            log.warning("sprite sheet %s too large: %s", sheet, probe.size)
                    except (Image.DecompressionBombError, OSError, ValueError, SyntaxError) as e:
                        log.info("bad sprite sheet %s: %s", sheet, e)
                if ok:
                    self.dir.mkdir(parents=True, exist_ok=True)
                    tmp = path.with_suffix(suffix + ".tmp")
                    tmp.write_bytes(data)
                    tmp.replace(path)
                    self._set_meta(key, self.clock())
                else:
                    self._back_off(key, RETRY_S)
                    if suffix == ".png":  # missing portraits must not block equipment icons
                        self._back_off("sheets", HOST_BACKOFF_S)
            im = self._decode(path)
            if im is None:
                return None
            with self._state:
                self._sheets[sheet] = im
                while len(self._sheets) > SHEET_LRU:
                    self._sheets.popitem(last=False)
            return im

    # ---- public ---------------------------------------------------------------
    def portrait_png(self, avatar: str) -> bytes | None:
        # Public portraits use five columns, three variants per face and one final 9c.
        match = re.fullmatch(r"([EHT][fm]|G|M)([1-8][abc]|9c)", avatar[:1].upper() + avatar[1:])
        if not match:
            return None
        image = self._load_sheet("faces-" + match[1])
        if image is None or image.width != image.height or image.width % 5:
            return None
        variant = match[2]
        cell = 24 if variant == "9c" else (int(variant[0]) - 1) * 3 + "abc".index(variant[1])
        size = image.width // 5
        x, y = cell % 5 * size, cell // 5 * size
        buf = io.BytesIO()
        image.crop((x, y, x + size, y + size)).save(buf, "PNG")
        return buf.getvalue()

    def icon_png(self, itemid: int) -> bytes | None:
        """The item's icon as PNG bytes, or None when unknown/unavailable."""
        try:
            with self._state:
                hit = self._crops.get(itemid)
                if hit is not None:
                    self._crops.move_to_end(itemid)
            if hit is not None and not (self._stale("index_at", self.dir / "sprites.json")
                                        and not self._backed_off("index")):
                return hit  # a week-old cache falls through to the refresh below
            idx = self._load_index()
            pos = (idx or {}).get("sprites", {}).get(str(int(itemid)))
            if not (isinstance(pos, list) and len(pos) == 3):
                return None
            sheet = self._load_sheet(str(pos[0]))
            if sheet is None:
                return None
            icon = int(idx.get("iconSize", 32))
            cell = int(idx.get("cellSize", icon))
            gut = int(idx.get("gutter", (cell - icon) // 2))
            x, y = int(pos[1]) * cell + gut, int(pos[2]) * cell + gut
            if x < 0 or y < 0 or x + icon > sheet.width or y + icon > sheet.height:
                return None
            buf = io.BytesIO()
            sheet.crop((x, y, x + icon, y + icon)).save(buf, "PNG")
            data = buf.getvalue()
            with self._state:
                self._crops[itemid] = data
                while len(self._crops) > CROP_LRU:
                    self._crops.popitem(last=False)
            return data
        except Exception:  # noqa: BLE001
            log.exception("icon %s failed", itemid)
            return None
