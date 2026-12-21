"""Player map pins: spots the wiki gives no grid cell for (fishing, farming), pinned by hand.

- Pins live in <data_dir>/pins.json, written atomically (same helper as config.toml).
- x, y are fractions of the map image; the cell is computed with the zone's grid calibration
  (cell_of is the inverse of extract.cell_rect).
- Labels and notes are user input: stored verbatim, validated here, escaped by the page.
"""
from __future__ import annotations

import json
import math
import re
import threading
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from rapidfuzz import fuzz, process

from jarvis.knowledge import extract
from jarvis.logs import get_logger
from jarvis.settings import _atomic_write

log = get_logger(__name__)

MAX_PINS = 2000
MAX_LABEL, MAX_NOTE, MAX_ZONE = 80, 500, 80
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f]")
_ID = re.compile(r"[A-Za-z0-9_-]{1,40}")


class PinError(ValueError):
    """Invalid pin input (HTTP 400)."""


class PinNotFound(KeyError):
    pass


@dataclass(frozen=True)
class Pin:
    id: str
    zone: str
    x: float
    y: float
    label: str
    note: str
    created: str

    @property
    def cell(self) -> str | None:
        return cell_of(self.zone, self.x, self.y)

    def to_dict(self) -> dict:
        return {**asdict(self), "cell": self.cell}


def cell_of(zone: str, x: float, y: float, calibration: Path | None = None) -> str | None:
    """Fractions of the map image -> 'F-8'; None outside the grid."""
    cfg = extract.grid_config(zone, calibration)
    if not (cfg["cols"] > 0 and cfg["rows"] > 0 and cfg["x1"] > cfg["x0"] and cfg["y1"] > cfg["y0"]):
        log.warning("bad grid calibration for %r, no cell computed", zone)
        return None
    w = (cfg["x1"] - cfg["x0"]) / cfg["cols"]
    h = (cfg["y1"] - cfg["y0"]) / cfg["rows"]
    if not (cfg["x0"] <= x <= cfg["x1"] and cfg["y0"] <= y <= cfg["y1"]):
        return None
    col = min(int((x - cfg["x0"]) / w), int(cfg["cols"]) - 1)
    row = min(int((y - cfg["y0"]) / h), int(cfg["rows"]) - 1)
    if not (0 <= col < cfg["cols"] and 0 <= row < cfg["rows"]) or col >= 26:
        return None
    return f"{chr(65 + col)}-{row + 1}"


# ---------------------------------------------------------------- validation
def _text(value, name: str, lo: int, hi: int) -> str:
    if not isinstance(value, str):
        raise PinError(f"{name}: Expected text")
    value = value.strip()
    if not lo <= len(value) <= hi:
        raise PinError(f"{name}: {lo} to {hi} characters" if lo else f"{name}: {hi} characters maximum")
    if _CONTROL.search(value):
        raise PinError(f"{name}: Control characters are not allowed")
    return value


def _frac(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PinError(f"{name}: Expected a number")
    value = float(value)
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise PinError(f"{name}: must be between 0 and 1")
    return value


def _clean_fields(f: dict) -> dict:
    out: dict = {}
    if "zone" in f:
        out["zone"] = _text(f["zone"], "zone", 1, MAX_ZONE)
    if "x" in f:
        out["x"] = _frac(f["x"], "x")
    if "y" in f:
        out["y"] = _frac(f["y"], "y")
    if "label" in f:
        out["label"] = _text(f["label"], "label", 1, MAX_LABEL)
    if "note" in f:
        out["note"] = _text(f["note"], "note", 0, MAX_NOTE)
    return out


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _entry(raw) -> Pin:
    if not isinstance(raw, dict):
        raise PinError("Expected a pin object")
    pid = raw.get("id")
    if not isinstance(pid, str) or not _ID.fullmatch(pid):
        raise PinError("Invalid ID")
    created = _text(raw.get("created", ""), "created", 0, 40)
    f = _clean_fields({"zone": raw.get("zone"), "x": raw.get("x"), "y": raw.get("y"),
                       "label": raw.get("label"), "note": raw.get("note", "")})
    return Pin(id=pid, created=created or _now(), **f)


# ---------------------------------------------------------------- store
class PinStore:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._lock = threading.RLock()
        self._pins: dict[str, Pin] = {}
        self._load()

    def _load(self) -> None:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return
        except (OSError, ValueError):
            log.warning("pins.json is unreadable, ignored")
            return
        for e in raw.get("pins", []) if isinstance(raw, dict) else []:
            try:
                p = _entry(e)
                self._pins[p.id] = p
            except PinError:
                log.warning("pins.json: one invalid entry skipped")

    def _commit(self, new: dict[str, Pin]) -> None:
        """Caller holds the lock. Save the new state first, swap it in only on success, so a
        failed write leaves memory identical to the disk."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write(self.path, self._dump(new))
        self._pins = new

    @staticmethod
    def _dump(pins: dict[str, Pin]) -> str:
        return json.dumps({"version": 1, "pins": [asdict(p) for p in pins.values()]},
                          ensure_ascii=False, indent=2)

    def all(self) -> list[Pin]:
        with self._lock:
            return list(self._pins.values())

    def get(self, pid: str) -> Pin:
        with self._lock:
            try:
                return self._pins[pid]
            except KeyError:
                raise PinNotFound(pid) from None

    def add(self, zone: str, x: float, y: float, label: str, note: str = "") -> Pin:
        f = _clean_fields({"zone": zone, "x": x, "y": y, "label": label, "note": note})
        with self._lock:
            if len(self._pins) >= MAX_PINS:
                raise PinError(f"{MAX_PINS} pins maximum")
            pin = Pin(id=uuid.uuid4().hex[:12], created=_now(), **f)
            self._commit({**self._pins, pin.id: pin})
            return pin

    def update(self, id: str, **fields) -> Pin:
        unknown = set(fields) - {"zone", "x", "y", "label", "note"}
        if unknown:
            raise PinError(f"Unknown fields {', '.join(sorted(unknown))}")
        f = _clean_fields(fields)
        with self._lock:
            old = self.get(id)
            new = Pin(**{**asdict(old), **f})
            self._commit({**self._pins, id: new})
            return new

    def delete(self, id: str) -> None:
        with self._lock:
            self.get(id)
            self._commit({k: v for k, v in self._pins.items() if k != id})

    def for_zone(self, zone: str) -> list[Pin]:
        z = zone.strip().lower()
        return [p for p in self.all() if p.zone.lower() == z]

    def search(self, entity: str) -> list[Pin]:
        return self.search_span(entity)[0]

    def search_span(self, entity: str) -> tuple[list[Pin], int]:
        """Pins whose label fuzzy-matches a word run of `entity` (a name or a whole question).
        Same rules as the wiki lookup: exact = 100, fuzzy via extract._score, and two plausible
        different labels mean no answer."""
        by_label: dict[str, list[Pin]] = {}
        for p in self.all():
            by_label.setdefault(extract._norm(p.label), []).append(p)
        keys = list(by_label)
        if not keys:
            return [], 0
        known = frozenset(w for k in keys for w in k.split())
        scores: dict[str, float] = {}
        spans: dict[str, tuple[float, int]] = {}  # label -> (best score, words of that span)
        for cand in extract._candidates(entity):
            nwords = len(cand.split())
            if cand in by_label:
                scores[cand] = 100
                spans[cand] = max(spans.get(cand, (0, 0)), (100, nwords))
                continue
            for name, _s, _i in process.extract(cand, keys, scorer=fuzz.ratio,
                                                score_cutoff=70, limit=None):
                sc = extract._score(cand, name, known)
                if sc:
                    scores[name] = max(scores.get(name, 0), sc)
                    spans[name] = max(spans.get(name, (0, 0)), (sc, nwords))
        if not scores:
            return [], 0
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], -len(kv[0])))
        best, score = ranked[0]
        if score < 100 and any(s >= score - extract.AMBIGUITY_MARGIN for _n, s in ranked[1:]):
            return [], 0
        return sorted(by_label[best], key=lambda p: p.created), spans[best][1]

    # -- backup
    def export(self) -> str:
        with self._lock:
            return self._dump(self._pins)

    def import_(self, data) -> int:
        """All-or-nothing: one invalid entry rejects the whole import. Known ids are skipped.
        `data` is a JSON string or an already parsed object. Returns the number of pins added."""
        raw = data
        if isinstance(data, (str, bytes)):
            try:
                raw = json.loads(data)
            except (ValueError, RecursionError) as e:
                raise PinError(f"JSON illisible : {e}") from e
        items = raw.get("pins") if isinstance(raw, dict) else raw
        if not isinstance(items, list):
            raise PinError("expected {\"pins\": [...]}")
        if len(items) > MAX_PINS:
            raise PinError(f"{MAX_PINS} pins maximum")
        new = [_entry(e) for e in items]  # raises on the first bad one, nothing written yet
        with self._lock:
            fresh = [p for p in {p.id: p for p in new}.values() if p.id not in self._pins]
            if len(self._pins) + len(fresh) > MAX_PINS:
                raise PinError(f"{MAX_PINS} pins maximum")
            if fresh:
                self._commit({**self._pins, **{p.id: p for p in fresh}})
            return len(fresh)
