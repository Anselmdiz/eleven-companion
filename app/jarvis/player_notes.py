"""What the player has told Eleven Companion about themselves (data_dir/player_notes.json).

Craft levels per character, ``{"characters": {"<name casefolded>": {"crafts": {"Fishing": 10}}}}``
(``""`` when no character is set). An old top-level ``{"crafts": ...}`` moves to the current
character on first read. The official crafts route needs a login and is never called, so
these values come from the player (said aloud, or typed in the Personnage tab).
Thread-safe, atomic writes.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Callable

from jarvis.logs import get_logger
from jarvis.settings import _atomic_write  # temp file + os.replace, retried on PermissionError

log = get_logger(__name__)

CRAFTS = ["Fishing", "Woodworking", "Smithing", "Goldsmithing", "Clothcraft", "Leathercraft",
          "Bonecraft", "Alchemy", "Cooking"]
MAX_LEVEL = 100  # 75-era craft cap
_BY_LOWER = {c.lower(): c for c in CRAFTS}


def canonical_craft(name) -> str:
    c = _BY_LOWER.get(str(name).strip().lower()) if isinstance(name, str) else None
    if c is None:
        raise ValueError(f"craft inconnu : {name!r}")
    return c


def _check_level(level) -> int:
    if isinstance(level, bool) or not isinstance(level, int) or not 0 <= level <= MAX_LEVEL:
        raise ValueError(f"Invalid level. Enter a whole number between 0 and {MAX_LEVEL}")
    return level


class PlayerNotes:
    def __init__(self, path: Path, character: Callable[[], str] | None = None):
        """character: the current character's name (Settings), read at every call."""
        self.path = Path(path)
        self._character = character
        self._lock = threading.RLock()
        self._wallet = self.path.with_suffix(".gil.json")

    def _balances(self) -> dict:
        try:
            data = json.loads(self._wallet.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        if not isinstance(data, dict):
            raise ValueError("Invalid balance format")
        return data

    def get_gil(self, name: str) -> int | None:
        with self._lock:
            try:
                amount = self._balances().get(name.strip().casefold())
            except (OSError, ValueError):
                return None
            return amount if type(amount) is int and 0 <= amount <= 2**53 - 1 else None

    def set_gil(self, name: str, amount: int | None) -> None:
        key = name.strip().casefold()
        if not key or (amount is not None and (type(amount) is not int or not 0 <= amount <= 2**53 - 1)):
            raise ValueError("Invalid character or amount")
        with self._lock:
            data = self._balances()
            if amount is None:
                data.pop(key, None)
            else:
                data[key] = amount
            self.path.parent.mkdir(parents=True, exist_ok=True)
            _atomic_write(self._wallet, json.dumps(data, indent=2))

    def _who(self) -> str:
        try:
            name = self._character() if self._character is not None else ""
        except Exception:  # noqa: BLE001
            name = ""
        return (name or "").strip().casefold()

    def _read(self) -> dict:
        """{"characters": {key: {"crafts": {...}}}}; an old top-level "crafts" is moved to the
        current character (and saved)."""
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {"characters": {}}
        except (OSError, ValueError):
            log.warning("%s is unreadable, ignored", self.path.name)
            return {"characters": {}}
        if not isinstance(raw, dict):
            return {"characters": {}}
        chars = raw.get("characters") if isinstance(raw.get("characters"), dict) else {}
        if isinstance(raw.get("crafts"), dict):
            chars.setdefault(self._who(), {"crafts": raw["crafts"]})
            data = {"characters": chars}
            try:
                self._write(data)
            except OSError:
                log.warning("could not move old craft levels to the current character")
            return data
        who = self._who()
        if who and who not in chars and isinstance(chars.get(""), dict):
            chars[who] = chars.pop("")  # levels saved before a character was set: theirs
            try:
                self._write({"characters": chars})
            except OSError:
                log.warning("could not move craft levels to the current character")
        return {"characters": chars}

    def _write(self, data: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write(self.path, json.dumps(data, ensure_ascii=False, indent=2))

    def _load(self) -> dict:
        entry = self._read()["characters"].get(self._who())
        crafts = entry.get("crafts") if isinstance(entry, dict) else None
        out: dict = {}
        for k, v in (crafts.items() if isinstance(crafts, dict) else ()):
            try:
                out[canonical_craft(k)] = _check_level(v)
            except ValueError:
                continue
        return out

    def _save(self, crafts: dict) -> None:
        data = self._read()
        entry = data["characters"].get(self._who())
        entry = dict(entry) if isinstance(entry, dict) else {}
        entry["crafts"] = crafts  # other keys (prefs) stay
        data["characters"][self._who()] = entry
        self._write(data)

    def get_pref(self, key: str) -> str | None:
        """A play preference Eleven Companion asked once ("style": "solo" / "group"), per character."""
        with self._lock:
            entry = self._read()["characters"].get(self._who())
            prefs = entry.get("prefs") if isinstance(entry, dict) else None
            v = prefs.get(key) if isinstance(prefs, dict) else None
            return v if isinstance(v, str) else None

    def set_pref(self, key: str, value: str) -> None:
        with self._lock:
            data = self._read()
            entry = data["characters"].get(self._who())
            entry = dict(entry) if isinstance(entry, dict) else {"crafts": {}}
            prefs = dict(entry.get("prefs") or {}) if isinstance(entry.get("prefs"), dict) else {}
            prefs[key] = str(value)
            entry["prefs"] = prefs
            data["characters"][self._who()] = entry
            self._write(data)

    def get_crafts(self) -> dict:
        with self._lock:
            return self._load()

    def set_craft(self, name: str, level: int) -> None:
        name, level = canonical_craft(name), _check_level(level)
        with self._lock:
            crafts = self._load()
            crafts[name] = level
            self._save(crafts)

    def clear_craft(self, name: str) -> None:
        name = canonical_craft(name)
        with self._lock:
            crafts = self._load()
            if crafts.pop(name, None) is not None:
                self._save(crafts)
