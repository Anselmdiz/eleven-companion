"""User settings editable from the window: schema, validation, atomic config.toml writes.

- Only keys of SCHEMA can be written; anything else raises SettingsError (HTTP 400).
- config.toml is rewritten through tomlkit, so comments and order survive, then swapped in
  atomically (temp file + os.replace).
- The PSXI token never goes to config.toml: it lives in secrets.toml next to it, is never
  logged, and load_settings() only says whether one is set (psxi_token_set).
"""
from __future__ import annotations

import json
import os
import re
import tempfile
import threading
import time
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from jarvis.logs import get_logger
from jarvis.voices import ENGLISH, valid_speaker

log = get_logger(__name__)

SECRETS_FILE = "secrets.toml"
SECRET_KEYS = ("psxi_token",)
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")
_LOCK = threading.RLock()  # one read-modify-write of config.toml / secrets.toml at a time
REPLACE_TRIES, REPLACE_WAIT_S = 5, 0.05  # Windows: AV / indexer can hold the file briefly


class SettingsError(ValueError):
    """A change was refused (unknown key or bad value)."""


@dataclass(frozen=True)
class Field:
    type: type
    default: Any
    choices: tuple | None = None
    min: float | None = None
    max: float | None = None
    nonempty: bool = False
    restart: bool = False  # True: applied at next start only
    secret: bool = False


SCHEMA: dict[str, Field] = {
    "hotkey": Field(str, "scroll_lock", nonempty=True),
    "controller_bindings": Field(list, []),
    "input_device": Field(str, ""),  # "" = system default (communications mic)
    "output_device": Field(str, ""),  # "" = system default, "communications" = follow it
    "voice_speaker": Field(int, 0, min=0),
    "voice_en": Field(str, "en_GB-alan-medium", choices=tuple(ENGLISH)),
    "tts_volume": Field(float, 1.0, min=0.0, max=2.0),
    "tts_length_scale": Field(float, 1.0, min=0.5, max=2.0),
    "language": Field(str, "en", choices=("en",)),
    "gaming_mode": Field(bool, False, restart=True),
    "llm_model": Field(str, "qwen3:8b", nonempty=True),
    "whisper_model": Field(str, "auto", choices=("auto", "base", "small", "medium", "large-v3-turbo"),
                           restart=True),
    "whisper_device": Field(str, "auto", choices=("auto", "cuda", "vulkan", "cpu"), restart=True),
    # what you say shows while you speak: auto = only when Whisper runs on the GPU
    "live_transcript": Field(str, "auto", choices=("auto", "on", "off")),
    # the player's own corrections of what Whisper hears: "rondfort = Ronfaure ; ..."
    "vocabulary": Field(str, ""),
    "answer_length": Field(str, "normal", choices=("short", "normal", "long", "full")),
    "always_speak": Field(bool, False),  # typed questions and page buttons answered aloud too
    "achievement_voice": Field(bool, True),
    "achievement_banner": Field(bool, True),
    "achievement_overlay": Field(bool, True),
    "achievement_chime": Field(bool, True),
    "achievement_corner": Field(str, "bottom-right", choices=("top-left", "top-right", "bottom-left", "bottom-right")),
    "ai_understanding": Field(bool, True),  # step 3: the AI translates questions and uses tools  # typed questions and page buttons answered aloud too
    "psxi_token": Field(str, "", secret=True),
    "character_name": Field(str, ""),
    "always_on_top": Field(bool, False),
    "start_with_windows": Field(bool, False),
    "duck_game_audio": Field(bool, False),
    "map_grid_cols": Field(int, 15, min=4, max=26),
    "map_grid_rows": Field(int, 15, min=4, max=26),
}
# read-only values shown by the window (not editable through POST /settings)
READ_ONLY = ("ollama_url", "ui_port")


def _check(key: str, value: Any) -> Any:
    f = SCHEMA.get(key)
    if f is None:
        raise SettingsError(f"unknown setting {key!r}")
    if f.type is float and isinstance(value, int) and not isinstance(value, bool):
        value = float(value)
    if f.type is not bool and isinstance(value, bool) or not isinstance(value, f.type):
        raise SettingsError(f"{key}: expected {f.type.__name__}")
    if key == "controller_bindings":
        from jarvis.controllers import validate_bindings
        try:
            return validate_bindings(value)
        except ValueError as exc:
            raise SettingsError(str(exc)) from exc
    if f.type is str:
        value = value.strip()
        if _CONTROL.search(value):
            raise SettingsError(f"{key}: control characters are not allowed")
        if f.nonempty and not value:
            raise SettingsError(f"{key}: must not be empty")
        if len(value) > 200:
            raise SettingsError(f"{key}: too long")
    if f.choices is not None and value not in f.choices:
        raise SettingsError(f"{key}: must be one of {', '.join(f.choices)}")
    if f.min is not None and value < f.min or f.max is not None and value > f.max:
        raise SettingsError(f"{key}: must be between {f.min} and {f.max}")
    return value


def validate(changes: dict) -> dict:
    if not isinstance(changes, dict):
        raise SettingsError("expected an object")
    clean = {k: _check(k, v) for k, v in changes.items()}
    if "voice_speaker" in clean and "voice_en" not in clean:
        raise SettingsError("Select a model with the speaker.")
    if "voice_en" in clean:
        if not valid_speaker(clean["voice_en"], clean.setdefault("voice_speaker", 0)):
            raise SettingsError("Unknown speaker for this voice.")
    return clean


def _flat(raw: dict) -> dict:
    flat: dict = {}
    for k, v in raw.items():
        if isinstance(v, dict):
            flat.update(v)
        else:
            flat[k] = v
    return flat


def _secrets_path(config_path: Path) -> Path:
    return Path(config_path).parent / SECRETS_FILE


def _read_toml(path: Path, tolerant: bool = False) -> dict:
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except tomllib.TOMLDecodeError:
        if not tolerant:
            raise
        log.warning("%s is unreadable, ignored", path.name)
        return {}


def read_psxi_token(config_path: Path) -> str:
    """For the wiring only (PriceSource). Never log the result."""
    return str(_read_toml(_secrets_path(config_path), tolerant=True).get("psxi_token", ""))


def load_settings(path: Path) -> dict:
    """Editable settings (defaults filled in) + read-only values + psxi_token_set."""
    flat = _flat(_read_toml(Path(path)))
    out: dict = {}
    for k, f in SCHEMA.items():
        if f.secret:
            continue
        v = flat.get(k, f.default)
        try:
            out[k] = _check(k, v)
        except SettingsError:
            out[k] = f.default  # a bad hand edit falls back to the default
    if out["llm_model"] == "auto":
        from jarvis.performance import hardware
        out["llm_model"] = hardware().recommended
    if not valid_speaker(out["voice_en"], out["voice_speaker"]):
        out["voice_speaker"] = 0
    for k in READ_ONLY:
        if k in flat:
            out[k] = flat[k]
    out["psxi_token_set"] = bool(read_psxi_token(path))
    return out


def _atomic_write(path: Path, text: str, private: bool = False) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        if private and os.name == "posix":
            os.chmod(tmp, 0o600)
        _replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _replace(src: str, dst: Path) -> None:
    for attempt in range(REPLACE_TRIES):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == REPLACE_TRIES - 1:
                raise
            time.sleep(REPLACE_WAIT_S)


def _render(path: Path, changes: dict) -> str:
    """Apply changes to the file's text, keeping comments (tomlkit) when possible."""
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    try:
        import tomlkit
    except ImportError:  # plain rewrite: comments are lost
        raw = tomllib.loads(text) if text else {}
        raw.update(changes)
        return "".join(f"{k} = {_toml_value(v)}\n" for k, v in _flat(raw).items())
    doc = tomlkit.parse(text)
    for k, v in changes.items():
        for tbl in doc.values():  # a key already in a one-level table stays there
            if isinstance(tbl, dict) and k in tbl:
                tbl[k] = v
                break
        else:
            doc[k] = v
    return tomlkit.dumps(doc)


def _toml_value(v: Any) -> str:
    if isinstance(v, list):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    return json.dumps(str(v), ensure_ascii=False)  # a valid TOML basic string


def achievement_account(path: Path) -> tuple[str, str]:
    data = _read_toml(_secrets_path(path), tolerant=True)
    return str(data.get("ra_user", "")), str(data.get("ra_key", ""))


def save_secrets(path: Path, values: dict) -> None:
    with _LOCK:
        sp = _secrets_path(path)
        current = _read_toml(sp)
        current.update(values)
        body = "# Local secrets of Eleven Companion. Never share this file.\n"
        body += "".join(f"{k} = {_toml_value(v)}\n" for k, v in current.items() if v != "")
        _atomic_write(sp, body, private=True)


def save_settings(path: Path, changes: dict) -> dict:
    """Validate everything first, then write. Returns {settings, changed, restart_required}."""
    path = Path(path)
    clean = validate(changes)  # raises before touching any file
    secrets = {k: v for k, v in clean.items() if SCHEMA[k].secret}
    plain = {k: v for k, v in clean.items() if not SCHEMA[k].secret}
    with _LOCK:
        if plain:
            _atomic_write(path, _render(path, plain))
        if secrets:
            save_secrets(path, secrets)
    log.info("settings saved: %s", ", ".join(sorted(clean)))  # keys only, never values
    return {
        "settings": load_settings(path),
        "changed": sorted(clean),
        "restart_required": any(SCHEMA[k].restart for k in clean),
    }


def describe_schema() -> dict:
    """For the window: choices and bounds of every field."""
    return {k: {"type": f.type.__name__, "choices": list(f.choices) if f.choices else None,
                "min": f.min, "max": f.max, "restart": f.restart}
            for k, f in SCHEMA.items()}

