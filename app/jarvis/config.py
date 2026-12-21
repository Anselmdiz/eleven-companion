from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Config:
    hotkey: str = "scroll_lock"
    llm_model: str = "qwen3:8b"
    gaming_mode: bool = False
    embed_model: str = "nomic-embed-text"
    whisper_model: str = "auto"  # auto: large-v3-turbo on GPU, small on CPU
    whisper_device: str = "auto"  # "auto" | "cuda" | "vulkan" (AMD/Intel GPU) | "cpu"
    voice_en: str = "en_GB-alan-medium"
    voice_speaker: int = 0
    mic_preroll: bool = False  # True: mic always open, 0.5 s kept before each press
    ollama_url: str = "http://127.0.0.1:11434"
    # Ollama keep_alive for the LLM and the embed model (-1 = stay loaded: no reload delay on
    # the first question after a quiet spell). Pause unloads both whatever this says.
    ollama_keep_alive: str | int = -1
    data_dir: Path = Path("data")
    log_dir: Path = Path("logs")
    web_timeout_s: float = 8
    price_timeout_s: float = 3
    hard_cap_s: float = 15
    wiki_refresh_hours: int = 24
    ui_port: int = 8765
    # wiki-vs-web gate: cosine of the best passage (embedder-specific, re-tune when
    # embed_model changes; see .sdd/task-4b-report.md)
    relevance_min: float = 0.60
    # HorizonXI character name (public profile: jobs, levels, gear). Empty: no player context.
    character_name: str = ""


def load_config(path: Path) -> Config:
    path = Path(path)
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    # accept both flat keys and keys nested in any one-level table
    flat: dict = {}
    for k, v in raw.items():
        if isinstance(v, dict):
            flat.update(v)
        else:
            flat[k] = v
    defaults = Config()
    kwargs = {}
    for name in Config.__dataclass_fields__:
        if name in flat:
            kwargs[name] = flat[name]
    for name in ("data_dir", "log_dir"):
        p = Path(kwargs.get(name, getattr(defaults, name)))
        kwargs[name] = p if p.is_absolute() else path.parent / p
    if isinstance(kwargs.get("ollama_url"), str):
        kwargs["ollama_url"] = ipv4_localhost(kwargs["ollama_url"])
    if "voice_speaker" in kwargs:
        from jarvis.voices import valid_speaker
        if not valid_speaker(kwargs.get("voice_en", defaults.voice_en), kwargs["voice_speaker"]):
            kwargs["voice_speaker"] = 0
    if kwargs.get("llm_model") == "auto":
        from jarvis.performance import hardware
        kwargs["llm_model"] = hardware().recommended
    if kwargs.get("ollama_keep_alive") == "auto":
        from jarvis.performance import hardware
        kwargs["ollama_keep_alive"] = "2m" if kwargs.get("gaming_mode") else hardware().idle_timeout
    elif kwargs.get("gaming_mode") and kwargs.get("ollama_keep_alive", -1) == -1:
        kwargs["ollama_keep_alive"] = "2m"
    return Config(**kwargs)


def ipv4_localhost(url: str) -> str:
    """"localhost" -> 127.0.0.1: on Windows a new connection to localhost tries ::1 first and
    loses ~2 s when Ollama listens on IPv4 only (every embedding and every answer paid it)."""
    return re.sub(r"^(https?://)localhost(?=[:/]|$)", r"\g<1>127.0.0.1", url.strip(), flags=re.I)
