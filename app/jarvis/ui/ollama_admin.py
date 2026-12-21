"""Default model management through Ollama's HTTP API (used when no hook is wired)."""
from __future__ import annotations

import json
from typing import Callable

import httpx

VRAM_WARN_BYTES = 7 * 10**9  # above this a model no longer leaves room for Whisper + Piper on 12 GB


def fetch_tags(url: str) -> list[dict]:
    r = httpx.get(f"{url.rstrip('/')}/api/tags", timeout=3)
    r.raise_for_status()
    return r.json().get("models", [])


def describe(models: list[dict], current: str | None = None) -> list[dict]:
    out = []
    for m in models:
        size = int(m.get("size") or 0)
        out.append({"name": m.get("name") or m.get("model", "?"), "size": size,
                    "size_gb": round(size / 1e9, 1), "vram_warning": size > VRAM_WARN_BYTES,
                    "current": (m.get("name") or m.get("model")) == current})
    return sorted(out, key=lambda m: m["name"])


def pull(url: str, name: str, progress: Callable[[dict], None]) -> None:
    """Streams POST /api/pull; progress gets {status, completed, total}."""
    with httpx.stream("POST", f"{url.rstrip('/')}/api/pull", json={"model": name, "stream": True},
                      timeout=httpx.Timeout(10, read=None)) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line.strip():
                continue
            msg = json.loads(line)
            if "error" in msg:
                raise RuntimeError(msg["error"])
            progress({"status": msg.get("status", ""), "completed": msg.get("completed"),
                      "total": msg.get("total")})


def delete(url: str, name: str) -> None:
    r = httpx.request("DELETE", f"{url.rstrip('/')}/api/delete", json={"model": name}, timeout=10)
    r.raise_for_status()


def unload(url: str, name: str) -> None:
    """keep_alive=0 frees the model's VRAM now."""
    httpx.post(f"{url.rstrip('/')}/api/generate", json={"model": name, "keep_alive": 0},
               timeout=10).raise_for_status()


def unload_embed(url: str, name: str) -> None:
    """Embedding models do not serve /api/generate: unload through /api/embed."""
    httpx.post(f"{url.rstrip('/')}/api/embed",
               json={"model": name, "input": [], "keep_alive": 0}, timeout=10).raise_for_status()
