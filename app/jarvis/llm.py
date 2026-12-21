"""Ollama streaming chat client (cancellable) and a streaming sentence splitter."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
import queue
import re
import threading
from typing import Iterator

import httpx

from jarvis.logs import get_logger

log = get_logger(__name__)

NUM_CTX = 4096
REPLY_RESERVE = 700  # tokens kept free for the reply
CHARS_PER_TOKEN = 3.5  # rough, on purpose a little pessimistic for French + game names
STATS_EVERY_S = 60.0
OPTIONS = {"temperature": 0.2, "num_ctx": NUM_CTX}


def estimate_tokens(text: str) -> int:
    return math.ceil(len(text or "") / CHARS_PER_TOKEN)
KEEP_ALIVE = "30m"
_POLL_S = 0.02


class ToolsUnsupported(RuntimeError):
    """The model cannot call tools (Ollama answers 400 "does not support tools")."""


class LLM:
    def __init__(self, url: str, model: str, transport: httpx.BaseTransport | None = None,
                 read_timeout: float = 60.0, keep_alive: str | int = KEEP_ALIVE, cpu_threads: int = 0):
        self.url = url.rstrip("/")
        self.model = model
        self.cpu_threads = cpu_threads
        self.keep_alive = keep_alive  # main: config value (-1 = stay loaded) unless paused
        self._transport = transport
        self._timeout = httpx.Timeout(connect=2.0, read=read_timeout, write=10.0, pool=2.0)
        self.stats_path: Path | None = None  # main: data_dir/llm_stats.json (Diagnostic)
        self._max_prompt = 0
        self._stats_at = 0.0

    def _payload(self, messages: list[dict]) -> dict:
        p = {"model": self.model, "messages": messages, "stream": True,
             "keep_alive": self.keep_alive, "options": dict(OPTIONS)}
        if self.cpu_threads:
            p["options"]["num_thread"] = self.cpu_threads
        # Bound voice latency on supported thinking models.
        if "qwen3" in self.model.lower() or self.model.lower().split(":")[0] == "gemma4":
            p["think"] = False
        return p

    def gear_intent(self, question: str, cancel: threading.Event) -> str:
        """Bounded local classification. Only an action, never model-generated item facts."""
        if cancel.is_set() or httpx.URL(self.url).host not in {"localhost", "127.0.0.1", "::1"}:
            return ""
        choices = ["read", "upgrade", "other"]
        payload = self._payload([
            {"role": "system", "content": "The last topic was equipped gear. Classify this follow-up. "
             "read means name the equipped items. upgrade means evaluate, keep, or replace them. "
             "Anything else, including buying, obtaining or unclear questions, is other."},
            {"role": "user", "content": question[:300]},
        ])
        payload.update(stream=False, format={"type": "object", "required": ["intent"],
                       "properties": {"intent": {"type": "string", "enum": choices}}})
        payload["options"].update(temperature=0, num_predict=16)
        try:
            with httpx.Client(timeout=1.2, transport=self._transport, trust_env=False) as client:
                res = client.post(self.url + "/api/chat", json=payload)
                res.raise_for_status()
                label = json.loads(res.json()["message"]["content"])["intent"]
                if label in ("read", "upgrade") and not cancel.is_set():
                    return label
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            pass
        return ""
    def _once(self, payload: dict, timeout_s: float) -> httpx.Response:
        timeout = httpx.Timeout(connect=2.0, read=timeout_s, write=10.0, pool=2.0)
        with httpx.Client(timeout=timeout, transport=self._transport) as c:
            return c.post(self.url + "/api/chat", json=payload)

    def chat_json(self, messages: list[dict], schema: dict, timeout_s: float = 2.5,
                  num_predict: int = 120) -> dict | None:
        """One answer constrained to `schema` (Ollama structured output), parsed. None on any
        failure (HTTP, timeout, not a JSON object): the caller then takes its usual path."""
        p = self._payload(messages)
        p["stream"], p["format"] = False, schema
        p["options"] = {**p["options"], "temperature": 0, "num_predict": num_predict}
        try:
            r = self._once(p, timeout_s)
            r.raise_for_status()
            out = json.loads((r.json().get("message") or {}).get("content") or "")
        except Exception as e:  # noqa: BLE001
            log.info("chat_json failed: %s", e)
            return None
        return out if isinstance(out, dict) else None

    def chat_tools(self, messages: list[dict], tools: list[dict], timeout_s: float = 15.0) -> dict:
        """One assistant message (content and/or tool_calls). ToolsUnsupported when the model
        cannot call tools; other errors raise as they are."""
        p = self._payload(messages)
        p["stream"] = False
        if tools:
            p["tools"] = tools
        r = self._once(p, timeout_s)
        if r.status_code == 400 and "does not support tools" in r.text:
            raise ToolsUnsupported(self.model)
        r.raise_for_status()
        data = r.json()
        self._prompt_tokens(data.get("prompt_eval_count"))
        return data.get("message") or {}

    def stream(self, messages: list[dict], cancel: threading.Event) -> Iterator[str]:
        """Yield content tokens; return within ~20 ms once `cancel` is set.

        The HTTP read runs in a pump thread: closing a socket from another thread does not
        reliably unblock a pending read, so the caller never waits on the socket. The pump
        drops the connection at the next chunk, which makes Ollama abort the generation.
        Connection errors propagate (httpx.ConnectError) so the caller can say Ollama is down.
        """
        if cancel.is_set():
            return
        q: queue.Queue = queue.Queue()
        abandon = threading.Event()
        payload = self._payload(messages)

        def pump() -> None:
            try:
                with httpx.Client(timeout=self._timeout, transport=self._transport) as client:
                    with client.stream("POST", self.url + "/api/chat", json=payload) as resp:
                        resp.raise_for_status()
                        for line in resp.iter_lines():
                            if cancel.is_set() or abandon.is_set():
                                return
                            if not line.strip():
                                continue
                            msg = json.loads(line)
                            if msg.get("error"):
                                raise RuntimeError(f"ollama: {msg['error']}")
                            tok = (msg.get("message") or {}).get("content") or ""
                            if tok:
                                q.put(("tok", tok))
                            if msg.get("done"):
                                self._prompt_tokens(msg.get("prompt_eval_count"))
                                return
            except Exception as e:  # noqa: BLE001
                q.put(("err", e))
            finally:
                q.put(("end", None))

        threading.Thread(target=pump, daemon=True, name="llm-pump").start()
        try:
            while True:
                try:
                    kind, val = q.get(timeout=_POLL_S)
                except queue.Empty:
                    if cancel.is_set():
                        return
                    continue
                if cancel.is_set() or kind == "end":
                    return
                if kind == "err":
                    raise val
                yield val
        finally:
            abandon.set()

    def _prompt_tokens(self, n) -> None:
        """Logs the prompt size Ollama reports; keeps the max for the Diagnostic."""
        if not isinstance(n, int):
            return
        log.info("llm prompt_tokens=%d num_ctx=%d", n, NUM_CTX)
        if n <= self._max_prompt:
            return
        first = self._max_prompt == 0
        self._max_prompt = n
        now = time.monotonic()
        if self.stats_path is None or (not first and now - self._stats_at < STATS_EVERY_S):
            return
        self._stats_at = now
        try:
            old = json.loads(self.stats_path.read_text(encoding="utf-8")) if self.stats_path.exists() else {}
            if n > int(old.get("max_prompt_tokens") or 0):
                self.stats_path.write_text(json.dumps({"max_prompt_tokens": n}), encoding="utf-8")
        except (OSError, ValueError):
            log.debug("llm stats not written", exc_info=True)

    def ping(self) -> bool:
        """True when Ollama answers and the configured model is installed."""
        try:
            with httpx.Client(timeout=2.0, transport=self._transport) as c:
                r = c.get(self.url + "/api/tags")
                r.raise_for_status()
                names = {m.get("name", "") for m in r.json().get("models", [])}
        except Exception as e:  # noqa: BLE001
            log.warning("ollama ping failed: %s", e)
            return False
        want = self.model if ":" in self.model else self.model + ":latest"
        ok = want in names or self.model in names
        if not ok:
            log.warning("ollama model %s not installed (have: %s)", self.model, sorted(names))
        return ok


# ---- sentence splitting ------------------------------------------------------
_BOUNDARY = re.compile(r"[.!?…]+[\"')\]]*(?=\s)|\n+")
_ABBREV = {"e.g", "i.e", "vs", "approx", "lv", "lvl", "cf", "mr", "mrs", "dr", "p.ex"}
_LAST_WORD = re.compile(r"([\w.]+)[.!?…]*$")
FLUSH_CHARS = 160  # a pending sentence longer than this is spoken up to its last comma
_COMMA = re.compile(r",(?=\s)")  # "1,000" has no space after the comma: never cut there
_MIN_FRAGMENT = 40


def _is_abbrev(before: str) -> bool:
    m = _LAST_WORD.search(before)
    return bool(m) and m.group(1).rstrip(".").lower() in _ABBREV


def split_sentences(tokens: Iterator[str]) -> Iterator[str]:
    """Group streamed tokens into sentences.

    Splits after `. ! ?` (or `…`) followed by whitespace, or on a newline; the tail is
    yielded at the end. `1.5` never splits (no space), nor `e.g.` / `i.e.` (abbreviations);
    `F-8.` ends a sentence intact. A pending sentence longer than FLUSH_CHARS is yielded up to
    and including its last comma followed by a space (so long answers start speaking sooner);
    such a fragment ends with ",".
    """
    buf = ""
    for tok in tokens:
        buf += tok
        start = 0
        while True:
            m = _BOUNDARY.search(buf, start)
            if not m:
                break
            end = m.end()
            if m.group(0)[0] != "\n" and _is_abbrev(buf[:m.start() + 1]):
                start = end
                continue
            sent = buf[:end].strip()
            buf = buf[end:].lstrip()
            start = 0
            if sent:
                yield sent
        if len(buf) > FLUSH_CHARS:
            cuts = [m.start() for m in _COMMA.finditer(buf) if m.start() >= _MIN_FRAGMENT]
            if cuts:
                frag = buf[:cuts[-1] + 1].strip()
                buf = buf[cuts[-1] + 1:].lstrip()
                yield frag
    tail = buf.strip()
    if tail:
        yield tail
