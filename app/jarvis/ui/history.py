"""Chat history: the last 300 turns in data/history.jsonl, plus the recorder that builds a turn
from the answer pipeline's events (question, say, detail, map, done / interrupted).

The file is append-only; once it holds more than MAX_TURNS lines it is rewritten atomically
(temp file + replace, with the PermissionError retry of settings.py). Only whitelisted fields
are stored, and any known secret (the PSXI token) is scrubbed from every string.
"""
from __future__ import annotations

import json
import queue
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from jarvis.logs import get_logger
from jarvis.settings import _atomic_write

log = get_logger(__name__)

MAX_TURNS = 300
BADGES = {1: "horizon", 2: "base"}
TURN_KEYS = ("lang", "question", "spoken", "detail_md", "route")


class HistoryStore:
    """In-memory list (last max_turns) + a single writer thread for the file, so add() and
    clear() never wait for the disk. The file is appended to; once it holds more than
    max_turns + TRIM_SLACK lines it is rewritten atomically down to max_turns."""

    TRIM_SLACK = 30

    def __init__(self, path: Path, secrets: Optional[Callable[[], Iterable[str]]] = None,
                 max_turns: int = MAX_TURNS):
        self.path = Path(path)
        self._secrets = secrets
        self._max = max_turns
        self._lock = threading.RLock()
        self._q: queue.Queue = queue.Queue()
        self._writer: Optional[threading.Thread] = None
        self._disk_lines = 0
        self._need_nl = False
        self._turns: list[dict] = self._load()
        self._next = max((t["id"] for t in self._turns if isinstance(t.get("id"), int)),
                         default=0) + 1

    def _load(self) -> list[dict]:
        out: list[dict] = []
        try:
            raw = self.path.read_bytes()
        except FileNotFoundError:
            return out
        except OSError as e:
            log.warning("history unreadable: %s", e)
            return out
        self._need_nl = bool(raw) and not raw.endswith(b"\n")
        lines = raw.decode("utf-8", errors="replace").splitlines()
        self._disk_lines = len(lines) + (1 if self._need_nl else 0)
        for line in lines:
            try:
                t = json.loads(line)
            except ValueError:
                continue
            if isinstance(t, dict):
                out.append(t)
        return out[-self._max:]

    def _scrub(self, v: Any) -> Any:
        try:
            secrets = [s for s in (self._secrets() if self._secrets else []) if s]
        except Exception:  # noqa: BLE001
            secrets = []
        if not secrets:
            return v

        def walk(x):
            if isinstance(x, str):
                for s in secrets:
                    x = x.replace(s, "***")
                return x
            if isinstance(x, list):
                return [walk(i) for i in x]
            if isinstance(x, dict):
                return {k: walk(i) for k, i in x.items()}
            return x
        return walk(v)

    @staticmethod
    def _clean(t: dict) -> dict:
        src = []
        for s in (t.get("sources") or []):
            if isinstance(s, dict):
                src.append({"title": str(s.get("title", "")), "url": str(s.get("url", "")),
                            "badge": str(s.get("badge", ""))})
        m = t.get("map")
        mp = ({"zone": str(m.get("zone", "")), "cells": [str(c) for c in (m.get("cells") or [])]}
              if isinstance(m, dict) and m.get("zone") else None)
        if mp and isinstance(m.get("targets"), list) and m["targets"]:
            mp["targets"] = [str(name) for name in m["targets"]]
        places = [{"zone": str(p["zone"]), "cells": [str(c) for c in p.get("cells") or []],
                   "targets": [str(s) for s in p.get("targets") or []]}
                  for p in (t.get("places") or []) if isinstance(p, dict) and p.get("zone")]
        return {**({"places": places} if places else {}),
                "lang": str(t.get("lang") or ""), "question": str(t.get("question") or ""),
                "spoken": str(t.get("spoken") or ""), "detail_md": str(t.get("detail_md") or ""),
                "sources": src, "map": mp, "route": str(t.get("route") or ""),
                "interrupted": bool(t.get("interrupted")), "error": bool(t.get("error"))}

    # -- writer thread
    def _submit(self, job: tuple) -> None:
        if self._writer is None:
            self._writer = threading.Thread(target=self._run, daemon=True, name="history-writer")
            self._writer.start()
        self._q.put(job)

    def _run(self) -> None:
        while True:
            job = self._q.get()
            if job is None:  # close(): everything queued before it has been written
                self._q.task_done()
                return
            try:
                if job[0] == "append":
                    self._do_append(job[1])
                else:
                    self._do_rewrite(job[1])
            except Exception as e:  # noqa: BLE001
                log.warning("history not written: %s", e)
            finally:
                self._q.task_done()

    def _do_append(self, line: str) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8", newline="\n") as fh:
            if self._need_nl:
                fh.write("\n")
                self._need_nl = False
            fh.write(line + "\n")

    def _do_rewrite(self, turns: list) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write(self.path, "".join(json.dumps(t, ensure_ascii=False) + "\n" for t in turns))
        self._need_nl = False

    def flush(self) -> None:
        self._q.join()

    def close(self, timeout: float = 2.0) -> None:
        """Writes what is still queued, then stops the writer thread (waits at most `timeout` s).
        Call it once at app shutdown (T10); add() after close() is kept in memory only."""
        w = self._writer
        if w is None or not w.is_alive():
            return
        self._q.put(None)
        w.join(timeout)
        self._writer = None

    def add(self, turn: dict) -> dict:
        with self._lock:
            t = self._scrub(self._clean(turn))
            t = {"id": self._next, "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), **t}
            self._next += 1
            self._turns.append(t)
            if len(self._turns) > self._max:
                self._turns = self._turns[-self._max:]
            self._disk_lines += 1  # lines the file will hold once the queue is drained
            if self._disk_lines > self._max + self.TRIM_SLACK:
                self._disk_lines = len(self._turns)
                self._submit(("rewrite", list(self._turns)))  # same queue: stays in order
            else:
                self._submit(("append", json.dumps(t, ensure_ascii=False)))
            return t

    def page(self, limit: int = 50, before: Optional[int] = None) -> dict:
        """The `limit` newest turns older than id `before`, oldest first."""
        with self._lock:
            pool = [t for t in self._turns if isinstance(t.get("id"), int)
                    and (before is None or t["id"] < before)]
            chosen = pool[-limit:] if limit > 0 else []
            return {"turns": list(chosen), "more": len(pool) > len(chosen)}

    def clear(self) -> None:
        with self._lock:
            self._turns = []
            self._disk_lines = 0
            self._submit(("rewrite", []))


class TurnRecorder:
    """Folds pipeline events into turns. on_turn(turn_dict) is called when one is stored."""

    def __init__(self, store: HistoryStore, on_turn: Optional[Callable[[dict], None]] = None):
        self.store = store
        self.on_turn = on_turn
        self._cur: Optional[dict] = None
        self._lock = threading.Lock()

    def _finish(self, interrupted: bool) -> Optional[dict]:
        cur, self._cur = self._cur, None
        if cur is None:
            return None
        cur["interrupted"] = cur["interrupted"] or interrupted
        cur["spoken"] = " ".join(cur.pop("_say"))
        return self.store.add(cur)

    def feed(self, ev: dict) -> None:
        typ = ev.get("type")
        saved = None
        with self._lock:
            if typ == "question":
                saved = self._finish(True)  # a new question cut the previous turn short
                self._cur = {"question": str(ev.get("text", "")), "lang": ev.get("lang", ""),
                             "route": ev.get("route", ""), "_say": [], "detail_md": "",
                             "sources": [], "map": None, "interrupted": False, "error": False}
            elif self._cur is None:
                return
            elif typ == "say":
                if ev.get("text"):
                    self._cur["_say"].append(str(ev["text"]))
            elif typ == "detail":
                self._cur["detail_md"] = str(ev.get("markdown", ""))
                if ev.get("places"):
                    self._cur["places"] = ev["places"]
                self._cur["sources"] = [
                    {"title": s.get("title", ""), "url": s.get("url", ""),
                     "badge": s.get("badge") or BADGES.get(s.get("rank"), "base")}
                    for s in (ev.get("sources") or []) if isinstance(s, dict)]
            elif typ == "map":
                self._cur["map"] = {"zone": ev.get("zone", ""), "cells": list(ev.get("cells") or []),
                                    "targets": list(ev.get("targets") or [])}
            elif typ == "done":
                if ev.get("route") and not self._cur["route"]:
                    self._cur["route"] = ev["route"]
                saved = self._finish(False)
            elif typ == "interrupted":
                saved = self._finish(True)
            elif typ == "error":
                self._cur["error"] = True
                saved = self._finish(False)
        if saved is not None and self.on_turn:
            self.on_turn(saved)
