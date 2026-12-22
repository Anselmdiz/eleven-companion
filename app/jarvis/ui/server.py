"""Local web UI of Eleven Companion: FastAPI on 127.0.0.1 only, shown in a pywebview window.

Everything the window can change goes through UiHooks (wired by main.py). A hook left to
None makes its control answer 501 "not available yet" instead of failing.

Events reach the page through GET /events (SSE): PublishBus.publish(event) fans out to every
connected page; a page that does not keep up is dropped (EventSource reconnects by itself
and gets the replay of the latest events).
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import json
import queue
import re
import secrets
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Optional
from urllib.parse import urlsplit

import httpx
from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from jarvis import card as cards, voices
from jarvis.logs import get_logger
from jarvis.pins import PinError, PinNotFound, PinStore
from jarvis.settings import (SettingsError, describe_schema, load_settings, read_psxi_token,
                             save_settings, validate)
from jarvis.player_notes import CRAFTS, PlayerNotes
from jarvis.tools.char_bazaar import CharBazaar
from jarvis.ui import ollama_admin
from jarvis.ui.icons import IconStore
from jarvis.ui.atlas import Atlas, RetryLater
from jarvis.ui.history import HistoryStore, TurnRecorder

log = get_logger(__name__)

HOST = "127.0.0.1"
STATIC_DIR = Path(__file__).parent / "static"
DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "config.toml"
HELP_FILE = Path(__file__).resolve().parents[2] / "docs" / "help.md"  # app/docs/help.md
NOT_AVAILABLE = "not available yet"
DEFAULT_OLLAMA = "http://127.0.0.1:11434"  # not localhost: ::1 first costs ~2 s on Windows
UNLOAD_WAIT_S = 60.0  # model switch: the old model is unloaded once the answer in progress ends
UNLOAD_POLL_S = 0.5
MODEL_SHORTCUTS = {"normal": "qwen3:8b", "precise": "qwen3:14b"}
TOKEN_HEADER = "X-Jarvis-Token"
MAX_CLIENTS = 8
PINS_MAX_BODY = 2 * 1024 * 1024
ASK_MAX_CHARS = 500
ASK_MAX_BODY = 16 * 1024
GATE_TIMEOUT_S = 120.0  # a turn that never ends no longer blocks typed questions
_clock = time.monotonic
ERA_JOBS = ["WAR", "MNK", "WHM", "BLM", "RDM", "THF", "PLD", "DRK", "BST", "BRD", "RNG", "SAM",
            "NIN", "DRG", "SMN", "BLU", "COR", "PUP"]  # the 75-era jobs
EQUIP_SLOTS = ["main", "sub", "ranged", "ammo", "head", "neck", "ear1", "ear2", "body", "hands",
               "ring1", "ring2", "back", "waist", "legs", "feet"]
PIN_PATCH_KEYS = frozenset({"label", "note", "x", "y", "zone"})
REPLAY_TYPES = {"state", "question", "detail", "map", "error", "wiki_status", "paused", "setup"}


@dataclass
class UiHooks:
    """Callbacks into the rest of the app. Every one is optional."""
    on_update_wiki: Optional[Callable[[], None]] = None            # blocking, run in a thread
    rebuild_graph: Optional[Callable[[], None]] = None             # blocking, run in a thread
    wiki_last_update: Optional[Callable[[], Optional[str]]] = None  # ISO date or None
    list_models: Optional[Callable[[], list]] = None               # default: GET /api/tags
    pull_model: Optional[Callable[[str, Callable[[dict], None]], None]] = None  # default: /api/pull
    delete_model: Optional[Callable[[str], None]] = None           # default: /api/delete
    set_model: Optional[Callable[[str], None]] = None              # next turn uses it; unload old
    set_hotkey: Optional[Callable[[str], None]] = None             # raises ValueError if unknown
    capture_key: Optional[Callable[[float], Optional[str]]] = None  # next key name, or None
    set_controller: Optional[Callable[[list[str]], None]] = None
    capture_controller: Optional[Callable[[], str]] = None
    cancel_controller: Optional[Callable[[], None]] = None
    list_input_devices: Optional[Callable[[], list]] = None        # default: jarvis.ui.devices
    list_output_devices: Optional[Callable[[], list]] = None
    set_devices: Optional[Callable[[str, str], None]] = None       # (input name, output choice)
    set_voice: Optional[Callable[[str, Any, float, float, int], None]] = None  # lang, voice, length_scale, volume, speaker ID
    set_paused: Optional[Callable[[bool], None]] = None            # ignore hotkey + unload LLM
    check_character: Optional[Callable[[str], Optional[str]]] = None  # jobString or None
    run_diag: Optional[Callable[[bool], Any]] = None               # Iterator[str] or str
    clear_cache: Optional[Callable[[], None]] = None
    reset_conversation: Optional[Callable[[], None]] = None        # forget the follow-up context
    turn_running: Optional[Callable[[], bool]] = None              # an answer is in progress
    map_info: Optional[Callable[[str], Optional[dict]]] = None     # {image_url, box, cols, rows}
    set_on_top: Optional[Callable[[bool], None]] = None            # window always on top
    set_autostart: Optional[Callable[[bool], None]] = None         # default: HKCU Run key
    on_settings_changed: Optional[Callable[[dict], None]] = None   # every saved change (incl. token)
    ask_text: Optional[Callable[..., None]] = None                 # (text, speak=False): typed question
    prepare_text: Optional[Callable[..., Optional[Callable[[], None]]]] = None
    wiki_running: Optional[Callable[[], bool]] = None              # a wiki job started outside /update-wiki
    focus: Optional[Callable[[], None]] = None                     # bring the window to the front
    services: Optional[Callable[[], dict]] = None
    updates: Optional[Any] = None


# ---- publish bus ------------------------------------------------------------------------
class Subscriber:
    def __init__(self, max_queue: int):
        self._q: queue.Queue = queue.Queue(maxsize=max_queue)
        self.dropped = False

    def put_nowait(self, ev: dict) -> None:
        self._q.put_nowait(ev)

    def get(self, timeout: float | None = None) -> dict:
        return self._q.get(timeout=timeout)

    def get_nowait(self) -> dict:
        return self._q.get_nowait()


class TooManyClients(RuntimeError):
    pass


class PublishBus:
    """Thread-safe fan-out. publish() never blocks: a full client queue drops that client."""

    def __init__(self, max_queue: int = 200, replay: int = 50, max_clients: int = MAX_CLIENTS):
        self._subs: list[Subscriber] = []
        self._taps: list[Callable[[dict], None]] = []
        self._max_clients = max_clients
        self._replay: collections.deque = collections.deque(maxlen=replay)
        self._lock = threading.Lock()
        self._max = max_queue

    def add_tap(self, fn: Callable[[dict], None]) -> None:
        """fn(event) sees every published event (used to record chat turns); never raises out."""
        self._taps.append(fn)

    def publish(self, event: dict) -> None:
        for fn in list(self._taps):
            try:
                fn(event)
            except Exception:  # noqa: BLE001
                log.exception("bus tap failed")
        with self._lock:
            if event.get("type") == "setup":  # one progress row = one replayed event (the last)
                row = (event.get("step"), event.get("name"))
                kept = [e for e in self._replay
                        if not (e.get("type") == "setup" and (e.get("step"), e.get("name")) == row)]
                if len(kept) != len(self._replay):
                    self._replay = collections.deque(kept, maxlen=self._replay.maxlen)
            if event.get("type") in REPLAY_TYPES:
                self._replay.append(event)
            for s in list(self._subs):
                try:
                    s.put_nowait(event)
                except queue.Full:
                    s.dropped = True
                    self._subs.remove(s)
                    log.warning("ui client too slow, dropped")

    def subscribe(self, replay: bool = False) -> Subscriber:
        """replay=True: the queue starts with replay_start, the latest events, replay_end
        (the page clears its history on replay_start, so a reconnect never duplicates it)."""
        with self._lock:
            if len(self._subs) >= self._max_clients:
                raise TooManyClients(f"more than {self._max_clients} windows connected")
            s = Subscriber(max(self._max, len(self._replay) + 2))
            if replay:
                s.put_nowait({"type": "replay_start"})
                for ev in self._replay:
                    s.put_nowait(ev)
                s.put_nowait({"type": "replay_end"})
            self._subs.append(s)
        return s

    def unsubscribe(self, s: Subscriber) -> None:
        with self._lock:
            if s in self._subs:
                self._subs.remove(s)

    def client_count(self) -> int:
        with self._lock:
            return len(self._subs)

    def forget(self, pred: Callable[[dict], bool]) -> None:
        """Drops matching events from the replay (a cleared error is not shown again)."""
        with self._lock:
            kept = [e for e in self._replay if not pred(e)]
            if len(kept) != len(self._replay):
                self._replay = collections.deque(kept, maxlen=self._replay.maxlen)

    def last(self, type_: str) -> dict | None:
        with self._lock:
            for ev in reversed(self._replay):
                if ev.get("type") == type_:
                    return ev
        return None


# ---- app ----------------------------------------------------------------------------------
def _need(hook, what: str):
    if hook is None:
        raise HTTPException(501, f"{what} : {NOT_AVAILABLE}")
    return hook


def _run_bg(name: str, fn: Callable[[], None]) -> None:
    threading.Thread(target=fn, daemon=True, name=name).start()


def create_app(hooks: UiHooks, publish_bus: PublishBus, config_path: Path | None = None,
               keepalive_s: float = 15.0, map_image_dir: Path | None = None,
               allowed_hosts: Iterable[str] = ("127.0.0.1", "localhost"),
               pins_store: PinStore | None = None,
               history_store: HistoryStore | None = None,
               character_client=None, horizon_api=None, icon_store: IconStore | None = None,
               player_notes: PlayerNotes | None = None, bazaar_client: CharBazaar | None = None,
               data_dir: Path | None = None, help_path: Path | None = None,
               wiki_index=None, price_client=None,
               character_provider: Callable[[], Any] | None = None) -> FastAPI:
    """character_provider (main.py): returns the app's ONE CharacterClient (or None when no
    name is set), so the window and the answers share its cache and follow name changes."""
    cfg_path = Path(config_path) if config_path else DEFAULT_CONFIG
    bus = publish_bus
    allowed = set(allowed_hosts)
    jobs = {"wiki": threading.Lock(), "diag": threading.Lock(), "pull": threading.Lock()}
    state = {"paused": False}
    token = secrets.token_urlsafe(32)  # per launch; injected in the page, required on writes
    app = FastAPI(title="Eleven Companion", docs_url=None, redoc_url=None, openapi_url=None)
    app.state.ui_token = token

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        """Blocks DNS rebinding (Host) and cross-site writes: any non-GET request needs a
        local (or absent) Origin and the per-launch token only our own page knows."""
        host = (request.headers.get("host") or "").rsplit(":", 1)[0].strip("[]")
        if host not in allowed:
            return JSONResponse({"detail": "forbidden host"}, status_code=403)
        if request.method not in ("GET", "HEAD"):
            origin = request.headers.get("origin")
            if origin is not None and (urlsplit(origin).hostname or "") not in allowed:
                return JSONResponse({"detail": "forbidden origin"}, status_code=403)  # incl. "null"
            if not secrets.compare_digest(request.headers.get(TOKEN_HEADER, ""), token):
                return JSONResponse({"detail": "missing or bad token"}, status_code=403)
        return await call_next(request)

    def settings() -> dict:
        return load_settings(cfg_path)

    pause_lock = threading.Lock()

    def set_paused(paused: bool) -> bool:
        """Single entry for the window and the tray, so /status and the tray agree."""
        with pause_lock:
            _need(hooks.set_paused, "Pause")(bool(paused))
            state["paused"] = bool(paused)
        bus.publish({"type": "paused", "paused": bool(paused)})
        return bool(paused)

    app.state.set_paused = set_paused
    app.state.is_paused = lambda: state["paused"]

    def ollama_url() -> str:
        return str(settings().get("ollama_url") or DEFAULT_OLLAMA)

    # -- page + events
    @app.get("/")
    def index():
        html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
        html = html.replace('<meta name="jarvis-token" content="">',
                            f'<meta name="jarvis-token" content="{token}">')
        return HTMLResponse(html, headers={"Cache-Control": "no-store"})

    @app.get("/help")
    def help_doc():
        """help.md as raw text (the window escapes it before rendering). Never HTML."""
        path = Path(help_path) if help_path else HELP_FILE
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            raise HTTPException(404, "Help not found")
        return Response(text, media_type="text/markdown",
                        headers={"X-Content-Type-Options": "nosniff", "Cache-Control": "no-cache"})

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    if map_image_dir:
        app.mount("/map-images", StaticFiles(directory=map_image_dir), name="map-images")

    @app.get("/events")
    async def events(request: Request):
        try:
            sub = bus.subscribe(replay=True)
        except TooManyClients as e:
            raise HTTPException(503, str(e)) from e

        def next_event():
            try:
                return sub.get(timeout=keepalive_s)
            except queue.Empty:
                return None

        async def gen():
            try:
                yield ": connected\n\n"
                while not sub.dropped:
                    ev = await run_in_threadpool(next_event)
                    if await request.is_disconnected():
                        break
                    if ev is None:
                        yield ": keepalive\n\n"
                    else:
                        yield "data: " + json.dumps(ev, ensure_ascii=False) + "\n\n"
            except asyncio.CancelledError:
                pass
            finally:
                bus.unsubscribe(sub)

        return StreamingResponse(gen(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.get("/capabilities")
    def capabilities():
        caps = {f.name: getattr(hooks, f.name) is not None for f in fields(UiHooks)}
        for k in ("list_models", "pull_model", "delete_model", "list_input_devices",
                  "list_output_devices", "set_autostart"):
            caps[k] = True  # built-in defaults
        return caps

    @app.get("/status")
    def status():
        return {"paused": state["paused"], "clients": bus.client_count()}

    @app.get("/app-update")
    def app_update():
        from jarvis.updates import VERSION
        if hooks.updates is None:
            return {"version": VERSION, "state": "disabled", "installed": False}
        return hooks.updates.status()

    @app.post("/app-update/check")
    def check_update():
        if hooks.updates is None:
            raise HTTPException(503, "App updates unavailable")
        hooks.updates.check()
        return hooks.updates.status()

    @app.post("/app-update/install")
    def install_update(version: str):
        if hooks.updates is None:
            raise HTTPException(503, "App updates unavailable")
        if any(job.locked() for job in jobs.values()):
            raise HTTPException(409, "Wait for the current task to finish.")
        try:
            hooks.updates.install(version)
        except RuntimeError as e:
            raise HTTPException(409, str(e)) from e
        return hooks.updates.status()

    # -- map
    @app.get("/map/{zone:path}")
    def map_info(zone: str):
        info = _need(hooks.map_info, "Maps")(zone)
        if not info:
            raise HTTPException(404, f"No map for {zone}")
        s = settings()
        out = dict(info)
        out.setdefault("cols", s["map_grid_cols"])
        out.setdefault("rows", s["map_grid_rows"])
        return out

    # -- player pins (data/pins.json next to config.toml unless a store is given)
    pins = pins_store or PinStore(cfg_path.parent / "data" / "pins.json")
    app.state.pins = pins
    app.state.character_provider = character_provider
    pins_lock = threading.Lock()  # one write at a time (the store has its own lock too)

    def pin_json(p) -> dict:
        return p.to_dict()

    @app.get("/pins")
    def list_pins(zone: str | None = None):
        items = pins.for_zone(zone) if zone else pins.all()
        return {"pins": [pin_json(p) for p in items]}

    @app.get("/pins/export")
    def export_pins():
        return JSONResponse(json.loads(pins.export()), headers={
            "Content-Disposition": 'attachment; filename="jarvis-pins.json"'})

    async def pins_body(request: Request):
        """Parsed JSON body of a pins write: 413 over 2 MB, 400 on bad or too deeply nested JSON."""
        declared = request.headers.get("content-length")
        try:
            if declared is not None and int(declared) > PINS_MAX_BODY:
                raise HTTPException(413, "Request too large (2 MB maximum)")
        except ValueError as e:
            raise HTTPException(400, "Invalid Content-Length") from e
        raw = await request.body()
        if len(raw) > PINS_MAX_BODY:
            raise HTTPException(413, "Request too large (2 MB maximum)")
        try:
            return json.loads(raw)
        except (ValueError, RecursionError) as e:
            raise HTTPException(400, "Invalid JSON") from e

    def pins_write(fn, *args, **kwargs):
        try:
            with pins_lock:
                return fn(*args, **kwargs)
        except PinNotFound as e:
            raise HTTPException(404, "Pin not found") from e
        except PinError as e:
            raise HTTPException(400, str(e)) from e
        except OSError as e:
            raise HTTPException(503, f"Could not save pins.json. {e}") from e

    @app.post("/pins/import")
    async def import_pins(request: Request):
        body = await pins_body(request)
        n = await run_in_threadpool(pins_write, pins.import_, body)
        return {"imported": n, "total": len(pins.all())}

    @app.post("/pins")
    async def add_pin(request: Request):
        body = await pins_body(request)
        if not isinstance(body, dict):
            raise HTTPException(400, "Expected an object")
        p = await run_in_threadpool(pins_write, pins.add, body.get("zone"), body.get("x"),
                                    body.get("y"), body.get("label"), body.get("note", ""))
        return pin_json(p)

    @app.patch("/pins/{pin_id}")
    async def patch_pin(pin_id: str, request: Request):
        body = await pins_body(request)
        if not isinstance(body, dict):
            raise HTTPException(400, "Expected an object")
        unknown = set(body) - PIN_PATCH_KEYS
        if unknown:
            raise HTTPException(400, f"Unknown fields {', '.join(sorted(map(str, unknown)))}")
        p = await run_in_threadpool(pins_write, pins.update, pin_id, **body)
        return pin_json(p)

    @app.delete("/pins/{pin_id}")
    def delete_pin(pin_id: str):
        pins_write(pins.delete, pin_id)
        return {"deleted": pin_id}

    # -- chat history (data/history.jsonl next to config.toml unless a store is given)
    secret_cache = {"v": []}

    def refresh_secrets() -> None:
        try:
            secret_cache["v"] = [read_psxi_token(cfg_path)]
        except Exception:  # noqa: BLE001
            secret_cache["v"] = []

    refresh_secrets()
    history = history_store or HistoryStore(
        cfg_path.parent / "data" / "history.jsonl", secrets=lambda: secret_cache["v"])
    app.state.history = history
    app.state.refresh_secrets = refresh_secrets
    recorder = TurnRecorder(history, on_turn=lambda t: bus.publish({"type": "turn", "turn": t}))
    bus.add_tap(recorder.feed)

    # one turn at a time: set when a question starts (or /ask is accepted), cleared on the end
    gate = {"active": False, "seen_question": False, "since": 0.0}
    gate_lock = threading.Lock()

    def gate_tap(ev: dict) -> None:
        t = ev.get("type")
        with gate_lock:
            if t == "question":
                gate["active"] = True
                gate["seen_question"] = True
                gate["since"] = _clock()
            elif t in ("done", "interrupted"):
                gate["active"] = False
            elif t == "error" and gate["seen_question"]:
                gate["active"] = False  # a mic/STT error with no question in flight does not count

    bus.add_tap(gate_tap)

    @app.get("/history")
    def get_history(limit: str = "50", before: str | None = None):
        try:
            n = min(max(int(limit), 1), 300)
            b = int(before) if before not in (None, "") else None
        except ValueError as e:
            raise HTTPException(400, "Invalid parameter") from e
        return history.page(n, b)

    @app.delete("/history")
    def delete_history():
        history.clear()
        if hooks.reset_conversation:
            hooks.reset_conversation()  # an empty chat starts a fresh conversation for the model too
        return {"cleared": True}

    @app.post("/ask", status_code=202)
    async def ask(request: Request):
        declared = request.headers.get("content-length")
        try:
            if declared is not None and int(declared) > ASK_MAX_BODY:
                raise HTTPException(413, "Request too large")
        except ValueError as e:
            raise HTTPException(400, "Invalid Content-Length") from e
        raw = await request.body()
        if len(raw) > ASK_MAX_BODY:
            raise HTTPException(413, "Request too large")
        try:
            body = json.loads(raw)
        except (ValueError, RecursionError) as e:
            raise HTTPException(400, "Invalid JSON") from e
        if not isinstance(body, dict) or not isinstance(body.get("text"), str):
            raise HTTPException(400, "Expected text")
        text = "".join(" " if (ord(c) < 32 or ord(c) == 127) else c for c in body["text"]).strip()
        if not text:
            raise HTTPException(400, "Empty question")
        if len(text) > ASK_MAX_CHARS:
            raise HTTPException(400, f"Question too long ({ASK_MAX_CHARS} characters maximum)")
        if hooks.ask_text is None:
            raise HTTPException(503, f"Typed question {NOT_AVAILABLE}")
        if hooks.prepare_text:
            # The desktop app serializes replacement turns itself. Stop playback even
            # when the previous answer is still streaming or has just finished.
            try:
                task = hooks.prepare_text(text, speak=body.get("speak") is True)
            except RuntimeError as e:
                raise HTTPException(409, str(e)) from e
            if task is None:
                return {"started": False}

            def replace():
                try:
                    task()
                except Exception as e:
                    log.exception("typed question failed")
                    bus.publish({"type": "error", "text": f"Could not submit question. {e}"})

            _run_bg("ask-text", replace)
            return {"started": True}
        with gate_lock:
            if gate["active"] and _clock() - gate["since"] > GATE_TIMEOUT_S:
                log.warning("turn gate stuck for over %.0f s: reopened", GATE_TIMEOUT_S)
                gate["active"] = False
            if gate["active"]:
                raise HTTPException(409, "A reply is already in progress.")
            gate["active"] = True
            gate["seen_question"] = False
            gate["since"] = _clock()
        fn, speak = hooks.ask_text, body.get("speak") is True

        def work():
            try:
                fn(text, speak=speak)
            except Exception as e:  # noqa: BLE001
                log.exception("ask_text failed")
                bus.publish({"type": "error", "text": f"Could not submit question. {e}"})
            finally:
                with gate_lock:  # the hook never started a turn: do not keep the gate shut
                    if not gate["seen_question"]:
                        gate["active"] = False

        _run_bg("ask-text", work)
        return {"started": True}

    # -- Personnage tab: character sheet, bazaar, icons, craft levels
    data_dir_ = Path(data_dir) if data_dir else cfg_path.parent / "data"
    icons = icon_store or IconStore(data_dir_ / "icons")
    atlas = Atlas(data_dir_ / "atlas")
    app.state.atlas = atlas

    @app.get("/atlas/maps")
    def atlas_maps():
        try:
            return atlas.maps()
        except (OSError, ValueError, httpx.HTTPError, RetryLater) as exc:
            raise HTTPException(503, "Catalog unavailable. Local maps are still available.") from exc

    @app.get("/atlas/image/{path:path}")
    def atlas_image(path: str):
        try:
            data = atlas.image(path)
        except RetryLater as exc:
            raise HTTPException(429, "Loading delayed", headers={"Retry-After": str(exc.args[0])}) from exc
        except ValueError as exc:
            raise HTTPException(404, "Unknown image") from exc
        except (OSError, httpx.HTTPError) as exc:
            raise HTTPException(503, "Image unavailable") from exc
        mime = "image/png" if data.startswith(b"\x89PNG") else "image/jpeg"
        return Response(data, media_type=mime, headers={"Cache-Control": "max-age=86400"})
    notes = player_notes or PlayerNotes(data_dir_ / "player_notes.json")
    bazaar = bazaar_client or CharBazaar()
    own_char: dict = {"client": None}
    seen: dict = {"info": None, "at": None}  # when the sheet last changed (wall clock)
    id_cache: dict[str, int | None] = {}
    char_lock = threading.Lock()

    def char_name() -> str:
        if character_provider is not None:
            c = character_provider()
            return getattr(c, "name", "") or "" if c is not None else ""
        if character_client is not None:
            n = getattr(character_client, "name", "") or ""
            if n:
                return n
        return str(settings().get("character_name") or "").strip()

    def char_client():
        """The injected client (wired by main.py), else one built from the setting."""
        if character_provider is not None:
            return character_provider()
        if character_client is not None:
            return character_client
        name = str(settings().get("character_name") or "").strip()
        if not name:
            return None
        with char_lock:
            cur = own_char["client"]
            if cur is None or cur.name != name.capitalize():
                from jarvis.tools.character import CharacterClient
                own_char["client"] = cur = CharacterClient(name)
            return cur

    def item_id(name: str) -> int | None:
        if name in id_cache:
            return id_cache[name]
        iid = None
        if horizon_api is not None:
            try:
                facts = horizon_api.item_facts(name, timeout=1.5)
                if isinstance(facts, dict) and isinstance(facts.get("id"), int):
                    iid = facts["id"]
            except Exception:  # noqa: BLE001
                log.info("item id lookup failed for %s", name)
                return None  # not cached: try again next time
        id_cache[name] = iid
        return iid

    def crafts_json() -> dict:
        have = notes.get_crafts()
        return {c: have.get(c) for c in CRAFTS}

    def sheet_json(summary=False) -> dict:
        client = char_client()
        out = {"status": "no_name", "name": "", "offline": False, "character": None,
               "jobs": [], "equipment": [], "crafts": crafts_json(), "updated_ago_s": None}
        out["gil"] = notes.get_gil(client.name) if client else None
        if client is None:
            return out
        info = client.get(timeout=3.0)
        info = info or client.peek()
        status = getattr(client, "status", None) or ("ok" if info else "down")
        out.update(status=status, name=client.name, offline=bool(status == "down" and info))
        if info is None:
            return out
        if seen["info"] is not info:
            seen["info"], seen["at"] = info, time.time()
        out["updated_ago_s"] = max(0, int(time.time() - seen["at"]))
        main, sub = info.main_job, info.sub_job
        out["character"] = {
            "name": info.name or client.name, "main_job": main, "main_level": info.main_level,
            "sub_job": sub, "sub_level": info.sub_level, "nation": info.nation, "rank": info.rank,
            "linkshell": getattr(info, "linkshell", "") or "", "avatar": info.avatar}
        if summary:
            return out
        out["character"].update(online=info.online, mentor=info.mentor,
                                search_comment=info.search_comment, linkshell_color=info.linkshell_color)

        def level_of(j: str) -> int:
            if j in info.jobs:
                return info.jobs[j]
            return (info.main_level if j == main else info.sub_level if j == sub else 0) or 0
        out["jobs"] = [{"job": j, "level": level_of(j), "main": j == main, "sub": j == sub,
                        "unlocked": level_of(j) >= 2 or j in (main, sub)} for j in ERA_JOBS]
        names = [info.equipment.get(s) for s in EQUIP_SLOTS]
        known = getattr(info, "equipment_ids", None) or {}  # ids from the equip API first
        with ThreadPoolExecutor(max_workers=8) as ex:
            ids = list(ex.map(lambda sn: known.get(sn[0]) or (item_id(sn[1]) if sn[1] else None),
                              zip(EQUIP_SLOTS, names)))
        out["equipment"] = [{"slot": s, "name": n, "itemid": i}
                            for s, n, i in zip(EQUIP_SLOTS, names, ids)]
        return out

    @app.get("/companion")
    def companion():
        out = sheet_json(summary=True)
        out["services"] = hooks.services() if hooks.services else {}
        return out

    @app.get("/character")
    async def character_sheet():
        return await run_in_threadpool(sheet_json)

    @app.post("/character/refresh")
    async def character_refresh():
        def work():
            client = char_client()
            if client is not None and hasattr(client, "refresh"):
                client.refresh()  # CharacterClient.refresh(): drop the cache, fetch now
            bazaar.get(char_name(), force=True) if char_name() else None
            return sheet_json()
        return await run_in_threadpool(work)

    @app.get("/character/bazaar")
    async def character_bazaar():
        name = char_name()
        if not name:
            return {"status": "no_name", "rows": [], "updated_ago_s": None}
        res = await run_in_threadpool(bazaar.get, name)
        ago = None if res.at is None else max(0, int(bazaar.clock() - res.at))
        return {"status": res.status, "updated_ago_s": ago, "offline": res.status == "down" and bool(res.rows),
                "rows": [{"name": r.name, "itemid": r.itemid, "quantity": r.quantity,
                          "price": r.price} for r in res.rows]}

    @app.get("/portraits/{avatar}.png")
    async def character_portrait(avatar: str):
        data = await run_in_threadpool(icons.portrait_png, avatar)
        if not data:
            raise HTTPException(404, "Portrait unavailable")
        return Response(data, media_type="image/png", headers={"Cache-Control": "max-age=86400"})

    @app.get("/icons/{itemid}.png")
    async def item_icon(itemid: str):
        if not re.fullmatch(r"[0-9]{1,7}", itemid):
            raise HTTPException(404, "Unknown icon")
        data = await run_in_threadpool(icons.icon_png, int(itemid))
        if data is None:
            return Response(icons.placeholder_png(), media_type="image/png",
                            headers={"X-Jarvis-Icon": "placeholder", "Cache-Control": "max-age=300"})
        return Response(data, media_type="image/png", headers={"Cache-Control": "max-age=86400"})

    @app.get("/item")
    async def item_detail(name: str):
        name = name.strip()[:100]
        if not name:
            raise HTTPException(400, "Expected a name")
        def work():
            facts = None
            if horizon_api is not None:
                try:
                    raw = horizon_api.item_facts(name, timeout=2.0)
                except Exception:  # noqa: BLE001
                    raw = None
                if isinstance(raw, dict):
                    facts = {k: raw.get(k) for k in ("name", "desc", "rare", "ex", "ah") if k in raw}
                    iid = raw.get("id") if isinstance(raw.get("id"), int) else None
                    return {"name": name, "itemid": iid, "facts": facts}
            return {"name": name, "itemid": item_id(name), "facts": None}
        return await run_in_threadpool(work)

    # -- Recherche tab: suggestions and instant cards (local index only, no LLM)
    card_src = cards.CardSource(wiki_index) if wiki_index is not None else None
    if card_src is not None:
        _run_bg("card-warm", card_src.snap)  # title tables built once, off the first keystroke
    psxi = {"key": None, "client": None, "old": None}
    psxi_lock = threading.Lock()

    def need_src() -> cards.CardSource:
        if card_src is None:
            raise HTTPException(503, f"Search {NOT_AVAILABLE}")
        return card_src

    def prices_client():
        """The injected PSXI client, else one built from the saved token (rebuilt when the
        token changes). The token stays here: never logged, never sent to the page.
        A replaced client may still be in use by a request in flight: it is closed only at
        the next swap (or at shutdown)."""
        if price_client is not None:
            return price_client
        try:
            tok = read_psxi_token(cfg_path)
        except Exception:  # noqa: BLE001
            tok = ""
        with psxi_lock:
            if psxi["client"] is None or psxi["key"] != tok:
                from jarvis.tools.prices import PriceClient
                if psxi["old"] is not None:
                    psxi["old"].close()
                psxi["old"] = psxi["client"]
                psxi["client"], psxi["key"] = PriceClient(token=tok or ""), tok
            return psxi["client"]

    def close_prices() -> None:
        with psxi_lock:
            for k in ("old", "client"):
                if psxi[k] is not None:
                    psxi[k].close()
                    psxi[k] = None

    app.router.on_shutdown.append(close_prices)

    def char_info():
        """The loaded character (cache only, no network wait); a stale cache is refreshed
        in the background for the next card."""
        try:
            client = char_client()
            if client is None or not hasattr(client, "peek"):
                return None
            info = client.peek()
            if info is None and hasattr(client, "prefetch"):
                client.prefetch()
            return info
        except Exception:  # noqa: BLE001
            return None

    def card_title(raw: str) -> str:
        t = "".join(" " if ord(c) < 32 else c for c in (raw or "")).strip()[:120]
        if not t:
            raise HTTPException(400, "Expected a title")
        return t

    @app.get("/search/suggest")
    async def search_suggest(q: str = "", kind: str = ""):
        src = need_src()
        if kind == "quest":
            return await run_in_threadpool(cards.suggest, src, q, 250, kind="quest")
        if kind == "zone":
            matches = await run_in_threadpool(cards.suggest, src, q, 48)
            return [m for m in matches if m["kind"] == kind][:10]
        return await run_in_threadpool(cards.suggest, src, q)

    @app.get("/card")
    async def get_card(title: str = "", fuzzy: str = ""):
        src, t = need_src(), card_title(title)

        def work():
            c = cards.build_card(src, t, info=char_info(), pins=pins)
            if c is None and fuzzy in ("1", "true"):
                best = cards.best_title(src, t)
                if best:
                    c = cards.build_card(src, best, info=char_info(), pins=pins)
            return c
        c = await run_in_threadpool(work)
        if c is None:
            raise HTTPException(404, f"No page named “{t}” in the local wiki")
        return c

    def known_title(raw: str) -> str:
        src, t = need_src(), card_title(raw)
        name = cards.canonical(src, t)
        if name is None:
            raise HTTPException(404, f"No page named “{t}” in the local wiki")
        return name

    @app.get("/card/used")
    async def get_card_used(title: str = ""):
        name = known_title(title)
        return {"title": name, "used_in": await run_in_threadpool(cards.used_in, card_src, name) or []}

    @app.get("/card/prices")
    async def get_card_prices(title: str = ""):
        name = known_title(title)
        return await run_in_threadpool(cards.prices_block, card_src, name, horizon_api, prices_client())

    @app.put("/gil")
    def put_gil(body: dict = Body(...)):
        name = char_name()
        if not name or body.get("name") != name:
            raise HTTPException(409, "Refresh your character sheet.")
        if "gil" not in body:
            raise HTTPException(400, "Missing amount")
        try:
            notes.set_gil(name, body["gil"])
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except OSError as exc:
            raise HTTPException(503, "Unable to save") from exc
        return {"gil": notes.get_gil(name)}

    @app.get("/crafts")
    def get_crafts():
        return {"crafts": crafts_json()}

    @app.put("/crafts")
    async def put_craft(body: Any = Body(...)):
        if not isinstance(body, dict) or "name" not in body:
            raise HTTPException(400, "Expected a skill name")
        try:
            if body.get("level") is None:
                notes.clear_craft(body["name"])
            else:
                notes.set_craft(body["name"], body["level"])
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        return {"crafts": crafts_json()}

    # -- wiki
    @app.get("/wiki-status")
    def wiki_status():
        last = hooks.wiki_last_update() if hooks.wiki_last_update else None
        running = jobs["wiki"].locked()
        if not running and hooks.wiki_running is not None:
            try:
                running = bool(hooks.wiki_running())
            except Exception:  # noqa: BLE001
                log.exception("wiki_running hook failed")
        return {"last_update": last, "running": running}

    @app.post("/focus")
    def focus():
        """A second launch of Eleven Companion asks the running one to show its window (token required,
        like every write)."""
        _need(hooks.focus, "Window")()
        return {"focused": True}

    @app.post("/update-wiki", status_code=202)
    def update_wiki():
        fn = _need(hooks.on_update_wiki, "Wiki update")
        if not jobs["wiki"].acquire(blocking=False):
            return {"started": False, "running": True}

        def work():
            try:
                bus.publish({"type": "wiki_status", "running": True})
                fn()
                last = hooks.wiki_last_update() if hooks.wiki_last_update else None
                bus.publish({"type": "wiki_status", "running": False, "last_update": last})
            except Exception as e:  # noqa: BLE001
                log.exception("wiki update failed")
                bus.publish({"type": "wiki_status", "running": False, "error": str(e)})
            finally:
                jobs["wiki"].release()

        _run_bg("wiki-update", work)
        return {"started": True}

    @app.get("/graph-status")
    def graph_status():
        try:
            rep = json.loads((data_dir_ / "graph_report.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {"built": False}
        if not isinstance(rep, dict):
            return {"built": False}
        def total(v):  # the report counts per kind
            return sum(n for n in v.values() if isinstance(n, int)) if isinstance(v, dict) else v
        return {"built": True, "entities": total(rep.get("entities")), "edges": total(rep.get("edges")),
                **{k: rep.get(k) for k in ("seconds", "built_at", "error")}}

    @app.post("/rebuild-graph", status_code=202)
    def rebuild_graph():
        fn = _need(hooks.rebuild_graph, "Rebuild graph")
        if not jobs["wiki"].acquire(blocking=False):
            return {"started": False, "running": True}

        def work():
            try:
                bus.publish({"type": "wiki_status", "running": True,
                             "text": "Building the knowledge graph (about 2 minutes)…"})
                fn()
                bus.publish({"type": "wiki_status", "running": False})
            except Exception as e:  # noqa: BLE001
                log.exception("graph rebuild failed")
                bus.publish({"type": "wiki_status", "running": False, "error": str(e)})
            finally:
                jobs["wiki"].release()

        _run_bg("graph-rebuild", work)
        return {"started": True}

    # -- settings
    voice_dir = data_dir_ / "voices"

    def render_voice(name, s):
        if not isinstance(name, str) or name not in voices.ENGLISH:
            raise HTTPException(400, "Choose an English voice from the list.")
        if not voices.valid_speaker(name, s["voice_speaker"]):
            raise HTTPException(400, "Invalid speaker for this voice.")
        try:
            return voices.preview_wav(name, voice_dir, s["tts_length_scale"], s["tts_volume"], s["voice_speaker"])
        except Exception as exc:
            log.warning("Voice preview failed for %s (%s)", name, type(exc).__name__)
            raise HTTPException(503, "Unable to load this voice. Check the download and try again.") from exc

    @app.post("/voices/preview")
    def voice_preview(body: dict = Body(...)):
        audio = render_voice(body.get("voice_en"), {**settings(), "voice_speaker": body.get("voice_speaker", 0)})
        return Response(audio, media_type="audio/wav", headers={"Cache-Control": "no-store"})

    @app.get("/settings")
    def get_settings():
        from jarvis.performance import hardware
        hw = hardware()
        s = settings()
        return {"settings": s, "effective": effective_devices(s), "schema": describe_schema(),
                "voices": voices.catalog(voice_dir), "current_voice": voices.ENGLISH[s["voice_en"]],
                "hardware": {"gpu": hw.gpu, "vram_mb": hw.vram_mb, "ram_gb": hw.ram_gb,
                             "threads": hw.threads, "recommended": hw.recommended},
                "model_shortcuts": {**MODEL_SHORTCUTS, "recommended": hw.recommended, "quality": "qwen3.5:9b"}}

    def effective_devices(s: dict) -> dict:
        """'' output = 'communications' as soon as a Bluetooth endpoint exists."""
        from jarvis.ui import devices as dev
        out = s.get("output_device", "")
        if not out:
            try:
                out = (dev.default_output_from_list(hooks.list_output_devices())
                       if hooks.list_output_devices else dev.default_output_choice())
            except Exception as e:  # noqa: BLE001
                log.info("default output unknown: %s", e)
        return {"input_device": s.get("input_device", ""), "output_device": out}

    @app.post("/settings")
    def post_settings(changes: dict = Body(...)):
        try:
            clean = validate(changes)
        except SettingsError as e:
            raise HTTPException(400, str(e)) from e
        before = settings()
        if "voice_en" in clean:
            render_voice(clean["voice_en"], {**before, **clean})  # verify before saving
        try:  # hooks run only once the file is safely written
            res = save_settings(cfg_path, clean)
        except SettingsError as e:
            raise HTTPException(400, str(e)) from e
        except OSError as e:
            log.warning("settings not written: %s", e)
            raise HTTPException(503, f"Could not save config.toml. {e}") from e
        if "hotkey" in clean and hooks.set_hotkey is not None:
            try:
                hooks.set_hotkey(clean["hotkey"])
            except Exception as e:  # noqa: BLE001  put the old values back
                rollback = {k: before[k] for k in clean if k in before}
                try:
                    save_settings(cfg_path, rollback)
                except Exception:  # noqa: BLE001
                    log.exception("settings rollback failed")
                if isinstance(e, ValueError):  # unknown key name
                    raise HTTPException(400, str(e)) from e
                log.exception("set_hotkey failed")
                raise HTTPException(500, f"Unable to change hotkey. Previous setting restored "
                                         f"({type(e).__name__}: {e})") from e
        if "psxi_token" in clean:
            refresh_secrets()
        s, changed = res["settings"], set(res["changed"])
        applied, pending = [], []

        def apply(keys: set, hook, *args):
            hit = keys & changed
            if not hit:
                return
            if hook is None:
                pending.extend(sorted(hit))
                return
            try:
                hook(*args)
                applied.extend(sorted(hit))
            except Exception as e:  # noqa: BLE001
                log.warning("live apply of %s failed: %s", sorted(hit), e)
                pending.extend(sorted(hit))

        if "hotkey" in changed and hooks.set_hotkey is not None:
            applied.append("hotkey")
        elif "hotkey" in changed:
            pending.append("hotkey")
        apply({"controller_bindings"}, hooks.set_controller, s["controller_bindings"])
        apply({"llm_model"}, hooks.set_model, s["llm_model"])
        old_model = before.get("llm_model")
        if "llm_model" in applied and old_model and old_model != s["llm_model"]:
            url = str(s.get("ollama_url") or DEFAULT_OLLAMA)

            def unload_old():  # frees the old model's VRAM (keep_alive=0), after the answer in progress
                waited = 0.0
                while hooks.turn_running is not None and waited < UNLOAD_WAIT_S:
                    try:
                        if not hooks.turn_running():
                            break
                    except Exception:  # noqa: BLE001
                        break
                    time.sleep(UNLOAD_POLL_S)
                    waited += UNLOAD_POLL_S
                if settings().get("llm_model") == old_model:
                    return  # switched back meanwhile: it is the model in use again
                try:
                    ollama_admin.unload(url, old_model)
                except Exception as e:  # noqa: BLE001
                    log.info("unload of %s failed: %s", old_model, e)

            _run_bg("model-unload", unload_old)
        apply({"input_device", "output_device"}, hooks.set_devices, s["input_device"], s["output_device"])
        apply({"language", "voice_en", "voice_speaker", "tts_volume", "tts_length_scale"}, hooks.set_voice,
              s["language"], clean.get("voice_en"), s["tts_length_scale"], s["tts_volume"], s["voice_speaker"])
        apply({"always_on_top"}, hooks.set_on_top, s["always_on_top"])
        autostart = hooks.set_autostart or _default_autostart
        apply({"start_with_windows"}, autostart, s["start_with_windows"])
        pending.extend(sorted(changed & {"gaming_mode", "whisper_device", "whisper_model"}))
        rest = changed - set(applied) - set(pending)
        if hooks.on_settings_changed is not None:
            try:
                hooks.on_settings_changed(dict(clean))
                applied.extend(sorted(rest))
                rest = set()
            except Exception as e:  # noqa: BLE001
                log.warning("on_settings_changed failed: %s", e)
        live_free = {"map_grid_cols", "map_grid_rows"}  # read by the page itself
        applied.extend(sorted(rest & live_free))
        pending.extend(sorted(rest - live_free))
        return {"settings": s, "applied": sorted(set(applied)), "pending": sorted(set(pending)),
                "restart_required": res["restart_required"] or bool(pending)}

    @app.post("/controller/capture")
    def capture_controller():
        try:
            return {"binding": _need(hooks.capture_controller, "Controller capture")()}
        except TimeoutError as e:
            raise HTTPException(408, str(e)) from e
        except RuntimeError as e:
            raise HTTPException(409, str(e)) from e

    @app.post("/controller/cancel")
    def cancel_controller():
        _need(hooks.cancel_controller, "Controller capture")()
        return {"cancelled": True}

    @app.post("/hotkey/capture")
    def capture_key(body: dict = Body(default={})):
        fn = _need(hooks.capture_key, "Hotkey capture")
        try:
            timeout = float(body.get("timeout", 10)) if isinstance(body, dict) else 10.0
        except (TypeError, ValueError) as e:
            raise HTTPException(400, "Invalid timeout") from e
        if timeout != timeout:  # NaN
            raise HTTPException(400, "Invalid timeout")
        key = fn(min(max(timeout, 1.0), 30.0))
        if not key:
            raise HTTPException(408, "No key pressed")
        return {"key": key}

    # -- models
    @app.get("/models")
    def models():
        current = settings()["llm_model"]
        try:
            raw = hooks.list_models() if hooks.list_models else ollama_admin.fetch_tags(ollama_url())
        except Exception as e:  # noqa: BLE001
            raise HTTPException(503, f"Ollama is unavailable. {e}") from e
        return {"models": ollama_admin.describe(raw, current), "current": current,
                "shortcuts": MODEL_SHORTCUTS}

    @app.post("/models/pull", status_code=202)
    def pull_model(body: dict = Body(...)):
        name = str(body.get("name", "")).strip() if isinstance(body, dict) else ""
        if not name or len(name) > 100 or any(c.isspace() for c in name):
            raise HTTPException(400, "Invalid model name")
        if not jobs["pull"].acquire(blocking=False):
            raise HTTPException(409, "Download already in progress")
        url = ollama_url()

        def progress(p: dict) -> None:
            bus.publish({"type": "pull", "name": name, **p})

        def work():
            try:
                if hooks.pull_model:
                    hooks.pull_model(name, progress)
                else:
                    ollama_admin.pull(url, name, progress)
                bus.publish({"type": "pull", "name": name, "done": True})
            except Exception as e:  # noqa: BLE001
                log.warning("pull %s failed: %s", name, e)
                bus.publish({"type": "pull", "name": name, "error": str(e)})
            finally:
                jobs["pull"].release()

        _run_bg("model-pull", work)
        return {"started": True, "name": name}

    @app.delete("/models/{name:path}")
    def delete_model(name: str):
        if name == settings()["llm_model"]:
            raise HTTPException(409, "Select another model before removing the active one")
        try:
            if hooks.delete_model:
                hooks.delete_model(name)
            else:
                ollama_admin.delete(ollama_url(), name)
        except Exception as e:  # noqa: BLE001
            raise HTTPException(502, f"Could not delete. {e}") from e
        return {"deleted": name}

    # -- devices
    @app.get("/devices")
    def devices():
        from jarvis.ui import devices as dev
        try:
            ins = hooks.list_input_devices() if hooks.list_input_devices else dev.list_input_devices()
            outs = hooks.list_output_devices() if hooks.list_output_devices else dev.list_output_devices()
            default_out = dev.default_output_from_list(outs)
            outs = dev.mark_bluetooth(outs)
        except Exception as e:  # noqa: BLE001
            raise HTTPException(503, f"Cannot list audio devices. {e}") from e
        return {"input": ins, "output": outs, "default_output": default_out,
                "communications": dev.COMMUNICATIONS}

    # -- pause, character, diag, cache
    @app.post("/pause")
    def pause(body: dict = Body(...)):
        paused = bool(body.get("paused")) if isinstance(body, dict) else False
        return {"paused": set_paused(paused)}

    @app.post("/character/check")
    def check_character(body: dict = Body(...)):
        fn = _need(hooks.check_character, "Character lookup")
        name = str(body.get("name", "")).strip() if isinstance(body, dict) else ""
        if not name:
            raise HTTPException(400, "Empty name")
        job = fn(name)
        if not job:
            raise HTTPException(404, f"personnage {name} not found")
        return {"job": job}

    @app.post("/diag", status_code=202)
    def diag(body: dict = Body(default={})):
        fn = _need(hooks.run_diag, "Diagnostic")
        quick = bool(body.get("quick", True)) if isinstance(body, dict) else True
        if not jobs["diag"].acquire(blocking=False):
            raise HTTPException(409, "Diagnostics already running")

        def work():
            try:
                bus.publish({"type": "diag_start", "quick": quick})
                out = fn(quick)
                lines: Iterator[str] = iter(out.splitlines()) if isinstance(out, str) else iter(out or [])
                for line in lines:
                    bus.publish({"type": "diag", "line": str(line)})
            except Exception as e:  # noqa: BLE001
                log.exception("diag failed")
                bus.publish({"type": "diag", "line": f"ERREUR : {e}"})
            finally:
                bus.publish({"type": "diag_done"})
                jobs["diag"].release()

        _run_bg("diag", work)
        return {"started": True}

    @app.post("/cache/clear")
    def clear_cache():
        _need(hooks.clear_cache, "Cache reset")()
        return {"cleared": True}

    return app


def _default_autostart(enabled: bool) -> None:
    from jarvis.ui import autostart
    autostart.set_enabled(enabled)


# ---- serving ------------------------------------------------------------------------------
def build_server(app: FastAPI, port: int):
    import uvicorn
    return uvicorn.Server(uvicorn.Config(app, host=HOST, port=port, log_level="warning",
                                         access_log=False))


def start_in_thread(app: FastAPI, port: int, timeout: float = 10.0):
    """Starts uvicorn in a daemon thread and waits until it accepts connections."""
    import time
    server = build_server(app, port)
    t = threading.Thread(target=server.run, daemon=True, name="ui-server")
    t.start()
    deadline = time.monotonic() + timeout
    while not server.started and t.is_alive() and time.monotonic() < deadline:
        time.sleep(0.05)
    if not server.started:
        raise RuntimeError(f"UI server did not start on {HOST}:{port}")
    return server, t


# ---- demo (manual check on the Mac) ---------------------------------------------------------
def _demo_map(dirpath: Path) -> dict:
    """Draws a fake zone map (no game asset needed)."""
    from PIL import Image, ImageDraw
    w = h = 512
    img = Image.new("RGB", (w, h), (58, 74, 52))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, w, 40], fill=(40, 70, 120))  # moat
    d.polygon([(0, 300), (180, 260), (260, 330), (512, 280), (512, 512), (0, 512)], fill=(70, 90, 60))
    d.line([(256, 0), (240, 200), (300, 380), (280, 512)], fill=(150, 130, 90), width=10)
    d.ellipse([140, 330, 230, 400], fill=(40, 80, 140))  # pond
    for x, y in [(60, 120), (400, 150), (380, 420), (90, 440)]:
        d.ellipse([x, y, x + 50, y + 40], fill=(35, 60, 35))
    img.save(dirpath / "west_ronfaure.png")
    return {"image_url": "/map-images/west_ronfaure.png", "box": [0, 0, w, h], "cols": 16, "rows": 16}


def _demo_turn(bus: PublishBus, kind: str, question: str | None = None, pause: float = 0.3) -> None:
    """One fake turn, published exactly like the answer pipeline does."""
    import time
    pub = lambda ev: (bus.publish(ev), time.sleep(pause))  # noqa: E731
    if kind == "price":
        pub({"type": "question", "text": question or "How much is a Moat Carp?", "lang": "en", "route": "price"})
        pub({"type": "say", "text": "Moat Carp sells for about 1,200 gil.", "lang": "en"})
        pub({"type": "detail", "markdown": (
            "**Moat Carp** (PSXI prices)\n\n- Average sale 1,200 gil\n- Last sale 1,150 gil\n"
            "- 14 for sale\n\n**Sources**\n- [Moat Carp](https://horizonffxi.wiki/Moat_Carp)"),
            "sources": [{"title": "Moat Carp", "url": "https://horizonffxi.wiki/Moat_Carp", "rank": 1}]})
        pub({"type": "done", "route": "price"})
    elif kind == "map":
        pub({"type": "question", "text": question or "Where can I fish Moat Carp?", "lang": "en", "route": "wiki"})
        pub({"type": "state", "state": "THINKING"})
        pub({"type": "say", "text": "You can fish Moat Carp in the moats of West Ronfaure.", "lang": "en"})
        pub({"type": "detail", "markdown": (
            "**Moat Carp** can be fished in the moats of **West Ronfaure** and "
            "Northern San d'Oria, with a Willow or Yew Fishing Rod and Insect Paste.\n\n"
            "- Fishing skill cap: about 11\n- Best spot: the pond south of the gate (F-8)\n"
            "- Bait: Insect Paste, Sinking Minnow\n- Rod: Willow Fishing Rod\n- Weather: any\n"
            "- Time of day: any\n- Sells for about 1 200 gil\n- Skill-up: small, only useful below skill 10\n\n"
            "⚠ Sources disagree on the bait: the Horizon wiki says Insect Paste, BG-Wiki says Sinking Minnow.\n\n"
            "**Sources**\n- [Moat Carp](https://horizonffxi.wiki/Moat_Carp)"),
            "sources": [{"title": "Moat Carp", "url": "https://horizonffxi.wiki/Moat_Carp", "rank": 1},
                        {"title": "Moat Carp (BG-Wiki)", "url": "https://www.bg-wiki.com/ffxi/Moat_Carp",
                         "rank": 2}]})
        pub({"type": "map", "zone": "West Ronfaure", "cells": ["F-8"]})
        pub({"type": "state", "state": "SPEAKING"})
        pub({"type": "done", "route": "wiki"})
        pub({"type": "state", "state": "IDLE"})
    else:  # interrupted
        pub({"type": "question", "text": question or "Tell me about the quest Sands of Jehuty", "lang": "en",
             "route": "wiki"})
        pub({"type": "say", "text": "This quest takes place in Jeuno, and", "lang": "en"})
        pub({"type": "interrupted"})
        pub({"type": "state", "state": "IDLE"})


def _demo_events(bus: PublishBus) -> None:
    import time
    bus.publish({"type": "wiki_status", "running": False, "last_update": "2026-12-20T08:12:00"})
    time.sleep(0.3)
    _demo_turn(bus, "price")
    _demo_turn(bus, "map")
    _demo_turn(bus, "interrupted")


def _demo_character(tmp: Path) -> dict:
    """Synthetic character, bazaar, item facts and a generated sprite sheet: no network."""
    import io
    import types
    from dataclasses import dataclass

    import httpx
    from PIL import Image, ImageDraw

    from jarvis.tools.character import CharacterInfo

    @dataclass(frozen=True)
    class DemoInfo(CharacterInfo):
        linkshell: str = "DemoShell"

    gear = {"main": ("Yew Wand +1", 17140), "ranged": ("Yew Fishing Rod", 17390),
            "ammo": ("Ball Of Insect Paste", 16998), "head": ("Silver Hairpin", 12495),
            "body": ("Seer's Tunic", 12600), "ear1": ("Energy Earring", 13300),
            "ring1": ("Jelly Ring", 13500), "legs": ("Seer's Slacks", 12700)}
    info = DemoInfo(name="Testaroo", main_job="WHM", main_level=39, sub_job="BLM", sub_level=19,
                    jobs={"WHM": 39, "BLM": 31, "RDM": 8, "WAR": 1, "THF": 12}, nation="San d'Oria",
                    rank="Rank 3", equipment={s: n for s, (n, _) in gear.items()})
    char = types.SimpleNamespace(name="Testaroo", status="ok", peek=lambda: info,
                                 get=lambda timeout=2.0: info, prefetch=lambda: None)
    ids = {n: i for n, i in gear.values()}
    ids["Moat Carp"] = 4401
    from jarvis.tools.horizon_api import BazaarOffer
    api = types.SimpleNamespace(item_facts=lambda name, timeout=2.0: (
        {"id": ids[name], "name": name, "desc": "Demo item.", "rare": False, "ex": False, "ah": True,
         "stackable": True}
        if name in ids else None),
        bazaar_offers=lambda name, timeout=2.0: (
            [BazaarOffer(450, 12, "Port Jeuno", True), BazaarOffer(300, 1, "Port Jeuno", False)]
            if name == "Moat Carp" else []))
    # sprite sheet: one flat coloured square per item
    sprites, sheet = {}, Image.new("RGBA", (16 * 36, 36), (0, 0, 0, 0))
    d = ImageDraw.Draw(sheet)
    for n, iid in enumerate(sorted(set(ids.values()) | {4401, 4431})):
        d.rounded_rectangle((n * 36 + 2, 2, n * 36 + 33, 33), 6, fill=(60 + n * 20, 120, 220 - n * 15, 255))
        sprites[str(iid)] = ["items-0", n, 0]
    buf = io.BytesIO(); sheet.save(buf, "PNG")
    index = {"cols": 16, "iconSize": 32, "cellSize": 36, "gutter": 2, "sprites": sprites}
    def handler(req):
        if req.url.path.endswith("/items/sprites"):
            return httpx.Response(200, json=index)
        return httpx.Response(200, content=buf.getvalue())
    store = IconStore(tmp / "icons", client=httpx.Client(transport=httpx.MockTransport(handler)))
    rows = {"rows": [{"name": "moat_carp", "itemid": 4401, "quantity": 12, "bazaar": 450},
                     {"name": "bunch_of_san_dorian_grapes", "itemid": 4431, "quantity": 4, "bazaar": 10}],
            "itemNames": {"4401": "Moat Carp"}}
    bz = CharBazaar(client=httpx.Client(transport=httpx.MockTransport(
        lambda r: httpx.Response(200, json=rows))))
    return {"character_client": char, "horizon_api": api, "icon_store": store, "bazaar_client": bz,
            "player_notes": PlayerNotes(tmp / "player_notes.json")}


def _demo_index(tmp: Path):
    """FTS-only index of the eval pages (no Ollama needed) for the Recherche tab."""
    from jarvis.knowledge.index import WikiIndex, chunks_from_dir
    pages = Path(__file__).resolve().parents[2] / "data" / "eval_pages"
    ix = WikiIndex(tmp / "demo-wiki.db", lambda texts: (_ for _ in ()).throw(RuntimeError("no embedder")))
    ix.build(chunks_from_dir(pages), vectors=False)
    return ix


def main(argv: list[str] | None = None) -> None:
    import shutil
    import tempfile
    p = argparse.ArgumentParser(prog="python -m jarvis.ui.server")
    p.add_argument("--demo", action="store_true", help="fake Moat Carp answer with a map")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-window", action="store_true", help="serve only (open the URL yourself)")
    a = p.parse_args(argv)
    tmp = Path(tempfile.mkdtemp(prefix="jarvis-ui-"))
    bus, hooks, cfg = PublishBus(), UiHooks(), DEFAULT_CONFIG
    extra: dict = {}
    if a.demo:
        extra = _demo_character(tmp)
        extra["wiki_index"] = _demo_index(tmp)
        cfg = tmp / "config.toml"  # the demo never writes the real config
        if DEFAULT_CONFIG.exists():
            shutil.copy(DEFAULT_CONFIG, cfg)
        else:
            cfg.write_text("", encoding="utf-8")
        info = _demo_map(tmp)
        hooks = UiHooks(
            services=lambda: {"demo": True, "wiki": True},
            map_info=lambda z: info if z.lower() == "west ronfaure" else None,
            list_models=lambda: [{"name": "qwen3:8b", "size": 5_225_000_000},
                                 {"name": "qwen3:14b", "size": 9_276_000_000}],
            run_diag=lambda quick: iter(["GPU (demo) none", "Ollama (demo) OK"]),
            check_character=lambda n: "FSH/WAR (demo)",
            set_model=lambda m: log.info("demo: model -> %s", m),
            set_paused=lambda v: log.info("demo: paused=%s", v),
            wiki_last_update=lambda: "2026-12-20T08:12:00",
            ask_text=lambda text, speak=False: _demo_turn(bus, "map", question=text),
        )
    app = create_app(hooks, bus, config_path=cfg, map_image_dir=tmp,
                     history_store=HistoryStore(tmp / "history.jsonl") if a.demo else None,
                     data_dir=tmp if a.demo else None, **extra)
    server, _ = start_in_thread(app, a.port)
    url = f"http://{HOST}:{a.port}/"
    print(f"Eleven Companion UI on {url}", flush=True)
    if a.demo:
        _run_bg("demo", lambda: _demo_events(bus))
    try:
        if a.no_window:
            threading.Event().wait()
        else:
            from jarvis.ui.window import open_window
            open_window(url, title="Eleven Companion", on_top=load_settings(cfg).get("always_on_top", False))
    except KeyboardInterrupt:
        pass
    finally:
        server.should_exit = True


if __name__ == "__main__":
    main()
