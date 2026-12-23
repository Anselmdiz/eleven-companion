"""Eleven Companion entry point: wires every component and runs the app.

Startup (each step logged as ``startup step=<name>``):
  1. config + logs (frozen .exe: config next to Eleven Companion.exe, logs in %LOCALAPPDATA%\\Eleven Companion\\logs)
  2. ping       LLM.ping(). Down: the error goes to the window (replayed when it connects) and
                "Ollama is not running." is spoken once the voices are loaded. The app keeps
                running and pings again every 15 s; once up, the error is cleared quietly and
                the setup continues. Reachable but a model missing: pulled in the background
                (setup events), in parallel with the voices and Whisper.
  3. warm_llm   one-token request in the background (keep_alive = config ollama_keep_alive,
                -1: stay loaded; Pause unloads both models) + one embedding.
  4. index      ensure_index (rebuilt from data/wiki when empty / old schema); facts DB and
                the map lookup (guarded). Opened BEFORE Whisper: Whisper's initial_prompt is
                the index vocabulary (misheard game names, Review Focus 5).
  5. whisper    Transcriber.load(); CUDA failure (missing cuBLAS/cuDNN DLLs) -> CPU.
  6. voices     missing voice models downloaded; Speaker.warmup() + prerender().
  7. ui         FastAPI server on 127.0.0.1 (UiHooks wired here).
  8. hotkey     push-to-talk listener (scroll_lock; f13 on macOS where scroll_lock does not exist).
  9. refresh    background wiki update when last_update is older than wiki_refresh_hours;
                a first full fetch when the index is empty.
Then the window (pywebview) runs on the main thread until closed; --no-window serves only.

UI event contract per turn (PublishBus): question, say*, detail?, map?, done|interrupted|error.
The Session publishes question/detail/map/error/state; UiAnswerer (below) adds say and
done/interrupted. Typed questions (POST /ask) run the same Answerer without STT.
"""
from __future__ import annotations

import argparse
import inspect
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from jarvis import bootstrap, performance
from jarvis.answer import Detail, Done, MapMarks, Say
from jarvis.config import Config, load_config
from jarvis.conversation import stop_speech
from jarvis.logs import configure, get_logger

log = get_logger("main")

SR = 16000
STEPS = ("config", "index", "ui", "hotkey", "ping", "warm_llm", "voices", "whisper", "pipeline",
         "wiki")
PAUSED_KEEP_ALIVE = "5m"  # Pause unloads the models; a call while paused keeps them 5 min
OLLAMA_RETRY_S = 15.0  # Ollama down at startup: ping again every 15 s in the background
GATED_ROUTES = ("wiki", "web")  # need the Horizon pages; price / self / clarify do not
WHISPER_SIZES = {"tiny": "75 MB", "base": "145 MB", "small": "480 MB", "medium": "1.5 GB",
                 "large-v2": "3 GB", "large-v3": "3 GB", "large-v3-turbo": "1.6 GB"}
PULL_EVENTS_PER_S = 2
WIKI_JOIN_S = 5.0
GRAPH_CLOSE_DELAY_S = 30.0  # an answer still reading the old graph finishes first
MAC_HOTKEY = "f13"
WARM_MESSAGES = [{"role": "user", "content": "Hi"}]


# ---- small adapters ---------------------------------------------------------------------
class NullSpeaker:
    """Stands in when the voices cannot load: the app runs, answers show in the window."""

    def __init__(self):
        self.current_turn = 0
        self.listener = None
        self.volume, self.length_scale = 1.0, 1.0

    def enqueue(self, text, lang, turn_id):
        pass

    def stop(self):
        pass

    def busy(self):
        return False

    def warmup(self, *a, **k):
        pass

    def prerender(self, *a, **k):
        pass

    def set_length_scale(self, x):
        self.length_scale = x

    def close(self):
        pass


class FailedTranscriber:
    """Stands in when Whisper cannot load: every voice turn ends with an error event."""

    def __init__(self, error: Exception):
        self.error = error
        self.device = "none"

    def transcribe(self, audio, cancel=None):
        raise RuntimeError(f"Whisper not loaded: {self.error}")


PARTIAL_EVERY_GPU_S = 0.8
PARTIAL_EVERY_CPU_S = 1.5  # forced on without a GPU: fewer decodes, the final one waits less


def partial_every(setting: str, transcriber) -> float | None:
    """How often the live transcript refreshes, None for none. auto: GPU only (on the CPU a
    partial decode still running delays the final transcript)."""
    gpu = getattr(transcriber, "device", "cpu") in ("cuda", "vulkan")
    slow = (getattr(transcriber, "sample_ms", None) or 0) > 500
    if setting == "off" or (setting == "auto" and (not gpu or slow)):
        return None
    return PARTIAL_EVERY_GPU_S if gpu else PARTIAL_EVERY_CPU_S


class Swappable:
    """A stable reference handed to create_app / Answerer whose target can be replaced later
    (PSXI token change -> new PriceClient)."""

    def __init__(self, target):
        object.__setattr__(self, "_target", target)

    def swap(self, target):
        old = self._target
        object.__setattr__(self, "_target", target)
        return old

    @property
    def target(self):
        return self._target

    def __getattr__(self, name):
        return getattr(self._target, name)


def event_message(ev) -> dict | None:
    """Detail / MapMarks -> the window's message (same shape as Session publishes)."""
    if isinstance(ev, Detail):
        msg = {"type": "detail", "markdown": ev.markdown,
               "sources": [{"title": s.title, "url": s.url, "rank": s.rank} for s in ev.sources]}
        if getattr(ev, "resolved_entity", None):
            msg["resolved_entity"] = ev.resolved_entity
        if ev.places:
            msg["places"] = ev.places
        return msg
    if isinstance(ev, MapMarks):
        return ev.message()
    return None


class UiAnswerer:
    """Wraps the Answerer for the Session: publishes the 'say' and 'done' / 'interrupted'
    events the window needs (the Session publishes question / detail / map / error)."""

    def __init__(self, inner, publish: Callable[[dict], None],
                 gate: Callable[[str, str], str | None] | None = None):
        """gate(question, lang) -> a refusal text (the turn is answered with it), or None."""
        self.inner, self.publish, self.gate = inner, publish, gate
        try:
            self._inner_started = "started" in inspect.signature(inner.run).parameters
        except (TypeError, ValueError):
            self._inner_started = False

    @property
    def conversation(self):
        return getattr(self.inner, "conversation", None)

    def run(self, question: str, lang: str, cancel: threading.Event, turn_id: int = 0,
            started: float | None = None):
        refusal = None
        if self.gate is not None:
            try:
                refusal = self.gate(question, lang)
            except Exception:  # noqa: BLE001
                log.exception("answer gate failed: answering normally")
        if refusal:
            yield from self._refuse(refusal, lang, cancel, turn_id)
            return
        if self._inner_started:
            gen = self.inner.run(question, lang, cancel, turn_id=turn_id, started=started)
        else:
            gen = self.inner.run(question, lang, cancel, turn_id=turn_id)
        ended = False
        try:
            for ev in gen:
                if isinstance(ev, Say):
                    if not cancel.is_set():
                        self.publish({"type": "say", "text": ev.text, "lang": ev.lang})
                elif isinstance(ev, Done):
                    ended = True
                    if cancel.is_set():
                        self.publish({"type": "interrupted"})
                    else:
                        tm = ev.timings or {}
                        msg = {"type": "done"}
                        if tm.get("route_kind"):
                            msg["route"] = tm["route_kind"]
                        if tm.get("pending"):
                            msg["pending"] = tm["pending"]  # the window shows Yes / No
                        self.publish(msg)
                yield ev
        finally:
            gen.close()
            if not ended and cancel.is_set():
                self.publish({"type": "interrupted"})

    def _refuse(self, text: str, lang: str, cancel: threading.Event, turn_id: int):
        """Said and shown (spoken sentence + detail), then done (route wiki_pending)."""
        if cancel.is_set():
            self.publish({"type": "interrupted"})
            yield Done({"route_kind": "wiki_pending"})
            return
        self.publish({"type": "say", "text": text, "lang": lang})
        yield Say(text, lang, turn_id)
        yield Detail(text, [])
        self.publish({"type": "done", "route": "wiki_pending"})
        yield Done({"route_kind": "wiki_pending"})


# ---- injectable heavy parts ---------------------------------------------------------------
def _default_llm(cfg: Config):
    from jarvis.llm import LLM
    return LLM(cfg.ollama_url, cfg.llm_model, keep_alive=cfg.ollama_keep_alive,
               cpu_threads=performance.hardware().game_threads if cfg.gaming_mode else 0)


def _default_transcriber(cfg: Config, device: str, prompt: str):
    """faster-whisper (NVIDIA GPU or CPU), or whisper.cpp on Vulkan for a GPU without CUDA
    (AMD / Intel) when its server is there or can be fetched. "cpu" never tries Vulkan."""
    from jarvis import stt_cpp
    from jarvis.stt import Transcriber, resolve_device
    hw = performance.hardware()
    threads = min(3, hw.game_threads) if cfg.gaming_mode else min(4, hw.threads)

    def model(gpu):
        return hw.speech_model(gpu, cfg.gaming_mode) if cfg.whisper_model == "auto" else cfg.whisper_model

    if stt_cpp.wanted(device):
        server = stt_cpp.ensure_server(cfg.data_dir)
        if server is not None:
            return stt_cpp.WhisperCppTranscriber(model(True), server, threads=threads,
                                                 models_dir=cfg.data_dir / "whisper-models", initial_prompt=prompt)
        log.info("whisper.cpp (Vulkan) unavailable: faster-whisper")
    backend = resolve_device("cpu" if device == "vulkan" else device)[0]
    return Transcriber(model(backend == "cuda"), backend, initial_prompt=prompt, cpu_threads=threads)


def _default_speaker(cfg: Config, settings: dict, output_device):
    from jarvis.tts import Speaker
    return Speaker(cfg.voice_en, voices_dir=cfg.data_dir / "voices", speaker_id=cfg.voice_speaker,
                   length_scale=float(settings.get("tts_length_scale", 1.0)),
                   volume=float(settings.get("tts_volume", 1.0)), device=output_device)


def _default_recorder(cfg: Config, stream_factory):
    from jarvis.audio_in import Recorder
    return Recorder(stream_factory=stream_factory, preroll=cfg.mic_preroll)


def _default_hotkey(key: str, on_press, on_release):
    from jarvis.hotkey import HotkeyListener
    return HotkeyListener(key, on_press, on_release)


def _default_index(cfg: Config):
    """Opens the index only: an empty / outdated index is rebuilt by the wiki setup step,
    after the window exists and the embed model is present."""
    from jarvis.knowledge.index import WikiIndex, ollama_embedder
    return WikiIndex(cfg.data_dir / "wiki.db", ollama_embedder(
        cfg.ollama_url, cfg.embed_model, keep_alive=cfg.ollama_keep_alive))


def _default_embedder(cfg: Config):
    from jarvis.knowledge.index import ollama_embedder
    return ollama_embedder(cfg.ollama_url, cfg.embed_model, keep_alive=cfg.ollama_keep_alive)


def _default_window(url: str, on_top: bool) -> None:
    from jarvis.ui.window import open_window
    open_window(url, title="Eleven Companion", on_top=on_top)


def _default_focus() -> None:
    from jarvis.ui import window
    window.focus()


def _default_tray(app):
    """Windows notification area."""
    if sys.platform != "win32":
        return None
    from jarvis import tray
    from jarvis.ui import window
    icon = tray.create_tray(
        on_open=window.show,
        on_toggle_pause=lambda: app.state.set_paused(not app.state.is_paused()),
        on_diag=lambda: window.show_tab("diag"),
        on_quit=lambda: app.state.jarvis_quit(),
        is_paused=app.state.is_paused)
    icon.run_detached()
    return icon


def _default_tags(url: str) -> list[dict]:
    from jarvis.ui import ollama_admin
    return ollama_admin.fetch_tags(url)


def _default_pull(url: str, name: str, progress) -> None:
    from jarvis.ui import ollama_admin
    ollama_admin.pull(url, name, progress)


def _default_unload(url: str, name: str) -> None:
    from jarvis.ui import ollama_admin
    ollama_admin.unload(url, name)


def _default_unload_embed(url: str, name: str) -> None:
    from jarvis.ui import ollama_admin
    ollama_admin.unload_embed(url, name)


def _default_price_client(token: str | None):
    from jarvis.tools.prices import PriceClient
    return PriceClient(token=token)


def _default_download_voice(name: str, dest: Path) -> None:
    from jarvis.voices import download_voice
    download_voice(name, dest)


def _default_answerer(index, llm, cfg, **kwargs):
    from jarvis.answer import Answerer
    params = inspect.signature(Answerer).parameters
    for k in ("cache", "wiki_updated", "horizon"):  # the cache lookup/store lives in answer.py (later task)
        if k not in params:
            kwargs.pop(k, None)
    return Answerer(index, llm, cfg, **kwargs)


def _default_start_server(app, port: int):
    from jarvis.ui.server import start_in_thread
    return start_in_thread(app, port)


def _default_wiki_first_build(index, data_dir: Path, facts_db: Path, progress=None) -> dict:
    from jarvis import wiki_update
    return wiki_update.first_build(index, data_dir, facts_db, progress=progress)


def _default_wiki_refresh(index, data_dir: Path, facts_db: Path, progress=None) -> dict:
    from jarvis import wiki_update
    return wiki_update.refresh(index, data_dir, facts_db, progress=progress)


def _default_graph_build(pages_dir: Path, graph_db: Path, catalog: Path):
    from jarvis.graph import build
    return build.build_graph(pages_dir, graph_db, catalog)


def _default_wiki_rebuild(index, data_dir: Path) -> None:
    from jarvis import wiki_update
    wiki_update.build_index(index, Path(data_dir) / "wiki")


def _default_cuda_check(transcriber) -> None:
    """A visible GPU is not enough: run Whisper once so missing cuBLAS/cuDNN DLLs fail now."""
    if getattr(transcriber, "device", "cpu") == "cuda":
        transcriber.transcribe(np.zeros(SR // 2, dtype=np.float32))


@dataclass
class Deps:
    llm: Callable = _default_llm
    transcriber: Callable = _default_transcriber
    cuda_check: Callable = _default_cuda_check
    speaker: Callable = _default_speaker
    recorder: Callable = _default_recorder
    hotkey: Callable | None = _default_hotkey
    index: Callable = _default_index
    embedder: Callable = _default_embedder
    window: Callable | None = _default_window
    tray: Callable | None = _default_tray
    focus: Callable = _default_focus
    ollama_tags: Callable = _default_tags
    ollama_pull: Callable = _default_pull
    ollama_unload: Callable = _default_unload
    ollama_unload_embed: Callable = _default_unload_embed
    price_client: Callable = _default_price_client  # (token | None) -> PriceClient
    ollama_retry_s: float = OLLAMA_RETRY_S
    download_voice: Callable = _default_download_voice
    answerer: Callable = _default_answerer
    start_server: Callable = _default_start_server
    wiki_first_build: Callable = _default_wiki_first_build
    wiki_refresh: Callable = _default_wiki_refresh
    wiki_rebuild: Callable = _default_wiki_rebuild
    graph_build: Callable = _default_graph_build  # (pages_dir, graph_db, atlas_catalog)
    web_search: Callable | None = None  # default: jarvis.tools.websearch.web_search
    platform: str = field(default_factory=lambda: sys.platform)
    background: bool = True  # False (tests): background jobs run inline


# ---- the app ------------------------------------------------------------------------------
class JarvisApp:
    def __init__(self, config_path: Path, deps: Deps | None = None, *, window: bool = True,
                 hotkey: bool = True, refresh: bool = True, port: int | None = None,
                 on_step: Callable[[str], None] | None = None,
                 on_event: Callable[[dict], None] | None = None):
        self.config_path = Path(config_path)
        self.on_event = on_event
        self.deps = deps or Deps()
        self.use_window, self.use_hotkey, self.use_refresh = window, hotkey, refresh
        self.port_override = port
        self.on_step = on_step
        self.steps: list[str] = []
        self._stop = threading.Event()
        self._turn_lock = threading.Lock()
        self._chat_lock = threading.Lock()
        self._typed_cancel = threading.Event()
        self._ollama_down_said = False
        self.ollama_ok = False
        self.cfg: Config | None = None
        self.bus = None
        self.llm = self.index = self.transcriber = self.speaker = self.recorder = None
        self.session = self.answerer = self.ui_answerer = self.listener = None
        self.app = self.server = self.server_thread = self.tray = None
        self.cache = self.pins = self.history = self.notes = None
        self.prices = self.horizon_api = self.character = None
        self.facts_db: Path | None = None
        self.map_lookup = None
        self.url = ""
        self._input_device = ""
        self._jobs: list[threading.Thread] = []
        self.ready = False  # the voice pipeline (Session) is built
        self._typed_active = False
        self._wiki_lock = threading.Lock()  # ONE wiki job at a time: startup, 24 h, button
        self._wiki_thread: threading.Thread | None = None
        self._setup_thread: threading.Thread | None = None
        self._instance = None
        self._last_preparing = 0.0
        self._first_build_running = False
        self._has_horizon = False  # cached once true (pages never disappear while running)
        self._voices: dict[str, str] = {}

        self._vocab = ""  # Whisper's initial_prompt source (index vocabulary)
        self._llm_pending = False  # the LLM model is being pulled
        self._ollama_down_text = ""

    # -- helpers
    def _step(self, name: str) -> None:
        self.steps.append(name)
        log.info("startup step=%s", name)
        if self.on_step:
            self.on_step(name)

    def publish(self, ev: dict) -> None:
        if self.bus is not None:
            self.bus.publish(ev)

    def _bg(self, name: str, fn: Callable[[], None]) -> threading.Thread | None:
        def wrapped():
            try:
                fn()
            except Exception:  # noqa: BLE001
                log.exception("background job %s failed", name)
        if not self.deps.background:
            wrapped()
            return None
        t = threading.Thread(target=wrapped, daemon=True, name=name)
        self._jobs.append(t)
        t.start()
        return t

    def settings(self) -> dict:
        from jarvis.settings import load_settings
        try:
            return load_settings(self.config_path)
        except Exception as e:  # noqa: BLE001
            log.warning("settings unreadable: %s", e)
            return {}

    def spoken_lang(self) -> str:
        return "en"

    def setup_event(self, step: str, status: str, **kw) -> None:
        """First-launch progress for the window: {"type":"setup","step","status",...}."""
        self.publish({"type": "setup", "step": step, "status": status, **kw})

    # -- startup
    def start(self) -> None:
        """Fast part, before the window: config, logs, index (opened, never rebuilt here),
        stores, UI server, hotkey. Everything slow (model pulls, voices, Whisper, the wiki)
        then runs in setup() on a background thread, with progress events in the window."""
        from jarvis.ui.server import PublishBus
        cfg = load_config(self.config_path)
        self.cfg = cfg
        configure(bootstrap.log_dir(cfg.log_dir))
        cfg.data_dir.mkdir(parents=True, exist_ok=True)
        self._instance = bootstrap.InstanceLock(cfg.data_dir / "jarvis.lock")
        if not self._instance.acquire():
            raise bootstrap.AlreadyRunning(self._instance.read_url())
        self.bus = PublishBus()
        if self.on_event is not None:
            self.bus.add_tap(self.on_event)
        self._step("config")
        log.info("config %s data_dir=%s frozen=%s", self.config_path, cfg.data_dir,
                 bootstrap.is_frozen())
        self.llm = self.deps.llm(cfg)
        if hasattr(self.llm, "stats_path"):
            self.llm.stats_path = cfg.data_dir / "llm_stats.json"

        self._step("index")
        self._open_index(cfg)
        self._open_stores(cfg)

        self._step("ui")
        self._start_ui(cfg)
        self._instance.write_url(self.url)
        bootstrap.write_private(self.token_path, self.app.state.ui_token)  # for a 2nd launch

        self._step("hotkey")
        if self.use_hotkey and self.deps.hotkey is not None:
            self._start_hotkey(cfg)

        self._setup_thread = self._bg("setup", self.setup)
        if self.updates.folder and self.use_refresh and self.deps.background:
            self._bg("app-update", lambda: self.updates.monitor(self._stop))

    def setup(self) -> None:
        """Slow part, after the window: each step publishes setup events; a failure is
        logged and shown, and the remaining steps still run. Model pulls run in parallel with
        the voices and Whisper (typed and price answers work sooner); the wiki step waits
        for them. Ollama down: retried every 15 s in the background."""
        cfg = self.cfg
        try:
            self._step("ping")
            missing = self._missing_models(cfg)
            ollama_job = None
            if missing is None:
                self.ollama_ok = False
                self._ollama_down()
            else:
                self._llm_pending = cfg.llm_model in missing
                ollama_job = self._bg("ollama-setup", lambda: self._ollama_setup(missing))
            self._step("warm_llm")

            self._step("voices")
            self._load_speaker(cfg)
            if missing is None:
                self._say_ollama_down()

            self._step("whisper")
            self._load_whisper(cfg)

            self._step("pipeline")
            self._build_pipeline(cfg)
            self.ready = True
            self.setup_event("ready", "done")
            log.info("jarvis ready")

            self._step("wiki")
            if ollama_job is not None:
                ollama_job.join()  # the first build needs the embed model
            if self.use_refresh:
                still = self._missing_models(cfg) if missing is not None else None
                embed_ok = still is not None and cfg.embed_model not in still
                self._wiki_startup_job(cfg, embed_ok=embed_ok)
            if missing is None:
                self._start_ollama_retry()
        except Exception as e:  # noqa: BLE001
            log.exception("startup failed")
            self.publish({"type": "error", "text": f"Startup failed. {e}"})

    def _ollama_setup(self, missing: list[str]) -> None:
        """Pulls (first launch), then ping and warm-up."""
        try:
            if missing:
                self._pull_models(missing)
        finally:
            self._llm_pending = False
        self.ollama_ok = bool(self.llm.ping())
        if self.ollama_ok:
            self._bg("warm", self._warm)

    def _start_ollama_retry(self) -> None:
        t = threading.Thread(target=self._ollama_retry_loop, daemon=True, name="ollama-retry")
        self._jobs.append(t)
        t.start()

    def _ollama_retry_loop(self) -> None:
        """Ollama was down at startup: ping every 15 s. Once it answers, nothing loud: the
        error is cleared and the setup continues (pulls, warm-up, wiki embeddings)."""
        cfg = self.cfg
        while not self._stop.wait(self.deps.ollama_retry_s):
            try:
                missing = self._missing_models(cfg, quiet=True)
                if missing is None:
                    continue
                self._llm_pending = cfg.llm_model in missing
                self._ollama_setup(missing)
                if not self.ollama_ok:
                    continue
                log.info("ollama is up: setup continues")
                down = self._ollama_down_text
                if self.bus is not None:
                    self.bus.forget(lambda e: e.get("type") == "error" and e.get("text") == down)
                self.publish({"type": "error_clear"})
                if self.use_refresh and not self._wiki_lock.locked():
                    still = self._missing_models(cfg, quiet=True)
                    embed_ok = still is not None and cfg.embed_model not in still
                    self._wiki_startup_job(cfg, embed_ok=embed_ok)
                return
            except Exception:  # noqa: BLE001
                log.exception("ollama retry failed")

    def _missing_models(self, cfg: Config, quiet: bool = False) -> list[str] | None:
        """None when Ollama does not answer, else the configured models it lacks."""
        try:
            tags = self.deps.ollama_tags(cfg.ollama_url)
        except Exception as e:  # noqa: BLE001
            (log.debug if quiet else log.warning)("ollama unreachable: %s", e)
            return None
        names = {m.get("name") or m.get("model") or "" for m in tags}
        out = []
        for m in (cfg.llm_model, cfg.embed_model):
            want = m if ":" in m else m + ":latest"
            if want not in names and m not in names:
                out.append(m)
        return out

    def _ollama_down(self) -> None:
        from jarvis.texts import say
        text = say("ollama_down", self.spoken_lang())
        self._ollama_down_text = text
        log.error("ollama_down: %s", text)
        self.publish({"type": "error", "text": text})

    def _say_ollama_down(self) -> None:
        if self._ollama_down_said or self.speaker is None:
            return
        from jarvis.texts import say
        self._ollama_down_said = True
        lang = self.spoken_lang()
        try:
            self.speaker.enqueue(say("ollama_down", lang), lang, self.speaker.current_turn)
        except Exception:  # noqa: BLE001
            log.exception("could not speak ollama_down")

    def _pull_models(self, models: list[str]) -> None:
        url = self.cfg.ollama_url
        for m in models:
            self.setup_event("model", "running", name=m, text="Downloading")
            last = [0.0]

            def progress(p, m=m):
                now = time.monotonic()
                total, done = p.get("total"), p.get("completed")
                final = bool(total) and done == total
                if not final and now - last[0] < 1.0 / PULL_EVENTS_PER_S:
                    return
                last[0] = now
                self.setup_event("model", "running", name=m, text=p.get("status", ""),
                                 completed=done, total=total)
            try:
                self.deps.ollama_pull(url, m, progress)
            except Exception as e:  # noqa: BLE001
                log.exception("pull of %s failed", m)
                self.setup_event("model", "error", name=m, text=str(e))
                continue
            self.setup_event("model", "done", name=m)

    def _warm(self) -> None:
        t0 = time.perf_counter()
        cancel = threading.Event()
        try:
            for _tok in self.llm.stream(WARM_MESSAGES, cancel):
                break
            log.info("llm warm in %d ms", (time.perf_counter() - t0) * 1000)
        except Exception as e:  # noqa: BLE001
            log.warning("llm warm failed: %s", e)
        finally:
            cancel.set()
        try:
            self.deps.embedder(self.cfg)(["warm"])
        except Exception as e:  # noqa: BLE001
            log.info("embed warm failed: %s", e)

    def _open_index(self, cfg: Config) -> None:
        from jarvis.pins import PinStore
        self.pins = PinStore(cfg.data_dir / "pins.json")  # ONE store: map lookup + window
        try:
            self.index = self.deps.index(cfg)
        except Exception as e:  # noqa: BLE001
            log.exception("index unavailable")
            self.index = None
            self.publish({"type": "error", "text": f"Wiki index unavailable. {e}"})
        self.facts_db = cfg.data_dir / "facts.db"
        self.map_lookup = self._make_map_lookup(build=False)
        self.graph_db = cfg.data_dir / "graph.db"
        self._swap_graph()

    def _make_map_lookup(self, build: bool = True):
        """Guarded: a missing or broken facts DB means no map, never a crash. build=False
        (before the window): only open an existing DB."""
        from jarvis.knowledge import extract
        pages = self.cfg.data_dir / "wiki"
        try:
            if not self.facts_db.exists():
                if not build or not any(pages.glob("*.json")):
                    return None
                extract.build_facts(pages, self.facts_db)
            return extract.make_map_lookup(self.facts_db, pins=self.pins)
        except Exception as e:  # noqa: BLE001
            log.warning("map lookup unavailable: %s", e)
            return None

    @staticmethod
    def _close_lookup(lookup) -> None:
        """Closes the SQLite connection behind an old make_map_lookup (extract._Facts)."""
        facts = getattr(lookup, "__self__", None)
        con = getattr(facts, "con", None)
        if con is None:
            return
        lock = getattr(facts, "_lock", None)
        try:
            if lock is not None:
                with lock:
                    con.close()
            else:
                con.close()
        except Exception:  # noqa: BLE001
            log.debug("closing old facts connection failed", exc_info=True)

    def _swap_map_lookup(self) -> None:
        old, new = self.map_lookup, self._make_map_lookup()
        self.map_lookup = new
        if self.answerer is not None:
            self.answerer.map_lookup = new
        if old is not None and old is not new:
            self._close_lookup(old)

    def _swap_graph(self) -> None:
        """Opens the current graph.db (current format only), hands it to the answerer and
        closes the previous one GRAPH_CLOSE_DELAY_S later (a turn may still be reading it)."""
        from jarvis.graph import store
        from jarvis.graph.query import Graph
        old, new = getattr(self, "graph", None), None
        try:
            if self.graph_db.exists() and store.read_version(self.graph_db) == store.FORMAT_VERSION:
                new = Graph(self.graph_db)
        except Exception as e:  # noqa: BLE001
            log.warning("graph unavailable: %s", e)
        self.graph = new
        if getattr(self, "respeller", None) is not None:
            self.respeller.reset()  # the names of the new graph
        if getattr(self, "answerer", None) is not None:
            self.answerer.graph = new
        if old is not None:
            def close_old():
                try:
                    old.close()
                except Exception:  # noqa: BLE001
                    log.debug("closing the old graph", exc_info=True)
            timer = threading.Timer(GRAPH_CLOSE_DELAY_S, close_old)
            timer.daemon = True
            timer.start()

    def _graph_outdated(self) -> bool:
        from jarvis.graph import store
        return store.read_version(self.graph_db) != store.FORMAT_VERSION

    def _load_whisper(self, cfg: Config) -> None:
        from jarvis import stt_cpp
        from jarvis.stt import resolve_device
        device = resolve_device(cfg.whisper_device)[0]
        if device == "cuda" and bootstrap.is_frozen():
            from jarvis.accelerator import prepare_cuda
            from dataclasses import replace
            try:
                prepare_cuda(cfg.data_dir, lambda msg: self.setup_event(
                    "whisper", "running", name=cfg.whisper_model, text=msg))
            except Exception:
                log.warning("NVIDIA libraries unavailable, using CPU speech", exc_info=True)
                cfg = replace(cfg, whisper_device="cpu")
                device = "cpu"
        gpu = device == "cuda" or stt_cpp.wanted(cfg.whisper_device)
        model = cfg.whisper_model
        if model == "auto":
            model = performance.hardware().speech_model(gpu, cfg.gaming_mode)
        size = WHISPER_SIZES.get(model, "")
        label = model + (f" (~{size})" if size else "")
        self.setup_event("whisper", "running", name=cfg.whisper_model,
                         text=f"Loading Whisper {label} (downloaded on first launch)")
        prompt = ""
        try:
            prompt = self.index.vocabulary(200) if self.index is not None else ""
        except Exception as e:  # noqa: BLE001
            log.warning("whisper prompt unavailable: %s", e)
        self._vocab = prompt
        from jarvis.stt import GAME_TERMS
        prompt = GAME_TERMS + (", " + prompt if prompt else "")
        inner = self._load_transcriber(cfg, prompt)
        if hasattr(inner, "context"):
            inner.context = self._whisper_context
        model = getattr(inner, "model_name", cfg.whisper_model)
        size = WHISPER_SIZES.get(model, "")
        label = model + (f" (~{size})" if size else "")
        self.transcriber = inner
        if isinstance(inner, FailedTranscriber):
            self.setup_event("whisper", "error", name=cfg.whisper_model, text=str(inner.error))
        else:
            self.setup_event("whisper", "done", name=cfg.whisper_model,
                             text=f"{label} on {getattr(inner, 'device', '?')}")

    def _refresh_whisper_prompt(self) -> None:
        """After a wiki build / refresh that changed the titles: Whisper's initial_prompt
        follows the index vocabulary (misheard game names)."""
        try:
            vocab = self.index.vocabulary(200) if self.index is not None else ""
            setter = getattr(self.transcriber, "set_initial_prompt", None)
            if vocab and vocab != self._vocab and setter is not None:
                from jarvis.stt import GAME_TERMS
                setter(GAME_TERMS + ", " + vocab)
                self._vocab = vocab
                log.info("whisper prompt refreshed from the index vocabulary")
        except Exception as e:  # noqa: BLE001
            log.warning("whisper prompt refresh failed: %s", e)

    def _load_transcriber(self, cfg: Config, prompt: str, *, retry_cudnn=True):
        d = self.deps
        try:
            t = d.transcriber(cfg, cfg.whisper_device, prompt)
        except Exception as e:  # noqa: BLE001
            log.exception("whisper init failed")
            return FailedTranscriber(e)
        try:
            t.load()
            d.cuda_check(t)
            # Exercise real decoding before declaring the GPU ready. A silence-only check
            # can exit early in the voice activity detector without using GPU libraries.
            if d.transcriber is _default_transcriber:
                t.sample_ms = performance.calibrate(t, cfg.data_dir)
                log.info("speech calibration: %s %s %s ms", t.model_name, t.device, t.sample_ms)
            return t
        except Exception as e:  # noqa: BLE001
            if getattr(t, "device", "cpu") not in ("cuda", "vulkan"):
                log.exception("whisper load failed")
                self.publish({"type": "error", "text": f"Whisper unavailable. {e}"})
                return FailedTranscriber(e)
            retry = (retry_cudnn and t.device == "cuda" and bootstrap.is_frozen()
                     and d.transcriber is _default_transcriber and "cudnn" in str(e).lower())
            log.warning("whisper on %s failed (%s)", t.device, e)
            close = getattr(t, "close", None)
            if callable(close):
                close()
        # Release GPU resources before retrying or falling back to CPU.
        del t
        if retry:
            from jarvis.accelerator import prepare_cuda
            try:
                prepare_cuda(cfg.data_dir, lambda msg: self.setup_event(
                    "whisper", "running", name=cfg.whisper_model, text=msg), compatibility=True)
            except Exception:
                log.warning("cuDNN unavailable, using CPU speech", exc_info=True)
            else:
                return self._load_transcriber(cfg, prompt, retry_cudnn=False)
        try:
            t = d.transcriber(cfg, "cpu", prompt)
            t.load()
            return t
        except Exception as e:  # noqa: BLE001
            log.exception("whisper CPU load failed")
            self.publish({"type": "error", "text": f"Whisper unavailable. {e}"})
            return FailedTranscriber(e)

    def _output_device(self, choice: str):
        try:
            from jarvis.ui import devices
            return devices.resolve_output(choice)
        except Exception as e:  # noqa: BLE001
            log.info("output device %r not resolved (%s): system default", choice, e)
            return None

    def _load_speaker(self, cfg: Config) -> None:
        s = self.settings()
        from jarvis.voices import installed, KOKORO, PIPER_US
        voices_dir = cfg.data_dir / "voices"
        self._voices = {"en": cfg.voice_en}
        self._voice_speaker = cfg.voice_speaker
        for name in (cfg.voice_en,):
            if installed(name, voices_dir):
                continue
            size = 354 if name in KOKORO else 120 if name.endswith("-high") else 64
            if name in PIPER_US:
                size = round(sum(PIPER_US[name]["sizes"]) / 1e6)
            self.setup_event("voices", "running", name=name, text=f"Downloading (~{size} MB)")
            try:
                self.deps.download_voice(name, voices_dir)
                self.setup_event("voices", "done", name=name)
            except Exception as e:  # noqa: BLE001
                log.warning("voice %s download failed: %s", name, e)
                self.setup_event("voices", "error", name=name, text=str(e))
        try:
            self.speaker = self.deps.speaker(cfg, s, self._output_device(s.get("output_device", "")))
            self.speaker.warmup()
            self.speaker.prerender()
        except Exception as e:  # noqa: BLE001
            log.exception("voices unavailable")
            self.publish({"type": "error", "text": f"Voice unavailable. {e}"})
            self.speaker = NullSpeaker()

    def _stream_factory(self, callback):
        from jarvis.ui import devices
        return devices.open_input_stream(self._input_device or None, samplerate=SR, channels=1,
                                         dtype="float32", callback=callback)

    def _open_stores(self, cfg: Config) -> None:
        from jarvis.cache import AnswerCache
        from jarvis.player_notes import PlayerNotes
        from jarvis.settings import read_psxi_token
        from jarvis.tools.horizon_api import HorizonApi
        self.notes = PlayerNotes(cfg.data_dir / "player_notes.json", character=self._character_name)
        try:  # AnswerCache renames a corrupt file itself; anything else: run without cache
            self.cache = AnswerCache(cfg.data_dir / "answer_cache.db")
        except Exception:  # noqa: BLE001
            log.exception("answer cache unavailable: running without it")
            self.cache = None
        self.horizon_api = HorizonApi()
        self.prices = Swappable(self.deps.price_client(read_psxi_token(self.config_path) or None))
        self._warm_prices()
        # ONE CharacterClient (one cache) for the answers and the window
        self.character = self._character_client(self.settings().get("character_name")
                                                or cfg.character_name)

    def _warm_prices(self) -> None:
        """The PSXI snapshot is large: fetch it in the background now (only with a token),
        so the first price question finds it cached."""
        try:
            if self.prices is not None and self.prices.available():
                self.prices.warm()
        except Exception as e:  # noqa: BLE001
            log.info("price warm-up failed: %s", e)

    def _build_pipeline(self, cfg: Config) -> None:
        from jarvis.session import Session
        s = self.settings()
        web = self.deps.web_search
        if web is None:
            from jarvis.tools.websearch import web_search as web
        self.answerer = self.deps.answerer(
            self.index, self.llm, cfg, prices=self.prices, web_search=web,
            map_lookup=self.map_lookup, character=self.character, notes=self.notes,
            cache=self.cache, wiki_updated=self.cache_stamp, horizon=self.horizon_api)
        self.answerer.graph = getattr(self, "graph", None)
        self.answerer.achievements = getattr(getattr(self.app, "state", None), "achievements", None)
        set_len = getattr(self.answerer, "set_answer_length", None)
        if set_len is not None:
            set_len(s.get("answer_length", "normal"))
        set_ai = getattr(self.answerer, "set_ai_understanding", None)
        if set_ai is not None:
            set_ai(bool(s.get("ai_understanding", True)))
        if hasattr(self.answerer, "stats_path"):
            self.answerer.stats_path = cfg.data_dir / "ai_stats.json"
        self.ui_answerer = UiAnswerer(self.answerer, self.publish, gate=self.wiki_gate)
        self._input_device = s.get("input_device", "") or ""
        try:
            self.recorder = self.deps.recorder(cfg, self._stream_factory)
            if cfg.mic_preroll:
                self.recorder.open()
        except Exception as e:  # noqa: BLE001
            log.exception("microphone unavailable")
            self.publish({"type": "error", "text": f"Microphone unavailable. {e}"})
        from jarvis.respell import Respeller
        self.respeller = Respeller(self._respell_names, s.get("vocabulary", ""))
        self.session = Session(self.recorder, self.transcriber, self.ui_answerer, self.speaker,
                               ui_publish=self.publish, sample_rate=SR,
                               partial_every_s=partial_every(s.get("live_transcript", "auto"),
                                                             self.transcriber),
                               respell=self.respeller.fix)

    def _respell_names(self):
        """Every graph name (zones, items, monsters, NPCs, quests) for jarvis.respell."""
        g = getattr(self, "graph", None)
        return g._q("SELECT name, kind FROM entity") if g is not None else []

    def _character_client(self, name: str):
        name = (name or "").strip()
        if not name:
            return None
        from jarvis.tools.character import CharacterClient
        tm = getattr(self.index, "match_title", None)
        return CharacterClient(name, title_match=tm)

    # -- UI
    def _service_status(self) -> dict:
        return {
            "model": self.llm.model if self.llm and self.llm.ping() else None,
            "speech_backend": getattr(self.transcriber, "device", None),
            "speech_model": getattr(self.transcriber, "model_name", None),
            "sample_ms": getattr(self.transcriber, "sample_ms", None),
            "wiki": self.index is not None and not self.wiki_pending(),
            "voice": bool(self.ready and self.transcriber and
                          not isinstance(self.transcriber, FailedTranscriber)),
        }

    def _start_ui(self, cfg: Config) -> None:
        from jarvis.updates import Updater, installed_folder
        self.updates = Updater(installed_folder(self.config_path), self.quit,
                               busy=lambda: not self.ready or self.turn_running() or self.wiki_running())
        from jarvis.settings import achievement_account, read_psxi_token
        from jarvis.ui.history import HistoryStore
        from jarvis.ui.server import UiHooks, create_app
        maps = cfg.data_dir / "maps"
        maps.mkdir(parents=True, exist_ok=True)
        self.history = HistoryStore(cfg.data_dir / "history.jsonl",
                                    secrets=lambda: [read_psxi_token(self.config_path),
                                                     achievement_account(self.config_path)[1]])
        hooks = UiHooks(
            updates=self.updates,
            services=self._service_status,
            on_update_wiki=self.update_wiki,
            rebuild_graph=self.rebuild_graph,
            wiki_last_update=self.wiki_last_update,
            set_model=self.set_model,
            set_hotkey=self.set_hotkey,
            capture_key=self.capture_key,
            set_controller=self.set_controller,
            capture_controller=self.capture_controller if self.use_hotkey and self.deps.platform == "win32" else None,
            cancel_controller=self.cancel_controller,
            set_devices=self.set_devices,
            set_voice=self.set_voice,
            set_paused=self.set_paused,
            check_character=self.check_character,
            run_diag=self.run_diag,
            reset_conversation=self._reset_conversation, turn_running=self.turn_running,
            clear_cache=self.clear_cache,
            map_info=self.map_info,
            set_on_top=self.set_on_top,
            on_settings_changed=self.on_settings_changed,
            ask_text=self.ask_text,
            prepare_text=self._prepare_text,
            wiki_running=self.wiki_running,
            focus=self.focus,
        )
        self.app = create_app(
            hooks, self.bus, config_path=self.config_path, map_image_dir=maps,
            pins_store=self.pins, history_store=self.history, horizon_api=self.horizon_api,
            player_notes=self.notes, data_dir=cfg.data_dir, help_path=bootstrap.help_path(),
            wiki_index=self.index, price_client=self.prices,
            character_provider=lambda: self.character)
        self.app.state.jarvis_quit = self.quit
        if self.deps.background:
            from jarvis.achievement_alerts import Alerts, monitor
            state = self.app.state
            state.alerts = Alerts(state, self.settings, cfg.data_dir, self.publish, self.turn_running, self._stop)
            self._bg("achievement-alerts", state.alerts.run)
            self._bg("achievement-monitor", lambda: monitor(state.achievements, self._stop.wait, state.alerts.update))
        port = self.port_override if self.port_override is not None else cfg.ui_port
        last: Exception | None = None
        for p in range(port, port + 10):
            try:
                self.server, self.server_thread = self.deps.start_server(self.app, p)
                self.url = f"http://127.0.0.1:{p}/"
                break
            except Exception as e:  # noqa: BLE001  port in use: next one
                last = e
                log.warning("ui port %d unavailable: %s", p, e)
        else:
            raise RuntimeError(f"UI server could not start: {last}")
        log.info("ui on %s", self.url)
        if self.use_window:
            threading.Thread(target=self._prefetch_atlas, daemon=True, name="atlas-prefetch").start()
        if self.use_window and self.deps.tray is not None:
            try:
                self.tray = self.deps.tray(self.app)
            except Exception as e:  # noqa: BLE001
                log.warning("tray unavailable: %s", e)

    def _prefetch_atlas(self) -> None:
        """World map tiles, once, in the background (one image per 10 s, the wiki's rule):
        the first Atlas view is then sharp at once. Cached for good in data/atlas."""
        if self._stop.wait(60):
            return
        try:
            n = self.app.state.atlas.prefetch_world(sleep=self._stop.wait, stopped=self._stop.is_set)
            if n:
                log.info("atlas: %d world tiles downloaded", n)
        except Exception:  # noqa: BLE001
            log.exception("atlas prefetch failed")

    def _start_hotkey(self, cfg: Config) -> None:
        key = self.settings().get("hotkey") or cfg.hotkey
        try:
            self.listener = self.deps.hotkey(key, self._press, self._release)
        except ValueError as e:
            if self.deps.platform != "darwin":
                log.error("hotkey %r unusable: %s", key, e)
                self.publish({"type": "error", "text": f"Cannot use key {key!r}. {e}"})
                return
            log.warning("hotkey %r does not exist on macOS: using %s", key, MAC_HOTKEY)
            self.listener = self.deps.hotkey(MAC_HOTKEY, self._press, self._release)
        try:
            self.listener.start()
        except Exception as e:  # noqa: BLE001
            log.exception("hotkey listener failed")
            self.publish({"type": "error", "text": f"Hotkey unavailable. {e}"})
        bindings = self.settings().get("controller_bindings")
        if bindings and self.deps.platform == "win32":
            self.set_controller(bindings)

    # keyboard hook thread: O(1) work only
    def _press(self) -> None:
        session = self.session
        if session is None or not self.ready:
            self._preparing()
            return
        session.on_press()

    def _release(self) -> None:
        session = self.session
        if session is not None and self.ready:
            session.on_release()

    def preparing_text(self, lang: str) -> str:
        from jarvis.texts import say
        return say("preparing", lang)

    def _preparing(self) -> None:
        """Key pressed before the pipeline is ready: shown (and spoken once voices exist),
        at most every 3 s."""
        now = time.monotonic()
        if now - self._last_preparing < 3.0:
            return
        self._last_preparing = now
        lang = "en"
        text = self.preparing_text(lang)
        self.publish({"type": "error", "text": text})
        sp = self.speaker
        if sp is not None and not isinstance(sp, NullSpeaker):
            try:
                sp.enqueue(text, lang, sp.current_turn)
            except Exception:  # noqa: BLE001
                log.debug("preparing not spoken", exc_info=True)

    def _wiki_startup_job(self, cfg: Config, embed_ok: bool) -> None:
        """First build (fresh / interrupted), embeddings rebuild (an index built without
        vectors, now that the embed model is here) or the 24 h refresh. Runs on its own
        thread, holding the shared wiki lock (the update button waits for it)."""
        from jarvis import wiki_update
        pages = cfg.data_dir / "wiki"
        state = wiki_update.wiki_state(pages)
        if state in ("fresh", "incomplete"):
            kind = "first"
        elif self.index is not None and getattr(self.index, "needs_rebuild", False):
            if embed_ok:
                kind = "rebuild"
            elif self._graph_outdated():
                kind = "graph"  # the vector rebuild waits for the embed model, the graph does not
            else:
                log.info("index without vectors: rebuild waits for the embed model")
                return
        elif wiki_update.is_stale(wiki_update.last_update(pages), cfg.wiki_refresh_hours):
            kind = "refresh"
        elif self._graph_outdated():
            kind = "graph"  # no download, no Ollama: builds graph.db from the saved pages
        else:
            log.info("wiki refresh not needed (last_update=%s)", wiki_update.last_update(pages))
            return
        if kind == "first" and not embed_ok:
            log.info("first wiki build: the embed model is missing, the index will be FTS only "
                     "and rebuilt with vectors at a later launch")
        log.info("wiki startup job: %s (state=%s)", kind, state)
        if kind == "first":
            self._first_build_running = True  # gate questions from now, not from thread start
        self._wiki_thread = self._bg("wiki-" + kind, lambda: self._run_wiki_job(kind))

    def _run_wiki_job(self, kind: str) -> None:
        if not self._wiki_lock.acquire(blocking=False):
            log.info("wiki job %s skipped: another one is running", kind)
            if kind == "first":
                self._first_build_running = False
            return
        try:
            self._wiki_job_locked(kind)
        finally:
            self._wiki_lock.release()

    def _wiki_job_locked(self, kind: str) -> None:
        cfg = self.cfg
        step = "wiki" if kind in ("first", "rebuild") else None

        def progress(stage: str, text: str) -> None:
            if step:
                self.setup_event(step, "running", text=text, stage=stage)
        if step:
            self.setup_event(step, "running", text="Preparing wiki")
        running = {"type": "wiki_status", "running": True}
        if kind == "graph":
            running["text"] = "Building the knowledge graph (about 2 minutes)…"
        self.publish(running)
        try:
            if kind == "first":
                self._first_build_running = True
                try:
                    res = self.deps.wiki_first_build(self.index, cfg.data_dir, self.facts_db,
                                                     progress=progress)
                finally:
                    self._first_build_running = False
            elif kind == "rebuild":
                progress("index", "Building the wiki index")
                res = self.deps.wiki_rebuild(self.index, cfg.data_dir)
            elif kind == "graph":
                from jarvis import wiki_update
                graph_db, catalog = wiki_update.graph_paths(cfg.data_dir, self.facts_db)
                res = self.deps.graph_build(cfg.data_dir / "wiki", graph_db, catalog)
            else:
                res = self.deps.wiki_refresh(self.index, cfg.data_dir, self.facts_db,
                                             progress=progress)
            log.info("wiki job %s done: %s", kind, res)
            self._swap_map_lookup()
            self._swap_graph()
            self._refresh_whisper_prompt()
        except Exception as e:  # noqa: BLE001
            log.exception("wiki job %s failed", kind)
            self.publish({"type": "wiki_status", "running": False, "error": str(e)})
            if step:
                self.setup_event(step, "error", text=str(e))
            return
        self.publish({"type": "wiki_status", "running": False,
                      "last_update": self.wiki_last_update()})
        if step:
            self.setup_event(step, "done")

    # -- hooks
    def update_wiki(self) -> None:
        """The update button. If the startup job is running, wait for it instead of
        starting a second one (same lock)."""
        if not self._wiki_lock.acquire(blocking=False):
            log.info("update button: the startup wiki job is running, waiting for it")
            with self._wiki_lock:
                return
        try:
            res = self.deps.wiki_refresh(self.index, self.cfg.data_dir, self.facts_db)
            log.info("wiki update done: %s", res)
            self._swap_map_lookup()
            self._swap_graph()
            self._refresh_whisper_prompt()
        finally:
            self._wiki_lock.release()

    def rebuild_graph(self) -> None:
        """The 'Rebuild graph' button: graph.db from the saved pages, no download."""
        from jarvis import wiki_update
        with self._wiki_lock:
            graph_db, catalog = wiki_update.graph_paths(self.cfg.data_dir, self.facts_db)
            res = self.deps.graph_build(self.cfg.data_dir / "wiki", graph_db, catalog)
            log.info("graph rebuild done: %s", res)
            self._swap_graph()

    @property
    def token_path(self) -> Path:
        return self.cfg.data_dir / "jarvis.token"

    def focus(self) -> None:
        """POST /focus (a second launch): bring the window up."""
        if not self.use_window:
            log.info("focus requested: no window (--no-window)")
            return
        self.deps.focus()

    def wiki_running(self) -> bool:
        return self._wiki_lock.locked()

    def cache_stamp(self) -> str:
        """AnswerCache's wiki_updated: the last wiki fetch, else the index file's mtime (an
        index rebuilt from local pages changes it too)."""
        last = self.wiki_last_update()
        if last:
            return last
        try:
            return str(int((self.cfg.data_dir / "wiki.db").stat().st_mtime))
        except OSError:
            return "no-index"

    def wiki_pending(self) -> bool:
        """True until the first Horizon wiki build is done: no rank-1 page on disk yet, or
        the first build is running."""
        if self._first_build_running:
            return True
        if self.cfg is None or self._has_horizon:
            return False
        from jarvis import wiki_update
        self._has_horizon = bool(wiki_update.horizon_pages(self.cfg.data_dir / "wiki"))
        return not self._has_horizon

    def wiki_gate(self, question: str, lang: str) -> str | None:
        """Wiki / web questions wait for the first wiki build (an empty index would answer
        "not found" or guess); character, price and clarify answers go through."""
        wiki_wait = self.wiki_pending()
        if not wiki_wait and not self._llm_pending:
            return None
        from jarvis import conversation, craft_answers, gear
        from jarvis.texts import say
        state = getattr(self.answerer, "conversation", None)
        q = conversation.clean_disfluency(question)
        from jarvis.achievements import is_question
        if is_question(q):
            return None
        from jarvis.tools.character import job_lookup
        if job_lookup(q, state.last() if state else None):
            return None
        equipment = gear.request(q, gear.context(state, q))
        if equipment:
            return say("wiki_pending", lang) if equipment[1] and wiki_wait else None
        if conversation.wallet_amount(q) or craft_answers.intent(q, state.last() if state else None) or (
                conversation.is_statement(q) and conversation.extract_player_facts(q).crafts):
            return None
        from jarvis.router import route
        r = route(question, self.index, relevance_min=self.cfg.relevance_min)
        if r.kind not in GATED_ROUTES:
            return None
        if wiki_wait:
            log.info("wiki_pending: %s question refused until the first wiki build", r.kind)
            return say("wiki_pending", lang)
        log.info("llm pending: %s question refused until the model is pulled", r.kind)
        return say("preparing", lang)

    def wiki_last_update(self) -> str | None:
        from jarvis import wiki_update
        return wiki_update.last_update(self.cfg.data_dir / "wiki")

    def set_model(self, name: str) -> None:
        self.llm.model = name  # the next turn uses it; the server unloads the old one
        self._bg("warm", self._warm)

    def set_hotkey(self, name: str) -> None:
        if self.listener is None:
            raise RuntimeError("Hotkey is inactive")
        self.listener.set_key(name)

    def set_controller(self, bindings: list[str]) -> None:
        if self.listener is None:
            raise RuntimeError("Hotkeys are inactive.")
        self.listener.controller.set_bindings(bindings)

    def capture_controller(self) -> str:
        if self.listener is None:
            raise RuntimeError("Hotkeys are inactive.")
        return self.listener.controller.capture()

    def cancel_controller(self) -> None:
        if self.listener is not None:
            self.listener.controller.cancel()

    def capture_key(self, timeout: float) -> str | None:
        from pynput import keyboard
        got: list = []
        done = threading.Event()

        def on_press(k):
            got.append(k)
            done.set()
            return False

        with keyboard.Listener(on_press=on_press, suppress=False):
            done.wait(timeout)
        if not got:
            return None
        k = got[0]
        return getattr(k, "name", None) or getattr(k, "char", None)

    def set_devices(self, input_name: str, output_choice: str) -> None:
        self._input_device = input_name or ""
        if self.recorder is not None and getattr(self.recorder, "preroll", False):
            self.recorder.close()
            self.recorder.open()
        sink = getattr(self.speaker, "sink", None)
        if sink is not None and hasattr(sink, "device"):
            sink.device = self._output_device(output_choice)
            close = getattr(sink, "close", None)
            if close:
                close()  # reopened on the next sentence, on the new device

    def set_voice(self, language: str, voice, length_scale: float, volume: float, speaker_id: int = 0) -> None:
        """Apply English speech settings without loading a second voice."""
        if self.speaker is None:
            raise RuntimeError("Voice is still loading")
        self.speaker.volume = float(volume)
        if voice and language == "en" and (self._voices.get("en"), self._voice_speaker) != (voice, speaker_id):
            self.speaker.set_voices(str(voice), speaker_id)
            self._voices["en"], self._voice_speaker = str(voice), speaker_id
        self.speaker.set_length_scale(float(length_scale))

    def set_paused(self, paused: bool) -> None:
        if self.listener is not None:
            self.listener.paused = paused
        if paused:
            if self.speaker is not None:
                self.speaker.stop()
            if self.session is not None:
                self.session.reset_conversation()
            self._set_keep_alive(PAUSED_KEEP_ALIVE)
            self._bg("llm-unload", self._unload_models)
        else:
            self._set_keep_alive(self.cfg.ollama_keep_alive)
            if self.ollama_ok:
                self._bg("warm", self._warm)

    def _set_keep_alive(self, value) -> None:
        if self.llm is not None and hasattr(self.llm, "keep_alive"):
            self.llm.keep_alive = value

    def _unload_models(self) -> None:
        """Pause frees the VRAM: the LLM and the embed model."""
        url = self.cfg.ollama_url
        for what, fn, name in (("llm", self.deps.ollama_unload, self.llm.model),
                               ("embed", self.deps.ollama_unload_embed, self.cfg.embed_model)):
            try:
                fn(url, name)
            except Exception as e:  # noqa: BLE001
                log.info("unload of %s model %s failed: %s", what, name, e)

    def check_character(self, name: str) -> str | None:
        from jarvis.tools.character import CharacterClient
        info = CharacterClient(name).get(timeout=5.0)
        return info.job_string if info else None

    def _reset_conversation(self) -> None:
        """Chat cleared from the page: forget the follow-up state, keep what the player stated."""
        if self.session is not None:
            self.session.reset_conversation(full=False)

    def run_diag(self, quick: bool):
        """Streams the diagnostic lines as they come."""
        import queue
        from diag import diagnose
        q: queue.Queue = queue.Queue()
        end = object()

        def work():
            try:
                diagnose.run(quick=quick, out=q.put, app_dir=self.config_path.parent)
            finally:
                q.put(end)

        threading.Thread(target=work, daemon=True, name="diag-run").start()
        while (line := q.get()) is not end:
            yield line

    def clear_cache(self) -> None:
        if self.cache is None:
            raise RuntimeError("Cache unavailable")
        self.cache.clear()

    def map_info(self, zone: str) -> dict | None:
        """{image_url, box, cols, rows} for the window; box from the same calibration as
        pins.cell_of. The wiki image is cached under data/maps on first use."""
        import sqlite3
        from jarvis.knowledge import extract
        from jarvis.knowledge.wiki_fetch import slug
        maps = self.cfg.data_dir / "maps"
        local = maps / f"{slug(zone)}.png"
        if not local.exists():
            try:
                con = sqlite3.connect(f"file:{self.facts_db}?mode=ro", uri=True)
                try:
                    row = con.execute("SELECT image_url FROM zone_maps WHERE lower(zone)=lower(?) "
                                      "ORDER BY map_index LIMIT 1", (zone,)).fetchone()
                finally:
                    con.close()
            except sqlite3.Error as e:
                log.info("no map for %s: %s", zone, e)
                return None
            if not row or not row[0]:
                return None
            try:
                import httpx
                from jarvis.knowledge.wiki_fetch import USER_AGENT
                r = httpx.get(row[0], timeout=8, follow_redirects=True,
                              headers={"User-Agent": USER_AGENT})
                r.raise_for_status()
                local.write_bytes(r.content)
            except Exception as e:  # noqa: BLE001
                log.info("map image for %s not downloaded: %s", zone, e)
                return None
        try:
            from jarvis.ui.raster import map_size
            w, h = map_size(local)
        except Exception as e:  # noqa: BLE001
            log.info("map image for %s unreadable: %s", zone, e)
            return None
        g = extract.grid_config(zone)
        return {"image_url": f"/map-images/{local.name}",
                "box": [g["x0"] * w, g["y0"] * h, g["x1"] * w, g["y1"] * h],
                "cols": int(g["cols"]), "rows": int(g["rows"])}

    def set_on_top(self, flag: bool) -> None:
        from jarvis.ui import window
        window.set_on_top(flag)

    def _whisper_context(self) -> str:
        """Names of the moment for Whisper: what was just talked about, then the character."""
        words = []
        conv = getattr(self.answerer, "conversation", None) if getattr(self, "answerer", None) else None
        for t in reversed((conv.turns() if conv is not None else [])[-3:]):
            words += [w for w in (t.entity, t.zone) if w and w not in words]
        name = self._character_name()
        if name:
            words.append(name)
        return ", ".join(words)

    def _character_name(self) -> str:
        """The current character (Settings): craft levels in player_notes.json follow it."""
        name = getattr(getattr(self, "character", None), "name", "") or ""
        if name:
            return name
        try:
            return self.settings().get("character_name") or ""
        except Exception:  # noqa: BLE001
            return ""

    def turn_running(self) -> bool:
        """A voice or typed answer is in progress (the model switch waits for it)."""
        session = self.session
        return bool(getattr(self, "_typed_active", False)) or (
            session is not None and getattr(session, "state", "IDLE") != "IDLE")

    def on_settings_changed(self, changes: dict) -> None:
        from jarvis.settings import read_psxi_token
        if "psxi_token" in changes:
            old = self.prices.swap(self.deps.price_client(read_psxi_token(self.config_path) or None))
            try:
                old.close()
            except Exception:  # noqa: BLE001
                pass
            self._warm_prices()
        if "vocabulary" in changes and getattr(self, "respeller", None) is not None:
            from jarvis.respell import parse_user
            self.respeller.user = parse_user(changes["vocabulary"])
        if "live_transcript" in changes and self.session is not None:
            self.session.partial_every_s = partial_every(changes["live_transcript"], self.transcriber)
        if "ai_understanding" in changes and self.answerer is not None:
            set_ai = getattr(self.answerer, "set_ai_understanding", None)
            if set_ai is not None:
                set_ai(bool(changes["ai_understanding"]))
        if "answer_length" in changes and self.answerer is not None:
            set_len = getattr(self.answerer, "set_answer_length", None)
            if set_len is not None:
                set_len(changes["answer_length"])
        if "character_name" in changes:
            self.character = self._character_client(changes.get("character_name") or "")
            if self.answerer is not None:  # else _build_pipeline picks self.character up
                self.answerer.character = self.character
            if self.session is not None:  # another character: no follow-up, no stated facts
                self.session.reset_conversation(full=True)

    # -- typed questions
    def ask_text(self, text: str, speak: bool = False) -> None:
        work = self._prepare_text(text, speak)
        if work:
            work()

    def _prepare_text(self, text: str, speak: bool = False):
        """Reserve the newest message in submission order, before dispatching its worker."""
        if not self.ready or self.ui_answerer is None:
            raise RuntimeError(self.preparing_text("en"))
        session = self.session
        with self._chat_lock:
            tid = session.turn_id if session else 0
            voice = session.interrupt_reply() if session else None
            if not session and self.speaker:
                self.speaker.stop()
            self._typed_cancel.set()
            if stop_speech(text):
                return None
            cancel = self._typed_cancel = threading.Event()

        def answer():
            with self._turn_lock:
                if voice and voice.is_alive():
                    voice.join(timeout=1)
                    if voice.is_alive():
                        raise RuntimeError("The previous voice reply is still stopping.")
                if cancel.is_set() or (session and session.turn_id != tid):
                    return
                self._typed_active = True
                try:
                    read = speak or bool(self.settings().get("always_speak", False))
                    self._ask_locked(text, read, session, tid, cancel)
                finally:
                    self._typed_active = False
        return answer

    def _ask_locked(self, text: str, speak: bool, session, tid: int, cancel: threading.Event) -> None:
        lang = "en"
        finished = threading.Event()

        def watch():  # a press starts a new voice turn: this one stops
            while not finished.wait(0.05):
                if self._stop.is_set() or (session is not None and session.turn_id != tid):
                    cancel.set()
                    return

        threading.Thread(target=watch, daemon=True, name="ask-watch").start()
        self.publish({"type": "question", "text": text, "lang": lang})
        log.info("typed question [%s] %r speak=%s", lang, text, speak)
        try:
            for ev in self.ui_answerer.run(text, lang, cancel, turn_id=tid):
                if cancel.is_set() or isinstance(ev, Done):
                    if isinstance(ev, Done):
                        log.info("typed turn done timings=%s", ev.timings)
                    continue
                if isinstance(ev, Say):
                    if speak:
                        with self._chat_lock:
                            if not cancel.is_set():
                                self.speaker.enqueue(ev.text, ev.lang, tid)
                    continue
                msg = event_message(ev)
                if msg:
                    self.publish(msg)
        except Exception as e:  # noqa: BLE001
            log.exception("typed question failed")
            self.publish({"type": "error", "text": f"Answer error: {e}"})
        finally:
            finished.set()

    # -- run / shutdown
    def run(self) -> None:
        """Blocks until the window closes (or quit() / Ctrl-C without a window)."""
        on_top = bool(self.settings().get("always_on_top", False))
        try:
            if self.use_window and self.deps.window is not None:
                try:
                    self.deps.window(self.url, on_top)
                except Exception as e:  # noqa: BLE001  no pywebview / WebView2 broken...
                    log.exception("window failed (%s): opening the browser", type(e).__name__)
                    import webbrowser
                    try:
                        webbrowser.open(self.url)
                    except Exception:  # noqa: BLE001
                        log.exception("browser could not be opened")
                    self._wait_stop()
            else:
                self._wait_stop()
        except KeyboardInterrupt:
            pass

    def _wait_stop(self) -> None:
        while not self._stop.wait(0.5):  # short waits: signals are handled promptly
            pass

    def quit(self) -> None:
        self._stop.set()
        if self.use_window:
            try:
                from jarvis.ui import window
                window.close()
            except Exception:  # noqa: BLE001
                pass

    def shutdown(self) -> None:
        """Idempotent, each part guarded: hotkey, session, mic, speaker, history, cache,
        HTTP clients, tray, server."""
        self._stop.set()
        for t, what in ((self._setup_thread, "setup"), (self._wiki_thread, "wiki job")):
            if t is not None and t.is_alive():
                t.join(WIKI_JOIN_S if what == "wiki job" else 2.0)
                if t.is_alive():
                    log.warning("shutdown: %s still running, abandoned", what)

        def guard(what, fn):
            try:
                fn()
            except Exception:  # noqa: BLE001
                log.exception("shutdown: %s failed", what)

        if self.listener is not None:
            guard("hotkey", self.listener.stop)
        if self.session is not None:
            close = getattr(self.session, "close", None)
            guard("session", close if close else lambda: self.session.join(2.0))
        if self.recorder is not None:
            guard("recorder", self.recorder.close)
        stt_close = getattr(self.transcriber, "close", None)
        if callable(stt_close):  # whisper.cpp's server process
            guard("whisper", stt_close)
        if self.speaker is not None:
            guard("speaker", self.speaker.close)
        if self.history is not None:
            guard("history", self.history.close)
        if self.cache is not None:
            guard("cache", self.cache.close)
        if self.prices is not None:
            guard("prices", lambda: self.prices.target.close())
        if self.horizon_api is not None:
            guard("horizon_api", self.horizon_api.close)
        if self.tray is not None:
            guard("tray", self.tray.stop)
        if self.server is not None:
            self.server.should_exit = True
            if self.server_thread is not None:
                guard("server", lambda: self.server_thread.join(3.0))
        if self._instance is not None and self._instance.held and self.cfg is not None:
            guard("token file", lambda: self.token_path.unlink(missing_ok=True))
        if self._instance is not None:
            guard("instance lock", self._instance.release)
            self._instance = None
        log.info("shutdown complete")


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="jarvis")
    p.add_argument("--config", type=Path, default=None, help="config.toml (default: next to the app)")
    p.add_argument("--no-window", action="store_true", help="serve the UI only (open the URL yourself)")
    p.add_argument("--no-hotkey", action="store_true", help="no push-to-talk listener")
    p.add_argument("--no-refresh", action="store_true", help="skip the background wiki update")
    p.add_argument("--port", type=int, default=None, help="UI port (default: ui_port)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None, deps: Deps | None = None) -> int:
    bootstrap.fix_stdio()
    bootstrap.add_dll_dirs()
    a = parse_args(argv)
    config_path = a.config or bootstrap.default_config_path()
    app = JarvisApp(config_path, deps, window=not a.no_window, hotkey=not a.no_hotkey,
                    refresh=not a.no_refresh, port=a.port)
    try:
        import signal
        signal.signal(signal.SIGTERM, lambda *_: app.quit())
    except (ValueError, OSError, AttributeError):  # not the main thread / platform
        pass
    try:
        try:
            app.start()
        except bootstrap.AlreadyRunning as e:
            token = bootstrap.read_private(app.cfg.data_dir / "jarvis.token")
            return bootstrap.report_already_running(
                e.url, focused=bootstrap.focus_running(e.url, token))
        except Exception:
            log.exception("startup failed")
            raise
        print(f"Eleven Companion on {app.url}", flush=True)
        app.run()
    finally:
        # Release resources even if startup fails partway through.
        app.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
