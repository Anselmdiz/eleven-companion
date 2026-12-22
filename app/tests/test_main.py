"""main.py wiring: startup order, Ollama down, CPU fallback, frozen paths, shutdown, typed
questions through POST /ask. Every heavy part (LLM, Whisper, Piper, hotkey, window, uvicorn)
is a fake injected through Deps."""
from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from jarvis import bootstrap, main as jm
from jarvis.answer import Detail, Done, MapMarks, Say, Source
from jarvis.config import load_config


# ---- fakes ------------------------------------------------------------------------------
class FakeLLM:
    def __init__(self, ok=True, log=None):
        self.ok, self.model, self.log = ok, "qwen3:8b", log if log is not None else []

    def ping(self):
        self.log.append("ping")
        return self.ok

    def stream(self, messages, cancel):
        self.log.append("stream")
        yield "Hi"


class FakeTranscriber:
    def __init__(self, device, fail_load=False):
        self.device, self.fail_load, self.loaded = device, fail_load, False

    def load(self):
        if self.fail_load:
            raise RuntimeError("Library cublas64_12.dll is not found")
        self.loaded = True

    def transcribe(self, audio, cancel=None):
        from jarvis.stt import Transcript
        return Transcript("where can I fish moat carp", "en")

    def set_initial_prompt(self, prompt):
        self.prompt = prompt


class FakeSpeaker:
    def __init__(self):
        self.current_turn, self.listener = 0, None
        self.volume, self.length_scale = 1.0, 1.0
        self.said, self.calls = [], []

    def enqueue(self, text, lang, turn_id):
        self.said.append((text, lang, turn_id))

    def stop(self):
        self.calls.append("stop")

    def busy(self):
        return False

    def warmup(self):
        self.calls.append("warmup")

    def prerender(self):
        self.calls.append("prerender")

    def set_length_scale(self, x):
        self.length_scale = x

    def close(self):
        self.calls.append("close")


class FakeRecorder:
    def __init__(self, preroll=False):
        self.preroll, self.calls = preroll, []

    def open(self):
        self.calls.append("open")

    def start(self):
        self.calls.append("start")

    def stop(self):
        import numpy as np
        return np.zeros(0, dtype=np.float32)

    def close(self):
        self.calls.append("close")


class FakeHotkey:
    def __init__(self, key, on_press, on_release, valid=("f13", "scroll_lock")):
        if key not in valid:
            raise ValueError(f"unknown hotkey {key!r} on this platform")
        self.key, self.paused, self.started, self.stopped = key, False, False, False

    def start(self):
        self.started = True

    def stop(self):
        self.stopped = True

    def set_key(self, k):
        self.key = k


class FakeIndex:
    needs_rebuild = False

    def vocabulary(self, n=200):
        return "Moat Carp, Ronfaure"

    def match_title(self, name, cutoff=None):
        return None

    def titles(self):
        return ["Moat Carp"]

    def chunks_for_titles(self, titles):
        return {}


class FakeServer:
    should_exit = False


class FakeAnswerer:
    """Yields what a wiki turn with a map yields."""

    def __init__(self, index, llm, cfg, **kw):
        self.kw, self.conversation, self.map_lookup, self.character = kw, None, None, None
        self.block = None  # threading.Event: wait on it before the first Say

    def run(self, question, lang, cancel, turn_id=0, started=None):
        if self.block is not None:
            self.block.wait(2)
        yield Say("Moat Carp bite in West Ronfaure.", lang, turn_id)
        yield Detail("**Moat Carp**: West Ronfaure F-8.",
                     [Source("Moat Carp", "https://horizonffxi.wiki/Moat_Carp", 1)])
        yield MapMarks("West Ronfaure", ["F-8"])
        yield Say("Map is ready.", lang, turn_id)
        yield Done({"route_kind": "map", "first_say": 12})


ALL_TAGS = [{"name": "qwen3:8b"}, {"name": "nomic-embed-text:latest"}]


def _offline_prices(token):
    """A real PriceClient that never reaches psxi.gg (startup warm-up included)."""
    import httpx
    from jarvis.tools.prices import PriceClient
    return PriceClient(token=token, client=httpx.Client(
        transport=httpx.MockTransport(lambda r: httpx.Response(401))))
DOWN = "down"


def make_deps(tmp_path, *, llm_ok=True, tags=ALL_TAGS, cuda_fail=False, platform="darwin",
              order=None, hotkey_valid=("f13",)):
    order = order if order is not None else []
    speakers: list[FakeSpeaker] = []
    transcribers: list[FakeTranscriber] = []
    state = {"tags": tags}

    def llm(cfg):
        order.append("llm")
        return FakeLLM(ok=llm_ok, log=order)

    def tags_fn(url):
        if state["tags"] == DOWN:
            raise ConnectionError("connection refused")
        return state["tags"]

    def transcriber(cfg, device, prompt):
        dev = "cuda" if device == "auto" and cuda_fail else ("cpu" if device == "auto" else device)
        t = FakeTranscriber(dev, fail_load=(dev == "cuda" and cuda_fail))
        t.prompt = prompt
        transcribers.append(t)
        order.append(f"transcriber:{dev}")
        return t

    def speaker(cfg, settings, out):
        s = FakeSpeaker()
        speakers.append(s)
        order.append("speaker")
        return s

    def index(cfg):
        order.append("index")
        return FakeIndex()

    def hotkey(key, on_press, on_release):
        return FakeHotkey(key, on_press, on_release, valid=hotkey_valid)

    def start_server(app, port):
        order.append("server")
        return FakeServer(), None

    def pull(url, name, progress):
        order.append(f"pull:{name}")
        state["tags"] = list(state["tags"]) + [{"name": name if ":" in name else name + ":latest"}]

    def first_build(ix, data_dir, facts, progress=None):
        order.append("wiki:first")
        progress and progress("wiki", "téléchargement")
        return {"mode": "full"}

    def refresh(ix, data_dir, facts, progress=None):
        order.append("wiki:refresh")
        return {"mode": "changed"}

    def rebuild(ix, data_dir):
        order.append("wiki:rebuild")

    def graph_build(pages, graph_db, catalog):
        order.append("wiki:graph")
        from jarvis.graph import store
        from jarvis.knowledge import dbswap
        # Mirror the real builder, including Windows readers holding the old file open.
        tmp = graph_db.with_suffix(".db.tmp")
        store.GraphWriter(tmp).finish({})
        dbswap.swap_in(tmp, graph_db)

    def download_voice(name, dest):
        order.append(f"voice:{name}")

    deps = jm.Deps(
        llm=llm, transcriber=transcriber, cuda_check=lambda t: None, speaker=speaker,
        recorder=lambda cfg, sf: FakeRecorder(cfg.mic_preroll), hotkey=hotkey, index=index,
        embedder=lambda cfg: (lambda texts: None), window=None, tray=None,
        ollama_tags=tags_fn, ollama_pull=pull, ollama_unload=lambda url, name: None,
        download_voice=download_voice, start_server=start_server, wiki_first_build=first_build,
        wiki_refresh=refresh, wiki_rebuild=rebuild, graph_build=graph_build,
        web_search=lambda q, t: [],
        answerer=FakeAnswerer, platform=platform, background=False,
        price_client=_offline_prices, ollama_unload_embed=lambda url, name: None)
    deps.speakers, deps.transcribers, deps.order, deps.state = speakers, transcribers, order, state
    return deps


def write_config(tmp_path, extra="") -> Path:
    cfg = tmp_path / "config.toml"
    cfg.write_text(f'hotkey = "scroll_lock"\ndata_dir = "data"\nlog_dir = "logs"\n'
                   f'mic_preroll = false\nwhisper_device = "auto"\n{extra}', encoding="utf-8")
    return cfg


def with_voices(tmp_path):
    v = tmp_path / "data" / "voices"
    v.mkdir(parents=True, exist_ok=True)
    for name in ("en_GB-alan-medium",):
        for ext in (".onnx", ".onnx.json"):
            (v / f"{name}{ext}").write_bytes(b"x")


def complete_wiki(tmp_path, when=None):
    pages = tmp_path / "data" / "wiki"
    pages.mkdir(parents=True, exist_ok=True)
    (pages / "Moat_Carp_1.json").write_text("{}", encoding="utf-8")
    when = when or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (pages / "_state.json").write_text(json.dumps({"last_update": when}), encoding="utf-8")


def start_app(tmp_path, deps, *, voices=True, wiki="complete", refresh=True, extra=""):
    if voices:
        with_voices(tmp_path)
    if wiki == "complete":
        complete_wiki(tmp_path)
    events: list[dict] = []
    app = jm.JarvisApp(write_config(tmp_path, extra), deps, window=False, refresh=refresh,
                       on_step=lambda s: deps.order.append(f"step:{s}"), on_event=events.append)
    app.start()
    return app, events


def rows(events):
    return [(e["step"], e.get("name"), e["status"]) for e in events if e["type"] == "setup"]


# ---- startup ------------------------------------------------------------------------------
def test_startup_order_window_first(tmp_path):
    deps = make_deps(tmp_path)
    app, _ = start_app(tmp_path, deps)
    try:
        assert app.steps == list(jm.STEPS)
        o = deps.order
        # the UI and the hotkey exist before anything slow
        assert o.index("server") < o.index("step:hotkey") < o.index("step:ping") < o.index("ping")
        assert o.index("ping") < o.index("stream")  # warm-up after the ping
        assert o.index("index") < o.index("server")  # opened (cheap), never rebuilt here
        assert o.index("server") < o.index("speaker") < o.index("transcriber:cpu")
        assert deps.transcribers[0].prompt.endswith(", Moat Carp, Ronfaure")  # game terms, then the index vocabulary
        assert deps.speakers[0].calls[:2] == ["warmup", "prerender"]
        assert app.listener.key == "f13" and app.listener.started  # macOS fallback
        assert app.app.state.pins is app.pins  # ONE PinStore for the map lookup and the window
        assert app.app.state.history is app.history
        assert app.ready and "wiki:first" not in o and "wiki:refresh" not in o  # fresh + complete
    finally:
        app.shutdown()


def test_first_launch_flow_and_setup_events(tmp_path, monkeypatch):
    from jarvis.performance import Hardware
    monkeypatch.setattr("jarvis.performance.hardware", lambda: Hardware(16, 8, "", 0))
    monkeypatch.setattr("jarvis.stt_cpp.wanted", lambda setting: False)
    monkeypatch.setattr("jarvis.stt.resolve_device", lambda device: ("cpu", "int8"))
    deps = make_deps(tmp_path, llm_ok=False, tags=[])
    pulls = []

    def pull(url, name, progress):
        deps.order.append(f"pull:{name}")
        for i in range(200):  # floods: throttled to 2 events per second (+ the final one)
            progress({"status": "pulling", "completed": i, "total": 199})
        deps.state["tags"] = deps.state["tags"] + [{"name": name if ":" in name else name + ":latest"}]
        pulls.append(name)

    deps.ollama_pull = pull
    deps.llm = lambda cfg: FakeLLM(ok=True, log=deps.order)  # ok once the model is pulled
    app, events = start_app(tmp_path, deps, voices=False, wiki="fresh")
    try:
        o = deps.order
        assert o.index("server") < o.index("pull:qwen3:8b") < o.index("pull:nomic-embed-text")
        assert o.index("pull:nomic-embed-text") < o.index("voice:en_GB-alan-medium")
        assert o.index("voice:en_GB-alan-medium") < o.index("transcriber:cpu") < o.index("wiki:first")
        r = rows(events)
        order = [(step, status) for step, _n, status in r]
        first = {k: order.index(k) for k in [("model", "running"), ("model", "done"),
                                             ("voices", "running"), ("whisper", "running"),
                                             ("whisper", "done"), ("ready", "done"),
                                             ("wiki", "running"), ("wiki", "done")]}
        assert list(first.values()) == sorted(first.values())
        model_running = [e for e in events if e["type"] == "setup" and e["step"] == "model"
                         and e["status"] == "running" and e.get("name") == "qwen3:8b"]
        assert len(model_running) <= 4  # 1 start + throttled progress + the final 100 %
        assert model_running[-1]["completed"] == 199
        assert [e["text"] for e in events if e["type"] == "setup" and e["step"] == "whisper"
                and e["status"] == "running"][0].count("480 MB") == 1
        assert app.ready
        # the window replays one event per setup row only
        replay = [e for e in app.bus._replay if e["type"] == "setup"]
        keys = [(e["step"], e.get("name")) for e in replay]
        assert len(keys) == len(set(keys))
    finally:
        app.shutdown()


def test_embed_model_checked_even_when_ping_ok(tmp_path):
    deps = make_deps(tmp_path, tags=[{"name": "qwen3:8b"}])
    app, _ = start_app(tmp_path, deps)
    try:
        assert "pull:nomic-embed-text" in deps.order and "pull:qwen3:8b" not in deps.order
    finally:
        app.shutdown()


def test_key_press_before_ready_says_preparing(tmp_path):
    deps = make_deps(tmp_path)
    app, events = start_app(tmp_path, deps)
    try:
        app.ready = False
        app._press()
        app._press()  # throttled: shown once
        app._release()
        errs = [e["text"] for e in events if e["type"] == "error"]
        assert errs == ["Eleven Companion is getting ready…"]
        assert deps.speakers[0].said[-1][0] == "Eleven Companion is getting ready…"
        assert app.session.state == "IDLE"  # never reached the session
        with pytest.raises(RuntimeError, match="getting ready"):
            app.ask_text("where can I fish moat carp")
    finally:
        app.shutdown()


def test_mic_preroll_opens_stream(tmp_path):
    deps = make_deps(tmp_path)
    app, _ = start_app(tmp_path, deps, extra="")
    app.shutdown()
    (tmp_path / "data" / "jarvis.lock").unlink()
    deps2 = make_deps(tmp_path)
    (tmp_path / "config.toml").write_text('mic_preroll = true\ndata_dir = "data"\n', encoding="utf-8")
    app = jm.JarvisApp(tmp_path / "config.toml", deps2, window=False)
    app.start()
    try:
        assert app.recorder.preroll is True and app.recorder.calls == ["open"]
    finally:
        app.shutdown()


def test_ollama_down_still_starts_ui_and_says_it_once(tmp_path):
    deps = make_deps(tmp_path, llm_ok=False, tags=DOWN)
    app, events = start_app(tmp_path, deps)
    try:
        assert "server" in deps.order and app.url  # UI is up
        assert "stream" not in deps.order  # no warm-up request against a dead Ollama
        said = [t for t, _l, _id in deps.speakers[0].said]
        assert said == ["Ollama is not running."]
        errs = [e for e in events if e["type"] == "error"]
        assert errs == [{"type": "error", "text": "Ollama is not running."}]
        assert app.bus.last("error")["text"] == "Ollama is not running."  # replayed to the page
        app._say_ollama_down()  # a second call never repeats it
        assert len(deps.speakers[0].said) == 1
        assert app.ready  # the window and typed questions still work (the Answerer says it)
    finally:
        app.shutdown()


def test_whisper_cuda_failure_falls_back_to_cpu(tmp_path):
    deps = make_deps(tmp_path, cuda_fail=True)
    app, _ = start_app(tmp_path, deps)
    try:
        assert [t.device for t in deps.transcribers] == ["cuda", "cpu"]
        assert app.transcriber.device == "cpu" and app.transcriber.loaded
    finally:
        app.shutdown()


def test_whisper_cuda_check_failure_falls_back_to_cpu(tmp_path):
    deps = make_deps(tmp_path)
    deps.transcriber = lambda cfg, device, prompt: FakeTranscriber(
        "cuda" if device == "auto" else device)

    def check(t):
        if t.device == "cuda":
            raise RuntimeError("cudnn_ops64_9.dll missing")

    deps.cuda_check = check
    app, _ = start_app(tmp_path, deps)
    try:
        assert app.transcriber.device == "cpu"
    finally:
        app.shutdown()


def test_hotkey_unknown_on_windows_reports_error(tmp_path):
    deps = make_deps(tmp_path, platform="win32", hotkey_valid=("f13",))
    app, _ = start_app(tmp_path, deps)
    try:
        assert app.listener is None
        assert "scroll_lock" in app.bus.last("error")["text"]
    finally:
        app.shutdown()


def test_voice_redownloaded_when_one_file_is_missing(tmp_path):
    with_voices(tmp_path)
    (tmp_path / "data" / "voices" / "en_GB-alan-medium.onnx.json").unlink()
    deps = make_deps(tmp_path)
    app, _ = start_app(tmp_path, deps, voices=False)
    try:
        assert [x for x in deps.order if x.startswith("voice:")] == ["voice:en_GB-alan-medium"]
    finally:
        app.shutdown()


# ---- wiki jobs --------------------------------------------------------------------------------
@pytest.mark.parametrize("case,expected", [
    ("fresh", "wiki:first"),
    ("incomplete", "wiki:first"),
    ("stale", "wiki:refresh"),
    ("recent", "wiki:graph"),           # wiki up to date but no graph.db yet
    ("recent_with_graph", None),
])
def test_wiki_startup_job(tmp_path, case, expected):
    deps = make_deps(tmp_path)
    if case == "incomplete":
        pages = tmp_path / "data" / "wiki"
        pages.mkdir(parents=True)
        (pages / "Moat_Carp_1.json").write_text("{}", encoding="utf-8")
    elif case == "stale":
        complete_wiki(tmp_path, "2020-01-01T00:00:00Z")
    elif case == "recent":
        complete_wiki(tmp_path)
    elif case == "recent_with_graph":
        complete_wiki(tmp_path)
        from jarvis.graph import store
        store.GraphWriter(tmp_path / "data" / "graph.db").finish({})
    app, events = start_app(tmp_path, deps, wiki=None)
    try:
        jobs = [x for x in deps.order if x.startswith("wiki:")]
        assert jobs == ([expected] if expected else [])
        if expected:
            assert events[-1] == {"type": "wiki_status", "running": False,
                                  "last_update": app.wiki_last_update()} or \
                events[-1]["type"] == "setup"
    finally:
        app.shutdown()


def test_graph_job_opens_the_graph(tmp_path):
    deps = make_deps(tmp_path)
    app, _ = start_app(tmp_path, deps)
    try:
        assert "wiki:graph" in deps.order
        assert app.graph is not None and app.graph.get("item:none") is None
    finally:
        app.shutdown()


def test_shutdown_closes_whisper_server(tmp_path):
    deps = make_deps(tmp_path)
    app, _ = start_app(tmp_path, deps)
    closed = []
    app.transcriber.close = lambda: closed.append(True)
    app.shutdown()
    assert closed == [True]


def test_graph_job_is_shown_while_it_runs(tmp_path):
    deps = make_deps(tmp_path)
    app, events = start_app(tmp_path, deps)
    try:
        shown = [e for e in events if e["type"] == "wiki_status" and e.get("running")]
        assert any("Building the knowledge graph" in (e.get("text") or "") for e in shown)
    finally:
        app.shutdown()


def test_rebuild_graph_button_builds_and_opens_it(tmp_path):
    deps = make_deps(tmp_path)
    app, _ = start_app(tmp_path, deps)
    try:
        if app._wiki_thread is not None:
            app._wiki_thread.join(5)
        before = deps.order.count("wiki:graph")
        app.rebuild_graph()
        assert deps.order.count("wiki:graph") == before + 1 and app.graph is not None
    finally:
        app.shutdown()


def test_old_graph_format_is_rebuilt(tmp_path):
    complete_wiki(tmp_path)
    import sqlite3
    from jarvis.graph import store
    db = tmp_path / "data" / "graph.db"
    store.GraphWriter(db).finish({})
    con = sqlite3.connect(db)
    con.execute("UPDATE meta SET value='0' WHERE key='format_version'")
    con.commit()
    con.close()
    deps = make_deps(tmp_path)
    app, _ = start_app(tmp_path, deps, wiki=None)
    try:
        assert "wiki:graph" in deps.order
    finally:
        app.shutdown()


def test_no_refresh_flag_skips_wiki_jobs(tmp_path):
    deps = make_deps(tmp_path)
    app, _ = start_app(tmp_path, deps, wiki="fresh", refresh=False)
    try:
        assert not [x for x in deps.order if x.startswith("wiki:")]
    finally:
        app.shutdown()


def test_index_without_vectors_rebuilt_only_with_embed_model(tmp_path):
    FakeIndex.needs_rebuild = True
    try:
        deps = make_deps(tmp_path)
        app, _ = start_app(tmp_path, deps)
        app.shutdown()
        assert "wiki:rebuild" in deps.order
        assert deps.order.index("wiki:rebuild") > deps.order.index("server")  # after the window
        (tmp_path / "data" / "jarvis.lock").unlink(missing_ok=True)
        deps2 = make_deps(tmp_path, tags=DOWN, llm_ok=False)
        app2, _ = start_app(tmp_path, deps2, voices=False, wiki=None)
        app2.shutdown()
        assert "wiki:rebuild" not in deps2.order  # waits for the embed model
    finally:
        FakeIndex.needs_rebuild = False


def test_update_button_waits_for_running_startup_job(tmp_path):
    deps = make_deps(tmp_path)
    app, _ = start_app(tmp_path, deps)
    try:
        app._wiki_lock.acquire()  # the startup job is running
        assert app.wiki_running()
        t = threading.Thread(target=app.update_wiki)
        t.start()
        time.sleep(0.1)
        assert t.is_alive()  # waiting, not a second job
        app._wiki_lock.release()
        t.join(2)
        assert "wiki:refresh" not in deps.order
        app.update_wiki()  # nothing running: a real refresh
        assert deps.order.count("wiki:refresh") == 1
    finally:
        app.shutdown()


def test_map_lookup_guard_on_broken_facts_db(tmp_path):
    deps = make_deps(tmp_path)
    data = tmp_path / "data"
    data.mkdir()
    (data / "facts.db").write_bytes(b"not a sqlite file at all" * 10)
    app, _ = start_app(tmp_path, deps)
    try:
        assert app.map_lookup is None  # no crash
    finally:
        app.shutdown()


def test_swap_map_lookup_closes_old_connection(tmp_path):
    import sqlite3
    from jarvis.knowledge.extract import build_facts
    deps = make_deps(tmp_path)
    app, _ = start_app(tmp_path, deps)
    try:
        build_facts(tmp_path / "data" / "wiki", app.facts_db)
        app._swap_map_lookup()
        first = app.map_lookup
        assert first is not None and app.answerer.map_lookup is first
        app._swap_map_lookup()
        with pytest.raises(sqlite3.ProgrammingError):
            first.__self__.con.execute("SELECT 1")
    finally:
        app.shutdown()


def test_corrupt_answer_cache_does_not_block_startup(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    (data / "answer_cache.db").write_bytes(b"garbage, not sqlite" * 50)
    deps = make_deps(tmp_path)
    app, _ = start_app(tmp_path, deps)
    try:
        assert app.cache is not None
        app.clear_cache()
        assert list(data.glob("answer_cache.db.corrupt"))
    finally:
        app.shutdown()


# ---- single instance --------------------------------------------------------------------------
@pytest.fixture
def no_launch_dialog(monkeypatch):
    # Do not block unattended Windows runs on a native confirmation dialog.
    if sys.platform == "win32":
        import ctypes
        monkeypatch.setattr(ctypes.windll.user32, "MessageBoxW", lambda *args: 1)


def test_second_instance_refused(tmp_path, capsys, monkeypatch, no_launch_dialog):
    monkeypatch.setattr(bootstrap, "focus_running", lambda *args: False)
    deps = make_deps(tmp_path)
    app, _ = start_app(tmp_path, deps)
    try:
        app2 = jm.JarvisApp(tmp_path / "config.toml", make_deps(tmp_path), window=False)
        with pytest.raises(bootstrap.AlreadyRunning) as ei:
            app2.start()
        assert ei.value.url == app.url
        app2.shutdown()  # releases nothing it does not hold
        rc = jm.main(["--config", str(tmp_path / "config.toml"), "--no-window"], deps=make_deps(tmp_path))
        assert rc == 1 and "already running" in capsys.readouterr().out
    finally:
        app.shutdown()
    lock = bootstrap.InstanceLock(tmp_path / "data" / "jarvis.lock")
    assert lock.acquire()  # released at shutdown
    lock.release()


# ---- frozen paths -------------------------------------------------------------------------
def test_frozen_paths(tmp_path, monkeypatch):
    exe_dir = tmp_path / "Eleven Companion"
    internal = exe_dir / "_internal"
    (internal / "docs").mkdir(parents=True)
    (internal / "config.toml").write_text('data_dir = "data"\nlog_dir = "logs"\n', encoding="utf-8")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(exe_dir / "Eleven Companion.exe"))
    monkeypatch.setattr(sys, "_MEIPASS", str(internal), raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "LocalAppData"))

    assert bootstrap.is_frozen()
    cfg_path = bootstrap.default_config_path()
    assert cfg_path == exe_dir / "config.toml"  # not the _internal template
    assert cfg_path.exists()  # missing: the template was copied next to the exe
    cfg = load_config(cfg_path)
    assert cfg.data_dir == exe_dir / "data"  # relative to the config
    assert bootstrap.log_dir(cfg.log_dir) == tmp_path / "LocalAppData" / "Eleven Companion" / "logs"
    assert bootstrap.help_path() == internal / "docs" / "help.md"

    added = []
    monkeypatch.setattr(bootstrap.os, "add_dll_directory", added.append, raising=False)
    assert bootstrap.add_dll_dirs("win32") == [str(internal)]
    assert added == [str(internal)]
    assert bootstrap.add_dll_dirs("darwin") == []


def test_not_frozen_paths(monkeypatch):
    monkeypatch.delattr(sys, "frozen", raising=False)
    assert bootstrap.default_config_path() == bootstrap.SOURCE_APP_DIR / "config.toml"
    assert bootstrap.log_dir(Path("/x/logs")) == Path("/x/logs")
    assert bootstrap.help_path() is None
    assert bootstrap.add_dll_dirs("win32") == []


def test_legacy_language_setting_is_ignored(tmp_path):
    deps = make_deps(tmp_path)
    app, _ = start_app(tmp_path, deps)
    try:
        app.settings = lambda: {"language": "fr"}
        assert app.spoken_lang() == "en"
    finally:
        app.shutdown()


# ---- shutdown -----------------------------------------------------------------------------
def test_clean_shutdown_closes_everything(tmp_path):
    deps = make_deps(tmp_path)
    app, _ = start_app(tmp_path, deps)
    closed = []
    hist_close, cache_close = app.history.close, app.cache.close
    app.history.close = lambda *a, **k: (closed.append("history"), hist_close())
    app.cache.close = lambda: (closed.append("cache"), cache_close())
    app.session.close = lambda: closed.append("session")
    slow = threading.Thread(target=time.sleep, args=(0.3,))
    slow.start()
    app._wiki_thread = slow  # a wiki job still running: shutdown waits for it
    app.shutdown()
    assert not slow.is_alive()
    assert closed == ["session", "history", "cache"]
    assert "close" in deps.speakers[0].calls
    assert app.recorder.calls[-1] == "close"
    assert app.listener.stopped
    assert app.server.should_exit is True


def test_shutdown_without_session_close_joins(tmp_path):
    deps = make_deps(tmp_path)
    app, _ = start_app(tmp_path, deps)
    if hasattr(type(app.session), "close"):
        pytest.skip("Session.close exists")
    app.shutdown()  # falls back to session.join(); must not raise
    app.shutdown()  # idempotent


# ---- typed question -------------------------------------------------------------------------
def _wait(pred, timeout=3.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.01)
    return False


def test_typed_question_via_ask_endpoint(tmp_path):
    deps = make_deps(tmp_path)
    app, events = start_app(tmp_path, deps)
    events.clear()
    try:
        client = TestClient(app.app, base_url="http://127.0.0.1")
        r = client.post("/ask", json={"text": "where can I fish moat carp"},
                        headers={"X-Jarvis-Token": app.app.state.ui_token})
        assert r.status_code == 202
        assert _wait(lambda: any(e["type"] == "turn" for e in events))
        assert _wait(lambda: any(e["type"] == "done" for e in events))
        types = [e["type"] for e in events if e["type"] != "turn"]
        assert types == ["question", "say", "detail", "map", "say", "done"]
        assert events[0] == {"type": "question", "text": "where can I fish moat carp", "lang": "en"}
        assert events[1]["text"] == "Moat Carp bite in West Ronfaure."
        assert [e for e in events if e["type"] == "map"][0]["cells"] == ["F-8"]
        assert [e for e in events if e["type"] == "done"][0]["route"] == "map"
        assert deps.speakers[0].said == []  # speak=False: window only
        turn = [e for e in events if e["type"] == "turn"][0]["turn"]
        assert turn["spoken"].startswith("Moat Carp bite") and not turn["interrupted"]
        # the gate reopened: a second question is accepted
        r = client.post("/ask", json={"text": "où pêcher le Moat Carp", "speak": True},
                        headers={"X-Jarvis-Token": app.app.state.ui_token})
        assert r.status_code == 202
        assert _wait(lambda: len(deps.speakers[0].said) == 2)
        assert deps.speakers[0].said[0][1] == "en"
    finally:
        app.shutdown()


def test_typed_question_refused_while_recording(tmp_path):
    deps = make_deps(tmp_path)
    app, events = start_app(tmp_path, deps)
    try:
        app.session.on_press()  # key held: LISTENING
        assert _wait(lambda: app.session.state == "LISTENING")
        with pytest.raises(RuntimeError, match="already in progress"):
            app.ask_text("where can I fish moat carp")
        assert not [e for e in events if e["type"] == "question"]
        app.session.on_release()
        assert _wait(lambda: app.session.state == "IDLE")
    finally:
        app.shutdown()


@pytest.mark.parametrize("next_text", ["stop talking", "What's my rank?"])
def test_chat_interrupts_an_active_reply(tmp_path, next_text):
    deps = make_deps(tmp_path)
    app, events = start_app(tmp_path, deps)
    try:
        client = TestClient(app.app, base_url="http://127.0.0.1",
                            headers={"X-Jarvis-Token": app.app.state.ui_token})
        block = threading.Event()
        app.answerer.block = block
        assert client.post("/ask", json={"text": "first", "speak": True}).status_code == 202
        assert _wait(lambda: any(e["type"] == "question" for e in events))
        before = deps.speakers[0].calls.count("stop")
        assert client.post("/ask", json={"text": next_text}).status_code == 202
        assert _wait(lambda: deps.speakers[0].calls.count("stop") > before)
        block.set()
        assert _wait(lambda: any(e["type"] == "interrupted" for e in events))
        if next_text != "stop talking":
            assert _wait(lambda: any(e["type"] == "done" for e in events))
        assert [e["text"] for e in events if e["type"] == "question"] == (
            ["first"] if next_text == "stop talking" else ["first", next_text])
        assert not deps.speakers[0].said
    finally:
        app.shutdown()


def test_typed_question_interrupted_by_key_press(tmp_path):
    deps = make_deps(tmp_path)
    app, events = start_app(tmp_path, deps)
    events.clear()
    try:
        block = threading.Event()
        app.answerer.block = block
        t = threading.Thread(target=app.ask_text, args=("where can I fish moat carp",), kwargs={"speak": True})
        t.start()
        assert _wait(lambda: any(e["type"] == "question" for e in events))
        app._press()  # the player starts a voice turn
        assert _wait(lambda: app.session.turn_id == 1)
        time.sleep(0.15)
        block.set()
        t.join(3)
        types = [e["type"] for e in events if e["type"] in ("question", "say", "done", "interrupted")]
        assert types == ["question", "interrupted"]
        assert deps.speakers[0].said == []
        app._release()
    finally:
        app.shutdown()


def test_voice_turn_through_session_publishes_one_done(tmp_path):
    """Real Session + UiAnswerer: question, says, detail, map and exactly ONE done."""
    import numpy as np
    from jarvis.session import Session
    published: list[dict] = []
    lock = threading.Lock()

    def pub(ev):
        with lock:
            published.append(ev)

    class Rec(FakeRecorder):
        def stop(self):
            return np.ones(16000, dtype=np.float32) * 0.1  # 1 s of audio

    sp = FakeSpeaker()
    ui = jm.UiAnswerer(FakeAnswerer(None, None, None), pub)
    s = Session(Rec(), FakeTranscriber("cpu"), ui, sp, ui_publish=pub)
    s.on_press()
    assert _wait(lambda: s.state == "LISTENING")
    s.on_release()
    assert _wait(lambda: any(e["type"] == "done" for e in published))
    s.join(2)
    types = [e["type"] for e in published if e["type"] != "state"]
    assert types == ["question", "say", "detail", "map", "say", "done"]
    assert types.count("done") == 1 and "interrupted" not in types
    assert [t for t, _l, _i in sp.said] == ["Moat Carp bite in West Ronfaure.", "Map is ready."]


def test_voice_turn_publishes_say_and_done():
    """The Session publishes question/detail/map; UiAnswerer adds say + done."""
    published = []
    ui = jm.UiAnswerer(FakeAnswerer(None, None, None), published.append)
    cancel = threading.Event()
    evs = list(ui.run("q", "en", cancel, turn_id=3, started=0.0))
    assert isinstance(evs[-1], Done)
    assert published == [{"type": "say", "text": "Moat Carp bite in West Ronfaure.", "lang": "en"},
                         {"type": "say", "text": "Map is ready.", "lang": "en"},
                         {"type": "done", "route": "map"}]
    published.clear()
    cancel.set()
    gen = ui.run("q", "en", cancel)
    next(gen)
    gen.close()
    assert published == [{"type": "interrupted"}]


def test_settings_hooks(tmp_path):
    deps = make_deps(tmp_path)
    app, _ = start_app(tmp_path, deps)
    try:
        app.set_model("qwen3:14b")
        assert app.llm.model == "qwen3:14b"
        sp = deps.speakers[0]
        sp.set_voices = lambda en, sid: sp.calls.append(("voices", en, sid))
        app.set_voice("en", "en_US-sample-medium", 1.2, 0.5)
        assert sp.length_scale == 1.2 and sp.volume == 0.5
        assert ("voices", "en_US-sample-medium", 0) in sp.calls
        app.set_voice("auto", None, 1.0, 1.0)  # no voice: kept
        assert sum(1 for c in sp.calls if isinstance(c, tuple)) == 1
        app.set_paused(True)
        assert app.listener.paused is True and "stop" in sp.calls
        app.app.state.set_paused(False)  # the tray's entry point
        assert app.listener.paused is False and app.app.state.is_paused() is False
        old = app.prices.target
        (tmp_path / "secrets.toml").write_text('psxi_token = "abc"\n', encoding="utf-8")
        app.on_settings_changed({"psxi_token": "abc"})
        assert app.prices.target is not old and app.prices.available()
        app.set_hotkey("scroll_lock")
        assert app.listener.key == "scroll_lock"
        app.clear_cache()
        assert app.answerer.kw["cache"] is app.cache
        assert callable(app.answerer.kw["wiki_updated"])
    finally:
        app.shutdown()


# ---- R2 /wiki-status reports the startup job, R3 POST /focus ------------------------------
def test_wiki_status_reports_startup_job(tmp_path):
    deps = make_deps(tmp_path)
    app, _ = start_app(tmp_path, deps)
    try:
        client = TestClient(app.app, base_url="http://127.0.0.1")
        assert client.get("/wiki-status").json()["running"] is False
        app._wiki_lock.acquire()  # the startup / 24 h job holds the shared lock
        try:
            assert client.get("/wiki-status").json()["running"] is True
        finally:
            app._wiki_lock.release()
    finally:
        app.shutdown()


def test_focus_endpoint_requires_token_and_calls_window(tmp_path):
    deps = make_deps(tmp_path)
    focused = []
    deps.focus = lambda: focused.append(True)
    with_voices(tmp_path)
    complete_wiki(tmp_path)
    app = jm.JarvisApp(write_config(tmp_path), deps, window=True)
    app.start()
    try:
        client = TestClient(app.app, base_url="http://127.0.0.1")
        assert client.post("/focus").status_code == 403  # no token
        assert client.post("/focus", headers={"X-Jarvis-Token": "nope"}).status_code == 403
        r = client.post("/focus", headers={"X-Jarvis-Token": app.app.state.ui_token})
        assert r.status_code == 200 and focused == [True]
        tok = tmp_path / "data" / "jarvis.token"
        assert tok.read_text() == app.app.state.ui_token
        if sys.platform != "win32":
            assert (tok.stat().st_mode & 0o777) == 0o600  # readable by the user only
    finally:
        app.shutdown()
    assert not (tmp_path / "data" / "jarvis.token").exists()  # removed at shutdown


def test_second_launch_focuses_the_running_window(tmp_path, capsys, monkeypatch, no_launch_dialog):
    deps = make_deps(tmp_path)
    focused = []
    deps.focus = lambda: focused.append(True)
    with_voices(tmp_path)
    complete_wiki(tmp_path)
    app = jm.JarvisApp(write_config(tmp_path), deps, window=True)
    app.start()
    client = TestClient(app.app, base_url="http://127.0.0.1")
    calls = []

    def post(url, headers, timeout):
        calls.append(url)
        return client.post("/focus", headers=headers)

    try:
        token = bootstrap.read_private(tmp_path / "data" / "jarvis.token")
        assert bootstrap.focus_running(app.url, token, post=post) is True
        assert focused == [True] and calls == [app.url.rstrip("/") + "/focus"]
        assert bootstrap.focus_running(app.url, "wrong", post=post) is False
        assert bootstrap.focus_running(app.url, None, post=post) is False
        # The fake server does not listen on a real HTTP port.
        monkeypatch.setattr(bootstrap, "focus_running", lambda *args: False)
        rc = jm.main(["--config", str(tmp_path / "config.toml")], deps=make_deps(tmp_path))
        assert rc == 1
        out = capsys.readouterr().out
        assert "already running" in out and token not in out
    finally:
        app.shutdown()


# ---- last round: wiki gate, Answerer wiring ---------------------------------------------------
def test_wiki_question_gated_until_first_build(tmp_path, monkeypatch):
    from jarvis import router
    from jarvis.router import Route
    kinds = {"how does treasure hunter work": "wiki", "what level am I": "self",
             "how much is a moat carp": "price", "latest news": "web"}
    monkeypatch.setattr(router, "route", lambda q, ix, **kw: Route(kinds[q], None, []))
    deps = make_deps(tmp_path)
    app, events = start_app(tmp_path, deps, wiki=None, refresh=False)  # no Horizon page yet
    try:
        assert app.wiki_pending()
        assert app.wiki_gate("Qu’est-ce que j’ai dans ma main hand ?", "fr") is None
        assert app.wiki_gate("How can I upgrade my weapon?", "en").startswith("The wiki is still")
        for q in ("how does treasure hunter work", "latest news"):
            events.clear()
            app.ask_text(q, speak=True)
            types = [e["type"] for e in events if e["type"] != "turn"]
            assert types == ["question", "say", "detail", "done"]
            msg = "The wiki is still downloading, try again in a few minutes."
            assert events[1]["text"] == msg and events[2]["markdown"] == msg
            assert [e for e in events if e["type"] == "done"][0]["route"] == "wiki_pending"
        assert deps.speakers[0].said[-1][0].startswith("The wiki is still downloading")
        for q in ("what level am I", "how much is a moat carp"):  # character, price: answered
            events.clear()
            app.ask_text(q)
            assert [e for e in events if e["type"] == "say"][0]["text"].startswith("Moat Carp bite")
        # first build done: no gate
        complete_wiki(tmp_path)
        assert not app.wiki_pending()
        assert app.wiki_gate("how does treasure hunter work", "en") is None
        app._first_build_running = True  # while the first build runs: gated again
        assert app.wiki_gate("how does treasure hunter work", "fr").startswith("The wiki is still downloading")
    finally:
        app.shutdown()


@pytest.mark.parametrize("command", ["Stop talking!", "What's my rank?"])
def test_chat_interrupts_playback_after_text_has_finished(tmp_path, command):
    from test_tts_queue import make
    app, events = start_app(tmp_path, make_deps(tmp_path))
    speaker, _, sink = make()
    app.speaker = app.session.speaker = speaker
    try:
        client = TestClient(app.app, base_url="http://127.0.0.1",
                            headers={"X-Jarvis-Token": app.app.state.ui_token})
        assert client.post("/ask", json={"text": "first", "speak": True}).status_code == 202
        assert _wait(lambda: len(sink.blocks) > 2 and any(e["type"] == "done" for e in events))
        start = time.monotonic()
        assert client.post("/ask", json={"text": command}).status_code == 202
        assert _wait(lambda: sink.aborts and not speaker.busy())
        assert sink.aborts[-1] - start < 0.2
        if command.startswith("What"):
            assert _wait(lambda: len([e for e in events if e["type"] == "done"]) == 2)
        else:
            assert len([e for e in events if e["type"] == "question"]) == 1
    finally:
        app.shutdown()


def test_typed_stop_silences_playback_without_another_reply(tmp_path):
    deps = make_deps(tmp_path)
    app, events = start_app(tmp_path, deps)
    try:
        speaker = deps.speakers[0]
        before = speaker.calls.count("stop")
        events.clear()
        app.ask_text("Stop talking.", speak=True)
        assert speaker.calls.count("stop") == before + 1
        assert not any(e["type"] in ("question", "say") for e in events)
    finally:
        app.shutdown()


def test_always_speak_setting_voices_typed_questions(tmp_path, monkeypatch):
    from jarvis import router
    from jarvis.router import Route
    monkeypatch.setattr(router, "route", lambda q, ix, **kw: Route("wiki", None, []))
    deps = make_deps(tmp_path)
    app, _ = start_app(tmp_path, deps, wiki=None, refresh=False, extra="always_speak = true\n")
    try:
        before = len(deps.speakers[0].said)
        app.ask_text("how does treasure hunter work")          # speak not asked by the page
        assert len(deps.speakers[0].said) > before
    finally:
        app.shutdown()


def test_gate_through_ui_answerer_when_cancelled():
    published = []
    ui = jm.UiAnswerer(FakeAnswerer(None, None, None), published.append, gate=lambda q, l: "wait")
    cancel = threading.Event()
    cancel.set()
    evs = list(ui.run("q", "en", cancel))
    assert published == [{"type": "interrupted"}] and isinstance(evs[-1], Done)


def test_answerer_gets_horizon_stamp_and_answer_length(tmp_path):
    deps = make_deps(tmp_path)
    lengths = []
    FakeAnswerer.set_answer_length = lambda self, v: lengths.append(v)
    try:
        app, _ = start_app(tmp_path, deps, extra='answer_length = "short"\n')
        try:
            kw = app.answerer.kw
            assert kw["horizon"] is app.horizon_api
            stamp = kw["wiki_updated"]()
            assert isinstance(stamp, str) and stamp  # never empty
            assert lengths == ["short"]
            app.on_settings_changed({"answer_length": "normal"})
            assert lengths == ["short", "normal"]
        finally:
            app.shutdown()
    finally:
        del FakeAnswerer.set_answer_length


def test_shutdown_joins_setup_before_wiki_job(tmp_path):
    deps = make_deps(tmp_path)
    app, _ = start_app(tmp_path, deps)
    order = []

    class T:
        def __init__(self, name):
            self.name = name

        def is_alive(self):
            return True

        def join(self, timeout=None):
            order.append(self.name)

    app._setup_thread, app._wiki_thread = T("setup"), T("wiki")
    app.shutdown()
    assert order == ["setup", "wiki"]


# ---- final review fixes ----------------------------------------------------------------------
def test_window_failure_falls_back_to_browser(tmp_path, monkeypatch):
    import webbrowser
    deps = make_deps(tmp_path)
    opened = []
    monkeypatch.setattr(webbrowser, "open", lambda url: opened.append(url))

    def broken_window(url, on_top):
        raise RuntimeError("WebView2 runtime missing")
    deps.window = broken_window
    with_voices(tmp_path)
    complete_wiki(tmp_path)
    app = jm.JarvisApp(write_config(tmp_path), deps, window=True)
    app.start()
    t = threading.Thread(target=app.run, daemon=True)
    try:
        t.start()
        assert _wait(lambda: opened == [app.url])
        assert t.is_alive()  # still serving: waits for quit / the tray
        app._stop.set()
        t.join(2)
        assert not t.is_alive()
    finally:
        app.shutdown()


def test_pause_unloads_llm_and_embed_model_and_keep_alive(tmp_path):
    deps = make_deps(tmp_path)
    unloaded = []
    deps.ollama_unload = lambda url, name: unloaded.append(("llm", name))
    deps.ollama_unload_embed = lambda url, name: unloaded.append(("embed", name))
    app, _ = start_app(tmp_path, deps)
    try:
        app.llm.keep_alive = -1
        app.set_paused(True)
        assert ("llm", "qwen3:8b") in unloaded and ("embed", "nomic-embed-text") in unloaded
        assert app.llm.keep_alive == jm.PAUSED_KEEP_ALIVE
        app.set_paused(False)
        assert app.llm.keep_alive == -1  # config value (default -1: stay loaded)
    finally:
        app.shutdown()


def test_default_factories_pass_keep_alive(tmp_path):
    cfg = load_config(write_config(tmp_path, 'ollama_keep_alive = "45m"\n'))
    assert jm._default_llm(cfg).keep_alive == "45m"


def test_prices_warmed_at_startup_when_token(tmp_path):
    deps = make_deps(tmp_path)
    made = []

    def factory(token):
        c = _offline_prices(token)
        c.warm = lambda: made.append(token)
        return c
    deps.price_client = factory
    (tmp_path / "secrets.toml").write_text('psxi_token = "abc"\n', encoding="utf-8")
    app, _ = start_app(tmp_path, deps)
    try:
        assert made == ["abc"]
        app.on_settings_changed({"psxi_token": "abc"})
        assert made == ["abc", "abc"]  # a new token warms the new client too
    finally:
        app.shutdown()


def test_ollama_down_then_up_continues_setup_quietly(tmp_path):
    deps = make_deps(tmp_path, tags=jm_down(), llm_ok=True)
    deps.ollama_retry_s = 0.05
    app, events = start_app(tmp_path, deps)
    try:
        assert not app.ollama_ok and app.bus.last("error") is not None
        n_said = len(deps.speakers[0].said)
        deps.state["tags"] = [{"name": "qwen3:8b"}]  # up, the embed model still missing
        assert _wait(lambda: app.ollama_ok)
        assert _wait(lambda: "stream" in deps.order)  # warm-up done
        assert "pull:nomic-embed-text" in deps.order
        # The retry thread publishes this after warm-up, not when streaming starts.
        assert _wait(lambda: any(e["type"] == "error_clear" for e in events))
        assert app.bus.last("error") is None
        assert len(deps.speakers[0].said) == n_said  # nothing spoken
    finally:
        app.shutdown()


def jm_down():
    return DOWN


def test_first_launch_voices_and_whisper_do_not_wait_for_the_pull(tmp_path):
    deps = make_deps(tmp_path, tags=[])
    deps.background = True
    release = threading.Event()

    def pull(url, name, progress):
        deps.order.append(f"pull:{name}")
        release.wait(5)
        deps.state["tags"] = deps.state["tags"] + [{"name": name if ":" in name else name + ":latest"}]
    deps.ollama_pull = pull
    app, _ = start_app(tmp_path, deps, wiki="fresh")
    try:
        assert _wait(lambda: app.ready)  # typed / price answers work during the pull
        assert "pull:qwen3:8b" in deps.order and "wiki:first" not in deps.order
        assert app.wiki_pending()  # wiki answers still wait
        release.set()
        assert _wait(lambda: "wiki:first" in deps.order)
        assert _wait(lambda: "stream" in deps.order)
    finally:
        release.set()
        app.shutdown()


def test_character_set_before_pipeline_is_applied_and_shared(tmp_path):
    deps = make_deps(tmp_path)
    with_voices(tmp_path)
    complete_wiki(tmp_path)
    app = jm.JarvisApp(write_config(tmp_path), deps, window=False)
    app.setup = lambda: None  # stop before the pipeline
    app.start()
    try:
        app.on_settings_changed({"character_name": "Testaroo"})  # no answerer yet: no crash
        ch = app.character
        assert ch is not None and ch.name == "Testaroo"
        assert app.app.state.character_provider() is ch  # ONE client for the window too
        jm.JarvisApp.setup(app)
        assert app.answerer.kw["character"] is ch
        app.on_settings_changed({"character_name": ""})
        assert app.character is None and app.answerer.character is None
        assert app.app.state.character_provider() is None
    finally:
        app.shutdown()


def test_preparing_does_not_read_config_in_the_key_hook(tmp_path):
    deps = make_deps(tmp_path)
    app, events = start_app(tmp_path, deps)
    try:
        app.ready = False

        def boom():
            raise AssertionError("config.toml read in the keyboard hook")
        app.settings = boom
        app._press()
        assert [e["text"] for e in events if e["type"] == "error"][-1] == "Eleven Companion is getting ready…"
        app._last_preparing = 0.0
        app.on_settings_changed({"language": "en"})
        app._press()
        assert [e["text"] for e in events if e["type"] == "error"][-1] == "Eleven Companion is getting ready…"
    finally:
        app.shutdown()


def test_whisper_prompt_refreshed_after_wiki_build(tmp_path):
    deps = make_deps(tmp_path)
    vocab = ["Moat Carp, Ronfaure"]
    deps.index = lambda cfg: type("Ix", (FakeIndex,), {"vocabulary": lambda self, n=200: vocab[0]})()

    def first_build(ix, data_dir, facts, progress=None):
        deps.order.append("wiki:first")
        vocab[0] = "Moat Carp, Ronfaure, Selbina"
        return {"mode": "full"}
    deps.wiki_first_build = first_build
    app, _ = start_app(tmp_path, deps, wiki="fresh")
    try:
        assert "wiki:first" in deps.order
        assert app.transcriber.prompt.endswith(", Moat Carp, Ronfaure, Selbina")
    finally:
        app.shutdown()


def test_answerer_gets_the_graph_at_startup_and_on_swap(tmp_path):
    deps = make_deps(tmp_path)
    app, _ = start_app(tmp_path, deps)
    try:
        if app._wiki_thread is not None:
            app._wiki_thread.join(5)
        assert app.graph is not None and app.answerer.graph is app.graph
        old = app.graph
        app._swap_graph()
        assert app.answerer.graph is app.graph and app.graph is not old
        assert old.get("item:none") is None  # a turn still reading the old graph is not cut
    finally:
        app.shutdown()


def test_old_format_graph_is_not_used(tmp_path):
    import sqlite3
    deps = make_deps(tmp_path)
    app, _ = start_app(tmp_path, deps)
    try:
        if app._wiki_thread is not None:
            app._wiki_thread.join(5)
        con = sqlite3.connect(app.graph_db)
        con.execute("UPDATE meta SET value='1' WHERE key='format_version'")
        con.commit()
        con.close()
        app._swap_graph()
        assert app.graph is None and app.answerer.graph is None
    finally:
        app.shutdown()


def test_character_change_resets_the_conversation(tmp_path):
    deps = make_deps(tmp_path)
    app, _ = start_app(tmp_path, deps)
    try:
        resets = []
        app.session.reset_conversation = lambda full=True: resets.append(full)
        app.on_settings_changed({"character_name": "Otherone"})
        assert resets == [True]
    finally:
        app.shutdown()


def test_notes_follow_the_current_character(tmp_path):
    deps = make_deps(tmp_path)
    app, _ = start_app(tmp_path, deps)
    try:
        app.on_settings_changed({"character_name": "Testaroo"})
        app.notes.set_craft("Fishing", 30)
        app.on_settings_changed({"character_name": "Otherone"})
        assert app.notes.get_crafts() == {}
        app.on_settings_changed({"character_name": "Testaroo"})
        assert app.notes.get_crafts() == {"Fishing": 30}
    finally:
        app.shutdown()


def test_done_carries_pending_yes_no():
    class Asks:
        def run(self, q, lang, cancel, turn_id=None):
            yield Done({"route_kind": "web", "pending": "yes_no"})
    published = []
    list(jm.UiAnswerer(Asks(), published.append).run("q", "en", threading.Event(), turn_id=1, started=0.0))
    assert published == [{"type": "done", "route": "web", "pending": "yes_no"}]
