import json
import threading
import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from jarvis.settings import load_settings
from jarvis.ui.server import HOST, PublishBus, UiHooks, build_server, create_app

CONFIG = 'hotkey = "f9"\nllm_model = "qwen3:8b"\nollama_url = "http://ollama.test"\nui_port = 8765\n'


@pytest.fixture
def cfg(tmp_path):
    p = tmp_path / "config.toml"
    p.write_text(CONFIG, encoding="utf-8")
    return p


TEST_HOSTS = ("127.0.0.1", "localhost", "testserver")


def make_client(cfg, hooks=None, bus=None, token=True):
    bus = bus or PublishBus()
    app = create_app(hooks or UiHooks(), bus, config_path=cfg, keepalive_s=0.2,
                     allowed_hosts=TEST_HOSTS)
    headers = {"X-Jarvis-Token": app.state.ui_token} if token else {}
    return TestClient(app, headers=headers), bus


def read_events(resp, n, timeout=5.0):
    out, deadline = [], time.monotonic() + timeout
    for line in resp.iter_lines():
        if line.startswith("data:"):
            out.append(json.loads(line[5:].strip()))
            if len(out) >= n:
                break
        if time.monotonic() > deadline:
            break
    return out


# ---- brief tests ----------------------------------------------------------------------
def test_events_stream_delivers_published_event(cfg):
    client, bus = make_client(cfg)
    with client:
        def later():
            time.sleep(0.3)
            bus.publish({"type": "question", "text": "where is moat carp", "lang": "en"})
        threading.Thread(target=later, daemon=True).start()
        with client.stream("GET", "/events") as resp:
            assert resp.status_code == 200
            assert resp.headers["content-type"].startswith("text/event-stream")
            evs = read_events(resp, 3)
    assert [e for e in evs if not e["type"].startswith("replay")] == [
        {"type": "question", "text": "where is moat carp", "lang": "en"}]


def test_events_fan_out_to_every_client():
    bus = PublishBus()
    a, b = bus.subscribe(), bus.subscribe()
    bus.publish({"type": "state", "state": "LISTENING"})
    assert a.get_nowait()["state"] == "LISTENING" and b.get_nowait()["state"] == "LISTENING"


def test_slow_client_is_dropped():
    bus = PublishBus(max_queue=3)
    slow, ok = bus.subscribe(), bus.subscribe()
    for i in range(5):
        bus.publish({"type": "state", "state": str(i)})
        ok.get_nowait()
    assert slow.dropped and not ok.dropped
    assert bus.client_count() == 1


def test_update_wiki_returns_202(cfg):
    called = threading.Event()
    client, _ = make_client(cfg, UiHooks(on_update_wiki=called.set))
    r = client.post("/update-wiki")
    assert r.status_code == 202
    assert called.wait(2)


def test_rebuild_graph_returns_202(cfg):
    called = threading.Event()
    client, _ = make_client(cfg, UiHooks(rebuild_graph=called.set))
    assert client.post("/rebuild-graph").status_code == 202
    assert called.wait(2)


def test_graph_status_reads_the_build_report(cfg, tmp_path):
    import json as _json
    client, _ = make_client(cfg)
    assert client.get("/graph-status").json() == {"built": False}
    report = cfg.parent / "data" / "graph_report.json"
    report.parent.mkdir(exist_ok=True)
    report.write_text(_json.dumps({"entities": {"item": 100, "zone": 20}, "edges": {"drops": 600, "exit_to": 300}, "seconds": 95.2,
                                   "built_at": "2026-12-21T13:00:00+00:00", "error": None}))
    r = client.get("/graph-status").json()
    assert r == {"built": True, "entities": 120, "edges": 900, "seconds": 95.2,
                 "built_at": "2026-12-21T13:00:00+00:00", "error": None}


def test_binds_localhost_only():
    assert HOST == "127.0.0.1"
    server = build_server(create_app(UiHooks(), PublishBus()), port=8765)
    assert server.config.host == "127.0.0.1" and server.config.port == 8765


def test_rejects_foreign_host_and_cross_origin_posts(cfg):
    client, _ = make_client(cfg)
    assert client.get("/", headers={"host": "evil.example"}).status_code == 403
    r = client.post("/settings", json={"hotkey": "f8"}, headers={"origin": "https://evil.example"})
    assert r.status_code == 403
    assert load_settings(cfg)["hotkey"] == "f9"


def test_page_served(cfg):
    client, _ = make_client(cfg)
    r = client.get("/")
    assert r.status_code == 200 and "Eleven Companion" in r.text
    assert client.get("/static/leaflet/leaflet.js").status_code == 200


def test_map_route_uses_hook(cfg):
    info = {"image_url": "/map-images/x.png", "box": [0, 0, 512, 512], "cols": 16, "rows": 16}
    client, _ = make_client(cfg, UiHooks(map_info=lambda z: info if z == "West Ronfaure" else None))
    assert client.get("/map/West Ronfaure").json() == info
    assert client.get("/map/Nowhere").status_code == 404


# ---- settings ---------------------------------------------------------------------------
def test_settings_lists_ollama_models(cfg, monkeypatch):
    calls = []

    def fake_tags(url):
        calls.append(url)
        return [{"name": "qwen3:8b", "size": 5_200_000_000},
                {"name": "qwen3:14b", "size": 9_300_000_000}]

    monkeypatch.setattr("jarvis.ui.ollama_admin.fetch_tags", fake_tags)
    client, _ = make_client(cfg)
    models = client.get("/models").json()["models"]
    assert calls == ["http://ollama.test"]
    by = {m["name"]: m for m in models}
    assert by["qwen3:8b"]["vram_warning"] is False and by["qwen3:14b"]["vram_warning"] is True
    assert by["qwen3:8b"]["size_gb"] == pytest.approx(5.2, abs=0.05)
    assert by["qwen3:8b"]["current"] is True


def test_settings_lists_models_from_hook(cfg):
    client, _ = make_client(cfg, UiHooks(list_models=lambda: [{"name": "m:1b", "size": 10**9}]))
    assert [m["name"] for m in client.get("/models").json()["models"]] == ["m:1b"]


def test_model_switch_applies_next_turn(cfg):
    applied = []
    client, _ = make_client(cfg, UiHooks(set_model=applied.append))
    r = client.post("/settings", json={"llm_model": "qwen3:14b"})
    assert r.status_code == 200
    assert applied == ["qwen3:14b"]
    assert r.json()["restart_required"] is False
    assert load_settings(cfg)["llm_model"] == "qwen3:14b"


def test_settings_post_rejects_unknown_key(cfg):
    client, _ = make_client(cfg)
    r = client.post("/settings", json={"nope": 1})
    assert r.status_code == 400


def test_psxi_token_never_returned(cfg):
    client, _ = make_client(cfg)
    assert client.post("/settings", json={"psxi_token": "tok-123456"}).status_code == 200
    body = client.get("/settings").text
    assert "tok-123456" not in body
    assert json.loads(body)["settings"]["psxi_token_set"] is True
    assert "tok-123456" not in client.post("/settings", json={"hotkey": "f8"}).text


def test_missing_hook_reports_not_available(cfg):
    client, _ = make_client(cfg)
    r = client.post("/character/check", json={"name": "Juvi"})
    assert r.status_code == 501 and "not available yet" in r.json()["detail"]
    assert client.get("/capabilities").json()["check_character"] is False


def test_character_check_uses_hook(cfg):
    client, _ = make_client(cfg, UiHooks(check_character=lambda n: "WAR37/NIN18"))
    assert client.post("/character/check", json={"name": "Juvi"}).json() == {"job": "WAR37/NIN18"}


def test_pause_ignores_hotkey(cfg):
    from pynput.keyboard import KeyCode

    from jarvis.hotkey import HotkeyListener
    presses = []
    hk = HotkeyListener("a", on_press=lambda: presses.append(1), on_release=lambda: None)
    client, _ = make_client(cfg, UiHooks(set_paused=lambda p: setattr(hk, "paused", p)))
    assert client.post("/pause", json={"paused": True}).json() == {"paused": True}
    hk._on_press(KeyCode.from_char("a"))
    assert presses == []
    client.post("/pause", json={"paused": False})
    hk._on_press(KeyCode.from_char("a"))
    assert presses == [1]


def test_diag_streams_lines(cfg):
    bus = PublishBus()
    sub = bus.subscribe()
    client, _ = make_client(cfg, UiHooks(run_diag=lambda quick: iter(["GPU: ok", "Ollama: ok"])), bus)
    assert client.post("/diag", json={"quick": True}).status_code == 202
    got, deadline = [], time.monotonic() + 3
    while time.monotonic() < deadline and not any(e["type"] == "diag_done" for e in got):
        try:
            got.append(sub.get(timeout=0.1))
        except Exception:  # noqa: BLE001
            pass
    assert [e["line"] for e in got if e["type"] == "diag"] == ["GPU: ok", "Ollama: ok"]


# ---- audio devices (coexistence + Bluetooth) ---------------------------------------------
class FakeSD:
    def __init__(self, devices, hostapis, default=(0, 1)):
        self._devices, self._hostapis = devices, hostapis
        self.default = SimpleNamespace(device=default)
        self.opened = []

    def query_devices(self):
        return self._devices

    def query_hostapis(self):
        return self._hostapis

    class WasapiSettings:
        def __init__(self, exclusive=False, **kw):
            self.exclusive = exclusive

    def InputStream(self, **kw):  # noqa: N802
        self.opened.append(("in", kw))
        return SimpleNamespace(**kw)

    def OutputStream(self, **kw):  # noqa: N802
        self.opened.append(("out", kw))
        return SimpleNamespace(**kw)


def _dev(name, hostapi, ins=0, outs=0):
    return {"name": name, "hostapi": hostapi, "max_input_channels": ins,
            "max_output_channels": outs, "default_samplerate": 48000.0}


HOSTAPIS = [{"name": "MME", "default_input_device": 0, "default_output_device": 1},
            {"name": "Windows WASAPI", "default_input_device": 2, "default_output_device": 4}]
DEVICES = [
    _dev("Microphone (Realtek)", 0, ins=2),
    _dev("Speakers (Realtek)", 0, outs=2),
    _dev("Microphone (Realtek Audio)", 1, ins=2),
    _dev("Speakers (Realtek Audio)", 1, outs=2),
    _dev("Headphones (WH-1000XM4 Stereo)", 1, outs=2),
    _dev("Headset (WH-1000XM4 Hands-Free AG Audio)", 1, ins=1, outs=1),
]


def test_streams_open_shared_mode():
    from jarvis.ui import devices
    sd = FakeSD(DEVICES, HOSTAPIS)
    devices.open_input_stream("Microphone (Realtek Audio)", sd=sd, platform="win32",
                              samplerate=16000, channels=1)
    devices.open_output_stream(None, sd=sd, platform="win32", samplerate=22050, channels=1,
                               communications_name=lambda: None)
    (k1, kin), (k2, kout) = sd.opened
    assert k1 == "in" and kin["device"] == 2 and kin["extra_settings"].exclusive is False
    # the WASAPI default output (4) is a BT stereo endpoint -> its Hands-Free twin (5)
    assert k2 == "out" and kout["device"] == 5 and kout["extra_settings"].exclusive is False
    # outside Windows: no WASAPI settings at all
    sd2 = FakeSD(DEVICES, HOSTAPIS)
    devices.open_input_stream(None, sd=sd2, platform="darwin", samplerate=16000, channels=1)
    assert "extra_settings" not in sd2.opened[0][1]


def test_device_lists_use_wasapi_on_windows():
    from jarvis.ui import devices
    sd = FakeSD(DEVICES, HOSTAPIS)
    outs = devices.list_output_devices(sd=sd, platform="win32")
    assert [d["name"] for d in outs] == ["Speakers (Realtek Audio)",
                                         "Headphones (WH-1000XM4 Stereo)",
                                         "Headset (WH-1000XM4 Hands-Free AG Audio)"]
    assert outs[1]["bluetooth"] is True and outs[0]["bluetooth"] is False


def test_bluetooth_output_follows_communications_device():
    from jarvis.ui import devices
    sd = FakeSD(DEVICES, HOSTAPIS)
    # the user picked the stereo endpoint of a BT headset -> play on the Hands-Free one
    idx = devices.resolve_output("Headphones (WH-1000XM4 Stereo)", sd=sd, platform="win32",
                                 communications_name=lambda: None)
    assert idx == 5
    # "communications" follows the Windows default communications device when known
    idx = devices.resolve_output(devices.COMMUNICATIONS, sd=sd, platform="win32",
                                 communications_name=lambda: "Headset (WH-1000XM4 Hands-Free AG Audio)")
    assert idx == 5
    # a wired device is left alone
    assert devices.resolve_output("Speakers (Realtek Audio)", sd=sd, platform="win32",
                                  communications_name=lambda: None) == 3
    # default output setting is "communications" once a Bluetooth endpoint is present
    assert devices.default_output_choice(sd=sd, platform="win32") == devices.COMMUNICATIONS
    wired = [d for d in DEVICES if "WH-1000" not in d["name"]]
    assert devices.default_output_choice(sd=FakeSD(wired, HOSTAPIS), platform="win32") == ""


def test_game_ducking_only_touches_the_game():
    from jarvis.ui.devices import GameDucker

    def sess(name, vol):
        v = SimpleNamespace(level=vol)
        v.GetMasterVolume = lambda: v.level
        v.SetMasterVolume = lambda x, ctx: setattr(v, "level", x)
        return SimpleNamespace(Process=SimpleNamespace(name=lambda: name), SimpleAudioVolume=v)

    game, discord = sess("pol.exe", 0.9), sess("Discord.exe", 1.0)
    d = GameDucker(get_sessions=lambda: [game, discord])
    d.duck()
    assert game.SimpleAudioVolume.level == pytest.approx(0.36) and discord.SimpleAudioVolume.level == 1.0
    d.restore()
    assert game.SimpleAudioVolume.level == pytest.approx(0.9)


# ---- tray ---------------------------------------------------------------------------------
def test_tray_menu_items():
    from jarvis.tray import menu_items
    calls = []
    items = menu_items(on_open=lambda: calls.append("open"), on_toggle_pause=lambda: calls.append("p"),
                       on_diag=lambda: calls.append("d"), on_quit=lambda: calls.append("q"),
                       is_paused=lambda: False)
    labels = [i[0]() if callable(i[0]) else i[0] for i in items]
    assert labels == ["Open", "Pause", "Diagnostics", "Quit"]
    for _, fn in items:
        fn()
    assert calls == ["open", "p", "d", "q"]


def test_tray_icon_image_builds_without_display():
    from jarvis.tray import icon_image
    active, paused = icon_image(False), icon_image(True)
    assert active.size == paused.size == (64, 64)
    # Check the opaque core, away from the antialiased tip of the crystal.
    assert paused.getpixel((32, 32))[3] == 255
    assert paused.getpixel((0, 0))[3] == 0
    assert active.getchannel("A").tobytes() == paused.getchannel("A").tobytes()


def test_autostart_writes_hkcu_run_key():
    from jarvis.ui import autostart
    store = {}

    class Key:
        def __enter__(self): return self
        def __exit__(self, *a): return False

    fake = SimpleNamespace(HKEY_CURRENT_USER="HKCU", KEY_SET_VALUE=2, REG_SZ=1,
                           OpenKey=lambda root, path, res, acc: Key(),
                           SetValueEx=lambda k, n, r, t, v: store.__setitem__(n, v),
                           DeleteValue=lambda k, n: store.pop(n))
    assert autostart.set_enabled(True, winreg=fake, command='"C:\\Eleven Companion\\Eleven Companion.exe"')
    assert store == {"Eleven Companion": '"C:\\Eleven Companion\\Eleven Companion.exe"'}
    autostart.set_enabled(False, winreg=fake)
    assert store == {}


# ---- review round 1 -----------------------------------------------------------------------
def test_origin_null_rejected(cfg):
    cleared = []
    client, _ = make_client(cfg, UiHooks(clear_cache=lambda: cleared.append(1),
                                         on_update_wiki=lambda: None))
    for path in ("/cache/clear", "/update-wiki"):
        r = client.post(path, content="x", headers={"origin": "null", "content-type": "text/plain"})
        assert r.status_code == 403
    assert cleared == []


def test_post_without_token_403(cfg):
    cleared = []
    client, _ = make_client(cfg, UiHooks(clear_cache=lambda: cleared.append(1)), token=False)
    assert client.post("/cache/clear").status_code == 403
    assert client.post("/cache/clear", headers={"X-Jarvis-Token": "wrong"}).status_code == 403
    assert cleared == []
    assert client.get("/settings").status_code == 200  # reads stay open


def test_post_with_token_ok(cfg):
    client, _ = make_client(cfg, UiHooks(clear_cache=lambda: None))
    assert client.post("/cache/clear").status_code == 200


def test_token_injected_in_page(cfg):
    client, _ = make_client(cfg, token=False)
    token = client.app.state.ui_token
    assert len(token) >= 32 and f'content="{token}"' in client.get("/").text


def test_testserver_not_allowed_by_default(cfg):
    app = create_app(UiHooks(), PublishBus(), config_path=cfg)
    assert TestClient(app).get("/").status_code == 403


def test_hotkey_applied_only_after_save(cfg, monkeypatch):
    import jarvis.settings as st
    applied = []
    client, _ = make_client(cfg, UiHooks(set_hotkey=applied.append, set_model=applied.append))

    def locked(src, dst):
        raise PermissionError("locked")

    monkeypatch.setattr(st.os, "replace", locked)
    monkeypatch.setattr(st, "REPLACE_WAIT_S", 0.001)
    r = client.post("/settings", json={"hotkey": "f7", "llm_model": "qwen3:14b"})
    assert r.status_code == 503 and applied == []


def test_unknown_hotkey_rolled_back(cfg):
    def set_hotkey(name):
        if name == "bogus":
            raise ValueError("unknown hotkey 'bogus'")

    client, _ = make_client(cfg, UiHooks(set_hotkey=set_hotkey))
    assert client.post("/settings", json={"hotkey": "bogus"}).status_code == 400
    assert load_settings(cfg)["hotkey"] == "f9"


def test_model_switch_unloads_old_model(cfg, monkeypatch):
    unloaded = threading.Event()
    calls = []

    def fake_unload(url, name):
        calls.append((url, name))
        unloaded.set()

    monkeypatch.setattr("jarvis.ui.ollama_admin.unload", fake_unload)
    client, _ = make_client(cfg, UiHooks(set_model=lambda m: None))
    client.post("/settings", json={"llm_model": "qwen3:14b"})
    assert unloaded.wait(2) and calls == [("http://ollama.test", "qwen3:8b")]


def test_model_unload_waits_for_the_running_answer(cfg, monkeypatch):
    unloaded = threading.Event()
    running = {"on": True}
    monkeypatch.setattr("jarvis.ui.ollama_admin.unload", lambda url, name: unloaded.set())
    monkeypatch.setattr("jarvis.ui.server.UNLOAD_POLL_S", 0.02)
    client, _ = make_client(cfg, UiHooks(set_model=lambda m: None, turn_running=lambda: running["on"]))
    client.post("/settings", json={"llm_model": "qwen3:14b"})
    assert not unloaded.wait(0.3)  # the answer in progress keeps its model
    running["on"] = False
    assert unloaded.wait(2)


def test_model_switched_back_is_not_unloaded(cfg, monkeypatch):
    calls = []
    running = {"on": True}
    monkeypatch.setattr("jarvis.ui.ollama_admin.unload", lambda url, name: calls.append(name))
    monkeypatch.setattr("jarvis.ui.server.UNLOAD_POLL_S", 0.02)
    client, _ = make_client(cfg, UiHooks(set_model=lambda m: None, turn_running=lambda: running["on"]))
    client.post("/settings", json={"llm_model": "qwen3:14b"})
    client.post("/settings", json={"llm_model": "qwen3:8b"})  # back before the answer ended
    running["on"] = False
    time.sleep(0.3)
    assert "qwen3:8b" not in calls


def test_model_not_unloaded_when_hook_fails(cfg, monkeypatch):
    calls = []
    monkeypatch.setattr("jarvis.ui.ollama_admin.unload", lambda u, n: calls.append(n))

    def boom(m):
        raise RuntimeError("no")

    client, _ = make_client(cfg, UiHooks(set_model=boom))
    r = client.post("/settings", json={"llm_model": "qwen3:14b"})
    assert "llm_model" in r.json()["pending"]
    time.sleep(0.1)
    assert calls == []


def test_capture_bad_timeout_400(cfg):
    client, _ = make_client(cfg, UiHooks(capture_key=lambda t: "f8"))
    assert client.post("/hotkey/capture", json={"timeout": "soon"}).status_code == 400
    assert client.post("/hotkey/capture", json={"timeout": 5}).json() == {"key": "f8"}


def test_sse_subscribers_capped():
    bus = PublishBus(max_clients=2)
    bus.subscribe(), bus.subscribe()
    with pytest.raises(Exception):
        bus.subscribe()


def test_replay_is_framed_by_markers():
    bus = PublishBus()
    bus.publish({"type": "question", "text": "q1", "lang": "en"})
    sub = bus.subscribe(replay=True)
    got = [sub.get_nowait()["type"] for _ in range(3)]
    assert got == ["replay_start", "question", "replay_end"]


def test_pause_setter_shared_by_tray_and_status(cfg):
    seen = []
    client, bus = make_client(cfg, UiHooks(set_paused=seen.append))
    sub = bus.subscribe()
    client.app.state.set_paused(True)  # what the tray calls
    assert seen == [True] and client.get("/status").json()["paused"] is True
    assert client.app.state.is_paused() is True
    assert sub.get_nowait() == {"type": "paused", "paused": True}


def test_settings_report_effective_output(cfg, monkeypatch):
    from jarvis.ui import devices
    monkeypatch.setattr(devices, "default_output_choice", lambda *a, **k: devices.COMMUNICATIONS)
    client, _ = make_client(cfg)
    body = client.get("/settings").json()
    assert body["settings"]["output_device"] == ""
    assert body["effective"]["output_device"] == devices.COMMUNICATIONS


def test_input_default_is_communications_capture():
    from jarvis.ui import devices
    sd = FakeSD(DEVICES, HOSTAPIS)
    idx = devices.resolve_input("", sd=sd, platform="win32",
                                communications_name=lambda: "Headset (WH-1000XM4 Hands-Free AG Audio)")
    assert idx == 5
    # unknown communications device -> console default of WASAPI
    assert devices.resolve_input("", sd=sd, platform="win32", communications_name=lambda: None) == 2
    # an explicit choice wins
    assert devices.resolve_input("Microphone (Realtek Audio)", sd=sd, platform="win32",
                                 communications_name=lambda: "Headset (WH-1000XM4 Hands-Free AG Audio)") == 2


def test_empty_output_follows_communications_when_bluetooth_present():
    from jarvis.ui import devices
    hostapis = [dict(HOSTAPIS[0]), dict(HOSTAPIS[1], default_output_device=3)]  # default = wired
    sd = FakeSD(DEVICES, hostapis)
    assert devices.resolve_output("", sd=sd, platform="win32",
                                  communications_name=lambda: "Headset (WH-1000XM4 Hands-Free AG Audio)") == 5
    wired = [d for d in DEVICES if "WH-1000" not in d["name"]]
    assert devices.resolve_output("", sd=FakeSD(wired, hostapis), platform="win32",
                                  communications_name=lambda: None) == 3


# ---- review round 2 -----------------------------------------------------------------------
class FakeComtypes:
    def __init__(self, fail_init=False):
        self.calls, self.fail_init = [], fail_init

    def CoInitialize(self):  # noqa: N802
        self.calls.append("init")
        if self.fail_init:
            raise OSError("RPC_E_CHANGED_MODE")

    def CoUninitialize(self):  # noqa: N802
        self.calls.append("uninit")


def _fake_utilities(name=None, error=None):
    def enum():
        def endpoint(flow, role):
            if error:
                raise error
            return ("dev", flow, role)
        return SimpleNamespace(GetDefaultAudioEndpoint=endpoint)
    return SimpleNamespace(GetDeviceEnumerator=enum,
                           CreateDevice=lambda d: SimpleNamespace(FriendlyName=name))


def test_communications_endpoint_initialises_com_per_call():
    from jarvis.ui import devices
    com = FakeComtypes()
    name = devices._communications_endpoint(1, platform="win32", comtypes_mod=com,
                                             utilities=_fake_utilities("Headset (X Hands-Free AG Audio)"))
    assert name == "Headset (X Hands-Free AG Audio)" and com.calls == ["init", "uninit"]


def test_communications_endpoint_failure_logs_and_falls_back(caplog):
    import logging

    from jarvis.ui import devices
    com = FakeComtypes()
    with caplog.at_level(logging.WARNING):
        name = devices._communications_endpoint(
            0, platform="win32", comtypes_mod=com,
            utilities=_fake_utilities(error=OSError("CO_E_NOTINITIALIZED")))
    assert name is None and com.calls == ["init", "uninit"]
    assert any("OSError" in r.getMessage() and r.levelno == logging.WARNING for r in caplog.records)


def test_com_already_initialised_differently_is_not_uninitialised():
    from jarvis.ui import devices
    com = FakeComtypes(fail_init=True)
    name = devices._communications_endpoint(0, platform="win32", comtypes_mod=com,
                                             utilities=_fake_utilities("Speakers"))
    assert name == "Speakers" and com.calls == ["init"]


def test_effective_output_uses_hook_device_list(cfg):
    from jarvis.ui import devices
    outs = [{"name": "Speakers (Realtek Audio)"}, {"name": "Headset (WH-1000XM4 Hands-Free AG Audio)"}]
    client, _ = make_client(cfg, UiHooks(list_output_devices=lambda: outs, list_input_devices=lambda: []))
    assert client.get("/settings").json()["effective"]["output_device"] == devices.COMMUNICATIONS
    assert client.get("/devices").json()["default_output"] == devices.COMMUNICATIONS


def test_hotkey_hook_crash_rolls_back_500(cfg):
    def set_hotkey(name):
        raise RuntimeError("pynput listener died")

    client, _ = make_client(cfg, UiHooks(set_hotkey=set_hotkey))
    r = client.post("/settings", json={"hotkey": "f7"})
    assert r.status_code == 500 and "pynput listener died" in r.json()["detail"]
    assert load_settings(cfg)["hotkey"] == "f9"


# ---- chat history + typed questions (task 9b) -----------------------------------------------
def make_chat_client(cfg, tmp_path, hooks=None):
    from jarvis.ui.history import HistoryStore
    bus = PublishBus()
    hist = HistoryStore(tmp_path / "history.jsonl")
    app = create_app(hooks or UiHooks(), bus, config_path=cfg, keepalive_s=0.2,
                     allowed_hosts=TEST_HOSTS, history_store=hist)
    return TestClient(app, headers={"X-Jarvis-Token": app.state.ui_token}), bus, hist, app


def pipeline_turn(bus, q="Where is Moat Carp?", interrupted=False):
    bus.publish({"type": "question", "text": q, "lang": "en", "route": "wiki"})
    bus.publish({"type": "say", "text": "Sentence one.", "lang": "en"})
    bus.publish({"type": "say", "text": "Sentence two.", "lang": "en"})
    bus.publish({"type": "detail", "markdown": "**x**\n\n**Sources**\n- [a](https://a.b)",
                 "sources": [{"title": "a", "url": "https://a.b", "rank": 1},
                             {"title": "b", "url": "https://c.d", "rank": 2}]})
    bus.publish({"type": "map", "zone": "West Ronfaure", "cells": ["F-8"]})
    bus.publish({"type": "interrupted"} if interrupted else {"type": "done"})


def test_turns_recorded_from_events_and_paged(cfg, tmp_path):
    client, bus, hist, _ = make_chat_client(cfg, tmp_path)
    with client:
        for i in range(5):
            pipeline_turn(bus, q=f"q{i}")
        pipeline_turn(bus, q="cut", interrupted=True)
        r = client.get("/history?limit=4").json()
        assert [t["question"] for t in r["turns"]] == ["q2", "q3", "q4", "cut"]
        assert r["more"] is True
        t = r["turns"][0]
        assert t["spoken"] == "Sentence one. Sentence two." and t["route"] == "wiki"
        assert t["map"] == {"zone": "West Ronfaure", "cells": ["F-8"]}
        assert [s["badge"] for s in t["sources"]] == ["horizon", "base"]
        assert r["turns"][-1]["interrupted"] is True
        older = client.get(f"/history?limit=4&before={r['turns'][0]['id']}").json()
        assert [t["question"] for t in older["turns"]] == ["q0", "q1"]
        assert older["more"] is False


def test_get_history_paging(cfg, tmp_path):
    client, _, hist, _ = make_chat_client(cfg, tmp_path)
    with client:
        for i in range(60):
            hist.add({"question": f"q{i}"})
        r = client.get("/history?limit=50").json()
        assert len(r["turns"]) == 50 and r["more"] is True
        assert client.get("/history?limit=abc").status_code == 400


def test_delete_history_requires_token(cfg, tmp_path):
    client, _, hist, app = make_chat_client(cfg, tmp_path)
    hist.add({"question": "q"})
    with client:
        assert client.delete("/history", headers={"X-Jarvis-Token": "bad"}).status_code == 403
        assert client.delete("/history", headers={"Origin": "http://evil.com"}).status_code == 403
        assert len(client.get("/history").json()["turns"]) == 1
        assert client.delete("/history").status_code == 200
        assert client.get("/history").json()["turns"] == []


def test_ask_text_hook_called(cfg, tmp_path):
    calls = []
    done = threading.Event()

    def ask(text, speak=False):
        calls.append((text, speak))
        done.set()
    client, _, _, _ = make_chat_client(cfg, tmp_path, UiHooks(ask_text=ask))
    with client:
        r = client.post("/ask", json={"text": "  Where is Moat Carp? ", "speak": True})
        assert r.status_code == 202
        assert done.wait(2)
        assert calls == [("Where is Moat Carp?", True)]
        assert client.post("/ask", json={"text": "   "}).status_code == 400
        assert client.post("/ask", json={"text": "x" * 1000}).status_code == 400
        assert client.post("/ask", json={"text": "q"}, headers={"X-Jarvis-Token": "bad"}).status_code == 403
        assert client.get("/capabilities").json()["ask_text"] is True


def test_ask_text_without_hook_503(cfg, tmp_path):
    client, _, _, _ = make_chat_client(cfg, tmp_path)
    with client:
        r = client.post("/ask", json={"text": "hello"})
        assert r.status_code == 503
        assert "not available yet" in r.json()["detail"]


def test_publish_not_blocked_by_slow_disk(cfg, tmp_path):
    client, bus, hist, _ = make_chat_client(cfg, tmp_path)
    hist._do_append = lambda line: time.sleep(0.5)
    with client:
        bus.publish({"type": "question", "text": "q", "lang": "en"})
        t0 = time.monotonic()
        bus.publish({"type": "done"})
        assert time.monotonic() - t0 < 0.25


def test_error_closes_turn_with_flag(cfg, tmp_path):
    client, bus, hist, _ = make_chat_client(cfg, tmp_path)
    with client:
        bus.publish({"type": "question", "text": "q", "lang": "en"})
        bus.publish({"type": "say", "text": "partial", "lang": "en"})
        bus.publish({"type": "error", "text": "boom"})
        t = client.get("/history").json()["turns"][0]
        assert t["error"] is True and t["spoken"] == "partial"


def test_ask_gate_409_while_turn_active(cfg, tmp_path):
    started, release = threading.Event(), threading.Event()
    calls = []

    def ask(text, speak=False):
        calls.append(text)
        started.set()
        release.wait(3)

    client, bus, _, _ = make_chat_client(cfg, tmp_path, UiHooks(ask_text=ask))
    with client:
        assert client.post("/ask", json={"text": "one"}).status_code == 202
        r = client.post("/ask", json={"text": "two"})  # double POST before any question event
        assert r.status_code == 409 and "already in progress" in r.json()["detail"]
        assert started.wait(2)
        bus.publish({"type": "question", "text": "one", "lang": "en"})
        release.set()
        assert client.post("/ask", json={"text": "three"}).status_code == 409  # turn still active
        bus.publish({"type": "done"})
        assert client.post("/ask", json={"text": "four"}).status_code == 202
        assert calls[0] == "one"


def test_ask_gate_opens_after_interrupted_error_and_hookless_return(cfg, tmp_path):
    client, bus, _, _ = make_chat_client(cfg, tmp_path, UiHooks(ask_text=lambda t, speak=False: None))
    with client:
        for end in ({"type": "interrupted"}, {"type": "error", "text": "x"}):
            bus.publish({"type": "question", "text": "q", "lang": "en"})
            assert client.post("/ask", json={"text": "a"}).status_code == 409
            bus.publish(end)
            assert client.post("/ask", json={"text": "a"}).status_code == 202
            time.sleep(0.1)  # hook returned without a question: gate reopened by itself


def test_ask_validation(cfg, tmp_path):
    seen = []
    done = threading.Event()

    def ask(text, speak=False):
        seen.append((text, speak))
        done.set()

    client, _, _, _ = make_chat_client(cfg, tmp_path, UiHooks(ask_text=ask))
    with client:
        assert client.post("/ask", json={"text": 5}).status_code == 400
        assert client.post("/ask", json=["x"]).status_code == 400
        assert client.post("/ask", content=b"nope").status_code == 400
        assert client.post("/ask", json={"text": "x" * 20000}).status_code == 413
        assert client.post("/ask", json={"text": "a\x00b\x07c", "speak": "yes"}).status_code == 202
        assert done.wait(2)
        assert seen == [("a b c", False)]


def test_psxi_token_scrubbed_and_refreshed_on_save(cfg, tmp_path):
    bus = PublishBus()
    app = create_app(UiHooks(), bus, config_path=cfg, allowed_hosts=TEST_HOSTS)
    client = TestClient(app, headers={"X-Jarvis-Token": app.state.ui_token})
    with client:
        assert client.post("/settings", json={"psxi_token": "SECRETTOKEN12345"}).status_code == 200
        bus.publish({"type": "question", "text": "my SECRETTOKEN12345", "lang": "en"})
        bus.publish({"type": "done"})
        assert "SECRETTOKEN12345" not in json.dumps(client.get("/history").json())


def test_ask_gate_stuck_opens_after_timeout(cfg, tmp_path, monkeypatch):
    import jarvis.ui.server as srv
    now = [1000.0]
    monkeypatch.setattr(srv, "_clock", lambda: now[0])
    client, bus, _, _ = make_chat_client(cfg, tmp_path, UiHooks(ask_text=lambda t, speak=False: None))
    with client:
        bus.publish({"type": "question", "text": "q", "lang": "en"})
        assert client.post("/ask", json={"text": "a"}).status_code == 409
        now[0] += srv.GATE_TIMEOUT_S - 1
        assert client.post("/ask", json={"text": "a"}).status_code == 409
        now[0] += 2
        assert client.post("/ask", json={"text": "a"}).status_code == 202


def test_unrelated_error_does_not_reopen_gate_of_text_turn(cfg, tmp_path):
    release = threading.Event()
    client, bus, _, _ = make_chat_client(
        cfg, tmp_path, UiHooks(ask_text=lambda t, speak=False: release.wait(3)))
    with client:
        assert client.post("/ask", json={"text": "a"}).status_code == 202
        bus.publish({"type": "error", "text": "micro introuvable"})  # no question in flight
        assert client.post("/ask", json={"text": "b"}).status_code == 409
        release.set()


def test_unload_embed_uses_the_embed_route(monkeypatch):
    from types import SimpleNamespace

    from jarvis.ui import ollama_admin
    calls = []
    monkeypatch.setattr(ollama_admin.httpx, "post", lambda url, json, timeout: (
        calls.append((url, json)), SimpleNamespace(raise_for_status=lambda: None))[1])
    ollama_admin.unload_embed("http://ollama.test/", "nomic-embed-text")
    assert calls == [("http://ollama.test/api/embed",
                      {"model": "nomic-embed-text", "input": [], "keep_alive": 0})]


def test_clearing_the_conversation_also_forgets_the_follow_up_context(cfg, tmp_path):
    resets = []
    client, _, hist, _app = make_chat_client(cfg, tmp_path, UiHooks(reset_conversation=lambda: resets.append(1)))
    hist.add({"question": "q"})
    with client:
        assert client.delete("/history").status_code == 200
    assert resets == [1] and client.get("/history").json()["turns"] == []
