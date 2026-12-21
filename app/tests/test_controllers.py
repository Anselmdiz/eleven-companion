"""Controller push-to-talk, without a physical controller or microphone."""
import ctypes as ct
import sys
import threading

import pytest

from jarvis.controllers import ControllerInput
from jarvis.hotkey import HotkeyListener
from jarvis.settings import SettingsError, save_settings, load_settings
from jarvis.ui.server import UiHooks
from tests.test_ui import make_client


def listener(events, monkeypatch):
    monkeypatch.setattr(ControllerInput, "_start", lambda self: None)
    return HotkeyListener("f13", lambda: events.append("start"), lambda: events.append("stop"))


def test_chords_never_span_devices_and_overlap_with_keyboard(monkeypatch):
    from pynput.keyboard import Key
    events = []
    hk = listener(events, monkeypatch)
    pad = hk.controller
    pad.set_bindings(["LB+RB", "A"])
    pad.update({1: set(), 2: set()})
    pad.update({1: {"LB"}, 2: {"RB"}})
    assert not events
    pad.update({1: {"LB", "RB"}, 2: set()})
    hk._on_press(Key.f13)
    pad.update({1: {"LB"}, 2: {"A"}})
    hk._on_release(Key.f13)
    assert events == ["start"]
    pad.update({1: {"LB"}})  # second controller disconnected
    assert events == ["start", "stop"]
    hk._on_press(Key.f13)
    pad.update({1: {"LB", "RB"}})
    pad.update({})
    assert events[-1] == "start"
    hk._on_release(Key.f13)
    assert events == ["start", "stop"] * 2


def test_pause_disconnect_and_remap_do_not_leave_mic_open(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr("jarvis.controllers.monotonic", lambda: clock[0])
    events = []
    hk = listener(events, monkeypatch)
    pad = hk.controller
    pad.set_bindings(["A"])
    pad.update({1: set()})
    pad.update({1: {"A"}})
    hk.paused = True
    hk.paused = False
    pad.update({1: {"A"}})
    assert events == ["start", "stop"]
    pad.update({1: set()})
    clock[0] += 0.12
    pad.update({1: set()})
    pad.update({1: {"A"}})
    pad.set_bindings([])
    assert events == ["start", "stop"] * 2


def test_capture_waits_for_neutral_and_ignores_other_controllers(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr("jarvis.controllers.monotonic", lambda: clock[0])
    events = []
    pad = ControllerInput(events.append)
    ready = threading.Event()
    monkeypatch.setattr(pad, "_start", ready.set)
    pad.set_bindings(["LT"])
    ready.clear()
    result = []
    worker = threading.Thread(target=lambda: result.append(pad.capture(2)))
    worker.start()
    assert ready.wait(1)
    for state in ({"A"}, set(), {"LT"}, {"LT", "RT"}, {"RT"}, set()):
        pad.update({1: state, 2: {"X"} if "LT" in state else set()})
    clock[0] += 0.12
    pad.update({1: set(), 2: set()})
    worker.join(2)
    assert result == ["LT+RT"]
    assert True not in events


def test_saved_bindings_and_api(tmp_path):
    cfg = tmp_path / "config.toml"
    cfg.write_text('hotkey="f9"\n')
    changes = []
    client, _ = make_client(cfg, UiHooks(capture_controller=lambda: "LT+RT",
                                        set_controller=changes.append))
    assert client.post("/controller/capture").json()["binding"] == "LT+RT"
    bindings = ["LT+RT", "B12", "H1Up"]
    assert client.post("/settings", json={"controller_bindings": bindings}).json()["applied"] == ["controller_bindings"]
    assert changes == [bindings]
    assert load_settings(cfg)["controller_bindings"] == bindings
    assert load_settings(cfg)["hotkey"] == "f9"
    for bad in (["LT+LT"], ["LT+RT", "RT+LT"], ["Unknown"], "LB", [0], [""]):
        with pytest.raises(SettingsError):
            save_settings(cfg, {"controller_bindings": bad})
    assert load_settings(cfg)["controller_bindings"] == bindings
    save_settings(cfg, {"controller_bindings": []})
    assert load_settings(cfg)["controller_bindings"] == []


@pytest.mark.parametrize("binding", ["RT", "LT+RT", "LB+RB"])
def test_interrupted_shoulder_signal_stays_one_hold(binding, monkeypatch):
    events = []
    hk = listener(events, monkeypatch)
    pad = hk.controller
    pad.set_bindings([binding])
    clock = [0.0]
    monkeypatch.setattr("jarvis.controllers.monotonic", lambda: clock[0])
    pad.update({1: set()})
    held = set(binding.split("+"))
    partial = set(binding.split("+")[:-1])
    for frame in range(120):
        clock[0] += 0.016
        pad.update({1: held if frame % 2 == 0 else partial})
    assert events == ["start"]
    clock[0] += 0.12
    pad.update({1: partial})
    assert events == ["start", "stop"]
    pad.update({1: held})
    pad.update({})
    assert events == ["start", "stop"] * 2


def test_capture_tolerates_missing_frame_before_second_trigger(monkeypatch):
    events = []
    pad = listener(events, monkeypatch).controller
    clock = [0.0]
    monkeypatch.setattr("jarvis.controllers.monotonic", lambda: clock[0])
    ready = threading.Event()
    monkeypatch.setattr(pad, "_start", ready.set)
    result = []
    worker = threading.Thread(target=lambda: result.append(pad.capture(2)))
    worker.start()
    assert ready.wait(1)
    for held in (set(), {"RT"}, set(), {"LT", "RT"}, {"LT"}, {"LT", "RT"}, set()):
        clock[0] += 0.016
        pad.update({1: held})
    clock[0] += 0.12
    pad.update({1: set()})
    worker.join(2)
    assert result == ["LT+RT"]
    assert not events


@pytest.mark.skipif(sys.platform != "win32", reason="Windows SDL2 runtime")
@pytest.mark.parametrize("mapped", [True, False])
def test_sdl_virtual_controller_hotplug_and_release(mapped):
    from jarvis.controller_sdl import Pads
    with Pads() as pads:
        lib = pads.sdl
        lib.SDL_JoystickAttachVirtual.argtypes = [ct.c_int] * 4
        lib.SDL_JoystickDetachVirtual.argtypes = [ct.c_int]
        lib.SDL_JoystickSetVirtualButton.argtypes = [ct.c_void_p, ct.c_int, ct.c_uint8]
        lib.SDL_JoystickSetVirtualAxis.argtypes = [ct.c_void_p, ct.c_int, ct.c_int16]
        lib.SDL_JoystickSetVirtualHat.argtypes = [ct.c_void_p, ct.c_int, ct.c_uint8]
        index = lib.SDL_JoystickAttachVirtual(int(mapped), 6, 21, 1)
        assert index >= 0
        uid = lib.JoystickGetDeviceInstanceID(index)
        try:
            pads.read()
            stick = pads.devices[uid].stick
            assert lib.SDL_JoystickSetVirtualButton(stick, 0, 1) == 0
            if mapped:
                for axis in (4, 5):
                    assert lib.SDL_JoystickSetVirtualAxis(stick, axis, 32767) == 0
                assert {"A", "LT", "RT"} <= pads.read()[uid]
                lib.SDL_JoystickSetVirtualAxis(stick, 4, -32768)
                assert "LT" not in pads.read()[uid]
            else:
                assert lib.SDL_JoystickSetVirtualHat(stick, 0, 1) == 0
                assert {"B1", "H1Up"} <= pads.read()[uid]
        finally:
            lib.SDL_JoystickDetachVirtual(index)
        assert uid not in pads.read()
