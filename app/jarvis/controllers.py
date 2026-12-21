"""Shared push-to-talk bindings across controllers. One chord belongs to one device."""
from __future__ import annotations

from dataclasses import dataclass, field
import re
import threading
from time import monotonic
from typing import Callable

from jarvis.logs import get_logger

log = get_logger(__name__)

# SDL_GameControllerButton order, followed by the two analog triggers.
BUTTONS = ("A", "B", "X", "Y", "Back", "Guide", "Start", "LS", "RS", "LB", "RB",
           "Up", "Down", "Left", "Right", "Misc", "Paddle1", "Paddle2", "Paddle3",
           "Paddle4", "Touchpad")
TRIGGERS = ("LT", "RT")

# A missing sample at 60 Hz need not mean the player released a button.
RELEASE_DELAY = 0.090


def validate_bindings(values: list) -> list[str]:
    if len(values) > 32:
        raise ValueError("Use up to 32 controller shortcuts.")
    result = []
    for value in values:
        if not isinstance(value, str) or len(value) > 128:
            raise ValueError("Invalid controller shortcut.")
        keys = value.split("+")
        if len(set(keys)) != len(keys) or len(keys) > 8:
            raise ValueError("Hold up to eight different buttons together.")
        for key in keys:
            if key not in BUTTONS + TRIGGERS and not re.fullmatch(r"B[1-9][0-9]{0,2}|H[1-9][0-9]?(Up|Down|Left|Right)", key):
                raise ValueError("Unknown controller button.")
        shortcut = "+".join(sorted(keys))
        if shortcut in result:
            raise ValueError("That controller shortcut is already assigned.")
        result.append(shortcut)
    return result


@dataclass
class _Capture:
    done: threading.Event = field(default_factory=threading.Event)
    device: int | None = None
    chord: set[str] = field(default_factory=set)
    released_at: float | None = None
    result: str = ""
    error: str = ""

    def finish(self, error=""):
        self.error = error
        self.done.set()

    def sample(self, states):
        if self.device is None:
            self.device = next((i for i, held in states.items() if held), None)
            if self.device is None:
                return
        if self.device not in states:
            self.finish("Controller disconnected. Reconnect it and try again.")
            return
        held = states[self.device]
        if self.chord - held:
            now = monotonic()
            if self.released_at is None:
                self.released_at = now
            elif now - self.released_at >= RELEASE_DELAY:
                self.result = "+".join(sorted(self.chord))
                self.finish()
        else:
            self.released_at = None
            self.chord = set(held)


class ControllerInput:
    def __init__(self, on_change: Callable[[bool], None]):
        self._on_change = on_change
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._bindings = []
        self._capture = None
        self._active = False
        self._sources = set()
        self._released_at = None
        self._armed = set()
        self._connected = False

    def _set_active(self, active):
        self._released_at = None
        if not active:
            self._sources.clear()
        if active != self._active:
            self._active = active
            self._on_change(active)

    def set_bindings(self, bindings):
        with self._lock:
            self._bindings = [frozenset(s.split("+")) for s in bindings]
            self._armed.clear()
            self._set_active(False)
            if bindings:
                self._start()

    def capture(self, timeout=15.0):
        with self._lock:
            if self._capture or self._active or self._stop.is_set():
                raise RuntimeError("Release the current shortcut and finish any other capture first.")
            request = self._capture = _Capture()
            self._armed.clear()
            self._start()
        request.done.wait(timeout)
        with self._lock:
            self._capture = None
            self._armed.clear()
            if request.error:
                raise RuntimeError(request.error)
            if not request.result:
                raise TimeoutError("No shortcut recorded. Press and release the buttons." if self._connected
                                   else "No controller detected. Connect one and try again.")
            return request.result

    def cancel(self):
        with self._lock:
            if self._capture:
                self._capture.finish("Capture cancelled.")

    def update(self, states: dict[int, set[str]]):
        with self._lock:
            if self._stop.is_set():
                return
            self._connected = bool(states)
            # Ignore a button already down at connection, remap or capture start.
            self._armed.intersection_update(states)
            self._armed.update(i for i, held in states.items() if not held)
            if self._capture:
                if not self._capture.done.is_set():
                    self._capture.sample({i: held for i, held in states.items() if i in self._armed})
                return
            # Only a complete, simultaneous chord starts recording. Filter gaps on
            # release, never combine buttons from different frames or devices.
            matches = {i for i in self._armed if any(combo <= states[i] for combo in self._bindings)}
            if matches:
                self._sources = matches
                self._set_active(True)
            elif self._active:
                now = monotonic()
                if self._sources.isdisjoint(states):
                    self._set_active(False)  # physical disconnect
                elif self._released_at is None:
                    self._released_at = now
                elif now - self._released_at >= RELEASE_DELAY:
                    self._set_active(False)

    def _start(self):
        if self._thread is None and not self._stop.is_set():
            self._thread = threading.Thread(target=self._run, name="controller-ptt", daemon=True)
            self._thread.start()

    def _run(self):
        # SDL ownership stays on this thread. Release devices when the last binding is removed.
        try:
            from jarvis.controller_sdl import Pads
            while not self._stop.is_set():
                with Pads() as pads:
                    while not self._stop.is_set():
                        with self._lock:
                            if not self._bindings and self._capture is None:
                                break
                        states = pads.read()
                        self.update(states)
                        self._stop.wait(0.016 if states else 0.25)
                with self._lock:
                    if not self._bindings and self._capture is None:
                        self._thread = None
                        return
        except Exception:
            log.exception("Controller input unavailable")
            with self._lock:
                self._set_active(False)
                self._armed.clear()
                if self._capture:
                    self._capture.finish("Controller support unavailable. Check the SDL2 installation.")
                self._thread = None

    def stop(self):
        self._stop.set()
        self.cancel()
        with self._lock:
            self._set_active(False)
            thread = self._thread
        if thread:
            thread.join(timeout=1)
