"""Global push-to-talk key, observed only (never suppressed: Discord must still see it)."""
from __future__ import annotations

import threading
from typing import Callable

from jarvis.controllers import ControllerInput
from jarvis.logs import get_logger

log = get_logger(__name__)


def parse_key(name: str):
    """'scroll_lock' / 'f13' / 'pause' -> pynput Key; a single character -> KeyCode."""
    from pynput.keyboard import Key, KeyCode
    n = name.strip()
    if len(n) == 1:
        return KeyCode.from_char(n.lower())
    k = getattr(Key, n.lower().replace(" ", "_"), None)
    if k is None:
        raise ValueError(f"unknown hotkey {name!r} on this platform")
    return k


class HotkeyListener:
    def __init__(self, key: str, on_press: Callable[[], None], on_release: Callable[[], None]):
        self.on_press, self.on_release = on_press, on_release
        self._paused = False
        self._key = parse_key(key)
        self._down = False
        self._pad_down = False
        self.controller = ControllerInput(self._controller_changed)
        self._lock = threading.Lock()
        self._listener = None

    @property
    def paused(self) -> bool:
        return self._paused

    @paused.setter
    def paused(self, value: bool) -> None:
        """Pausing while the key is held releases it now (never leave the mic open)."""
        with self._lock:
            self._paused = bool(value)
            if self._paused and (self._down or self._pad_down):
                self._down = self._pad_down = False
                self._call(self.on_release)

    def set_key(self, name: str) -> None:
        k = parse_key(name)  # raises before changing anything
        with self._lock:
            was_down = self._down and not self._pad_down
            self._key, self._down = k, False
            if was_down:
                self._call(self.on_release)

    def _controller_changed(self, active: bool) -> None:
        # Serialize input edges. Only the first press and final release reach Session.
        with self._lock:
            if self._paused or self._pad_down == active:
                return
            self._pad_down = active
            if not self._down:
                self._call(self.on_press if active else self.on_release)

    def start(self) -> None:
        from pynput import keyboard
        self._listener = keyboard.Listener(on_press=self._on_press, on_release=self._on_release,
                                           suppress=False)
        self._listener.daemon = True
        self._listener.start()

    def stop(self) -> None:
        self.paused = True
        self.controller.stop()
        if self._listener is not None:
            self._listener.stop()
            self._listener = None

    def _match(self, key) -> bool:
        k = self._key
        if key == k:
            return True
        # chars: compare case-insensitively (Shift held, caps lock)
        kc, c = getattr(key, "char", None), getattr(k, "char", None)
        return c is not None and kc is not None and kc.lower() == c

    # pynput callbacks: must return fast (on Windows they run inside the keyboard hook)
    def _on_press(self, key) -> None:
        with self._lock:
            if self._paused or not self._match(key) or self._down:
                return  # auto-repeat: one press until release
            self._down = True
            if not self._pad_down:
                self._call(self.on_press)

    def _on_release(self, key) -> None:
        with self._lock:
            if not self._match(key) or not self._down:
                return
            self._down = False  # delivered even if paused meanwhile: the press was
            if not self._pad_down:
                self._call(self.on_release)

    @staticmethod
    def _call(fn) -> None:
        try:
            fn()
        except Exception:  # noqa: BLE001
            log.exception("hotkey callback failed")
