"""Independent polling and presentation for the desktop app."""
import io
import queue
import sys
import threading
import time
import wave

import numpy as np

from jarvis import achievements as ra, voices
from jarvis.logs import get_logger
from jarvis.texts import say

log = get_logger(__name__)
RATE = 44100
DURATION = 5.6


def monitor(tracker, wait, publish):
    """Use one small request per tick, with periodic full reconciliation."""
    delay = 30
    if tracker.last and wait(delay):
        return
    while True:
        if tracker.state["user"]:
            try:
                full = not tracker.last or ra.now() - tracker.last >= 300
                data = tracker.sync() if full else tracker.recent()
                if full or data["new"]:
                    publish(data)
                delay = 300 if ra.now() < tracker.blocked_until else 30
            except PermissionError:
                delay = 300
            except Exception:
                # The upstream exception can contain a URL with the Web API key.
                delay = min(delay * 2, 300)
                log.warning("Achievement check unavailable, retrying in %s seconds", delay)
        else:
            delay = 30
        if wait(delay):
            return


def chime(tier):
    """Original ascending bell arpeggios, mono float PCM."""
    notes = {"common": (74, 81, 86), "rare": (69, 76, 81, 85, 88),
             "legendary": (62, 69, 74, 78, 81, 86, 90)}[tier]
    t = np.arange(int((0.93 + 0.105 * len(notes)) * RATE)) / RATE
    clip = np.zeros_like(t)
    for i, note in enumerate(notes):
        age = np.maximum(0, t - i * 0.105)
        phase = 2 * np.pi * 440 * 2 ** ((note - 69) / 12) * age
        tone = np.sin(phase) + 0.25 * np.sin(2.003 * phase) + 0.08 * np.sin(3.99 * phase)
        clip += tone * np.minimum(1, age * 130) * np.exp(-5 * age)
    clip *= np.minimum(1, (t[-1] - t) * 8)
    return (0.32 * clip / np.max(np.abs(clip))).astype(np.float32)


def sound(item, root, prefs):
    if prefs["achievement_chime"]:
        yield chime(item.get("tier", "common")) * min(1.0, prefs["tts_volume"])
    if prefs["achievement_voice"]:
        text = say("ra_unlocked").format(**item)
        wav = voices.achievement_wav(text, root / "voices", prefs)
        with wave.open(io.BytesIO(wav)) as f:
            pcm = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2") / 32768
            yield np.interp(np.arange(0, len(pcm), f.getframerate() / RATE),
                            np.arange(len(pcm)), pcm).astype(np.float32)


def play(item, root, prefs, interrupted):
    from jarvis.tts import SoundDeviceSink
    from jarvis.ui.devices import resolve_output
    if interrupted() or not prefs["tts_volume"] or not (prefs["achievement_chime"] or prefs["achievement_voice"]):
        return
    sink = None
    try:
        sink = SoundDeviceSink(device=resolve_output(prefs["output_device"]))
        sink.open(RATE)
        for clip in sound(item, root, prefs):
            for start in range(0, len(clip), 1024):
                if interrupted():
                    return
                sink.write(clip[start:start + 1024])
        sink.drain()
    except Exception as exc:
        log.warning("Achievement audio unavailable (%s)", type(exc).__name__)
    finally:
        if sink:
            sink.close()


class Alerts:
    def __init__(self, state, settings, root, publish, busy, stop):
        self.state, self.settings, self.root = state, settings, root
        self.publish, self.busy, self.stop = publish, busy, stop
        self.queue = queue.Queue(maxsize=4)
        self.ticket = 0

    def cancel(self):
        self.ticket += 1
        while True:
            try:
                self.queue.get_nowait()
            except queue.Empty:
                return

    def __call__(self, items, preview=False):
        if preview:
            self.cancel()
        for item in items[:4]:
            try:
                self.queue.put_nowait((self.ticket, item, preview))
            except queue.Full:
                break

    def update(self, data):
        if data["user"] != self.state.achievements.state["user"]:
            return
        self.publish({"type": "achievement_update"})
        self(data["new"])

    def run(self):
        while not self.stop.is_set():
            try:
                ticket, item, preview = self.queue.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                self._show(ticket, item, preview)
            except Exception as exc:
                log.warning("Achievement notification unavailable (%s)", type(exc).__name__)

    def _show(self, ticket, item, preview):
        def cancelled():
            return self.stop.is_set() or self.ticket != ticket

        if cancelled():
            return
        prefs = self.settings()
        audio = threading.Thread(target=play, args=(item, self.root, prefs,
            lambda: cancelled() or self.busy() or self.state.is_paused()), daemon=True)
        audio.start()
        start = time.monotonic()
        native = False
        if preview or prefs["achievement_banner"]:
            if sys.platform == "win32" and prefs["achievement_overlay"]:
                try:
                    from jarvis.ui.unlock_overlay import show
                    show(item, prefs["achievement_corner"], preview, cancelled)
                    native = True
                except Exception as exc:
                    log.warning("Using in-app banner (%s)", type(exc).__name__)
            if not native:
                self.publish({"type": "achievement_banner", "item": item, "preview": preview})
        while not native and not cancelled() and time.monotonic() - start < DURATION:
            self.stop.wait(0.05)
        while audio.is_alive() and not cancelled():
            audio.join(0.05)
