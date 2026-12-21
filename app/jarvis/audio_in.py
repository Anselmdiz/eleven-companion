"""Microphone recorder: 16 kHz mono float32.

Default: the microphone is opened on start() and closed on stop(), so nothing listens
between presses (the stream takes ~0.1 s to open, which may clip the first syllable).
preroll=True: one stream stays open and keeps the last `preroll_s` seconds in a ring
buffer that is prepended on start(). Opt-in only (config `mic_preroll`).
"""
from __future__ import annotations

import collections
import threading

import numpy as np

from jarvis.logs import get_logger

log = get_logger(__name__)

SAMPLE_RATE = 16000


class Recorder:
    def __init__(self, device=None, samplerate: int = SAMPLE_RATE, stream_factory=None,
                 preroll: bool = False, preroll_s: float = 0.5):
        self.device, self.samplerate = device, samplerate
        self.preroll, self.preroll_s = preroll, preroll_s
        self._factory = stream_factory
        self._stream = None
        self._recording = False
        self._chunks: list[np.ndarray] = []
        self._ring: collections.deque = collections.deque()
        self._ring_len = 0
        self._lock = threading.Lock()

    def _open_stream(self):
        if self._factory is not None:
            stream = self._factory(self._callback)
        else:
            import sounddevice as sd
            stream = sd.InputStream(samplerate=self.samplerate, channels=1, dtype="float32",
                                    device=self.device, callback=self._callback)
        stream.start()
        return stream

    def _callback(self, indata, frames, time_info, status) -> None:
        if status:
            log.debug("input status: %s", status)
        block = indata[:, 0].copy()
        with self._lock:
            if self._recording:
                self._chunks.append(block)
                return
            if self.preroll:
                self._ring.append(block)
                self._ring_len += len(block)
                keep = int(self.samplerate * self.preroll_s)
                while self._ring and self._ring_len - len(self._ring[0]) >= keep:
                    self._ring_len -= len(self._ring.popleft())

    def open(self) -> None:
        """preroll mode: start the always-open stream now (startup)."""
        if self.preroll and self._stream is None:
            self._stream = self._open_stream()

    def start(self) -> None:
        if self.preroll:
            self.open()
            with self._lock:
                self._chunks = list(self._ring)
                self._ring.clear()
                self._ring_len = 0
                self._recording = True
            return
        if self._stream is not None:
            self.stop()
        with self._lock:
            self._chunks = []
            self._recording = True
        self._stream = self._open_stream()

    def snapshot(self) -> np.ndarray:
        """A copy of what was recorded so far (live transcript); recording goes on."""
        with self._lock:
            chunks = list(self._chunks)
        if not chunks:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(chunks).astype(np.float32, copy=False)

    def stop(self) -> np.ndarray:
        with self._lock:
            self._recording = False
        if not self.preroll:
            self._close_stream()
        with self._lock:
            chunks, self._chunks = self._chunks, []
        if not chunks:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(chunks).astype(np.float32, copy=False)

    def close(self) -> None:
        with self._lock:
            self._recording = False
        self._close_stream()

    def _close_stream(self) -> None:
        stream, self._stream = self._stream, None
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:  # noqa: BLE001
                log.exception("closing input stream failed")
