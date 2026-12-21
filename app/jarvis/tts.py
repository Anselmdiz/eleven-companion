"""Text-to-speech: Kokoro or Piper synthesis on a worker thread + interruptible playback.

Pipeline: enqueue() -> text queue -> [synth thread] -> audio queue (1 slot) -> [player thread]
-> sink, written in 20 ms blocks. While sentence N plays, N+1 is synthesized.

An item plays only if its turn_id == current_turn and no stop() happened since it was
enqueued (generation counter). Both are checked at dequeue, after synthesis and between
every block, so stop() silences within one block + the sink's abort.
"""
from __future__ import annotations

import queue
import re
import threading
import time
from functools import lru_cache
from pathlib import Path
from typing import Callable, Protocol

import numpy as np

from jarvis.logs import get_logger

log = get_logger(__name__)

BLOCK_S = 0.02
_CLOSE = object()

Synth = Callable[[str, str, float], "tuple[np.ndarray, int]"]  # (text, lang, length_scale)


class AudioSink(Protocol):
    def open(self, sr: int) -> None: ...
    def write(self, block: np.ndarray) -> None: ...  # blocking, float32 mono
    def abort(self) -> None: ...  # drop what is buffered, now
    def drain(self) -> None: ...  # let what is buffered finish


class SoundDeviceSink:
    """sounddevice OutputStream, blocking writes, low latency.

    Opened through devices.open_output_device (WASAPI shared + auto_convert on Windows, so a
    48 kHz device accepts Piper's 22.05 kHz). On any open/write error the broken stream is
    closed, reopened once on the same device, then once on the system default (device=None);
    a stream that failed is never reused, so an unplugged headset or a Bluetooth profile
    switch recovers at the latest on the next sentence."""

    def __init__(self, device=None, sd=None, platform: str | None = None):
        self.device = device
        self._sd, self._platform = sd, platform
        self._stream = None
        self._sr: int | None = None

    def _new_stream(self, sr: int, device):
        from jarvis.ui import devices
        st = devices.open_output_device(device, self._sd, self._platform, samplerate=sr,
                                        channels=1, dtype="float32", latency="low")
        self._stream, self._sr = st, sr
        st.start()

    def _recover(self, sr: int, err: Exception, action=None) -> None:
        """Close, then retry on the same device, then on the default; raise if both fail."""
        log.warning("audio output %r failed (%s: %s): reopening", self.device,
                    type(err).__name__, err)
        last = err
        for dev in (self.device, None):
            self.close()
            try:
                self._new_stream(sr, dev)
                if action is not None:
                    action()
                return
            except Exception as e:  # noqa: BLE001
                last = e
        self.close()
        raise last

    def open(self, sr: int) -> None:
        if self._stream is not None and self._sr == sr:
            try:
                if not self._stream.active:
                    self._stream.start()
                return
            except Exception as e:  # noqa: BLE001
                self._recover(sr, e)
                return
        self.close()
        try:
            self._new_stream(sr, self.device)
        except Exception as e:  # noqa: BLE001
            self._recover(sr, e)

    def write(self, block: np.ndarray) -> None:
        data = np.ascontiguousarray(block, dtype=np.float32).reshape(-1, 1)
        if self._stream is None:
            raise RuntimeError("audio output not open")
        try:
            self._stream.write(data)
        except Exception as e:  # noqa: BLE001
            sr = self._sr
            self._recover(sr, e, lambda: self._stream.write(data))

    def abort(self) -> None:
        if self._stream is not None and self._stream.active:
            self._stream.abort()

    def drain(self) -> None:
        if self._stream is not None and self._stream.active:
            self._stream.stop()

    def close(self) -> None:
        if self._stream is not None:
            try:
                self._stream.abort()
            except Exception:  # noqa: BLE001
                pass
            try:
                self._stream.close()
            except Exception:  # noqa: BLE001
                pass
        self._stream, self._sr = None, None


def speech_text(text: str, lang: str) -> str:
    """Make game shorthand pronounceable without changing chat, sources or map cells."""
    from jarvis.tools.character import _JOB_TITLE
    names = {**_JOB_TITLE, "DEF": "Defense", "DMG": "Damage", "MND": "Mind", "STR": "Strength", "DEX": "Dexterity",
             "VIT": "Vitality", "INT": "Intelligence", "AGI": "Agility", "CHR": "Charisma"}
    either = "or"
    text = re.sub(r"\b([A-O])/([A-O])-(1[0-5]|[1-9])\b", rf"\1 \3 {either} \2 \3", text)
    text = re.sub(r"\b([A-O])-(1[0-5]|[1-9])\b", r"\1 \2", text)
    text = re.sub(r"(?<=\d)\s*/\s*(?=[A-Z]{3} \d)", ", ", text)
    text = re.sub(r"\b[A-Z]{3}\b", lambda m: names.get(m[0], m[0]), text)
    text = re.sub(r"\s*\+(?=\d)", " plus ", text)
    return text.strip()


def pace_audio(samples: np.ndarray, sr: int) -> np.ndarray:
    """Limit Piper's variable edge padding. Keep quiet onsets and every internal pause."""
    active = np.flatnonzero(np.abs(samples) > 0.002)
    if not active.size:
        return samples
    start = max(0, active[0] - int(sr * .065))
    end = active[-1] + 1 + int(sr * .140)
    return samples[start:end]


class PiperSynth:
    """Loads `<voices_dir>/<name>.onnx` (+ .onnx.json) lazily, one voice per language."""

    def __init__(self, voices_dir: Path, voices: dict[str, str], use_cuda: bool = False, speaker_id: int = 0):
        self.speaker_id = speaker_id
        self.voices_dir, self.voices, self.use_cuda = Path(voices_dir), voices, use_cuda
        self._loaded: dict[str, object] = {}
        self._lock = threading.Lock()

    def voice(self, lang: str):
        name = self.voices.get(lang) or self.voices["en"]
        with self._lock:
            if name not in self._loaded:
                from piper_tts import PiperVoice
                path = self.voices_dir / f"{name}.onnx"
                if not path.exists():
                    raise FileNotFoundError(f"Piper voice missing: {path}")
                self._loaded = {name: PiperVoice.load(path, use_cuda=self.use_cuda)}
            return self._loaded[name]

    def __call__(self, text: str, lang: str, length_scale: float = 1.0):
        from piper_tts import SynthesisConfig
        v = self.voice(lang)
        cfg = SynthesisConfig(length_scale=v.config.length_scale * length_scale, speaker_id=self.speaker_id)
        chunks = [pace_audio(c.audio_float_array, v.config.sample_rate)
                  for c in v.synthesize(speech_text(text, lang), cfg)]
        audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
        return audio.astype(np.float32, copy=False), v.config.sample_rate


@lru_cache(maxsize=1)
def _kokoro(root: Path):
    """Use one CPU session across voice changes. Leave GPU memory for the game and Ollama."""
    import onnxruntime as ort
    from kokoro_onnx import Kokoro
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    model = ort.InferenceSession(str(root / "kokoro-v1.0.onnx"), sess_options=opts,
                                 providers=["CPUExecutionProvider"])
    return Kokoro.from_session(model, str(root / "voices-v1.0.bin"))


_kokoro_lock = threading.Lock()


class EnglishSynth:
    """Live answers and previews use identical pronunciation, pacing and model settings."""

    def __init__(self, voices_dir: Path, voices: dict[str, str], speaker_id: int = 0):
        self.voices_dir, self.voices = Path(voices_dir), voices
        self.piper = PiperSynth(self.voices_dir, self.voices, speaker_id=speaker_id)

    def __call__(self, text: str, lang: str, length_scale: float = 1.0):
        from jarvis.voices import KOKORO
        voice = KOKORO.get(self.voices["en"])
        if not voice:
            return self.piper(text, lang, length_scale)
        accent = "en-gb" if voice.startswith("b") else "en-us"
        with _kokoro_lock:
            engine = _kokoro(self.voices_dir / "kokoro")
            samples, sr = engine.create(speech_text(text, "en"), voice=voice, lang=accent,
                                        speed=1.0 / length_scale, sentence_pause=0.24, clause_pause=0.11)
        # Each voice turn is streamed one sentence at a time. Leave a breath between them.
        if samples.size and text.rstrip().endswith((".", "!", "?")):
            samples = np.pad(samples, (0, int(sr * .16)))
        return samples.astype(np.float32, copy=False), sr


class Speaker:
    def __init__(self, voice_en: str, voices_dir: Path = Path("data/voices"),
                 length_scale: float = 1.0, volume: float = 1.0,
                 synth: Synth | None = None, sink: AudioSink | None = None, device=None, speaker_id: int = 0):
        self.synth = synth or EnglishSynth(voices_dir, {"en": voice_en}, speaker_id)
        self.sink = sink or SoundDeviceSink(device)
        self.length_scale, self.volume = length_scale, volume
        self.current_turn = 0
        # fixed phrases rendered ahead: (text, lang) -> (audio, sr), valid for self._fixed_ls
        self._fixed: dict[tuple[str, str], tuple[np.ndarray, int]] = {}
        self._fixed_epoch = 0
        self._fixed_t: threading.Thread | None = None
        self._synth_lock = threading.Lock()  # one Piper synthesis at a time
        self._closed = False
        # listener(kind, turn_id): "start" when an item begins playing, "idle" when nothing
        # is left to play. Called outside the speaker's lock.
        self.listener: Callable[[str, int], None] | None = None
        self._lock = threading.Lock()
        self._gen = 0
        self._pending = 0
        self._text_q: queue.Queue = queue.Queue()
        self._audio_q: queue.Queue = queue.Queue(maxsize=1)
        self._synth_t = threading.Thread(target=self._synth_loop, daemon=True, name="tts-synth")
        self._play_t = threading.Thread(target=self._play_loop, daemon=True, name="tts-play")
        self._synth_t.start()
        self._play_t.start()

    # public -------------------------------------------------------------------------
    def enqueue(self, text: str, lang: str, turn_id: int) -> None:
        with self._lock:
            self._pending += 1
            self._text_q.put((text, lang, turn_id, self._gen))

    def stop(self) -> None:
        """Silence now and forget everything queued (the player aborts within one block)."""
        with self._lock:
            self._gen += 1
            dropped = _clear(self._text_q) + _clear(self._audio_q)
            self._pending -= dropped
            idle = self._pending == 0 and dropped > 0
        if idle:
            self._emit("idle", self.current_turn)

    def warmup(self, langs: tuple[str, ...] = ("en",)) -> None:
        """Load voices and run one silent synthesis each: the first ONNX run is slow (~2 s)."""
        for lang in langs:
            try:
                with self._synth_lock:
                    self.synth("Ready.", lang, self.length_scale)
            except Exception:  # noqa: BLE001
                log.exception("tts warmup failed (%s)", lang)

    def prerender(self, wait: bool = False) -> None:
        """Render every fixed texts.say() phrase to memory, in the background.

        Not-yet-rendered phrases fall back to normal synthesis. Call again after a voice or
        speed change (set_length_scale / set_voices already do): the old audio is dropped.
        Real speech always goes first; at most one prerender thread works at a time (a new one
        waits for the old one, which stops at its next check).
        """
        with self._lock:
            self._fixed_epoch += 1
            epoch, ls = self._fixed_epoch, self.length_scale
            self._fixed = {}
            prev = self._fixed_t
            t = threading.Thread(target=self._prerender_run, args=(epoch, ls, prev), daemon=True,
                                 name="tts-prerender")
            self._fixed_t = t
        t.start()
        if wait:
            t.join()

    def prerendered(self, text: str, lang: str):
        return self._fixed.get((text, lang))

    def _invalidate_fixed(self) -> None:
        with self._lock:
            self._fixed_epoch += 1
            self._fixed = {}

    def set_length_scale(self, length_scale: float) -> None:
        if length_scale != self.length_scale:
            self._invalidate_fixed()
            self.length_scale = length_scale
            self.prerender()

    def set_voices(self, voice_en: str, speaker_id: int = 0) -> None:
        self._invalidate_fixed()
        with self._synth_lock:
            voices = getattr(self.synth, "voices", None)
            if isinstance(voices, dict):
                voices["en"] = voice_en
            if isinstance(self.synth, EnglishSynth):
                self.synth.piper.speaker_id = speaker_id
        self.prerender()

    def _prerender_run(self, epoch: int, ls: float, prev: threading.Thread | None) -> None:
        from jarvis import texts
        if prev is not None:
            prev.join()  # never two prerender threads at once
        dead: set[str] = set()
        for key, text in texts._TEXTS.items():
            if key == "voice_sample":  # long on-demand preview, never a reply
                continue
            for lang in ("en",):
                if not text or "{" in text or lang in dead:
                    continue
                # real speech first: wait while anything is pending or queued
                while epoch == self._fixed_epoch and not self._closed and (
                        self.busy() or not self._text_q.empty()):
                    time.sleep(0.01)
                if epoch != self._fixed_epoch or self._closed:
                    return
                try:
                    with self._synth_lock:
                        if epoch != self._fixed_epoch or self._closed:
                            return
                        audio, sr = self.synth(text, lang, ls)
                except FileNotFoundError as e:
                    log.warning("tts prerender aborted for %s: %s", lang, e)
                    dead.add(lang)
                    continue
                except Exception:  # noqa: BLE001
                    log.exception("tts prerender failed (%s)", lang)
                    continue
                with self._lock:
                    if epoch != self._fixed_epoch:
                        return
                    self._fixed[(text, lang)] = (audio, sr)

    def busy(self) -> bool:
        with self._lock:
            return self._pending > 0

    def close(self) -> None:
        self._closed = True
        self.stop()
        self._text_q.put(_CLOSE)
        self._synth_t.join(1)
        self._play_t.join(1)
        close = getattr(self.sink, "close", None)
        if close:
            close()

    # internals ------------------------------------------------------------------------
    def _alive(self, turn_id: int, gen: int) -> bool:
        return gen == self._gen and turn_id == self.current_turn

    def _emit(self, kind: str, turn_id: int) -> None:
        cb = self.listener
        if cb is not None:
            try:
                cb(kind, turn_id)
            except Exception:  # noqa: BLE001
                log.exception("speaker listener failed")

    def _finish(self, turn_id: int, drain: bool = False) -> None:
        with self._lock:
            last = self._pending == 1
        if last and drain:
            try:
                self.sink.drain()  # let the tail of the last sentence play out
            except Exception:  # noqa: BLE001
                log.exception("sink drain failed")
        with self._lock:
            self._pending -= 1
            idle = self._pending == 0
        if idle:
            self._emit("idle", turn_id)

    def _synth_loop(self) -> None:
        while True:
            item = self._text_q.get()
            if item is _CLOSE:
                self._audio_q.put(_CLOSE)
                return
            text, lang, turn_id, gen = item
            if not self._alive(turn_id, gen):
                self._finish(turn_id)
                continue
            try:
                ready = self._fixed.get((text, lang))
                if ready is not None:
                    audio, sr = ready
                else:
                    with self._synth_lock:
                        audio, sr = self.synth(text, lang, self.length_scale)
            except Exception:  # noqa: BLE001
                log.exception("tts synthesis failed (%s)", lang)
                self._finish(turn_id)
                continue
            if not self._alive(turn_id, gen):
                self._finish(turn_id)
                continue
            # one slot: blocks while the previous sentence is still waiting to play
            while True:
                try:
                    self._audio_q.put((audio, sr, turn_id, gen), timeout=0.05)
                    break
                except queue.Full:
                    if not self._alive(turn_id, gen):
                        self._finish(turn_id)
                        break

    def _play_loop(self) -> None:
        while True:
            item = self._audio_q.get()
            if item is _CLOSE:
                return
            audio, sr, turn_id, gen = item
            if not self._alive(turn_id, gen):
                self._finish(turn_id)
                continue
            self._emit("start", turn_id)
            completed = self._play(audio, sr, turn_id, gen)
            self._finish(turn_id, drain=completed)

    def _play(self, audio: np.ndarray, sr: int, turn_id: int, gen: int) -> bool:
        try:
            self.sink.open(sr)
            n = max(1, int(sr * BLOCK_S))
            for i in range(0, len(audio), n):
                if not self._alive(turn_id, gen):
                    self.sink.abort()
                    return False
                block = audio[i:i + n]
                vol = self.volume
                self.sink.write(block * vol if vol != 1.0 else block)
            return True
        except Exception:  # noqa: BLE001
            log.exception("audio playback failed")
            try:  # a broken stream is never reused: close it, reopened next sentence
                close = getattr(self.sink, "close", None)
                (close or self.sink.abort)()
            except Exception:  # noqa: BLE001
                pass
            return False


def _clear(q: queue.Queue) -> int:
    n = 0
    while True:
        try:
            item = q.get_nowait()
        except queue.Empty:
            return n
        if item is _CLOSE:
            q.put(item)
            return n
        n += 1
