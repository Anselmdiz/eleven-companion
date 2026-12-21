"""Speaker: worker-thread synthesis, turn-id filtering at dequeue, interruptible playback."""
from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from jarvis.tts import Speaker

SR = 1000  # fake sample rate: 1 sample = 1 ms


class FakeSynth:
    """text -> 1 s of a constant whose value identifies the text."""

    def __init__(self, delay: float = 0.0, seconds: float = 1.0):
        self.delay, self.seconds = delay, seconds
        self.calls: list[tuple[str, str, float]] = []

    def __call__(self, text: str, lang: str, length_scale: float):
        self.calls.append((text, lang, time.monotonic()))
        time.sleep(self.delay)
        return np.full(int(SR * self.seconds), 0.5, dtype=np.float32), SR


class FakeSink:
    """write() blocks for the block's real duration, like a blocking audio stream."""

    def __init__(self):
        self.blocks: list[tuple[float, int, float]] = []  # (time, n, first sample)
        self.texts_started: list[str] = []
        self.aborts: list[float] = []
        self.lock = threading.Lock()

    def open(self, sr: int) -> None:
        self.sr = sr

    def write(self, block: np.ndarray) -> None:
        with self.lock:
            self.blocks.append((time.monotonic(), len(block), float(block[0])))
        time.sleep(len(block) / self.sr)

    def abort(self) -> None:
        self.aborts.append(time.monotonic())

    def drain(self) -> None:
        pass

    def last_write(self) -> float:
        with self.lock:
            return self.blocks[-1][0] if self.blocks else 0.0


def wait_for(pred, timeout=3.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.005)
    return False


def make(synth=None, sink=None, **kw):
    synth = synth or FakeSynth()
    sink = sink or FakeSink()
    sp = Speaker("en_voice", synth=synth, sink=sink, **kw)
    return sp, synth, sink


def test_plays_enqueued_sentence():
    sp, synth, sink = make(synth=FakeSynth(seconds=0.1))
    sp.enqueue("hello", "en", 0)
    assert wait_for(lambda: not sp.busy())
    assert [c[0] for c in synth.calls] == ["hello"]
    assert sum(n for _, n, _ in sink.blocks) == 100
    sp.close()


def test_stale_turn_dropped_at_dequeue():
    sp, synth, sink = make(synth=FakeSynth(seconds=0.1))
    sp.current_turn = 2
    sp.enqueue("old", "en", 1)
    sp.enqueue("new", "en", 2)
    assert wait_for(lambda: not sp.busy())
    assert [c[0] for c in synth.calls] == ["new"]
    sp.close()


def test_stop_silences_within_200ms_and_clears_queue():
    sp, synth, sink = make()
    for i in range(3):
        sp.enqueue(f"s{i}", "en", 0)
    assert wait_for(lambda: len(sink.blocks) > 3)
    time.sleep(0.3)
    t = time.monotonic()
    sp.stop()
    time.sleep(0.4)
    assert sink.last_write() - t < 0.2
    assert sink.aborts and sink.aborts[-1] - t < 0.2
    assert not sp.busy()
    assert sum(n for _, n, _ in sink.blocks) < SR  # s0 cut short, s1/s2 never played
    sp.enqueue("after", "en", 0)  # the speaker still works after a stop
    assert wait_for(lambda: len(sink.blocks) > 0 and sink.last_write() > t + 0.4)
    sp.close()


def test_next_sentence_synthesized_while_previous_plays():
    sp, synth, sink = make(synth=FakeSynth(delay=0.05, seconds=0.5))
    sp.enqueue("one", "en", 0)
    sp.enqueue("two", "en", 0)
    assert wait_for(lambda: len(synth.calls) == 2)
    assert wait_for(lambda: len(sink.blocks) > 0)
    first_block = sink.blocks[0][0]
    # "two" is synthesized long before "one" (0.5 s) finishes playing
    assert synth.calls[1][2] - first_block < 0.3
    sp.close()


def test_volume_and_lang_routing():
    sp, synth, sink = make(synth=FakeSynth(seconds=0.05), volume=0.5, length_scale=1.2)
    sp.enqueue("hello", "en", 0)
    assert wait_for(lambda: not sp.busy())
    assert synth.calls[0][1] == "en"
    assert sink.blocks[0][2] == pytest.approx(0.25)
    sp.close()


def test_events_start_and_idle():
    events = []
    sp, synth, sink = make(synth=FakeSynth(seconds=0.05))
    sp.listener = lambda kind, turn: events.append((kind, turn))
    sp.current_turn = 4
    sp.enqueue("x", "en", 4)
    assert wait_for(lambda: ("idle", 4) in events)
    assert events[0] == ("start", 4)
    sp.close()


# ---- SoundDeviceSink: WASAPI settings + recovery (fake sounddevice) ----------------
class _FakeStream:
    def __init__(self, sd, kw):
        self.sd, self.kw, self.active, self.closed, self.writes = sd, kw, False, False, 0

    def start(self):
        if self.kw["device"] in self.sd.fail_open:
            raise RuntimeError("Invalid sample rate [PaErrorCode -9997]")
        self.active = True

    def write(self, data):
        if self.kw["device"] in self.sd.fail_write:
            raise RuntimeError("Unanticipated host error")
        self.writes += 1

    def abort(self):
        self.active = False

    def stop(self):
        self.active = False

    def close(self):
        self.closed = True


class _FakeSoundDevice:
    def __init__(self):
        self.streams: list[_FakeStream] = []
        self.fail_open: set = set()
        self.fail_write: set = set()

    class WasapiSettings:
        def __init__(self, exclusive=False, auto_convert=False):
            self.exclusive, self.auto_convert = exclusive, auto_convert

    def OutputStream(self, **kw):  # noqa: N802
        s = _FakeStream(self, kw)
        self.streams.append(s)
        return s


def _sink(device=5, platform="win32"):
    from jarvis.tts import SoundDeviceSink
    sd = _FakeSoundDevice()
    return SoundDeviceSink(device, sd=sd, platform=platform), sd


def test_sink_opens_with_wasapi_auto_convert_on_windows():
    sink, sd = _sink()
    sink.open(22050)
    kw = sd.streams[0].kw
    assert kw["device"] == 5 and kw["samplerate"] == 22050
    assert kw["extra_settings"].auto_convert is True and kw["extra_settings"].exclusive is False
    mac, sd2 = _sink(platform="darwin")
    mac.open(22050)
    assert "extra_settings" not in sd2.streams[0].kw


def test_sink_write_failure_reopens_same_device_then_default():
    sink, sd = _sink()
    sink.open(22050)
    sd.fail_write.add(5)  # e.g. headset unplugged mid-sentence
    sink.write(np.zeros(10, dtype=np.float32))
    devs = [s.kw["device"] for s in sd.streams]
    assert devs == [5, 5, None]  # same device once, then the system default
    assert sd.streams[0].closed and sd.streams[1].closed  # broken streams never reused
    assert sd.streams[2].writes == 1


def test_sink_open_failure_falls_back_to_default_and_recovers_next_sentence():
    sink, sd = _sink()
    sd.fail_open.add(5)
    sink.open(22050)
    assert [s.kw["device"] for s in sd.streams] == [5, 5, None]
    sink.write(np.zeros(10, dtype=np.float32))
    assert sd.streams[-1].writes == 1


def test_sink_raises_when_default_fails_too_and_speaker_survives():
    sink, sd = _sink()
    sd.fail_open.update({5, None})
    with pytest.raises(RuntimeError):
        sink.open(22050)
    assert all(s.closed for s in sd.streams)
    # the speaker keeps going: next sentence plays once the device is back
    sp = Speaker("en_voice", synth=FakeSynth(seconds=0.05), sink=sink)
    sp.enqueue("lost", "en", 0)
    assert wait_for(lambda: not sp.busy())
    sd.fail_open.clear()
    sp.enqueue("back", "en", 0)
    assert wait_for(lambda: any(s.writes for s in sd.streams))
    sp.close()


def test_piper_pronunciation_and_pauses():
    from jarvis.tts import speech_text, pace_audio
    assert speech_text("WHM 39 / BLM 19, MND +2.", "fr") == "White Mage 39, Black Mage 19, Mind plus 2."
    assert speech_text("Take F-12 to La Theine Plateau.", "en") == "Take F 12 to La Theine Plateau."
    assert speech_text("Yew Wand +1, 10-12 gil.", "fr") == "Yew Wand plus 1, 10-12 gil."
    samples = np.r_[np.zeros(300), np.ones(120), np.zeros(400), np.ones(100), np.zeros(300)]
    result = pace_audio(samples, 1000)
    assert 800 <= len(result) <= 900
    assert np.array_equal(result[result.nonzero()[0][0]:result.nonzero()[0][-1]+1], samples[300:-300])
    assert not pace_audio(np.zeros(0), 1000).size
