"""Live transcript while the hotkey is held: grey partial text, replaced by the final one."""
import threading
import time

import numpy as np

from jarvis.audio_in import Recorder
from jarvis.stt import Transcript
from test_session import FakeAnswerer, make_session, says, SR16
from test_tts_queue import wait_for


class GrowingRecorder:
    """snapshot() returns what was 'said' so far: 0.5 s more at each call."""

    def __init__(self):
        self.n = 0
        self.lock = threading.Lock()

    def start(self):
        self.n = 0

    def snapshot(self):
        with self.lock:
            self.n += 1
            return np.zeros(int(SR16 * 0.5 * self.n), dtype=np.float32)

    def stop(self):
        return np.zeros(SR16 * 3, dtype=np.float32)


class WordsTranscriber:
    """One word per half second of audio; records overlapping calls."""

    def __init__(self):
        self.active = 0
        self.overlap = False
        self.calls = 0

    def transcribe(self, audio, cancel=None):
        self.active += 1
        self.overlap |= self.active > 1
        self.calls += 1
        time.sleep(0.01)
        self.active -= 1
        n = int(len(audio) / (SR16 * 0.5))
        return Transcript(" ".join(["mot"] * n), "fr")


def _partials(pub):
    return [m["text"] for m in pub if m.get("type") == "partial"]


def test_partials_are_published_while_listening_then_the_final_question():
    tr = WordsTranscriber()
    s, _sp, _sy, _sk, pub = make_session(recorder=GrowingRecorder(), transcriber=tr,
                                         answerer=FakeAnswerer(says("ok")), partial_every_s=0.02)
    s.on_press()
    assert wait_for(lambda: len(_partials(pub)) >= 2)
    s.on_release()
    assert wait_for(lambda: any(m.get("type") == "question" for m in pub))
    s.join(2)
    parts = _partials(pub)
    assert parts[0].startswith("mot") and len(parts[-1]) >= len(parts[0])
    q = next(i for i, m in enumerate(pub) if m.get("type") == "question")
    assert all(m.get("type") != "partial" for m in pub[q:])  # nothing after the final text
    assert not tr.overlap  # never two decodes at once
    s.close()


def test_no_partials_when_disabled():
    s, _sp, _sy, _sk, pub = make_session(recorder=GrowingRecorder(), transcriber=WordsTranscriber(),
                                         answerer=FakeAnswerer(says("ok")))
    s.on_press()
    time.sleep(0.15)
    s.on_release()
    s.join(2)
    assert _partials(pub) == []
    s.close()


def test_same_text_is_not_published_twice():
    class Same(WordsTranscriber):
        def transcribe(self, audio, cancel=None):
            super().transcribe(audio, cancel)
            return Transcript("bonjour", "fr")
    s, _sp, _sy, _sk, pub = make_session(recorder=GrowingRecorder(), transcriber=Same(),
                                         answerer=FakeAnswerer(says("ok")), partial_every_s=0.02)
    s.on_press()
    time.sleep(0.2)
    s.on_release()
    s.join(2)
    assert _partials(pub) == ["bonjour"]
    s.close()


def test_recorder_snapshot_copies_what_was_recorded():
    blocks = []

    class Stream:
        def __init__(self, cb):
            self.cb = cb

        def start(self):
            pass

        def stop(self):
            pass

        def close(self):
            pass

    def factory(cb):
        st = Stream(cb)
        blocks.append(st)
        return st
    r = Recorder(stream_factory=factory)
    r.start()
    blocks[0].cb(np.ones((1600, 1), dtype=np.float32), 1600, None, None)
    snap = r.snapshot()
    assert snap.size == 1600
    blocks[0].cb(np.ones((1600, 1), dtype=np.float32), 1600, None, None)
    assert snap.size == 1600 and r.stop().size == 3200


def test_main_live_transcript_setting():
    from jarvis import main as jm
    from jarvis.settings import SCHEMA
    assert SCHEMA["live_transcript"].default == "auto"

    class T:
        def __init__(self, device):
            self.device = device
    assert jm.partial_every("auto", T("cuda")) == jm.PARTIAL_EVERY_GPU_S
    assert jm.partial_every("auto", T("cpu")) is None
    assert jm.partial_every("on", T("cpu")) == jm.PARTIAL_EVERY_CPU_S
    assert jm.partial_every("off", T("cuda")) is None
