"""Session state machine, hotkey repeat filtering, transcriber language rules."""
from __future__ import annotations

import logging
import threading
import time

import numpy as np
import pytest

from jarvis.answer import Detail, Done, MapMarks, Say, Source
from jarvis.hotkey import HotkeyListener, parse_key
from jarvis.session import Session
from jarvis.stt import Transcriber, Transcript
from jarvis.tts import Speaker
from test_tts_queue import FakeSink, FakeSynth, wait_for

SR16 = 16000


class FakeRecorder:
    def __init__(self, seconds: float = 1.0):
        self.seconds = seconds
        self.starts = 0

    def start(self) -> None:
        self.starts += 1

    def stop(self) -> np.ndarray:
        return np.zeros(int(SR16 * self.seconds), dtype=np.float32)


class FakeTranscriber:
    def __init__(self, *results: Transcript):
        self.results = list(results)
        self.calls = 0

    def transcribe(self, audio, cancel=None):
        self.calls += 1
        return self.results.pop(0) if len(self.results) > 1 else self.results[0]


class FakeAnswerer:
    """Each run() call plays the next script: a function (cancel, turn_id) -> iterator."""

    def __init__(self, *scripts):
        self.scripts = list(scripts)
        self.calls: list[tuple[str, str, int]] = []

    def run(self, question, lang, cancel, turn_id=0):
        self.calls.append((question, lang, turn_id))
        script = self.scripts.pop(0)
        return script(lang, cancel, turn_id)


def says(*texts, final=True):
    def script(lang, cancel, turn_id):
        for t in texts:
            yield Say(t, lang, turn_id)
        if final:
            yield Done({"total": 1.0})
    return script


def make_session(recorder=None, transcriber=None, answerer=None, seconds=1.0, **kw):
    published: list[dict] = []
    synth, sink = FakeSynth(seconds=seconds), FakeSink()
    speaker = Speaker("en", synth=synth, sink=sink)
    s = Session(recorder or FakeRecorder(), transcriber or FakeTranscriber(Transcript("hi", "en")),
                answerer or FakeAnswerer(says("a")), speaker, published.append, **kw)
    return s, speaker, synth, sink, published


def test_press_during_speaking_stops_within_200ms():
    ans = FakeAnswerer(says("one.", "two.", "three."), says("x"))
    s, sp, synth, sink, pub = make_session(answerer=ans)
    s.on_press()
    s.on_release()
    assert wait_for(lambda: s.state == "SPEAKING")
    assert wait_for(lambda: len(sink.blocks) > 5)
    time.sleep(0.3)
    t = time.monotonic()
    s.on_press()
    time.sleep(0.4)
    assert s.state == "LISTENING"
    assert sink.last_write() - t < 0.2
    assert sink.aborts and sink.aborts[-1] - t < 0.2
    assert [c[0] for c in synth.calls if c[2] > t] == []  # turn 1 never resumes
    sp.close()


def test_chat_interrupt_stops_voice_and_drops_queued_sentences():
    s, sp, synth, sink, _ = make_session(answerer=FakeAnswerer(says("one.", "two.", "three.")))
    try:
        s.on_press()
        s.on_release()
        assert wait_for(lambda: len(sink.blocks) > 3)
        start = time.monotonic()
        s.interrupt_reply()
        assert wait_for(lambda: sink.aborts and not sp.busy())
        assert sink.aborts[-1] - start < 0.2
        assert s.state == "IDLE"
    finally:
        s.close()
        sp.close()


def test_stale_sentence_never_plays():
    gate = threading.Event()

    def slow_turn1(lang, cancel, turn_id):
        gate.wait(2)  # turn 1 is THINKING; the user presses again meanwhile
        yield Say("stale", lang, turn_id)  # a buggy answerer ignoring cancel
        yield Done({"total": 1.0})

    ans = FakeAnswerer(slow_turn1, says("fresh"))
    s, sp, synth, sink, pub = make_session(answerer=ans, seconds=0.05)
    s.on_press()
    s.on_release()
    assert wait_for(lambda: len(ans.calls) == 1)
    assert wait_for(lambda: s.state == "THINKING")
    s.on_press()  # turn 2
    gate.set()
    time.sleep(0.1)
    s.on_release()
    assert wait_for(lambda: s.state == "IDLE" and len(ans.calls) == 2)
    assert wait_for(lambda: not sp.busy())
    s.join(2)
    assert [c[0] for c in synth.calls] == ["fresh"]
    sp.close()


def test_short_press_no_llm_call(caplog):
    ans = FakeAnswerer(says("never"))
    tr = FakeTranscriber(Transcript("hi", "en"))
    s, sp, synth, sink, pub = make_session(recorder=FakeRecorder(0.2), transcriber=tr, answerer=ans)
    with caplog.at_level(logging.INFO, logger="jarvis"):
        s.on_press()
        s.on_release()
        s.join(2)
    assert s.state == "IDLE"
    assert ans.calls == [] and tr.calls == 0
    assert "empty_input" in caplog.text
    sp.close()


def test_empty_transcript_no_llm_call(caplog):
    ans = FakeAnswerer(says("never"))
    s, sp, *_ = make_session(transcriber=FakeTranscriber(Transcript("  ", "en")), answerer=ans)
    with caplog.at_level(logging.INFO, logger="jarvis"):
        s.on_press()
        s.on_release()
        s.join(2)
    assert s.state == "IDLE" and ans.calls == []
    assert "empty_input" in caplog.text
    sp.close()


def test_legacy_transcript_routes_english():
    ans = FakeAnswerer(says("Le Moat Carp se pêche à Ronfaure."))
    s, sp, synth, sink, pub = make_session(
        transcriber=FakeTranscriber(Transcript("où pêcher le moat carp", "fr")),
        answerer=ans, seconds=0.05)
    s.on_press()
    s.on_release()
    s.join(2)
    assert wait_for(lambda: s.state == "IDLE")
    assert ans.calls[0][:2] == ("où pêcher le moat carp", "en")
    assert {"type": "question", "text": "où pêcher le moat carp", "lang": "en"} in pub
    assert synth.calls[0][1] == "en"
    sp.close()


def test_ui_events_forwarded():
    def script(lang, cancel, turn_id):
        yield Say("ok", lang, turn_id)
        yield Detail("**md**", [Source("Moat Carp", "https://x", 1)])
        yield MapMarks("West Ronfaure", ["F-7"])
        yield Done({"total": 1.0})

    s, sp, synth, sink, pub = make_session(answerer=FakeAnswerer(script), seconds=0.05)
    s.on_press()
    s.on_release()
    s.join(2)
    assert {"type": "detail", "markdown": "**md**",
            "sources": [{"title": "Moat Carp", "url": "https://x", "rank": 1}]} in pub
    assert {"type": "map", "zone": "West Ronfaure", "cells": ["F-7"]} in pub
    states = [p["state"] for p in pub if p["type"] == "state"]
    assert states[:2] == ["LISTENING", "THINKING"]
    assert wait_for(lambda: s.state == "IDLE")
    sp.close()


def test_transcriber_error_goes_idle():
    class Boom:
        def transcribe(self, audio, cancel=None):
            raise RuntimeError("no model")

    s, sp, synth, sink, pub = make_session(transcriber=Boom())
    s.on_press()
    s.on_release()
    s.join(2)
    assert s.state == "IDLE"
    assert any(p["type"] == "error" for p in pub)
    sp.close()


# ---- hotkey -------------------------------------------------------------------------
def test_key_repeat_single_press():
    from pynput.keyboard import Key, KeyCode
    presses, releases = [], []
    hk = HotkeyListener("f13", lambda: presses.append(1), lambda: releases.append(1))
    for _ in range(5):  # OS auto-repeat sends repeated presses while held
        hk._on_press(Key.f13)
    hk._on_press(KeyCode.from_char("a"))  # other keys ignored
    hk._on_release(Key.f13)
    assert presses == [1] and releases == [1]
    hk._on_press(Key.f13)
    assert presses == [1, 1]
    hk._on_release(KeyCode.from_char("a"))
    assert releases == [1]


def test_hotkey_paused_and_set_key():
    from pynput.keyboard import Key, KeyCode
    presses = []
    hk = HotkeyListener("f13", lambda: presses.append(1), lambda: None)
    hk.paused = True
    hk._on_press(Key.f13)
    assert presses == []
    hk.paused = False
    hk.set_key("j")
    hk._on_press(Key.f13)
    hk._on_press(KeyCode.from_char("j"))
    assert presses == [1]


def test_parse_key():
    from pynput.keyboard import Key, KeyCode
    assert parse_key("f13") == Key.f13
    assert parse_key("J") == KeyCode.from_char("j")
    if hasattr(Key, "scroll_lock"):
        assert parse_key("scroll_lock") == Key.scroll_lock
    with pytest.raises(ValueError):
        parse_key("not_a_key")


# ---- transcriber (fake whisper model) ------------------------------------------------
class FakeSeg:
    def __init__(self, text):
        self.text = text


class FakeWhisper:
    def __init__(self, detected, probs=None):
        self.detected = detected
        self.probs = probs or [(detected, 0.9)]
        self.kwargs = None
        self.detect_kwargs = None

    def detect_language(self, audio, **kw):
        self.detect_kwargs = kw
        return self.detected, self.probs[0][1], self.probs

    def transcribe(self, audio, **kw):
        self.kwargs = kw
        return iter([FakeSeg(" Where is"), FakeSeg(" Moat Carp?")]), None


@pytest.mark.parametrize("detected,expected", [("fr", "en"), ("en", "en"), ("it", "en")])
def test_transcriber_lang_rules(detected, expected):
    m = FakeWhisper(detected)
    tr = Transcriber("small", "cpu", "Moat Carp, Ronfaure", model_factory=lambda *a, **k: m)
    out = tr.transcribe(np.zeros(SR16, dtype=np.float32))
    assert out == Transcript("Where is Moat Carp?", expected)
    assert m.kwargs["language"] == expected
    assert m.kwargs["vad_filter"] is True and m.kwargs["beam_size"] == 1
    assert m.kwargs["initial_prompt"] == "Moat Carp, Ronfaure"
    assert m.detect_kwargs is None


def test_transcriber_ignores_language_probs():
    m = FakeWhisper("it", [("it", 0.5), ("fr", 0.3), ("en", 0.2)])
    tr = Transcriber("small", "cpu", "", model_factory=lambda *a, **k: m)
    assert tr.transcribe(np.zeros(SR16, dtype=np.float32)).lang == "en"
    m = FakeWhisper("it", [("it", 0.5), ("en", 0.3), ("fr", 0.2)])
    tr = Transcriber("small", "cpu", "", model_factory=lambda *a, **k: m)
    assert tr.transcribe(np.zeros(SR16, dtype=np.float32)).lang == "en"


def test_transcriber_cancel_stops_between_segments():
    cancel = threading.Event()

    class SegModel(FakeWhisper):
        def transcribe(self, audio, **kw):
            def gen():
                yield FakeSeg("one")
                cancel.set()
                yield FakeSeg("two")
                yield FakeSeg("three")
            return gen(), None

    tr = Transcriber("small", "cpu", "", model_factory=lambda *a, **k: SegModel("en"))
    assert tr.transcribe(np.zeros(SR16, dtype=np.float32), cancel=cancel).text == "one"


def test_initial_prompt_capped_keeps_most_frequent():
    from jarvis.stt import cap_prompt
    terms = [f"term{i:03d}" for i in range(300)]  # most frequent first
    count = lambda t: len(t.split(","))  # 1 token per term
    out = cap_prompt(", ".join(terms), count, max_tokens=200)
    assert out.split(", ") == terms[:200]
    assert cap_prompt("Moat Carp, Ronfaure", count) == "Moat Carp, Ronfaure"


# ---- fix round 1: hook thread, pause / set_key while held, recording cap ----------------
class SlowRecorder(FakeRecorder):
    def start(self) -> None:
        time.sleep(0.3)
        super().start()


def test_hook_callbacks_return_fast():
    s, sp, *_ = make_session(recorder=SlowRecorder())
    t = time.perf_counter()
    s.on_press()
    assert time.perf_counter() - t < 0.02
    assert wait_for(lambda: s.state == "LISTENING")
    t = time.perf_counter()
    s.on_release()
    assert time.perf_counter() - t < 0.02
    s.join(2)
    sp.close()


def test_ui_publish_not_called_under_session_lock():
    held = []
    s, sp, *_ = make_session(seconds=0.05)
    s.ui_publish = lambda msg: held.append(s._lock.locked())
    s.on_press()
    s.on_release()
    s.join(2)
    assert wait_for(lambda: s.state == "IDLE")
    assert held and not any(held)
    sp.close()


def _wire(hk_key="f13", **kw):
    s, sp, synth, sink, pub = make_session(**kw)
    hk = HotkeyListener(hk_key, s.on_press, s.on_release)
    return s, sp, hk


def test_pause_while_held_releases():
    from pynput.keyboard import Key
    ans = FakeAnswerer(says("a"))
    rec = FakeRecorder()
    s, sp, hk = _wire(recorder=rec, answerer=ans, seconds=0.05)
    hk._on_press(Key.f13)
    assert wait_for(lambda: s.state == "LISTENING")
    hk.paused = True
    assert wait_for(lambda: s.state != "LISTENING")
    hk._on_release(Key.f13)  # the physical release afterwards changes nothing
    s.join(2)
    assert len(ans.calls) == 1 and rec.starts == 1
    sp.close()


def test_release_delivered_even_if_paused_during_hold():
    from pynput.keyboard import Key
    releases = []
    hk = HotkeyListener("f13", lambda: None, lambda: releases.append(1))
    hk._on_press(Key.f13)
    hk._paused = True  # raw flag, as if paused without the setter
    hk._on_release(Key.f13)
    assert releases == [1]


def test_set_key_while_held_releases():
    from pynput.keyboard import Key
    s, sp, hk = _wire(seconds=0.05)
    hk._on_press(Key.f13)
    assert wait_for(lambda: s.state == "LISTENING")
    hk.set_key("f14")
    assert wait_for(lambda: s.state != "LISTENING")
    s.join(2)
    sp.close()


def test_recording_capped_30s():
    ans = FakeAnswerer(says("a"))
    s, sp, *_ = make_session(answerer=ans, seconds=0.05, max_record_s=0.2)
    s.on_press()  # never released
    assert wait_for(lambda: len(ans.calls) == 1)
    s.on_release()  # late physical release is ignored
    s.join(2)
    assert len(ans.calls) == 1
    from jarvis.session import MAX_RECORD_S
    assert MAX_RECORD_S == 30.0
    sp.close()


# ---- recorder pre-roll -----------------------------------------------------------------
class FakeStream:
    def __init__(self, cb):
        self.cb, self.started, self.closed = cb, 0, False

    def start(self):
        self.started += 1

    def stop(self):
        pass

    def close(self):
        self.closed = True

    def feed(self, value, n=1600):  # 0.1 s at 16 kHz
        self.cb(np.full((n, 1), value, dtype=np.float32), n, None, None)


def test_recorder_preroll_prepends_last_half_second():
    from jarvis.audio_in import Recorder
    streams = []
    r = Recorder(preroll=True, preroll_s=0.5,
                 stream_factory=lambda cb: streams.append(FakeStream(cb)) or streams[-1])
    r.open()
    st = streams[0]
    for v in range(10):  # 1 s before the press: values 0..9, 0.1 s each
        st.feed(float(v))
    r.start()
    st.feed(100.0)
    out = r.stop()
    blocks = out.reshape(-1, 1600)[:, 0].tolist()
    assert blocks == [5.0, 6.0, 7.0, 8.0, 9.0, 100.0]  # last 0.5 s + the press
    assert len(streams) == 1 and not st.closed  # one always-open stream


def test_recorder_default_opens_only_while_pressed():
    from jarvis.audio_in import Recorder
    from jarvis.config import Config
    assert Config().mic_preroll is False
    streams = []
    r = Recorder(stream_factory=lambda cb: streams.append(FakeStream(cb)) or streams[-1])
    assert streams == []
    r.start()
    streams[0].feed(1.0)
    assert r.stop().size == 1600 and streams[0].closed


def test_voice_urls():
    from jarvis.voices import voice_urls
    base = "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_GB/alan/medium/"
    assert voice_urls("en_GB-alan-medium") == [
        base + "en_GB-alan-medium.onnx?download=true",
        base + "en_GB-alan-medium.onnx.json?download=true"]
    assert voice_urls("en_US-lessac-medium")[0].startswith(
        "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/")
    with pytest.raises(ValueError):
        voice_urls("bad")


def test_transcriber_set_initial_prompt_before_and_after_load():
    m = FakeWhisper("en")
    tr = Transcriber("small", "cpu", "", model_factory=lambda *a, **k: m)
    tr.set_initial_prompt("Moat Carp")  # before load: kept for load()
    tr.transcribe(np.zeros(SR16, dtype=np.float32))
    assert m.kwargs["initial_prompt"] == "Moat Carp"
    tr.set_initial_prompt("Moat Carp, Ronfaure, Selbina")  # after load: capped and used now
    tr.transcribe(np.zeros(SR16, dtype=np.float32))
    assert m.kwargs["initial_prompt"] == "Moat Carp, Ronfaure, Selbina"
    tr.set_initial_prompt("")
    tr.transcribe(np.zeros(SR16, dtype=np.float32))
    assert m.kwargs["initial_prompt"] is None


def _errors(pub):
    return [e["text"] for e in pub if e.get("type") == "error"]


def test_no_audio_at_all_tells_the_player_to_check_the_microphone(caplog):
    s, sp, synth, sink, pub = make_session(recorder=FakeRecorder(0.0))
    with caplog.at_level(logging.INFO, logger="jarvis"):
        s.on_press()
        s.on_release()
        s.join(2)
    assert s.state == "IDLE"
    assert any("micro" in t.lower() for t in _errors(pub))
    sp.close()


def test_short_press_tells_the_player_to_hold_the_key():
    s, sp, synth, sink, pub = make_session(recorder=FakeRecorder(0.2))
    s.on_press()
    s.on_release()
    s.join(2)
    assert any("hold the key" in t.lower() for t in _errors(pub))
    sp.close()


def test_empty_transcript_says_nothing_was_heard_and_logs_the_level(caplog):
    s, sp, synth, sink, pub = make_session(transcriber=FakeTranscriber(Transcript("  ", "en")))
    with caplog.at_level(logging.INFO, logger="jarvis"):
        s.on_press()
        s.on_release()
        s.join(2)
    assert wait_for(lambda: any("hear you" in t.lower() for t in _errors(pub)))
    assert "peak=" in caplog.text
    sp.close()
