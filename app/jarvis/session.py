"""Push-to-talk state machine: IDLE -> LISTENING -> THINKING -> SPEAKING -> IDLE.

Threads:
  - keyboard hook (pynput): on_press / on_release do O(1) work only. A press cancels the
    current turn at once (cancel event + speaker.stop() + new turn id), then both hands
    the rest to the session worker through a queue;
  - session worker: opens / closes the microphone, caps recordings, applies speaker events;
  - one thread per turn: transcription, then the answerer's events.
Anything a stale turn still produces is dropped here and, as a second guard, by the
speaker's turn check. ui_publish is never called while the state lock is held: messages
go to an ordered outbox, flushed under a separate publish lock.
"""
from __future__ import annotations

import collections
import inspect
import queue
import threading
import time
from typing import Callable

import numpy as np

from jarvis.answer import Detail, Done, MapMarks, Say
from jarvis.conversation import stop_speech
from jarvis.logs import get_logger

log = get_logger(__name__)

IDLE, LISTENING, THINKING, SPEAKING = "IDLE", "LISTENING", "THINKING", "SPEAKING"
MIN_AUDIO_S = 0.4
NO_AUDIO_TEXT = "The microphone is silent. Check the connection and your microphone in Settings."
SHORT_PRESS_TEXT = "Hold the key down while you speak."
NOT_HEARD_TEXT = "I couldn’t hear you. Check your microphone and input volume in Settings."
MAX_RECORD_S = 30.0
_STALE_DRAIN_S = 3.0  # how long a cancelled turn's generator is drained for its Done
_POLL_S = 0.05


PARTIAL_MIN_S = 0.6  # less audio than this: nothing worth showing yet


class Session:
    def __init__(self, recorder, transcriber, answerer, speaker,
                 ui_publish: Callable[[dict], None], sample_rate: int = 16000,
                 max_record_s: float = MAX_RECORD_S, partial_every_s: float | None = None,
                 respell: Callable[[str], str] | None = None):
        """partial_every_s: while the key is held, transcribe what was said so far this often
        and publish it ({"type": "partial"}); None: no live transcript (main decides: GPU only)."""
        self.recorder, self.transcriber = recorder, transcriber
        self.answerer, self.speaker = answerer, speaker
        self.ui_publish, self.sample_rate = ui_publish, sample_rate
        self.max_record_s = max_record_s
        self.partial_every_s = partial_every_s
        self.respell = respell  # heard -> game spelling ("West RondFort" -> "West Ronfaure")
        self._stt_lock = threading.Lock()  # one Whisper decode at a time (partial or final)
        self._partial_stop = threading.Event()
        self.turn_id = 0
        self._state = IDLE
        self._cancel = threading.Event()
        self._answer_done = True
        self._key_down = False
        self._rec_started: float | None = None
        self._released: float | None = None  # key release (time.monotonic), for the filler
        try:  # answerers that take the key-release time (Task 4e); fakes may not
            self._pass_started = "started" in inspect.signature(answerer.run).parameters
        except (TypeError, ValueError):
            self._pass_started = False
        self._thread: threading.Thread | None = None
        self._closed = False
        self._lock = threading.Lock()
        self._pub_lock = threading.Lock()
        self._outbox: collections.deque = collections.deque()
        self._cmds: queue.Queue = queue.Queue()
        speaker.listener = self._on_speaker
        self._worker = threading.Thread(target=self._work_loop, daemon=True, name="session")
        self._worker.start()

    @property
    def state(self) -> str:
        return self._state

    # keyboard hook: O(1) ---------------------------------------------------------------
    def on_press(self) -> None:
        with self._lock:
            if self._closed or self._key_down:
                return
            self._key_down = True
            self._cancel.set()
            self._answer_done = False  # the old turn's "speaker idle" must not end the new one
            self.speaker.stop()  # O(1): flags + clears queues; the player aborts by itself
            self.turn_id += 1
            self.speaker.current_turn = self.turn_id
            self._cancel = threading.Event()
            tid = self.turn_id
        self._cmds.put(("press", tid))

    def on_release(self) -> None:
        with self._lock:
            if self._closed or not self._key_down:
                return
            self._key_down = False
            tid = self.turn_id
        self._cmds.put(("release", tid))

    def interrupt_reply(self) -> threading.Thread | None:
        """Stop the voice queue immediately. Drain the old turn before publishing the next."""
        with self._lock:
            if self._key_down or self._state == LISTENING:
                raise RuntimeError("A recording is already in progress.")
            self._cancel.set()
            self.speaker.stop()
            self._idle()
            thread = self._thread
        self._flush()
        return thread

    def join(self, timeout: float = 5.0) -> None:
        """Wait until the worker is idle and the current turn's thread ended (tests, shutdown).
        Returns at once after close()."""
        if self._closed and not self._worker.is_alive():
            return
        end = time.monotonic() + timeout
        while self._cmds.unfinished_tasks and time.monotonic() < end:
            time.sleep(0.005)
        t = self._thread
        if t is not None:
            t.join(max(0.0, end - time.monotonic()))

    def close(self, timeout: float = 3.0) -> None:
        """Shutdown: stop the current turn, then a sentinel ends the worker after the commands
        already queued; join it. Idempotent; key events after close are ignored; a recording
        in progress is stopped."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._key_down = False
            self._partial_stop.set()
            self._cancel.set()
            listening = self._state == LISTENING
        if listening:
            try:
                self.recorder.stop()
            except Exception:  # noqa: BLE001
                log.exception("recorder stop failed on close")
            self._state = IDLE
        try:
            self.speaker.stop()
        except Exception:  # noqa: BLE001
            log.exception("speaker stop failed on close")
        self._cmds.put(("close",))
        w = self._worker
        if w is not threading.current_thread():
            w.join(timeout)
        t = self._thread
        if t is not None and t is not threading.current_thread():
            t.join(max(0.0, timeout))

    # session worker ------------------------------------------------------------------------
    def _work_loop(self) -> None:
        while True:
            try:
                cmd = self._cmds.get(timeout=_POLL_S)
            except queue.Empty:
                self._check_cap()
                continue
            if cmd[0] == "close":
                self._cmds.task_done()
                return
            try:
                kind = cmd[0]
                if kind == "press":
                    self._start_recording(cmd[1])
                elif kind == "release":
                    self._finish_recording(cmd[1])
                elif kind == "speaker":
                    self._speaker_event(cmd[1], cmd[2])
            except Exception:  # noqa: BLE001
                log.exception("session worker failed on %s", cmd)
            finally:
                self._cmds.task_done()
            self._check_cap()

    def _start_recording(self, tid: int) -> None:
        if tid != self.turn_id:
            return  # already superseded by a newer press
        try:
            self.recorder.start()
        except Exception as e:  # noqa: BLE001
            log.exception("microphone failed")
            with self._lock:
                self._post({"type": "error", "text": f"Microphone error: {e}"})
                self._idle()
            self._flush()
            return
        with self._lock:
            self._rec_started = time.monotonic()
            self._set_state(LISTENING)
        self._flush()
        self._start_partials(tid)

    # live transcript ---------------------------------------------------------------------------
    def _start_partials(self, tid: int) -> None:
        self._partial_stop.set()
        every = self.partial_every_s
        if not every or not hasattr(self.recorder, "snapshot"):
            return
        stop = self._partial_stop = threading.Event()
        threading.Thread(target=self._partials, args=(tid, stop, every), daemon=True,
                         name=f"partial-{tid}").start()

    def _partials(self, tid: int, stop: threading.Event, every: float) -> None:
        last = ""
        while not stop.wait(every):
            try:
                audio = np.asarray(self.recorder.snapshot(), dtype=np.float32).reshape(-1)
            except Exception:  # noqa: BLE001
                log.debug("snapshot failed", exc_info=True)
                return
            if audio.size < PARTIAL_MIN_S * self.sample_rate:
                continue
            if not self._stt_lock.acquire(blocking=False):
                continue
            try:
                if stop.is_set():
                    return
                text = self._respelled((self.transcriber.transcribe(audio, cancel=stop).text or "").strip())
            except Exception:  # noqa: BLE001 - the final transcription will say what failed
                log.debug("partial transcription failed", exc_info=True)
                return
            finally:
                self._stt_lock.release()
            with self._lock:
                if stop.is_set() or tid != self.turn_id or self._state != LISTENING:
                    return
                if text and text != last:
                    last = text
                    self._post({"type": "partial", "text": text})
            self._flush()

    def _check_cap(self) -> None:
        started = self._rec_started
        if started is not None and time.monotonic() - started >= self.max_record_s:
            log.info("recording capped at %.0f s", self.max_record_s)
            with self._lock:
                self._key_down = False  # the real key release is then ignored
            self._finish_recording(self.turn_id)

    def _finish_recording(self, tid: int) -> None:
        if tid != self.turn_id or self._rec_started is None:
            return
        self._rec_started = None
        self._partial_stop.set()  # no partial after the key is released
        released = time.monotonic()
        try:
            audio = np.asarray(self.recorder.stop(), dtype=np.float32).reshape(-1)
        except Exception as e:  # noqa: BLE001
            log.exception("microphone failed")
            with self._lock:
                self._post({"type": "error", "text": f"Microphone error: {e}"})
                self._idle()
            self._flush()
            return
        seconds = audio.size / self.sample_rate
        with self._lock:
            if tid != self.turn_id:
                return
            if seconds < MIN_AUDIO_S:
                log.info("empty_input (%.2f s of audio)", seconds)
                self._post({"type": "error", "text": NO_AUDIO_TEXT if seconds < 0.01
                            else SHORT_PRESS_TEXT})
                self._idle()
            else:
                self._set_state(THINKING)
                t = threading.Thread(target=self._turn, args=(tid, audio, self._cancel, released),
                                     daemon=True, name=f"turn-{tid}")
                self._thread = t
                t.start()
        self._flush()

    def _speaker_event(self, kind: str, tid: int) -> None:
        with self._lock:
            if tid == self.turn_id:
                if kind == "start" and self._state == THINKING:
                    self._set_state(SPEAKING)
                elif (kind == "idle" and self._answer_done
                      and self._state in (THINKING, SPEAKING)):
                    self._set_state(IDLE)
        self._flush()

    def _on_speaker(self, kind: str, tid: int) -> None:  # player thread (or hook, via stop)
        self._cmds.put(("speaker", kind, tid))

    # turn ------------------------------------------------------------------------------------
    def reset_conversation(self, full: bool = True) -> None:
        """Pause: forget the follow-up state (and, full, the player's stated session facts;
        craft levels stay in player_notes.json)."""
        conv = getattr(self.answerer, "conversation", None)
        if conv is not None:
            conv.reset(full=full)

    def _turn(self, tid: int, audio: np.ndarray, cancel: threading.Event,
              released: float | None = None) -> None:
        t0 = time.perf_counter()
        try:
            with self._stt_lock:  # waits for a partial decode still running (cancelled already)
                tr = self.transcriber.transcribe(audio, cancel=cancel)
        except Exception as e:  # noqa: BLE001
            log.exception("transcription failed")
            with self._lock:
                if self._current(tid):
                    self._post({"type": "error", "text": f"Speech recognition error: {e}"})
                    self._idle()
            self._flush()
            return
        stt_ms = round((time.perf_counter() - t0) * 1000)
        text = self._respelled((tr.text or "").strip())
        with self._lock:
            current = self._current(tid) and not cancel.is_set()
            if current and stop_speech(text):
                self._idle()  # the press already stopped playback
                current = False
            elif current and not text:
                peak = float(np.max(np.abs(audio))) if audio.size else 0.0
                log.info("empty_input (empty transcript, stt %d ms, %.1f s, peak=%.3f)", stt_ms,
                         audio.size / self.sample_rate, peak)
                self._post({"type": "error", "text": NOT_HEARD_TEXT})
                self._idle()
            elif current:
                log.info("turn %s question [%s] %r (stt %d ms)", tid, "en", text, stt_ms)
                self._post({"type": "question", "text": text, "lang": "en"})
        self._flush()
        if not current or not text:
            return

        if self._pass_started:
            gen = self.answerer.run(text, "en", cancel, turn_id=tid, started=released)
        else:
            gen = self.answerer.run(text, "en", cancel, turn_id=tid)
        stale_since: float | None = None
        try:
            for ev in gen:
                with self._lock:
                    stale = cancel.is_set() or not self._current(tid)
                    if not stale and not isinstance(ev, Done):
                        self._route(ev, tid)
                self._flush()
                if isinstance(ev, Done):
                    if stale:
                        log.info("turn %s done cancelled=True stt_ms=%d timings=%s",
                                 tid, stt_ms, ev.timings)
                    else:
                        log.info("turn %s done stt_ms=%d timings=%s", tid, stt_ms, ev.timings)
                    continue
                if stale:  # keep draining for Done's timings, but not forever
                    stale_since = stale_since or time.monotonic()
                    if time.monotonic() - stale_since > _STALE_DRAIN_S:
                        break
        except Exception as e:  # noqa: BLE001
            log.exception("answer stream failed")
            with self._lock:
                if self._current(tid):
                    self._post({"type": "error", "text": f"Answer error: {e}"})
            self._flush()
        finally:
            gen.close()
        with self._lock:
            if self._current(tid) and not cancel.is_set():
                self._answer_done = True
                if not self.speaker.busy():
                    self._set_state(IDLE)
        self._flush()

    def _route(self, ev, tid: int) -> None:
        """Caller holds self._lock."""
        if isinstance(ev, Say):
            self.speaker.enqueue(ev.text, ev.lang, tid)
        elif isinstance(ev, Detail):
            msg = {"type": "detail", "markdown": ev.markdown,
                   "sources": [{"title": s.title, "url": s.url, "rank": s.rank}
                               for s in ev.sources]}
            resolved = getattr(ev, "resolved_entity", None)
            if resolved:  # follow-up: what Eleven Companion understood "it" to be, e.g. "(Moat Carp)"
                msg["resolved_entity"] = resolved
            if ev.places:
                msg["places"] = ev.places
            self._post(msg)
        elif isinstance(ev, MapMarks):
            self._post(ev.message())

    def _respelled(self, text: str) -> str:
        if not text or self.respell is None:
            return text
        try:
            return self.respell(text)
        except Exception:  # noqa: BLE001 - the heard text is still a question
            log.exception("respell failed")
            return text

    # helpers (callers hold self._lock, except _flush) ----------------------------------------
    def _current(self, tid: int) -> bool:
        return tid == self.turn_id

    def _idle(self) -> None:
        self._answer_done = True
        self._set_state(IDLE)

    def _set_state(self, state: str) -> None:
        if state != self._state:
            self._state = state
            self._post({"type": "state", "state": state})

    def _post(self, msg: dict) -> None:
        self._outbox.append(msg)

    def _flush(self) -> None:
        """Publish queued UI messages in order, without holding the state lock."""
        with self._pub_lock:
            while True:
                try:
                    msg = self._outbox.popleft()
                except IndexError:
                    return
                try:
                    self.ui_publish(msg)
                except Exception:  # noqa: BLE001
                    log.exception("ui publish failed")
