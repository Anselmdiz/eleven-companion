"""Task 4e: the session passes the key-release time, publishes resolved_entity, resets the
conversation on Pause."""
import time

from jarvis.answer import Detail, Done, Say
from jarvis.conversation import ConversationState, TurnRecord
from test_session import FakeAnswerer, make_session, says
from test_tts_queue import wait_for


class StartedAnswerer(FakeAnswerer):
    def __init__(self, *scripts):
        super().__init__(*scripts)
        self.started = []
        self.conversation = ConversationState()

    def run(self, question, lang, cancel, turn_id=0, started=None):
        self.started.append(started)
        return super().run(question, lang, cancel, turn_id)


def test_release_time_passed_and_resolved_entity_published():
    def script(lang, cancel, tid):
        yield Detail("F-8", [], resolved_entity="Moat Carp")
        yield Say("F-8.", lang, tid)
        yield Done({})

    ans = StartedAnswerer(script)
    s, sp, *_rest, pub = make_session(answerer=ans)
    t_release = time.monotonic()
    s.on_press()
    s.on_release()
    assert wait_for(lambda: any(m.get("type") == "detail" for m in pub))
    d = [m for m in pub if m.get("type") == "detail"][0]
    assert d["resolved_entity"] == "Moat Carp"
    assert ans.started[0] is not None and ans.started[0] >= t_release - 0.01
    sp.close()


def test_old_style_answerer_still_works():
    ans = FakeAnswerer(says("a"))
    s, sp, *_rest, pub = make_session(answerer=ans)
    s.on_press()
    s.on_release()
    assert wait_for(lambda: ans.calls)
    sp.close()


def test_pause_resets_conversation():
    ans = StartedAnswerer(says("a"))
    ans.conversation.record(TurnRecord("q", "en", "wiki", "Moat Carp"))
    s, sp, *_rest = make_session(answerer=ans)
    s.reset_conversation()
    assert ans.conversation.last() is None
    sp.close()


def test_close_stops_worker_and_is_idempotent():
    ans = FakeAnswerer(says("one.", "two."))
    s, sp, *_rest = make_session(answerer=ans)
    s.on_press()
    s.on_release()
    assert wait_for(lambda: ans.calls)
    t = time.monotonic()
    s.close()
    assert time.monotonic() - t < 3.0
    assert not s._worker.is_alive()
    s.close()  # second call: no error, no hang
    sp.close()


def test_close_while_listening_stops_recorder_and_ignores_keys():
    from test_session import FakeRecorder

    class Rec(FakeRecorder):
        stopped = 0

        def stop(self):
            Rec.stopped += 1
            return super().stop()

    s, sp, *_rest = make_session(recorder=Rec(), answerer=FakeAnswerer(says("a")))
    s.on_press()
    assert wait_for(lambda: s.state == "LISTENING")
    s.close()
    assert Rec.stopped == 1
    t = time.monotonic()
    s.close()
    s.join(timeout=2)
    assert time.monotonic() - t < 0.1
    tid = s.turn_id
    s.on_press()
    s.on_release()
    assert s.turn_id == tid
    sp.close()
