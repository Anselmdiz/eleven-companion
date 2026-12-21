import threading
import time

import httpx
import pytest

from jarvis.answer import (Answerer, Detail, Done, MapMarks, Say, Source)
from jarvis.config import Config
from jarvis.knowledge.clean import Chunk
from jarvis.knowledge.index import Passage
from jarvis.llm import LLM, split_sentences
from jarvis.prompts import build_messages
from jarvis.router import Route
from jarvis.texts import say


def P(title="Moat Carp", text="Moat Carp is fished in Bastok Markets.", rank=1, score=0.05):
    return Passage(Chunk(title, f"https://x/{title.replace(' ', '_')}", "Fishing", text, rank), score)


class FakeLLM:
    def __init__(self, tokens, delay=0.0, before=None, after_each=None):
        self.tokens, self.delay, self.before, self.after_each = tokens, delay, before, after_each
        self.calls = 0
        self.yielded = 0

    def stream(self, messages, cancel):
        self.calls += 1
        self.messages = messages
        if self.before:
            self.before(cancel)
        for t in self.tokens:
            if cancel.is_set():
                return
            if self.delay:
                time.sleep(self.delay)
            if cancel.is_set():
                return
            self.yielded += 1
            yield t
            if self.after_each:
                self.after_each(t, cancel)

    def ping(self):
        return True


def fixed_router(kind, passages, item=None):
    return lambda q, ix: Route(kind, item, passages)


def mk(llm, kind="wiki", passages=None, **kw):
    passages = [P()] if passages is None else passages
    return Answerer(index=None, llm=llm, config=Config(),
                    router=fixed_router(kind, passages, kw.pop("item", None)), **kw)


def run(a, q="where do I fish moat carp", lang="en", cancel=None):
    return list(a.run(q, lang, cancel or threading.Event()))


def says(evs):
    return [e.text for e in evs if isinstance(e, Say)]


# ---- sentence splitting ----------------------------------------------------
def test_split_sentences_keeps_grid_refs():
    out = list(split_sentences(iter(["Go to F", "-8. Th", "en fish."])))
    assert out == ["Go to F-8.", "Then fish."]


def test_split_sentences_no_split_eg_and_numbers():
    toks = ["Use bait, e.g. a lure. It costs 1.5 ", "gil! Really?"]
    assert list(split_sentences(iter(toks))) == ["Use bait, e.g. a lure.", "It costs 1.5 gil!", "Really?"]


# ---- answer orchestration --------------------------------------------------
def test_wiki_answer_streams_sentences_and_detail():
    a = mk(FakeLLM(["Fish it at F-8. ", "Use a lure."]))
    evs = run(a)
    assert says(evs) == ["Fish it at F-8.", "Use a lure."]
    d = [e for e in evs if isinstance(e, Detail)][0]
    assert "Fish it at F-8." in d.markdown
    assert d.sources == [Source("Moat Carp", "https://x/Moat_Carp", 1)]
    done = evs[-1]
    assert isinstance(done, Done)
    assert set(done.timings) >= {"route", "retrieve", "llm_first_token", "first_say", "total"}


def test_spoken_answer_capped_at_three_sentences():
    a = mk(FakeLLM(["One. ", "Two. ", "Three. ", "Four. ", "Five."]))
    evs = run(a, "tell me about moat carp")  # "where do I ..." is practical: up to 5 (4e)
    assert says(evs) == ["One.", "Two.", "Three."]
    assert "Five." in [e for e in evs if isinstance(e, Detail)][0].markdown


def test_no_answer_maps_to_not_found_phrase():
    a = mk(FakeLLM(["NO_", "ANSWER"]))
    evs = run(a, lang="fr")
    assert says(evs)[0] == say("not_found", "fr")
    assert len(says(evs)) == 1


def test_web_route_stays_quiet_until_result():
    calls = []

    def web(q, timeout):
        calls.append((q, timeout))
        return []

    a = mk(FakeLLM(["x"]), kind="web", passages=[], web_search=web)
    offer = list(a.run("where is the forum guide", "fr", threading.Event()))  # asks first
    assert calls == [] and offer[0].text == say("web_offer", "fr")
    events = list(a.run("yes", "en", threading.Event()))
    assert calls == [("where is the forum guide", 8)]
    assert says(events) == [say("not_found", "en")]


def test_web_results_become_passages():
    class R:
        def __init__(s, title, url, snippet, rank):
            s.title, s.url, s.snippet, s.rank = title, url, snippet, rank

    llm = FakeLLM(["Ask the guild."])
    a = mk(llm, kind="web", passages=[],
           web_search=lambda q, t: [R("Guide", "https://horizonxi.com/g", "Ask the guild master.", 1)])
    assert says(run(a)) == [say("web_offer", "en")]
    evs = run(a, q="yes")
    assert says(evs) == ["Ask the guild."]
    assert "Ask the guild master." in llm.messages[-1]["content"]
    assert [e for e in evs if isinstance(e, Detail)][0].sources == [Source("Guide", "https://horizonxi.com/g", 1)]


def test_web_unavailable():
    a = mk(FakeLLM(["x"]), kind="web", passages=[], web_search=None)
    assert says(run(a)) == [say("web_unavailable", "en")]


def test_hard_cap():
    now = [0.0]
    clock = lambda: now[0]

    def fake_sleep(s):
        now[0] += s

    def slow(cancel):  # "sleeps 16 s" but wakes up when the turn is stopped
        cancel.wait(2)  # real wait bounded; the cap cancels at fake 15 s

    llm = FakeLLM(["Too late."], before=slow)
    a = mk(llm, clock=clock, sleep=fake_sleep)
    t0 = time.monotonic()
    got = []
    for e in a.run("q", "en", threading.Event()):
        got.append((now[0], e))
    sayings = [(t, e.text) for t, e in got if isinstance(e, Say)]
    # 4e: the spoken acknowledgement may come first (fake time can outrun the worker that
    # arms it), then the cap phrase, and nothing after it
    sayings = [x for x in sayings if x[1] != say("filler_wiki", "en")]
    assert sayings[0][1] == say("too_slow", "en")
    assert sayings[0][0] <= 15.2
    assert len(sayings) == 1  # nothing after the cap
    assert time.monotonic() - t0 < 1.5


def test_rank2_only_adds_tag():
    a = mk(FakeLLM(["Fish it at F-8."]), passages=[P(rank=2), P("Lure", "x", rank=2)])
    out = " ".join(says(run(a)))
    assert "base game info, may differ on Horizon" in out


def test_rank1_present_no_tag():
    a = mk(FakeLLM(["Fish it at F-8."]), passages=[P(rank=2), P("Lure", "x", rank=1)])
    assert "base game info" not in " ".join(says(run(a)))


def test_cancel_stops_stream():
    cancel = threading.Event()
    a = mk(FakeLLM(["First. ", "Second. ", "Third. ", "Fourth."], delay=0.05))
    got = []
    llm = a.llm
    for e in a.run("q", "en", cancel):
        got.append(e)
        if isinstance(e, Say):
            cancel.set()
    assert says(got) == ["First."]
    time.sleep(0.3)  # let the worker notice
    assert llm.yielded < 4  # the producer itself stopped, not only the consumer filter


def test_map_event_is_silent():
    marks = MapMarks("Bastok Markets", ["F-8"])
    a = mk(FakeLLM(["Fish it at F-8."]), map_lookup=lambda q: marks)
    evs = run(a, lang="fr")
    assert says(evs) == ["Fish it at F-8."]
    assert marks in evs


def test_ignore_stale_map_when_spoken_coordinates_disagree():
    a = mk(FakeLLM(["Fish it at F-8. Map is ready."]), map_lookup=lambda q: MapMarks("Bastok Markets", ["G-9"]))
    evs = run(a)
    assert says(evs) == ["Fish it at F-8."]
    assert not any(isinstance(ev, MapMarks) for ev in evs)


def test_price_route():
    class Info:
        item, median, stack_median, last_sale_iso, url = "Moat Carp", 1200, 14000, None, "https://psxi/x"

    class Prices:
        def available(self):
            return True

        def lookup(self, item, timeout):
            assert timeout == 3
            return Info()

    llm = FakeLLM(["x"])
    a = mk(llm, kind="price", passages=[], item="Moat Carp", prices=Prices())
    s = says(run(a))
    assert len(s) == 1 and "Moat Carp" in s[0] and "1,200" in s[0] and "14,000" in s[0]
    assert llm.calls == 0


def test_prices_unavailable_fr():
    a = mk(FakeLLM(["x"]), kind="price", passages=[], item="Moat Carp", prices=None)
    assert says(run(a, lang="fr")) == [say("prices_unavailable", "fr")]


def test_ollama_down_spoken():
    class Down:
        def stream(self, messages, cancel):
            raise httpx.ConnectError("refused")
            yield  # pragma: no cover

    assert says(run(mk(Down()))) == [say("ollama_down", "en")]


def test_turn_id_propagates():
    a = mk(FakeLLM(["Hi."]))
    evs = list(a.run("q", "en", threading.Event(), turn_id=7))
    assert all(e.turn_id == 7 for e in evs if isinstance(e, Say))


# ---- prompts ----------------------------------------------------------------
def test_build_messages_rules_and_sources():
    m = build_messages("où pêcher la Moat Carp", "fr", [P(rank=2)], extra="note")
    sys, user = m[0]["content"], m[-1]["content"]
    assert m[0]["role"] == "system" and m[-1]["role"] == "user"
    for needle in ("NO_ANSWER", "English", "1 to 3", "3 or 4", "clarifying"):
        assert needle in sys
    # the base-game tag is added by the code (Task 4b), never by the model
    assert "base game info, may differ on Horizon" not in sys
    assert "Reply language: English" in user and "rank 2" in user and "Moat Carp is fished" in user and "note" in user


# ---- LLM client ---------------------------------------------------------------
def _ollama_transport(lines, seen):
    def handler(req):
        if req.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen3:8b"}]})
        seen.append(req)
        body = "".join(l + "\n" for l in lines)
        return httpx.Response(200, content=body.encode())
    return httpx.MockTransport(handler)


def test_llm_stream_payload_and_tokens():
    import json
    lines = [json.dumps({"message": {"content": c}, "done": False}) for c in ("Hel", "lo.")]
    lines.append(json.dumps({"message": {"content": ""}, "done": True}))
    seen = []
    llm = LLM("http://ollama", "qwen3:8b", transport=_ollama_transport(lines, seen))
    assert "".join(llm.stream([{"role": "user", "content": "hi"}], threading.Event())) == "Hello."
    payload = json.loads(seen[0].content)
    assert payload["stream"] is True and payload["keep_alive"] == "30m"
    assert payload["think"] is False
    assert payload["options"] == {"temperature": 0.2, "num_ctx": 4096}
    assert llm.ping() is True


def test_gemma_voice_skips_thinking():
    assert LLM("http://ollama", "gemma4:12b")._payload([])["think"] is False
    assert "think" not in LLM("http://ollama", "other:7b")._payload([])


def test_llm_stream_stops_on_cancel():
    import json
    lines = [json.dumps({"message": {"content": f"t{i} "}, "done": False}) for i in range(50)]
    llm = LLM("http://ollama", "qwen3:8b", transport=_ollama_transport(lines, []))
    cancel = threading.Event()
    got = []
    for t in llm.stream([], cancel):
        got.append(t)
        cancel.set()
    assert got == ["t0 "]


def test_llm_ping_down():
    def handler(req):
        raise httpx.ConnectError("refused")
    assert LLM("http://ollama", "qwen3:8b", transport=httpx.MockTransport(handler)).ping() is False


# ---- fix round 1 ------------------------------------------------------------------
def test_answerer_with_real_index(tmp_path):
    from jarvis.knowledge.index import WikiIndex
    from tests.test_router import fake_embed, C
    ix = WikiIndex(tmp_path / "w.db", fake_embed)  # built on this thread, searched on the worker
    ix.build([
        C("Moat Carp", "Moat Carp can be fished in Bastok Markets with a lure at the moat.", section="Fishing"),
        C("Crayfish", "Crayfish is caught with sinking minnow in Sarutabaruta.", section="Fishing"),
        C("Bastok Markets", "A zone of Bastok with many merchants."),
    ])
    a = Answerer(index=ix, llm=FakeLLM(["Fish it in Bastok Markets."]), config=Config())
    evs = run(a, "where do I fish moat carp")
    assert says(evs) == ["Fish it in Bastok Markets."]
    assert evs[-1].timings["route_kind"] == "wiki"


def test_hard_cap_after_answer_stall():
    now = [0.0]
    said = threading.Event()

    def fake_sleep(s):
        said.wait(2)  # fake time only runs once the first sentence is out
        now[0] += s

    def stall(tok, cancel):  # one sentence, then Ollama hangs
        said.set()
        cancel.wait(5)

    a = mk(FakeLLM(["First. ", "never"], after_each=stall), clock=lambda: now[0], sleep=fake_sleep)
    t0 = time.monotonic()
    evs = run(a)
    assert time.monotonic() - t0 < 1.5
    assert now[0] <= 15.3
    assert says(evs) == ["First."]


def test_cap_truncation_drops_fragment():
    now = [0.0]

    def jump(tok, cancel):
        now[0] = 16.0  # the cap passes while the model is mid-sentence

    a = mk(FakeLLM(["The NPC", " is at", " the gate"], after_each=jump), clock=lambda: now[0])
    s = says(run(a))
    assert s == [say("too_slow", "en")]


def test_generator_close_stops_worker():
    llm = FakeLLM([f"S{i}. " for i in range(20)], delay=0.05)
    gen = mk(llm).run("q", "en", threading.Event())
    for e in gen:
        if isinstance(e, Say):
            break
    gen.close()
    time.sleep(0.4)
    assert llm.yielded <= 3


def test_no_answer_after_sentence_is_dropped():
    s = says(run(mk(FakeLLM(["Fish at F-8. ", "NO_ANSWER"]))))
    assert s == ["Fish at F-8."]


def test_web_latency_measures_the_actual_reply():
    a = mk(FakeLLM(["x"]), kind="web", passages=[],
           web_search=lambda q, t: time.sleep(0.3) or [])
    assert says(run(a)) == [say("web_offer", "en")]
    evs = run(a, q="yes")
    assert evs[-1].timings["first_say"] >= 250


@pytest.mark.parametrize("exc", [httpx.ConnectTimeout("t"), httpx.ConnectError("c")])
def test_connect_errors_say_ollama_down(exc):
    class Down:
        def stream(self, messages, cancel):
            raise exc
            yield  # pragma: no cover

    assert says(run(mk(Down()))) == [say("ollama_down", "en")]


def test_model_missing_404_says_ollama_down():
    def handler(req):
        return httpx.Response(404, json={"error": "model 'qwen3:8b' not found"})
    llm = LLM("http://ollama", "qwen3:8b", transport=httpx.MockTransport(handler))
    assert says(run(mk(llm))) == [say("ollama_down", "en")]


def test_llm_keep_alive_configurable():
    import json
    lines = [json.dumps({"message": {"content": "Hi."}, "done": True})]
    seen = []
    llm = LLM("http://ollama", "qwen3:8b", transport=_ollama_transport(lines, seen), keep_alive=-1)
    "".join(llm.stream([{"role": "user", "content": "hi"}], threading.Event()))
    assert json.loads(seen[0].content)["keep_alive"] == -1
    llm.keep_alive = "5m"
    "".join(llm.stream([{"role": "user", "content": "hi"}], threading.Event()))
    assert json.loads(seen[-1].content)["keep_alive"] == "5m"
