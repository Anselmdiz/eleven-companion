"""Answer cache (wiki route only) and pre-rendered fixed phrases."""
from __future__ import annotations

import time

import numpy as np

from jarvis import texts
from jarvis.answer import Detail, MapMarks, Say, Source
from jarvis.cache import AnswerCache
from jarvis.tts import Speaker

CTX = dict(wiki_updated="2026-12-01T00:00:00", model="qwen3:8b", schema_version=2, cacheable=True)
STORE = dict(CTX, completed=True)


def _events(turn=1):
    return [Say("Moat Carp is in Bastok.", "en", turn),
            Detail("**Moat Carp**: Bastok Markets.", [Source("Moat Carp", "https://x/y", 1)]),
            MapMarks("Bastok Markets", ["H-8"]),
            Say("Look near the gate.", "en", turn)]


def _replay(cache, q, lang="en", route="wiki", turn=7, **ctx):
    return cache.lookup(q, lang, route, turn_id=turn, **{**CTX, **ctx})


def test_map_targets_survive_cache_and_history():
    from jarvis.cache import _decode, _encode
    from jarvis.ui.history import HistoryStore
    marks = MapMarks("Sample", [], targets=("Sample Guard",))
    raw = _encode([Say("Map is ready.", "en", 1), marks])
    assert _decode(raw, 2)[1] == marks
    assert _decode('[["map", "Sample", ["C-8"]]]', 2)[0] == MapMarks("Sample", ["C-8"])
    saved = HistoryStore._clean({"map": marks.message()})
    assert saved["map"]["targets"] == ["Sample Guard"]


def test_cache_hit_replays_without_llm(tmp_path):
    cache = AnswerCache(tmp_path / "c.db")
    llm_calls = []

    def answer(q):  # stands in for the Answerer: hit -> replay, miss -> "LLM" + store
        hit = _replay(cache, q)
        if hit is not None:
            return hit
        llm_calls.append(q)
        evs = _events()
        cache.store(q, "en", "wiki", evs, **STORE)
        return evs

    first = answer("where can I fish moat carp")
    second = answer("Where can I fish, Moat Carp?")  # same normalised form
    assert len(llm_calls) == 1
    assert [type(e) for e in second] == [type(e) for e in first]
    assert second[0].text == first[0].text and second[0].turn_id == 7
    assert second[1].sources == first[1].sources
    assert second[2] == first[2]
    assert not any(e.__class__.__name__ == "Done" for e in second)
    assert _replay(cache, "where can I fish moat carp", lang="fr") is None  # lang is in the key


def test_cache_invalidated_on_wiki_update(tmp_path):
    cache = AnswerCache(tmp_path / "c.db")
    cache.store("q one", "en", "wiki", _events(), **STORE)
    assert _replay(cache, "q one") is not None
    assert _replay(cache, "q one", wiki_updated="2026-12-02T00:00:00") is None
    assert _replay(cache, "q one", schema_version=3) is None


def test_cache_invalidated_on_model_change(tmp_path):
    cache = AnswerCache(tmp_path / "c.db")
    cache.store("q one", "en", "wiki", _events(), **STORE)
    assert _replay(cache, "q one", model="qwen3:14b") is None
    assert _replay(cache, "q one") is not None


def test_ttl_and_clear(tmp_path):
    now = [1000.0]
    cache = AnswerCache(tmp_path / "c.db", clock=lambda: now[0])
    cache.store("q one", "en", "wiki", _events(), **STORE)
    now[0] += 6 * 86400
    assert _replay(cache, "q one") is not None
    now[0] += 2 * 86400
    assert _replay(cache, "q one") is None
    cache.store("q two", "en", "wiki", _events(), **STORE)
    cache.clear()
    assert _replay(cache, "q two") is None


def test_price_answers_never_cached(tmp_path):
    cache = AnswerCache(tmp_path / "c.db")
    for route in ("price", "web", "character", "conflict"):
        assert cache.store("how much is x", "en", route, _events(), **STORE) is False
        assert _replay(cache, "how much is x", route=route) is None
    # a "not found" wiki answer is not worth keeping either
    nf = [Say(texts.say("not_found", "en"), "en", 1)]
    assert cache.store("nothing here", "en", "wiki", nf, **STORE) is False


def test_not_cacheable_turns_are_skipped(tmp_path):
    cache = AnswerCache(tmp_path / "c.db")
    off = dict(STORE, cacheable=False)
    assert cache.store("q one", "en", "wiki", _events(), **off) is False
    assert _replay(cache, "q one") is None
    cache.store("q one", "en", "wiki", _events(), **STORE)
    assert _replay(cache, "q one", cacheable=False) is None  # lookup also refuses
    assert _replay(cache, "q one") is not None


def test_incomplete_turn_not_stored(tmp_path):
    cache = AnswerCache(tmp_path / "c.db")
    assert cache.store("q one", "en", "wiki", _events(), **dict(STORE, completed=False)) is False
    assert _replay(cache, "q one") is None


def test_robustness(tmp_path):
    assert AnswerCache(tmp_path / "x.db").store(
        "q", "en", "wiki", _events(), **dict(STORE, wiki_updated="")) is False
    bad = tmp_path / "bad.db"
    bad.write_bytes(b"this is not sqlite" * 100)
    cache = AnswerCache(bad)
    assert (tmp_path / "bad.db.corrupt").exists()
    assert cache.store("q", "en", "wiki", _events(), **STORE) is True
    cache.close()
    assert _replay(cache, "q") is None
    assert cache.store("q", "en", "wiki", _events(), **STORE) is False


class _Synth:
    def __init__(self):
        self.calls = []

    def __call__(self, text, lang, ls):
        self.calls.append((text, lang, ls))
        return np.zeros(100, dtype=np.float32), 1000


class _Sink:
    def open(self, sr): pass
    def write(self, b): pass
    def abort(self): pass
    def drain(self): pass


def test_fixed_phrases_prerendered():
    synth = _Synth()
    sp = Speaker("a", synth=synth, sink=_Sink())
    sp.prerender(wait=True)
    for key in ("checking_web", "map_ready", "not_found"):
        for lang in ("en",):
            assert sp.prerendered(texts.say(key, lang), lang) is not None
    assert not any("{" in t for t, _, _ in synth.calls)  # templates are not fixed phrases
    n = len(synth.calls)
    sp.enqueue(texts.say("not_found", "en"), "en", 0)
    t0 = time.time()
    while sp.busy() and time.time() - t0 < 3:
        time.sleep(0.01)
    assert len(synth.calls) == n  # played from memory, no synthesis
    sp.set_length_scale(1.3)  # speed change: re-rendered
    sp.prerender(wait=True)
    assert len(synth.calls) > n and synth.calls[-1][2] == 1.3
    sp.close()


def test_real_speech_preempts_prerender():
    import threading
    first_started, release = threading.Event(), threading.Event()
    calls, lock = [], threading.Lock()

    def synth(text, lang, ls):
        with lock:
            calls.append(text)
            n = len(calls)
        if n == 1:
            first_started.set()
            assert release.wait(5)
        return np.zeros(10, dtype=np.float32), 1000

    sp = Speaker("a", synth=synth, sink=_Sink())
    sp.prerender()
    assert first_started.wait(5)
    sp.enqueue("Hello real", "en", 0)  # pending is counted at once
    release.set()
    t0 = time.time()
    while sp.busy() and time.time() - t0 < 5:
        time.sleep(0.005)
    sp._fixed_t.join(5)
    assert calls[1] == "Hello real"
    assert len(calls) > 2
    sp.prerender(wait=True)  # restart: still a single prerender thread at a time
    assert sum(t.name == "tts-prerender" for t in threading.enumerate()) == 0
    sp.close()


def test_a_new_system_prompt_makes_old_answers_unreachable(monkeypatch):
    from jarvis import cache as c, prompts
    k1 = c.AnswerCache.key("q", "fr", "w", "m", 1)
    monkeypatch.setattr(prompts, "SYSTEM_PROMPT", prompts.SYSTEM_PROMPT + " changed")
    assert c.AnswerCache.key("q", "fr", "w", "m", 1) != k1
