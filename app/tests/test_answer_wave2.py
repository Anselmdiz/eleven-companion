"""Wave 2 wiring: answer modes, bazaars, official item facts, provenance, answer cache."""
import threading
import time

import pytest

from jarvis.answer import (Answerer, Detail, MapMarks, Say, level_cap_raise, spoken_limit)
from jarvis.cache import AnswerCache
from jarvis.config import Config
from jarvis.knowledge.clean import Chunk
from jarvis.knowledge.index import Passage, WikiIndex
from jarvis.router import Route
from jarvis.texts import say
from jarvis.tools.horizon_api import BazaarOffer
from test_answer_followup import (LLM, C, Prices, Router, details, fake_embed, ix, maps,  # noqa: F401
                                  run, says, user_msg)


class ModeRouter(Router):
    def __init__(self, mode, passages=None):
        super().__init__(passages)
        self.mode = mode

    def __call__(self, q, ix, **kw):
        r = super().__call__(q, ix, **kw)
        return Route(r.kind, None, r.passages, mode=self.mode)


class Horizon:
    def __init__(self, offers=(), facts=None, delay=0.0):
        self.offers, self.facts, self.delay = list(offers), facts, delay
        self.facts_calls = []

    def bazaar_offers(self, item, timeout=2.0):
        return list(self.offers)

    def item_facts(self, name, timeout=2.0):
        self.facts_calls.append(name)
        if self.delay:
            time.sleep(self.delay)
        return self.facts


def mk(ix, llm=None, router=None, **kw):
    kw.setdefault("map_lookup", maps)
    kw.setdefault("filler_after_s", None)
    return Answerer(ix, llm or LLM(), Config(), router=router or Router(), **kw)


SIX = "One. Two. Three. Four. Five. Six. Seven. Eight. Nine. Ten."


# ---- explain / lore -------------------------------------------------------------------------
def test_explain_spoken_max3_sentences_and_window_max8_bullets(ix):
    llm = LLM(SIX)
    a = mk(ix, llm=llm, router=ModeRouter("explain"), map_lookup=None)
    evs = run(a, "How do skillchains work?")
    assert says(evs) == ["One.", "Two.", "Three."]
    md = details(evs)[0].markdown
    assert md.count("\n- ") + md.startswith("- ") - md.count("](") == 8
    assert "Mode: explain" in user_msg(llm) and "what the player should DO" in user_msg(llm)
    assert "Mode:" not in llm.messages[-1][0]["content"].split("16.")[0]  # system stays static


def test_lore_mode_then_la_suite_tells_the_rest(ix):
    llm = LLM("Jeuno grew from a bridge. The duchy rose. The rest spoils the mission Z, ask if "
              "you want it. Four. Five.", "A. B. C. D. E. F. G.")
    a = mk(ix, llm=llm, router=ModeRouter("lore"), map_lookup=None)
    evs = run(a, "C'est quoi l'histoire de West Ronfaure ?", "fr")
    assert len(says(evs)) == 3 and "Mode: lore." in user_msg(llm)
    assert "The rest spoils the mission" in user_msg(llm)
    evs = run(a, "la suite", "fr")
    assert "Mode: lore, full story" in user_msg(llm)
    assert len(says(evs)) == 6


def test_spoken_limit_by_route_and_intent():
    assert spoken_limit("plain", "who drops Joyeuse?") == 3
    assert spoken_limit("plain", "what is the fastest way to level fishing?") == 5
    assert spoken_limit("explain", "how do I skill up fishing fastest") == 3
    assert spoken_limit("lore", "x") == 3 and spoken_limit("lore_full", "x") == 6


# ---- bazaars --------------------------------------------------------------------------------
def test_price_route_median_plus_bazaar(ix):
    h = Horizon([BazaarOffer(80, 3, "Port Jeuno", True), BazaarOffer(50, 1, "Selbina", False)])
    a = mk(ix, prices=Prices(median=100), horizon=h)
    evs = run(a, "What's the price of a Fly Lure?")
    assert "Fly Lure's median price is 100 gil." in says(evs)
    assert "Cheapest bazaar right now: 80 gil in Port Jeuno." in says(evs)
    md = details(evs)[0].markdown
    assert "AH median (PSXI): 100 gil" in md and "Cheapest bazaar (online seller): 80 gil" in md


def test_price_route_bazaar_only_without_psxi(ix):
    class Down(Prices):
        def available(self):
            return False
    h = Horizon([BazaarOffer(80, 3, "Port Jeuno", True)])
    a = mk(ix, prices=Down(), horizon=h)
    evs = run(a, "combien coûte une Fly Lure ?", "fr")
    assert says(evs) == ["Cheapest bazaar right now: 80 gil in Port Jeuno."]


def test_price_route_neither_source(ix):
    class Down(Prices):
        def available(self):
            return False
    a = mk(ix, prices=Down(), horizon=Horizon([]))
    assert says(run(a, "What's the price of a Fly Lure?")) == [say("prices_unavailable", "en")]


def test_price_sources_fetched_in_parallel(ix):
    class SlowPrices(Prices):
        def lookup(self, item, timeout):
            time.sleep(0.4)
            return super().lookup(item, timeout)

    class SlowH(Horizon):
        def bazaar_offers(self, item, timeout=2.0):
            time.sleep(0.4)
            return [BazaarOffer(80, 3, "Port Jeuno", True)]
    a = mk(ix, prices=SlowPrices(median=100), horizon=SlowH())
    t = time.monotonic()
    evs = run(a, "What's the price of a Fly Lure?")
    assert time.monotonic() - t < 0.75 and len(says(evs)) == 2


def test_stack_size_from_item_facts(ix):
    h = Horizon(facts={"id": 1, "stackable": 99, "desc": "x"})
    p = Prices(median=10)
    a = mk(ix, prices=p, horizon=h)
    evs = run(a, "how much do 2 stacks of Millioncorn cost")
    assert "That's 1,980 gil for 198." in says(evs)


# ---- official item facts --------------------------------------------------------------------
def test_item_facts_rank1_passage_and_conflict_warning(ix):
    h = Horizon(facts={"id": 4401, "name": "Bamboo Fish. Rod", "desc": "A freshwater fish.",
                       "rare": True, "stackable": 12, "ah": True})
    llm = LLM("Moat Carp is a fish.")
    page = [Passage(Chunk("Moat Carp", "https://x/Moat_Carp", "Statistics",
                          "Moat Carp - Statistics\ntags: \nstackable: 12", 1), 0.5, 0.9)]
    a = mk(ix, llm=llm, horizon=h, router=Router(passages=page), map_lookup=None)
    a.index = type("I", (), {"page_chunks": lambda self, t: page,
                              "match_title": lambda self, *a, **k: None,
                              "_title_hits": ix._title_hits})()
    a._prefetch_facts  # noqa: B018
    evs = run(a, "Tell me about Moat Carp")
    assert h.facts_calls == ["Moat Carp"]
    msg = user_msg(llm)
    assert "[official]" in msg and "HorizonXI item database" in msg
    assert msg.index("[official]") < msg.index("[Horizon wiki]")
    md = details(evs)[-1].markdown
    assert "⚠ Sources disagree" in md and "Rare" in md


def test_slow_official_api_does_not_delay_first_say(ix):
    def first_say(h):
        a = mk(ix, llm=LLM("Moat Carp is a fish."), horizon=h, map_lookup=None)
        t = time.monotonic()
        for ev in a.run("Tell me about Moat Carp", "en", threading.Event()):
            if isinstance(ev, Say):
                return time.monotonic() - t
    base = first_say(None)
    slow = first_say(Horizon(facts={"id": 1, "rare": True}, delay=2.0))
    assert slow - base < 0.05


def test_late_facts_conflict_posted_after(ix):
    page = [Passage(Chunk("Moat Carp", "https://x/Moat_Carp", "S", "tags: \nstackable: 12", 1),
                    0.5, 0.9)]
    h = Horizon(facts={"id": 1, "rare": True}, delay=0.3)
    a = mk(ix, llm=LLM("Moat Carp is a fish."), horizon=h, router=Router(passages=page),
           map_lookup=None)
    a.index = type("I", (), {"page_chunks": lambda self, t: page,
                              "match_title": lambda self, *a, **k: None,
                              "_title_hits": ix._title_hits})()
    evs = run(a, "Tell me about Moat Carp")
    ds = details(evs)
    assert len(ds) == 2 and "⚠" not in ds[0].markdown and "⚠ Sources disagree" in ds[1].markdown


# ---- provenance -----------------------------------------------------------------------------
def test_provenance_labels_in_detail(ix):
    ps = [Passage(C("Moat Carp", "Moat Carp is in West Ronfaure."), 0.5, 0.9),
          Passage(Chunk("Fishing (BG-Wiki)", "https://www.bg-wiki.com/ffxi/Fishing", "S",
                        "Fishing text", 2), 0.4, 0.8),
          Passage(Chunk("Reddit", "https://www.reddit.com/r/HorizonXI/x", "web", "tip", 1), 0.3, 0.7)]
    a = mk(ix, router=Router(passages=ps), map_lookup=None)
    md = details(run(a, "Where can I fish Moat Carp?"))[0].markdown
    assert "(Horizon)" in md and "(retail, may differ)" in md and "(Horizon forum)" in md


def test_rank2_only_keeps_base_game_tag(ix):
    ps = [Passage(Chunk("Skillchain (BG-Wiki)", "https://www.bg-wiki.com/ffxi/Skillchain", "S",
                        "Skillchain text", 2), 0.5, 0.9)]
    a = mk(ix, router=ModeRouter("explain", ps), map_lookup=None)
    assert say("base_game_tag", "en") + "." in says(run(a, "How do skillchains work?"))


def test_no_cap_raise_date_without_a_source(ix):
    assert level_cap_raise(ix) is None
    w = type("W", (), {"search": lambda self, q, k=8: [Passage(Chunk(
        "Level Cap", "https://x/cap", "S", "The level cap was raised to 80 in December 2010.", 1),
        0.5, 0.9)]})()
    assert level_cap_raise(w) == ("December 2010", "https://x/cap")


def test_era75_never_claims_a_date_it_has_no_source_for(ix):
    class R:
        title, url, snippet, rank = "FFXIAH", "https://ffxiah.com/x", "Posted 1 Nov 2007: lure ok", 2

    llm = LLM("It says lures are fine, 1 Nov 2007.")
    ps = [Passage(Chunk("Fishing (BG-Wiki)", "https://www.bg-wiki.com/ffxi/Fishing", "S",
                        "Fishing text", 2), 0.5, 0.9)]
    a = mk(ix, llm=llm, router=Router(passages=ps), web_search=lambda q, t: [R()], map_lookup=None)
    run(a, "Where can I fish Moat Carp?")
    assert says(run(a, "is that 75 era?")) == [say("web_offer", "en")]
    evs = run(a, "yes")
    assert "2010" not in user_msg(llm) and "level-cap raise date" in user_msg(llm)
    md = details(evs)[0].markdown
    assert "FFXIAH, 1 Nov 2007" in md and "(75 era)" not in md


# ---- answer cache ---------------------------------------------------------------------------
@pytest.fixture
def cache(tmp_path):
    c = AnswerCache(tmp_path / "c.db")
    yield c
    c.close()


def test_cache_hit_replays_at_once(ix, cache):
    llm = LLM("Moat Carp is in West Ronfaure.")
    a = mk(ix, llm=llm, cache=cache, wiki_updated=lambda: "r1")
    first = run(a, "Where can I fish Moat Carp?")
    n = len(llm.messages)
    again = run(a, "Where can I fish Moat Carp?")
    assert len(llm.messages) == n  # no LLM call
    assert says(again) == says(first)
    assert [type(e) for e in again if not isinstance(e, Say)][:-1] == \
        [type(e) for e in first if not isinstance(e, Say)][:-1]
    assert again[-1].timings.get("cache") == "hit"


def test_cache_not_used_for_followups_or_stated_facts(ix, cache):
    llm = LLM("Moat Carp is in West Ronfaure.")
    a = mk(ix, llm=llm, cache=cache, wiki_updated=lambda: "r1")
    run(a, "Where can I fish Moat Carp?")
    run(a, "is it rare?")  # follow-up: never stored
    assert cache.lookup("is it rare?", "en", "wiki", cacheable=True, wiki_updated="r1",
                        model="") is None
    run(a, "my fishing is 10.")
    n = len(llm.messages)
    run(a, "Where can I fish Moat Carp?")  # stated facts in the prompt: no replay
    assert len(llm.messages) == n + 1


def test_cache_not_stored_when_cancelled(ix, cache):
    class Slow(LLM):
        def stream(self, m, c):
            for x in ["Moat ", "Carp. ", "is ", "here. "]:
                time.sleep(0.1)
                if c.is_set():
                    return
                yield x
    a = mk(ix, llm=Slow(), cache=cache, wiki_updated=lambda: "r1")
    cancel = threading.Event()
    threading.Timer(0.25, cancel.set).start()
    list(a.run("Where can I fish Moat Carp?", "en", cancel))
    assert cache.lookup("Where can I fish Moat Carp?", "en", "wiki", cacheable=True,
                        wiki_updated="r1", model="") is None


def test_cache_disabled_without_wiki_stamp(ix, cache):
    llm = LLM("Moat Carp is in West Ronfaure.")
    a = mk(ix, llm=llm, cache=cache)
    run(a, "Where can I fish Moat Carp?")
    run(a, "Where can I fish Moat Carp?")
    assert len(llm.messages) == 2


def test_answer_length_short_keeps_exact_values(ix):
    llm = LLM("Moat Carp bites at dusk. Use a lure. It sits in cell F-8. Bring bait.")
    a = mk(ix, llm=llm, map_lookup=None)
    a.set_answer_length("short")
    assert a.answer_length == "short"
    assert says(run(a, "Tell me about Moat Carp")) == [
        "Moat Carp bites at dusk.", "Use a lure.", "It sits in cell F-8."]
    a.set_answer_length("normal")
    assert len(says(run(a, "Tell me about Moat Carp"))) == 3
    a.set_answer_length("short")
    llm.replies = ["One. Two. Three."]
    assert says(run(a, "Tell me about Moat Carp")) == ["One.", "Two."]


def test_preparing_text():
    assert say("preparing", "fr") == "Eleven Companion is getting ready…"


# ---- wave 2 fix round 1 ------------------------------------------------------------------
def _fake_index(ix, page):
    return type("I", (), {"page_chunks": lambda self, t: page,
                          "match_title": lambda self, *a, **k: None,
                          "_title_hits": ix._title_hits})()


def test_conflict_or_official_passage_never_cached(ix, cache):
    h = Horizon(facts={"id": 4401, "desc": "A fish.", "rare": True, "stackable": 12, "ah": True})
    page = [Passage(Chunk("Moat Carp", "https://x/Moat_Carp", "Statistics",
                          "Moat Carp - Statistics\ntags: \nstackable: 12", 1), 0.5, 0.9)]
    llm = LLM("Moat Carp is a fish.")
    a = mk(ix, llm=llm, horizon=h, router=Router(passages=page), map_lookup=None, cache=cache,
           wiki_updated=lambda: "r1")
    a.index = _fake_index(ix, page)
    run(a, "Tell me about Moat Carp")
    evs = run(a, "Tell me about Moat Carp")
    assert evs[-1].timings.get("cache") is None and len(llm.messages) == 2


def test_pinned_marks_never_cached(ix, cache):
    from jarvis.knowledge.extract import PinnedMarks
    pins = [1]

    def ml(q):
        return PinnedMarks("West Ronfaure", ["A-1", "F-8"], ("pin",), None) if pins else \
            MapMarks("West Ronfaure", ["F-8"])
    a = mk(ix, llm=LLM("Moat Carp is in West Ronfaure."), map_lookup=ml, cache=cache,
           wiki_updated=lambda: "r1")
    run(a, "Where can I fish Moat Carp?")
    pins.clear()
    evs = run(a, "Where can I fish Moat Carp?")
    assert evs[-1].timings.get("cache") is None
    assert [e.cells for e in evs if isinstance(e, MapMarks)] == [["F-8"]]


def test_lore_turns_not_cached_and_la_suite_works(ix, cache):
    qp = [Passage(Chunk("Quadav (FF Wiki)", "https://ff/Quadav", "History",
                        "The Quadav are beastmen.", 2), 0.5, 0.9)]
    llm = LLM("The Quadav are beastmen. They live in Beadeaux. Three.", "A. B. C. D. E. F.")
    a = mk(ix, llm=llm, router=ModeRouter("lore", qp), map_lookup=None, cache=cache,
           wiki_updated=lambda: "r1")
    run(a, "What's the lore of West Ronfaure?")
    b = mk(ix, llm=llm, router=ModeRouter("lore", qp), map_lookup=None, cache=cache,
           wiki_updated=lambda: "r1")
    assert run(b, "What's the lore of West Ronfaure?")[-1].timings.get("cache") is None
    evs = run(b, "tell me the rest")
    assert evs[-1].timings.get("mode") == "lore_full"


def test_cache_hit_restores_passages_for_era75(ix, cache):
    ps = [Passage(Chunk("Fishing (BG-Wiki)", "https://www.bg-wiki.com/ffxi/Fishing", "S",
                        "Fishing text", 2), 0.5, 0.9)]
    a = mk(ix, llm=LLM("Fish at dawn."), router=Router(passages=ps), map_lookup=None,
           cache=cache, wiki_updated=lambda: "r1")
    run(a, "When should I fish Moat Carp?")
    b = mk(ix, llm=LLM("x"), router=Router(passages=ps), map_lookup=None, cache=cache,
           wiki_updated=lambda: "r1")
    assert run(b, "When should I fish Moat Carp?")[-1].timings.get("cache") == "hit"
    assert b.conversation.turns()[-1].ranks == [2]
    assert says(run(b, "is that 75 era?")) == [say("era75_undated", "en")]


def test_cache_hit_claims_are_checked_and_recorded(tmp_path, cache):
    ix = WikiIndex(tmp_path / "w.db", fake_embed)
    ix.build([C("Insect Ball", "Insect Ball fishing cap 29 for bait.")])
    ip = [Passage(Chunk("Insect Ball", "https://x/Insect_Ball", "D",
                        "Insect Ball fishing cap 29. Some say cap 10.", 1), 0.5, 0.9)]
    a = mk(ix, llm=LLM("Insect Ball has a cap of 29."), router=Router(passages=ip),
           map_lookup=None, cache=cache, wiki_updated=lambda: "r1")
    run(a, "What is the Insect Ball cap?")
    b = mk(ix, llm=LLM("Insect Ball has a cap of 10."), router=Router(passages=ip),
           map_lookup=None, cache=cache, wiki_updated=lambda: "r1")
    run(b, "Insect Ball cap for fishing?")
    assert says(run(b, "What is the Insect Ball cap?")) == [
        "Insect Ball has a cap of 29.", "Correction: Insect Ball's cap is 29, not 10."]


def test_answer_length_is_in_the_cache_key(ix, cache):
    llm = LLM("One. Two. Three.")
    a = mk(ix, llm=llm, map_lookup=None, cache=cache, wiki_updated=lambda: "r1")
    run(a, "Tell me about Moat Carp")
    a.set_answer_length("short")
    assert says(run(a, "Tell me about Moat Carp")) == ["One.", "Two."]
    assert len(llm.messages) == 2


class _Char:
    def __init__(self, level=39):
        from jarvis.tools.character import CharacterInfo
        self.name, self.status = "Testaroo", "ok"
        self.info = CharacterInfo("Testaroo", "WHM", level, None, None, {"WHM": level})

    def peek(self):
        return self.info

    def prefetch(self):
        pass

    def get(self, timeout=2.0):
        return self.info


def test_character_loaded_but_unused_is_cacheable_by_fingerprint(ix, cache):
    llm = LLM("Moat Carp is in West Ronfaure.")
    a = mk(ix, llm=llm, map_lookup=None, cache=cache, wiki_updated=lambda: "r1",
           character=_Char(39))
    run(a, "Where can I fish Moat Carp?")
    assert run(a, "Where can I fish Moat Carp?")[-1].timings.get("cache") == "hit"
    a.character = _Char(40)  # another level: another key
    assert run(a, "Where can I fish Moat Carp?")[-1].timings.get("cache") is None
    assert len(llm.messages) == 2


def test_cap_raise_must_be_above_75():
    def w(text):
        return type("W", (), {"search": lambda self, q, k=8: [Passage(Chunk(
            "Level Cap", "https://x/cap", "S", text, 1), 0.5, 0.9)]})()
    assert level_cap_raise(w("The level cap was raised to 75 in March 2005.")) is None
    assert level_cap_raise(w("The level cap was raised to 60 in 2003.")) is None
    assert level_cap_raise(w("In December 2010 the level cap was raised to 80.")) == (
        "December 2010", "https://x/cap")


def test_check_item_uses_page_chunks_not_router_passages(ix):
    routed = [Passage(Chunk("Moat Carp", "https://x/Moat_Carp", "Fishing",
                            "Moat Carp - Fishing\ntags: Rare", 1), 0.5, 0.9)]
    page = [Passage(Chunk("Moat Carp", "https://x/Moat_Carp", "Statistics",
                          "Moat Carp - Statistics\ntags: \nstackable: 12", 1), 0.5, 0.9)]
    h = Horizon(facts={"id": 1, "rare": True})
    a = mk(ix, llm=LLM("Moat Carp is a fish."), horizon=h, router=Router(passages=routed),
           map_lookup=None)
    a.index = _fake_index(ix, page)
    md = details(run(a, "Tell me about Moat Carp"))[-1].markdown
    assert "⚠ Sources disagree" in md  # the page says not Rare; the routed chunk says Rare


def test_psxi_sentence_spoken_before_slow_bazaar(ix):
    class SlowH(Horizon):
        def bazaar_offers(self, item, timeout=2.0):
            time.sleep(0.5)
            return [BazaarOffer(80, 3, "Port Jeuno", True)]
    a = mk(ix, prices=Prices(median=100), horizon=SlowH())
    t = time.monotonic()
    got = []
    for ev in a.run("What's the price of a Fly Lure?", "en", threading.Event()):
        if isinstance(ev, Say):
            got.append((ev.text, time.monotonic() - t))
    assert got[0][0] == "Fly Lure's median price is 100 gil." and got[0][1] < 0.3
    assert got[1][0].startswith("Cheapest bazaar")


def test_detail_labels_follow_language_on_unlock_and_comparison():
    from jarvis.answer import Source, _detail_md
    md = _detail_md("x", [Source("Fishing (BG-Wiki)", "https://www.bg-wiki.com/f", 2)], "fr")
    assert "(retail, may differ)" in md


def test_wiki_pending_text():
    assert say("wiki_pending", "en").startswith("The wiki is still downloading")


def test_pin_event_is_silent(ix):
    from types import SimpleNamespace

    from jarvis.knowledge.extract import PinnedMarks
    pin = SimpleNamespace(cell="A-1", zone="West Ronfaure")
    ml = lambda q: PinnedMarks("West Ronfaure", ["A-1", "F-8"], (pin,), None)  # noqa: E731
    a = mk(ix, llm=LLM("Moat Carp is in West Ronfaure."), map_lookup=ml)
    said = [e.text for e in run(a, "Where can I fish Moat Carp?") if isinstance(e, Say)]
    assert said == ["Moat Carp is in West Ronfaure."]  # no "Map is ready", pin or not


def test_answer_length_long_and_full(ix):
    llm = LLM("One. Two. Three. Four. Five. Six. Seven.")
    a = mk(ix, llm=llm, map_lookup=None)
    a.set_answer_length("long")
    assert a.answer_length == "long"
    assert says(run(a, "Tell me about Moat Carp")) == ["One.", "Two.", "Three.", "Four.", "Five."]
    assert "up to 5 short sentences" in llm.messages[-1][1]["content"]
    a.set_answer_length("full")
    assert len(says(run(a, "Tell me about Moat Carp"))) == 7
    assert "no sentence limit" in llm.messages[-1][1]["content"]
    a.set_answer_length("bogus")
    assert a.answer_length == "normal"
