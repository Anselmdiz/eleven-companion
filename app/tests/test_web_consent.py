"""No web search without the player's yes (decided 2026-12-21): offer, then a yes within 30 s."""
import pytest
from test_answer_followup import LLM, Router, ix, mk, run, says  # noqa: F401

from jarvis.answer import Done
from jarvis.conversation import ConversationState, Pending, yes_no
from jarvis.texts import say


class Web:
    def __init__(self):
        self.qs = []

    def __call__(self, q, timeout):
        self.qs.append(q)

        class R:
            title, url, snippet, rank = "Guide", "https://horizonxi.com/g", "Ask the guild master.", 1
        return [R()]


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def _a(ix, web, clock=None):
    conv = ConversationState(clock=clock) if clock else None
    return mk(ix, llm=LLM("Ask the guild master."), router=Router(passages=[], kind="web"),
              web_search=web, conversation=conv)


def _done(evs):
    return next(e for e in evs if isinstance(e, Done)).timings


def test_low_relevance_offers_web_and_does_not_search(ix):
    web = Web()
    evs = run(_a(ix, web), "how do I unlock the secret thing?", "fr")
    assert web.qs == [] and says(evs) == [say("web_offer", "fr")]
    assert _done(evs)["pending"] == "yes_no"


def test_yes_within_30s_searches_the_original_question(ix):
    web, clock = Web(), Clock()
    a = _a(ix, web, clock)
    run(a, "how do I unlock the secret thing?")
    clock.t += 20
    evs = run(a, "yes")
    assert web.qs == ["how do I unlock the secret thing?"]
    assert "guild master" in " ".join(says(evs)) and _done(evs)["route_kind"] == "web"


def test_yes_after_31s_is_a_normal_question(ix):
    web, clock = Web(), Clock()
    a = _a(ix, web, clock)
    run(a, "how do I unlock the secret thing?")
    clock.t += 31
    run(a, "oui", "fr")
    assert web.qs == []


def test_no_declines_and_another_question_drops_the_offer(ix):
    web = Web()
    a = _a(ix, web)
    run(a, "how do I unlock the secret thing?", "fr")
    evs = run(a, "non merci", "fr")
    assert says(evs) == [say("web_declined", "fr")] and web.qs == []
    run(a, "how do I unlock the secret thing?", "fr")
    run(a, "how do I unlock another thing?", "fr")  # a new question: offered again, not searched
    run(a, "where is that other thing", "fr")
    assert web.qs == []


def test_general_followup_asks_first(ix):
    web = Web()
    a = mk(ix, llm=LLM("It is there."), web_search=web)
    run(a, "Where can I fish Moat Carp?")
    evs = run(a, "what does the general wiki say?")
    assert web.qs == [] and _done(evs).get("pending") == "yes_no"
    run(a, "yes")
    assert web.qs == ["Moat Carp FFXI wiki"]


def test_pending_expires_after_30s():
    clock = Clock()
    st = ConversationState(clock=clock)
    st.ask(Pending("web", "q"))
    assert st.pending().query == "q"
    clock.t += 30.5
    assert st.pending() is None


@pytest.mark.parametrize("text,want", [
    ("oui", True), ("Oui.", True), ("vas-y", True), ("ok", True), ("yes please", True),
    ("ouais vas-y", True), ("d'accord", True), ("go ahead", True),
    ("non", False), ("non merci", False), ("no", False), ("laisse tomber", False), ("nope", False),
    ("oui mais où est la Moat Carp", None), ("where is the Moat Carp", None), ("", None),
])
def test_yes_no_parsing(text, want):
    assert yes_no(text) is want


def test_late_yes_says_the_offer_expired_and_never_offers_web_for_it(ix):
    web, clock = Web(), Clock()
    a = _a(ix, web, clock)
    run(a, "how do I unlock the secret thing?", "fr")
    clock.t += 31
    evs = run(a, "oui", "fr")
    assert says(evs) == [say("pending_expired", "fr")] and "pending" not in _done(evs)
    evs = run(a, "oui", "fr")
    assert web.qs == [] and says(evs) == [say("pending_expired", "fr")]


@pytest.mark.parametrize("text", ["merci", "thanks", "merci merci", "thank you"])
def test_thanks_alone_is_neither_yes_nor_no(text):
    assert yes_no(text) is None
