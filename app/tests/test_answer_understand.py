"""Tier 1 inside Answerer: a misphrased question still gets the computed answer."""
import pytest
from test_answer_followup import C, LLM, Router, fake_embed, mk, run, says
from test_graph_facts import g  # noqa: F401

from jarvis.answer import Done, MapMarks
from jarvis.knowledge.index import WikiIndex


@pytest.fixture(scope="module")
def ix(tmp_path_factory):
    w = WikiIndex(tmp_path_factory.mktemp("ixu") / "w.db", fake_embed)
    w.build([C("Moat Carp", "Moat Carp can be fished in many zones.", section="Fishing"),
             C("Skillchain", "A skillchain links two weapon skills.", section="Mechanics"),
             C("West Ronfaure", "A zone outside San d'Oria.")])
    return w


class TLLM(LLM):
    """Streams like LLM; chat_json returns `out` (a dict, None, or raises an exception)."""

    def __init__(self, out, *replies):
        super().__init__(*replies)
        self.out, self.json_calls = out, []

    def chat_json(self, messages, schema, timeout_s=2.5, num_predict=120):
        self.json_calls.append(messages)
        if isinstance(self.out, Exception):
            raise self.out
        return self.out


def U(intent, names=(), **kw):
    return {"intent": intent, "self_topic": kw.get("topic"), "names": list(names),
            "zone_from": None, "zone_to": None, "search": kw.get("search", ""), "followup": False}


def _a(ix, g, llm, router=None):
    a = mk(ix, llm=llm, router=router or Router(), map_lookup=lambda q: None)
    a.graph = g
    return a


def _done(evs):
    return next(e for e in evs if isinstance(e, Done)).timings


def test_misphrased_fish_question_answers_from_graph_without_stream(ix, g):
    llm = TLLM(U("fish_where", ["Moat Carp"]))
    evs = run(_a(ix, g, llm), "c'est où qu'on choppe la mote carp", "fr")
    tm = _done(evs)
    assert tm["route_kind"] == "graph" and tm["tier"] == 1 and llm.messages == []
    assert any(isinstance(e, MapMarks) and e.zone == "West Ronfaure" for e in evs)
    assert len(llm.json_calls) == 1


def test_self_intent_reads_the_sheet_only_with_a_player_word(ix, g):
    llm = TLLM(U("self", topic="level"))
    tm = _done(run(_a(ix, g, llm), "dis voir à combien je suis monté", "fr"))
    assert tm["route_kind"] == "self"
    llm2 = TLLM(U("self", topic="level"))
    tm2 = _done(run(_a(ix, g, llm2), "et Kaede elle est à combien", "fr"))
    assert tm2["route_kind"] != "self"


@pytest.mark.parametrize("out", [None, RuntimeError("ollama down")])
def test_failed_translation_keeps_the_wiki_path_and_reuses_the_route(ix, g, out):
    router = Router()
    llm = TLLM(out)
    evs = run(_a(ix, g, llm, router), "tell me something about skillchains please")
    assert _done(evs)["route_kind"] == "wiki" and len(router.qs) == 1 and says(evs)


def test_wiki_intent_with_web_route_retries_with_the_search(ix, g):
    class R(Router):
        def __call__(self, q, ix, **kw):
            self.qs.append(q)
            return super().__call__(q, ix, **kw) if len(self.qs) > 1 else \
                __import__("jarvis.router", fromlist=["Route"]).Route("web", None, [])
    router = R()
    llm = TLLM(U("explain", search="skillchain how it works"))
    evs = run(_a(ix, g, llm, router), "comment ça marche les enchaînements d'armes", "fr")
    assert router.qs[1].endswith("(skillchain how it works)") and _done(evs)["route_kind"] == "wiki"


def test_rule_hit_skips_translation(ix, g):
    llm = TLLM(U("self", topic="level"))
    run(_a(ix, g, llm), "quel est mon niveau", "fr")
    assert llm.json_calls == []


def test_chat_gets_a_short_fixed_reply(ix, g):
    llm = TLLM(U("chat"))
    evs = run(_a(ix, g, llm), "merci beaucoup Jarvis", "fr")
    assert says(evs) == ["You're welcome."] and llm.messages == []


def test_fake_llm_without_chat_json_changes_nothing(ix, g):
    router = Router()
    evs = run(_a(ix, g, LLM(), router), "tell me something about skillchains please")
    tm = _done(evs)
    assert tm["route_kind"] == "wiki" and "tier" not in tm and len(router.qs) == 1


def test_setting_off_skips_translation(ix, g):
    llm = TLLM(U("fish_where", ["Moat Carp"]))
    a = _a(ix, g, llm)
    a.set_ai_understanding(False)
    run(a, "c'est où qu'on choppe la mote carp", "fr")
    assert llm.json_calls == []


def test_a_turn_never_ends_silent(ix, g):
    from jarvis.answer import Say
    llm = TLLM(None, "")  # the model streams nothing
    evs = run(_a(ix, g, llm), "Moat Carp fishing", "fr")
    says_ = [e.text for e in evs if isinstance(e, Say)]
    assert says_ and all(s.strip() for s in says_)
