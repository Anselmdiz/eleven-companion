"""Tier 2: a bounded tool loop for questions that chain several facts."""
import threading

import pytest
from test_answer_followup import LLM, Router, fake_embed, C, mk, run, says, details
from test_graph_facts import g  # noqa: F401

from jarvis import agent
from jarvis.agent_tools import ToolBox, ToolResult
from jarvis.answer import Done
from jarvis.graph_answers import Player
from jarvis.knowledge.index import WikiIndex
from jarvis.llm import ToolsUnsupported


def call(name, **args):
    return {"function": {"name": name, "arguments": args}}


class ToolLLM(LLM):
    """chat_tools replays `script` (a list of assistant messages); records what it was sent."""

    def __init__(self, script, json_out=None):
        super().__init__()
        self.script, self.sent, self.json_out = list(script), [], json_out

    def chat_tools(self, messages, tools, timeout_s=15.0):
        self.sent.append(([dict(m) for m in messages], tools))
        step = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        if isinstance(step, Exception):
            raise step
        return step

    def chat_json(self, messages, schema, timeout_s=2.5, num_predict=120):
        return self.json_out


class Box:
    def __init__(self):
        self.calls = []

    def run(self, name, args):
        self.calls.append((name, args))
        return ToolResult(f"{name} says ok", [(name.title(), "https://x/" + name)])


def test_two_tool_rounds_then_answer():
    llm = ToolLLM([{"tool_calls": [call("character")]}, {"tool_calls": [call("sources", item="Saber")]},
                   {"content": "Buy the Saber in Bastok. It needs level 20."}])
    box = Box()
    r = agent.run_agent(llm, "best sword for me and where to get it", "fr", "WAR 30", box, threading.Event())
    assert r.text == "Buy the Saber in Bastok. It needs level 20." and not r.capped
    assert [u[0] for u in r.used] == ["character", "sources"] and box.calls[1] == ("sources", {"item": "Saber"})
    first = llm.sent[0][0]
    assert first[0]["role"] == "system" and "WAR 30" in first[1]["content"]
    assert "Reply language: English" in first[1]["content"]
    assert llm.sent[2][0][-1] == {"role": "tool", "content": "sources says ok", "tool_name": "sources"}


def test_loop_stops_at_cap_and_answers():
    llm = ToolLLM([{"tool_calls": [call("character"), call("character")]}] * 3 + [{"content": "Here is what I have."}])
    llm.script = [{"tool_calls": [call("character"), call("character"), call("character")]},
                  {"tool_calls": [call("character"), call("character")]}, {"content": "Here is what I have."}]
    r = agent.run_agent(llm, "q", "en", None, Box(), threading.Event())
    assert len(r.used) == 4 and r.capped and r.text == "Here is what I have."
    assert llm.sent[-1][1] == [] and "answer now" in llm.sent[-1][0][-1]["content"].lower()


def test_arguments_as_json_string_are_parsed():
    llm = ToolLLM([{"tool_calls": [{"function": {"name": "sources", "arguments": '{"item": "Saber"}'}}]},
                   {"content": "Ok."}])
    box = Box()
    agent.run_agent(llm, "q", "en", None, box, threading.Event())
    assert box.calls == [("sources", {"item": "Saber"})]


def test_tools_unsupported_and_errors_give_none():
    assert agent.run_agent(ToolLLM([ToolsUnsupported("gemma3")]), "q", "en", None, Box(), threading.Event()) is None
    assert agent.run_agent(ToolLLM([{"content": "  "}]), "q", "en", None, Box(), threading.Event()) is None
    with pytest.raises(ToolsUnsupported):
        agent.run_agent(ToolLLM([ToolsUnsupported("gemma3")]), "q", "en", None, Box(), threading.Event(),
                        raise_unsupported=True)


def test_budget_trims_oldest_results_never_the_prompt():
    class Big(Box):
        def run(self, name, args):
            return ToolResult("y" * 1200)
    llm = ToolLLM([{"tool_calls": [call("character")]}] * 1)
    llm.script = [{"tool_calls": [call("character")]}, {"tool_calls": [call("character")]},
                  {"tool_calls": [call("character")]}, {"content": "Done."}]
    agent.run_agent(llm, "q", "en", None, Big(), threading.Event(), budget_chars=3000)
    last = llm.sent[-1][0]
    assert last[0]["content"] == agent.AGENT_PROMPT
    tools = [m["content"] for m in last if m["role"] == "tool"]
    assert tools[0] == "(trimmed)" and tools[-1] == "y" * 1200


def test_cancel_stops_the_loop():
    ev = threading.Event()
    ev.set()
    assert agent.run_agent(ToolLLM([{"content": "x"}]), "q", "en", None, Box(), ev) is None


# ---- inside Answerer ------------------------------------------------------------------------
@pytest.fixture(scope="module")
def ix(tmp_path_factory):
    w = WikiIndex(tmp_path_factory.mktemp("ixa") / "w.db", fake_embed)
    w.build([C("Moat Carp", "Moat Carp can be fished in many zones.", section="Fishing")])
    return w


MULTI = {"intent": "multi", "self_topic": None, "names": [], "zone_from": None, "zone_to": None,
         "search": "", "followup": False}


def test_multi_question_in_answerer_speaks_and_shows_tools(ix, g):
    llm = ToolLLM([{"tool_calls": [call("fishing", item="Moat Carp")]},
                   {"content": "Fish it in West Ronfaure. You need fishing 11."}], json_out=MULTI)
    a = mk(ix, llm=llm, router=Router(), map_lookup=lambda q: None)
    a.graph = g
    evs = run(a, "what can I fish around here and is it worth it for my level")
    tm = next(e for e in evs if isinstance(e, Done)).timings
    assert tm["route_kind"] == "agent" and tm["tier"] == 2
    assert says(evs) == ["Fish it in West Ronfaure.", "You need fishing 11."]
    md = details(evs)[0].markdown
    assert "fishing" in md and "West Ronfaure" in md


def test_unsupported_tools_disable_tier2_for_the_session(ix, g):
    llm = ToolLLM([ToolsUnsupported("gemma3")], json_out=MULTI)
    a = mk(ix, llm=llm, router=Router(), map_lookup=lambda q: None)
    a.graph = g
    evs = run(a, "what can I fish around here and is it worth it for my level")
    assert next(e for e in evs if isinstance(e, Done)).timings["route_kind"] == "wiki"
    n = len(llm.sent)
    run(a, "what else can I fish around here and is it worth it")
    assert len(llm.sent) == n and a.tier_stats()["tools_ok"] is False


def test_tool_warnings_are_spoken_when_the_model_drops_them(ix, g):
    llm = ToolLLM([{"tool_calls": [call("fishing", item="Moat Carp")]},
                   {"content": "Fish it in West Ronfaure."}], json_out=MULTI)
    a = mk(ix, llm=llm, router=Router(), map_lookup=lambda q: None)
    a.graph = g
    evs = run(a, "what can I fish around here and is it worth it for my level", "fr")
    said = says(evs)
    assert said[0] == "Fish it in West Ronfaure." and len(said) >= 2  # + the fishing cap warning
    assert "11" in " ".join(said[1:])


def test_failed_agent_past_the_cap_does_no_more_work(ix, g):
    now = [0.0]

    class Slow(ToolLLM):
        def chat_tools(self, messages, tools, timeout_s=15.0):
            now[0] += 20  # the call outlived the hard cap
            raise RuntimeError("timeout")
    llm = Slow([{"content": "x"}], json_out=MULTI)
    a = mk(ix, llm=llm, router=Router(), map_lookup=lambda q: None, clock=lambda: now[0])
    a.graph = g
    run(a, "what can I fish around here and is it worth it for my level")
    assert llm.messages == []  # no wiki LLM answer started after the cap
