"""Play style asked once, AI understanding in Diagnostic, the Settings switch."""
import json

import pytest
from test_agent import MULTI, ToolLLM, call
from test_answer_followup import C, Router, fake_embed, mk, run, says
from test_graph_facts import g  # noqa: F401
from test_main import FakeAnswerer, make_deps, start_app

from diag import diagnose
from jarvis.conversation import ConversationState, style_answer
from jarvis.knowledge.index import WikiIndex
from jarvis.player_notes import PlayerNotes
from jarvis.settings import SCHEMA
from jarvis.texts import say


@pytest.fixture(scope="module")
def ix(tmp_path_factory):
    w = WikiIndex(tmp_path_factory.mktemp("ixp") / "w.db", fake_embed)
    w.build([C("Moat Carp", "Moat Carp can be fished in many zones.", section="Fishing")])
    return w


def _gear_llm():
    return ToolLLM([{"tool_calls": [call("equippable", slot="Main")]}, {"content": "Take the Saber."}],
                   json_out=MULTI)


def test_style_asked_once_then_remembered(ix, g, tmp_path):
    notes = PlayerNotes(tmp_path / "notes.json", character=lambda: "Testchar")
    a = mk(ix, llm=_gear_llm(), router=Router(), map_lookup=lambda q: None,
           conversation=ConversationState(notes=notes))
    a.graph = g
    evs = run(a, "what is the best weapon for me and where do I get it", "fr")
    assert says(evs)[-1] == say("ask_style", "fr")
    evs = run(a, "plutôt en groupe", "fr")
    assert says(evs) == [say("noted_style", "fr").format(style="in a party")]
    assert notes.get_pref("style") == "group"
    a.llm = _gear_llm()
    evs = run(a, "what is the best weapon for me and where do I get it now", "fr")
    assert say("ask_style", "fr") not in says(evs)


def test_prefs_survive_craft_changes(tmp_path):
    notes = PlayerNotes(tmp_path / "notes.json", character=lambda: "Testchar")
    notes.set_pref("style", "solo")
    notes.set_craft("Fishing", 12)
    assert notes.get_pref("style") == "solo" and notes.get_crafts() == {"Fishing": 12}


@pytest.mark.parametrize("text,want", [("solo", "solo"), ("plutôt seul", "solo"), ("tout seul", "solo"),
                                       ("en groupe", "group"), ("party", "group"), ("in a group", "group"),
                                       ("je sais pas", None), ("où est la Moat Carp", None)])
def test_style_answer(text, want):
    assert style_answer(text) == want


def test_stats_file_and_diag_line(ix, g, tmp_path):
    a = mk(ix, llm=ToolLLM([{"content": "x"}], json_out=MULTI), router=Router(), map_lookup=lambda q: None)
    a.graph = g
    a.stats_path = tmp_path / "data" / "ai_stats.json"
    run(a, "what is the best weapon for me and where do I get it")
    data = json.loads(a.stats_path.read_text(encoding="utf-8"))
    assert data["json_ok"] is True and data["count"] == 1
    ctx = diagnose.Ctx(app_dir=tmp_path)
    r = diagnose.check_ai_understanding(ctx)
    assert r.status == "OK" and "active" in r.details and "ms" in r.details


def test_diag_line_when_never_used_and_when_off(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))  # ignore the installed app’s live statistics
    ctx = diagnose.Ctx(app_dir=tmp_path)
    assert "no question" in diagnose.check_ai_understanding(ctx).details
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "ai_stats.json").write_text(json.dumps(
        {"on": True, "json_ok": False, "tools_ok": None, "avg_ms": None, "count": 3, "model": "gemma3:12b"}))
    r = diagnose.check_ai_understanding(ctx)
    assert r.status == "WARN" and "gemma3:12b" in r.details


def test_setting_switch_reaches_the_answerer(tmp_path):
    assert SCHEMA["ai_understanding"].default is True
    deps = make_deps(tmp_path)
    got = []
    FakeAnswerer.set_ai_understanding = lambda self, v: got.append(v)
    try:
        app, _ = start_app(tmp_path, deps, extra="ai_understanding = false\n")
        try:
            assert got == [False]
            app.on_settings_changed({"ai_understanding": True})
            assert got == [False, True]
        finally:
            app.shutdown()
    finally:
        del FakeAnswerer.set_ai_understanding
