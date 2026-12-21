import threading

import pytest

from jarvis.answer import Answerer, Say, Detail
from jarvis.config import Config
from jarvis.knowledge.wiki_fetch import save_page
from jarvis.player_notes import PlayerNotes


@pytest.fixture
def bot(tmp_path):
    notes = PlayerNotes(tmp_path / "player_notes.json")
    notes.set_craft("Fishing", 10)
    return Answerer(None, None, Config(data_dir=tmp_path), notes=notes)


def ask(bot, q, lang="en"):
    events = list(bot.run(q, lang, threading.Event()))
    return (" ".join(e.text for e in events if isinstance(e, Say)),
            next(e for e in events if isinstance(e, Detail)))


def test_silent_while_thinking(bot):
    assert bot._filler_deadline() is None


def test_spoken_job_and_subjob():
    from jarvis.router import self_question
    assert self_question("Hello, what's my current job level and also the sub job please?") == "level"


def test_no_guessing_or_overwriting(bot):
    voice, detail = ask(bot, "What's the best route for leveling up fishing?")
    assert "10" in voice and not detail.sources
    assert "10" in ask(bot, "Is my fishing level 15?")[0]
    assert bot.conversation.crafts() == {"Fishing": 10}


def test_spoken_update_keeps_context(bot):
    ask(bot, "My fishing is 12.")
    assert "12" in ask(bot, "And what's the best route for me?")[0]
    assert bot.conversation.notes.get_crafts() == {"Fishing": 12}


def test_craft_changes_and_no_cross_talk(bot):
    from jarvis.craft_answers import intent
    bot.conversation.notes.set_craft("Cooking", 22)
    ask(bot, "What's my fishing level?")
    prev = bot.conversation.last()
    assert intent("What's the fastest route to Bastok?", prev) is None
    assert intent("Which bait for Black Sole?", prev) is None
    assert "22" in ask(bot, "And cooking?")[0]
    assert "10" in ask(bot, "Et la pêche ?", "fr")[0]


@pytest.mark.parametrize("q", ["How do I level fishing?", "Give me a fishing leveling guide",
                               "What's the best fishing route?", "Comment progresser en pêche ?",
                               "Where should I fish at my level?", "I want to level up fishing"])
def test_route_variations(q):
    from jarvis.craft_answers import intent
    assert intent(q, None) == "route"


def test_wiki_gate_lets_crafts_through(bot):
    from jarvis.main import JarvisApp
    app = JarvisApp(bot.cfg.data_dir / "config.toml")
    app.cfg, app.answerer = bot.cfg, bot
    app._first_build_running = app._llm_pending = True
    assert app.wiki_gate("What's my level in fishing?", "en") is None
    assert app.wiki_gate("My fishing is 14.", "en") is None


@pytest.mark.parametrize("q", ["What level do I need to start fishing?", "How much is a Fishing Rod?",
                               "What fishing skill do I need for Moat Carp?", "What is my job level?",
                               "Can I use my fishing rod?", "Where can I fish Moat Carp?"])
def test_unrelated_questions(q):
    from jarvis.craft_answers import intent
    assert intent(q, None) is None


@pytest.mark.parametrize("q", [
    "What's my level in fishing?", "I wanna tackle fishing, I think, what level is my fishing again?",
    "The crafting job level, the crafting level, I'm level how much in fucking fishing",
    "Okay, so what is my character like level for fishing then?",
    "I mean, the fishing skill, you know? Like, what's the fishing skill of my character?",
    "What's my level, craft?", "I mean, crafting level",
])
def test_personal_level(bot, q):
    voice, detail = ask(bot, q)
    assert "Fishing" in voice and "10" in voice and len(voice) < 60
    assert not detail.sources


def test_direct_answer_and_repeated_route(bot):
    assert ask(bot, "What's my level in fishing?")[0] == "Your Fishing skill is 10."
    assert "Fishing" in ask(bot, "My fishing skill?", "en")[0]
    save_page(bot.cfg.data_dir / "wiki", "Fishing Like a Pro 1-100 by Pepen", """
== Promotion Requirements ==
| 8-10 || Sample Carp || Recruit
== Pure Skill Fishing ==
===== 0-11 =====
'''''[[Sample Carp]]''''' (11) [[Test Rod]], [[Test Paste]], [[Test Pond]]- example
== Other ==
""", "wiki", "2026")
    first, _ = ask(bot, "How do I level fishing?")
    again, detail = ask(bot, "Give me the route again")
    assert "Recruit" in first and "Recruit" not in again and "Recruit" in detail.markdown
    assert "Sample Carp" in again and len(again) < len(first)


def test_live_edits_and_clear(bot):
    ask(bot, "My fishing is 12.")
    notes = bot.conversation.notes
    notes.set_craft("Fishing", 0)
    assert "Fishing skill is 0" in ask(bot, "Quel est mon niveau de pêche ?", "fr")[0]
    notes.clear_craft("Fishing")
    assert "12" not in ask(bot, "What's my fishing level?")[0]
    assert not bot.conversation.crafts()
    notes.set_craft("Cooking", 37)
    assert "Cooking skill is 37" in ask(Answerer(None, None, bot.cfg, notes=PlayerNotes(notes.path)),
                               "Mon niveau de cuisine ?", "fr")[0]


def test_fishing_progression(bot):
    save_page(bot.cfg.data_dir / "wiki", "Fishing Like a Pro 1-100 by Pepen", """
== Promotion Requirements ==
| 8-10 || Sample Carp || Recruit
== Pure Skill Fishing ==
===== 0-11 =====
'''''[[Sample Carp]]''''' (11) [[Test Rod]], [[Test Paste]], [[Test Pond]]- example
===== 11-27 =====
'''''[[Sample Fish]]''''' (17) [[Test Rod]], [[Test Rig]], [[Test Port]]- example
== Other ==
""", "wiki", "2026")
    ask(bot, "What level is my fishing?")
    for q in ["What's the best route for me to take? Please give me the route.",
              "So I'm fishing 10. I want to get to leveling up fishing. What do I need to fish?",
              "I'm talking about fishing still."]:
        voice, detail = ask(bot, q)
        assert all(w in voice for w in ("Sample Carp", "Test Pond", "Test Paste", "Test Rod", "11"))
        assert "Sample Fish" in detail.markdown and detail.sources[0].rank == 1
    voice, _ = ask(bot, "What bait do I need?")
    assert "Test Paste" in voice and "Test Port" not in voice and "Recruit" not in voice
    voice, _ = ask(bot, "Where exactly?")
    assert "Test Pond" in voice and "Test Port" not in voice
    voice, _ = ask(bot, "And after that?")
    assert "Test Port" in voice and "Test Pond" not in voice
    assert bot.conversation.crafts()["Fishing"] == 10
    voice, _ = ask(bot, "What bait?")
    assert "Test Rig" in voice and "Test Paste" not in voice
    bot.conversation.notes.set_craft("Fishing", 11)
    voice, _ = ask(bot, "Comment monter la pêche ?", "fr")
    assert "Sample Fish" in voice and "Sample Carp" not in voice
    assert "17" in voice and "Test Rig" in voice


# ---- owner's conversation (2026-12-21): "how do I raise my fishing" is not "what is my level"
@pytest.mark.parametrize("q", [
    "Qu'est-ce que je dois faire pour améliorer mon niveau de fishing ?",
    "Comment je fais pour augmenter mon niveau de pêche ?",
    "How can I raise my fishing skill?", "How do I improve my fishing level?",
    "Des conseils pour monter ma pêche ?"])
def test_how_to_raise_a_craft_is_the_route(q):
    from jarvis.craft_answers import intent
    assert intent(q, None) == "route"


@pytest.mark.parametrize("q", ["Quel est mon niveau de fishing ?", "Calais mon niveau de Fishing",
                               "What's my fishing level?"])
def test_asking_the_level_stays_the_level(q):
    from jarvis.craft_answers import intent
    assert intent(q, None) == "Fishing"


def test_bare_level_word_after_a_craft_turn_repeats_that_craft(bot):
    ask(bot, "Quel est mon niveau de fishing ?", "fr")
    from jarvis.craft_answers import intent
    assert intent("Niveau,", bot.conversation.last()) == "Fishing"


def test_correction_names_the_craft_of_the_previous_question(bot):
    from jarvis.conversation import TurnRecord
    from jarvis.craft_answers import intent
    prev = TurnRecord("et pour monter de niveau.", "fr", "wiki")
    assert intent("No, mais je parle en fishing justement.", prev) == "route"
    assert intent("Non, je parlais de la pêche", prev) == "route"
    assert intent("I mean fishing", TurnRecord("how do I level up faster?", "en", "wiki")) == "route"
    # a correction to a level question is the level
    assert intent("non, en pêche", TurnRecord("c'est quoi mon niveau ?", "fr", "self")) == "Fishing"


@pytest.mark.parametrize("q", ["How do I catch Moat Carp fishing?", "how to unlock fishing"])
def test_how_without_a_level_is_not_the_route(q):
    from jarvis.craft_answers import intent
    assert intent(q, None) != "route"


def test_system_prompt_keeps_craft_level_apart_from_job_level():
    from jarvis.prompts import SYSTEM_PROMPT
    assert "craft level" in SYSTEM_PROMPT and "apart from the job level" in SYSTEM_PROMPT


def test_graph_plan_when_the_guide_is_missing(tmp_path):
    from test_graph_build import _pages
    from jarvis.craft_answers import graph_fishing_plan
    from jarvis.graph import build
    from jarvis.graph.query import Graph
    build.build_graph(_pages(tmp_path), tmp_path / "g.db")
    g = Graph(tmp_path / "g.db")
    plan = graph_fishing_plan(g, 10, 39, "fr")
    assert plan is not None
    voice = " ".join(plan.voice)
    assert "Moat Carp" in voice and "11" in voice and "10" in voice
    assert "West Ronfaure" in voice  # a safe Horizon zone, not a dangerous one
    assert graph_fishing_plan(g, 200, 39, "fr") is None  # nothing above: no made-up plan
    g.close()


def test_bot_uses_the_graph_plan_without_the_guide(bot, tmp_path):
    from test_graph_build import _pages
    from jarvis.graph import build
    from jarvis.graph.query import Graph
    (tmp_path / "p").mkdir()
    build.build_graph(_pages(tmp_path / "p"), tmp_path / "g.db")
    bot.graph = Graph(tmp_path / "g.db")
    voice, _ = ask(bot, "Comment je fais pour augmenter mon niveau de pêche ?", "fr")
    assert "Moat Carp" in voice
    bot.graph.close()
