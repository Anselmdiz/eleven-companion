"""Tier 2 tools: read-only lookups the AI may call; short English text, never an exception."""
import json

import pytest
from test_answer_followup import C, fake_embed
from test_graph_facts import g  # noqa: F401

from jarvis import agent_tools as at
from jarvis.graph import facts
from jarvis.graph.query import Graph
from jarvis.graph.store import Entity, GraphWriter
from jarvis.graph_answers import Player
from jarvis.knowledge.index import WikiIndex


@pytest.fixture
def arms(tmp_path):
    w = GraphWriter(tmp_path / "arms.db")
    w.add([
        Entity.make("item", "Bronze Sword", type="Weapon", slot="Main", weapon_type="Sword",
                    level=1, jobs=["WAR", "PLD", "RDM"], damage=7, delay=231),
        Entity.make("item", "Iron Sword", type="Weapon", slot="Main", weapon_type="Sword",
                    level=14, jobs=["WAR", "PLD"], damage=14, delay=231),
        Entity.make("item", "Mythril Sword", type="Weapon", slot="Main", weapon_type="Sword",
                    level=40, jobs=["WAR", "PLD"], damage=29, delay=231),
        Entity.make("item", "Bronze Axe", type="Weapon", slot="Main", weapon_type="Axe",
                    level=5, jobs=["WAR"], damage=12, delay=276),
        Entity.make("item", "Leather Gloves", type="Armor", slot="Hands", level=7, jobs=["WAR", "WHM"]),
        Entity.make("item", "Moat Carp"),
    ], [])
    w.finish({})
    gg = Graph(tmp_path / "arms.db")
    yield gg
    gg.close()


@pytest.fixture(scope="module")
def ix(tmp_path_factory):
    w = WikiIndex(tmp_path_factory.mktemp("ixt") / "w.db", fake_embed)
    w.build([C("Skillchain", "A skillchain links two weapon skills in a row.", section="Mechanics"),
             C("Skillchain (BG-Wiki)", "Base game skillchain table and elements.", rank=2,
               section="Mechanics")])
    return w


def _box(g, ix=None, level=30, job="WAR"):
    return at.ToolBox(g, ix, lambda: Player(level, job, {job: level}, {"Fishing": 10}),
                      lambda: f"Main job {job} {level}. Fishing 10.")


def test_specs_cover_the_eight_tools_and_are_valid():
    names = [s["function"]["name"] for s in at.TOOL_SPECS]
    assert names == ["character", "lookup", "sources", "fishing", "danger", "equippable", "route", "wiki"]
    for s in at.TOOL_SPECS:
        assert s["type"] == "function" and s["function"]["parameters"]["type"] == "object"
        json.dumps(s)


def test_character_returns_the_sheet(g):
    assert _box(g).run("character", {}).text == "Main job WAR 30. Fishing 10."


def test_sources_ranked_for_player_with_warnings(g):
    r = _box(g, level=5).run("fishing", {"item": "moat carp"})
    assert "West Ronfaure" in r.text and r.pages
    r2 = _box(g).run("sources", {"item": "Moat Carp"})
    assert "fishing" in r2.text.lower() and "West Ronfaure" in r2.text


def test_lookup_and_danger(g):
    assert "West Ronfaure" in _box(g).run("lookup", {"name": "Forest Hare"}).text
    r = _box(g, level=1).run("danger", {"zone": "West Ronfaure"})
    assert "level" in r.text.lower() and "verdict" in r.text.lower()


def test_unknown_name_and_bad_args_never_raise(g):
    assert _box(g).run("sources", {"item": "Golden Moat Carp Deluxe"}).text.startswith("not found")
    assert _box(g).run("sources", {}).text.startswith("error")
    assert _box(g).run("explode", {"x": 1}).text.startswith("error")
    assert _box(g).run("route", {"from_zone": "Nowhere", "to_zone": "West Ronfaure"}).text.startswith("not found")


def test_result_is_capped(g):
    box = _box(g)
    box.sheet = lambda: "x" * 5000
    assert len(box.run("character", {}).text) <= at.MAX_RESULT_CHARS


def test_equippable_filters_job_level_slot_and_sorts(arms):
    got = facts.equippable(arms, "WAR", 20, slot="main", weapon_type="sword")
    assert [x["name"] for x in got] == ["Iron Sword", "Bronze Sword"]
    assert [x["name"] for x in facts.equippable(arms, "WHM", 75)] == ["Leather Gloves"]
    r = _box(arms, level=20).run("equippable", {"slot": "Main"})
    assert r.text.index("Iron Sword") < r.text.index("Bronze Sword") and "Mythril" not in r.text
    assert "assumed: solo" in r.text


def test_wiki_tool_returns_two_passages_rank1_first(g, ix):
    r = _box(g, ix).run("wiki", {"query": "skillchain"})
    assert r.text.index("links two weapon skills") < r.text.index("Base game") and len(r.pages) == 2


def test_equippable_says_the_stored_play_style(arms):
    box = at.ToolBox(arms, None, lambda: Player(20, "WAR", {"WAR": 20}), lambda: "", style=lambda: "group")
    assert "assumed: party play" in box.run("equippable", {}).text
    assert "assumed: solo" in _box(arms, level=20).run("equippable", {}).text
