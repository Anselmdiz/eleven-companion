"""Graph answers inside Answerer: computed, no LLM, never cached, silent fallback."""
import pytest
from test_answer_followup import C, LLM, Router, details, fake_embed, mk, run, says
from test_graph_build import _pages
from test_graph_facts import g  # noqa: F401

from jarvis.answer import Done, MapMarks
from jarvis.graph import build
from jarvis.graph.query import Graph
from jarvis.knowledge.index import WikiIndex


@pytest.fixture(scope="module")
def ix(tmp_path_factory):
    w = WikiIndex(tmp_path_factory.mktemp("ixg") / "w.db", fake_embed)
    w.build([C("Moat Carp", "Moat Carp can be fished in many zones.", section="Fishing"),
             C("Ahtapot", "Ahtapot is a large fish of Aht Urhgan.", section="Fishing"),
             C("West Ronfaure", "A zone outside San d'Oria."),
             C("Bamboo Fishing Rod", "A basic fishing rod.")])
    return w


def _a(ix, g, llm=None, **kw):
    kw.setdefault("map_lookup", lambda q: None)
    a = mk(ix, llm=llm or LLM(), **kw)
    a.graph = g
    return a


def _kind(evs):
    return next(e.timings.get("route_kind") for e in evs if isinstance(e, Done))


def test_graph_answer_without_llm_and_not_cached(ix, g):
    llm = LLM()
    a = _a(ix, g, llm)
    evs = run(a, "Where can I fish Moat Carp?")
    assert _kind(evs) == "graph" and llm.messages == []
    assert "West Ronfaure" in says(evs)[0]
    assert any(isinstance(e, MapMarks) and e.zone == "West Ronfaure" for e in evs)
    assert a.conversation.last().route == "graph" and a.conversation.last().entity == "Moat Carp"


def test_location_index_prefers_verified_zones_but_keeps_all_results(tmp_path, g):
    w = WikiIndex(tmp_path / "locations.db", fake_embed)
    try:
        w.build([C("West Ronfaure", "Connections: Test Gate"),
                 C("Davoi", "Connections: Test Gate"),
                 C("Test Hare", "Zone | Level | Drops\nDavoi | 5 | Hide\nWest Ronfaure | 4 | Hide")])
        a = _a(w, g)
        evs = run(a, "Where can I find Test Hare?")
        assert _kind(evs) == "locations"
        assert next(e for e in evs if isinstance(e, MapMarks)).zone == "West Ronfaure"
        assert "Davoi" not in says(evs)[0] and "West Ronfaure" in says(evs)[0]
        assert "Davoi" in details(evs)[0].markdown and "unconfirmed" in details(evs)[0].markdown
        evs = run(a, "Where can I find Test Hare in Davoi?")
        assert "can't confirm Davoi" in " ".join(says(evs))
    finally:
        w._db.close()


def test_graph_mob_marks_the_named_atlas_target(ix, g):
    evs = run(_a(ix, g), "Tell me about Ruaun Test Warder")
    assert _kind(evs) == "graph"
    mark = next(e for e in evs if isinstance(e, MapMarks))
    assert mark.zone == "Ru'Aun Gardens" and mark.targets == ("Ruaun Test Warder",)
    assert "map is ready" not in " ".join(says(evs)).lower()


def test_graph_answer_is_never_stored_in_the_cache(ix, g):
    class Cache:
        def __init__(self):
            self.puts = []

        def get(self, *a, **k):
            return None

        def put(self, *a, **k):
            self.puts.append(a)
    cache = Cache()
    a = _a(ix, g, cache=cache)
    run(a, "Where can I fish Moat Carp?")
    assert cache.puts == []


def test_no_graph_keeps_the_wiki_path(ix):
    llm = LLM()
    a = _a(ix, None, llm)
    evs = run(a, "Where can I fish Moat Carp?")
    assert _kind(evs) != "graph" and llm.messages


def test_closed_graph_falls_back_silently(ix, tmp_path):
    db = tmp_path / "graph.db"
    build.build_graph(_pages(tmp_path), db)
    closed = Graph(db)
    closed.close()
    llm = LLM()
    evs = run(_a(ix, closed, llm), "Where can I fish Moat Carp?")
    assert _kind(evs) != "graph" and llm.messages and says(evs) == ["It is there."]


def test_job_unlock_question_is_not_captured(ix, g):
    evs = run(_a(ix, g), "comment avoir le job Ninja", "fr")
    assert _kind(evs) != "graph"


def test_list_follow_up_reuses_the_previous_fish(ix, g):
    a = _a(ix, g)
    run(a, "Où pêcher la Moat Carp ?", "fr")
    evs = run(a, "liste-moi tous les endroits", "fr")
    assert _kind(evs) == "graph" and "Moat Carp" in says(evs)[0]
    assert details(evs)[0].resolved_entity == "Moat Carp"


def test_swap_after_a_graph_turn_uses_the_new_entity(ix, g):
    llm = LLM()
    a = _a(ix, g, llm)
    run(a, "Where can I fish Moat Carp?")
    evs = run(a, "what about Ahtapot?")
    assert _kind(evs) == "graph" and "Ahtapot" in says(evs)[0] and llm.messages == []


def test_coords_follow_up_after_a_graph_turn(ix, g):
    a = _a(ix, g)
    run(a, "Where can I fish Moat Carp?")
    evs = run(a, "the coordinates?")
    assert "West Ronfaure" in " ".join(says(evs))


class _Char:
    def __init__(self, name, level):
        from jarvis.tools.character import CharacterInfo
        self.name = name
        self.info = CharacterInfo(name, "WHM", level, None, None, {"WHM": level})

    def prefetch(self):
        pass

    def peek(self):
        return self.info


def test_graph_answer_follows_the_new_character(ix, g, tmp_path):
    from jarvis.player_notes import PlayerNotes
    a = _a(ix, g)
    a.character = _Char("Testaroo", 75)
    a.conversation.notes = PlayerNotes(tmp_path / "n.json", character=lambda: a.character.name)
    a.conversation.notes.set_craft("Fishing", 50)
    evs = run(a, "Is Ru'Aun Gardens dangerous?")
    assert "fine" in says(evs)[0]
    a.character = _Char("Otherone", 20)
    a.conversation.reset()
    evs = run(a, "Is Ru'Aun Gardens dangerous?")
    assert "dangerous for you" in says(evs)[0]
    evs = run(a, "Where can I fish Moat Carp?")
    assert any("don't know your fishing level" in s for s in says(evs))  # Testaroo's 50 is not Otherone's
