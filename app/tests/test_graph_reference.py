"""The owner's questions of 2026-12-21, end to end through Answerer over the fixture graph."""
import pytest
from test_answer_followup import C, LLM, fake_embed, mk, run, says
from test_graph_facts import g  # noqa: F401

from jarvis.answer import Detail, Done
from jarvis.knowledge.index import WikiIndex


@pytest.fixture(scope="module")
def ix(tmp_path_factory):
    w = WikiIndex(tmp_path_factory.mktemp("ixr") / "w.db", fake_embed)
    w.build([C("Moat Carp", "Moat Carp can be fished in many zones.", section="Fishing"),
             C("Bronze Sword", "Smithing recipe: Bronze Ingot, Ash Lumber.", section="Synthesis"),
             C("West Ronfaure", "A zone outside San d'Oria.")])
    return w


def _a(ix, g):
    llm = LLM("Craft it with Smithing.")
    a = mk(ix, llm=llm, map_lookup=lambda q: None)
    a.graph = g
    return a, llm


def _kind(evs):
    return next(e.timings.get("route_kind") for e in evs if isinstance(e, Done))


@pytest.mark.parametrize("q", ["Où est-ce que je peux pêcher la Moat Carp ?",
                               "Ou est-ce que je peux pécher la mouhatt-carpe ?"])
def test_where_to_fish_moat_carp(ix, g, q):
    a, llm = _a(ix, g)
    evs = run(a, q, "fr")
    first = says(evs)[0]
    assert _kind(evs) == "graph" and llm.messages == []
    assert "Ru'Aun Gardens" not in first and "11" in " ".join(says(evs))


def test_list_every_place(ix, g):
    a, llm = _a(ix, g)
    evs = run(a, "Je peux me lister tous les endroits où on peut trouver des Moat Carp", "fr")
    detail = next(e for e in evs if isinstance(e, Detail))
    assert _kind(evs) == "graph" and llm.messages == [] and detail.markdown.count("\n- ") >= 25


def test_list_after_the_fishing_question(ix, g):
    a, llm = _a(ix, g)
    run(a, "Où est-ce que je peux pêcher la Moat Carp ?", "fr")
    evs = run(a, "liste-moi tous les endroits", "fr")
    assert _kind(evs) == "graph" and "Moat Carp" in says(evs)[0] and llm.messages == []


def test_bronze_sword_recipe_stays_on_the_wiki_path(ix, g):
    a, _ = _a(ix, g)
    assert _kind(run(a, "Comment je fabrique une Bronze Sword ?", "fr")) != "graph"


def test_level_question_is_not_a_graph_question(ix, g):
    a, _ = _a(ix, g)
    assert _kind(run(a, "Quel est mon niveau ?", "fr")) != "graph"
