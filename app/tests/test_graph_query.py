import pytest
from graph_util import page

from jarvis.graph import fishing, query, store, zones


@pytest.fixture()
def graph(tmp_path):
    w = store.GraphWriter(tmp_path / "g.db")
    for parser, title in ((zones, "West Ronfaure"), (fishing, "Moat Carp")):
        w.add(*parser.parse(page(title)))
    w.finish({})
    g = query.Graph(tmp_path / "g.db")
    yield g
    g.close()


def test_find_fuzzy_by_kind(graph):
    hits = graph.find("moat karp", kinds=["item"])
    assert hits[0][0].id == "item:moat carp"
    assert graph.find("Moat Carp")[0][1] == 100


def test_get_out_inc(graph):
    assert graph.get("item:moat carp").attr("skill_cap") == 11
    assert graph.get("item:nothing") is None
    assert any(e.dst == "zone:bastok markets" for e in graph.out("item:moat carp", "fished_in"))
    assert any(e.src == "mob:tunnel worm" for e in graph.inc("zone:west ronfaure", "located_in"))


def test_route_uses_derived_reverse_edges(graph):
    assert graph.route("Southern San d'Oria", "East Ronfaure") == [
        "Southern San d'Oria", "West Ronfaure", "East Ronfaure"]


def test_route_respects_exit_only(graph):
    assert graph.route("Bostaunieux Oubliette", "West Ronfaure") == [
        "Bostaunieux Oubliette", "West Ronfaure"]
    assert graph.route("West Ronfaure", "Bostaunieux Oubliette") is None
    assert graph.route("West Ronfaure", "West Ronfaure") == ["West Ronfaure"]
