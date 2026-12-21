import random
import time

import pytest
from test_graph_build import _pages

from jarvis.graph import build, facts, names, store
from jarvis.graph.query import Graph
from jarvis.graph.store import Entity, GraphWriter


@pytest.fixture(scope="module")
def g(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("facts")
    db = tmp / "graph.db"
    build.build_graph(_pages(tmp), db)
    graph = Graph(db)
    yield graph
    graph.close()


def test_moat_carp_fishing_spots_cover_every_zone(g):
    spots = facts.fishing_spots(g, "item:moat carp")
    names_ = {s.where for s in spots}
    assert {"West Ronfaure", "Bastok Markets", "Ru'Aun Gardens"} <= names_
    assert len(names_) >= 25 and len(names_) == len(spots)  # one per zone
    assert all(s.kind == "fishing" and s.level == 11 for s in spots)


def test_spot_carries_zone_horizon(g):
    spots = {s.where: s for s in facts.fishing_spots(g, "item:moat carp")}
    assert spots["West Ronfaure"].horizon == "oui" and spots["Davoi"].horizon == "inconnu"


def test_starter_zone_is_not_dangerous(g):
    d = facts.zone_danger(g, "zone:west ronfaure")
    assert d.aggressive_max is not None and d.aggressive_max <= 15
    assert "Marauder Dvogzog" in d.nms  # the level 67 mission spawn is set aside


def test_ruaun_test_zone_is_dangerous(g):
    assert facts.zone_danger(g, "zone:ru'aun gardens").aggressive_max >= 70


def test_zone_without_mob_lines_is_unknown(g):
    d = facts.zone_danger(g, "zone:davoi")
    assert d.aggressive_max is None and d.level_max is None


def test_drop_source_carries_the_mob_rate(g):
    drops = [s for s in facts.sources_of(g, "item:kaiser sword") if s.kind == "drop"]
    assert drops and drops[0].rate == 5.0 and drops[0].where == "Qufim Island"
    assert "Dancing Weapon" in drops[0].detail


def test_merchant_and_auction_sources(g):
    kinds = {s.kind for s in facts.sources_of(g, "item:bamboo fishing rod")}
    assert "merchant" in kinds
    assert any(s.kind == "auction" for s in facts.sources_of(g, "item:ahtapot"))
    assert not any(s.kind == "auction" for s in facts.sources_of(g, "item:9999's broken collar"))


def test_card_of_an_item_and_a_quest(g):
    c = facts.card(g, "item:moat carp")
    assert c["kind"] == "item" and c["skill_cap"] == 11 and c["bait"]
    q = facts.card(g, "quest:ayame and kaede")
    assert q["level_req"] == 30 and q["start_zone"] == "Port Bastok"


def test_misheard_name(g):
    assert names.match("Ou est-ce que je peux pécher la mouhatt-carpe ?", g)[0][0] == "item:moat carp"


def test_exact_name_beats_a_short_name_inside(g):
    hits = names.match("où pêcher la Moat Carp", g)
    assert hits[0] == ("item:moat carp", 100)


def test_single_short_word_is_not_fuzzy_matched(g):
    assert names.match("explique le skillchain", g) == []


def _big_graph(tmp_path):
    rnd = random.Random(7)
    syll = ["ka", "ro", "mi", "tel", "vor", "an", "sul", "dra", "ben", "qui", "lo", "zar"]
    w = GraphWriter(tmp_path / "big.db")
    ents = [Entity.make("item", " ".join("".join(rnd.choice(syll) for _ in range(3)).title()
                                         for _ in range(rnd.randint(1, 3))) + f" {i}")
            for i in range(20000)]
    w.add(ents, [])
    w.finish({})
    return Graph(tmp_path / "big.db")


def test_lookups_stay_fast_on_a_large_graph(tmp_path, g):
    big = _big_graph(tmp_path)
    try:
        names.match("où pêcher la mouhatt-carpe", big)  # loads the names once
        t = time.perf_counter()
        names.match("Ou est-ce que je peux pécher la mouhatt-carpe dans le coin ?", big)
        assert (time.perf_counter() - t) < 0.05
    finally:
        big.close()
    t = time.perf_counter()
    facts.fishing_spots(g, "item:moat carp")
    assert (time.perf_counter() - t) < 0.05


def test_name_said_without_apostrophe(g):
    assert names.match("parle-moi de ruaun gardens", g)[0][0] == "zone:ru'aun gardens"
    assert names.match("où pêcher l'Ahtapot", g)[0][0] == "item:ahtapot"  # French elision kept apart


@pytest.fixture()
def gear(tmp_path):
    w = GraphWriter(tmp_path / "gear.db")
    w.add([Entity.make("item", n) for n in (
        "Commodore Frac -1", "Commodore Frac +1", "Commodore Frac", "Choco-delight",
        "High-Quality Antlion Jaw", "Antlion Jaw", "Hi-Potion +2", "Tonbo-Giri")], [])
    w.finish({})
    gg = Graph(tmp_path / "gear.db")
    yield gg
    gg.close()


def test_plus_one_and_minus_one_are_different_names(gear):
    assert names.match("où trouver Commodore Frac +1 ?", gear)[0][0] == "item:commodore frac +1"
    assert names.match("where can I get Commodore Frac -1?", gear)[0][0] == "item:commodore frac -1"
    assert names.match("où trouver commodore frac plus un", gear)[0][0] == "item:commodore frac +1"
    assert names.match("hi-potion +2", gear)[0][0] == "item:hi-potion +2"


def test_name_said_as_one_word_or_split(gear):
    assert names.match("where can I get chocodelight?", gear)[0][0] == "item:choco-delight"
    assert names.match("where can I get tonbogiri?", gear)[0][0] == "item:tonbo-giri"
    assert names.match("highquality antlion jaw", gear)[0][0] == "item:high-quality antlion jaw"
