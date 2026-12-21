from graph_util import edge, ent, page, page_text

from jarvis.graph import fishing


def test_zone_fishing_table_gives_caps_and_water():
    _, edges = fishing.parse(page("Bastok Mines/Fishing"))
    e = edge(edges, "item:tricolored carp", "fished_in", "zone:bastok mines")
    assert e.attr("cap") == 27 and e.attr("water") == "Pool"
    assert edge(edges, "item:crayfish", "fished_in", "zone:bastok mines").attr("cap") == 7
    assert edge(edges, "item:rusty bucket", "fished_in", "zone:bastok mines").attr("cap") == 0


def test_moat_carp_fishing_template():
    ents, edges = fishing.parse(page("Moat Carp"))
    carp = ent(ents, "item:moat carp")
    assert carp.attr("skill_cap") == 11 and "Insect Ball" in carp.attr("bait")
    assert "Halcyon Rod" in carp.attr("rods")
    zones = {e.dst for e in edges if e.rel == "fished_in"}
    assert "zone:bastok markets" in zones and "zone:bastok markets (s)" not in zones
    assert edge(edges, "item:moat carp", "fished_in", "zone:al zahbi").attr("expansion") == "toau"


def test_other_pages_give_nothing():
    assert fishing.parse(page_text("Guide", "prose")) == ([], [])


def test_fishing_bullet_locations_and_recommended():
    _, edges = fishing.parse(page("Ahtapot"))
    assert edge(edges, "item:ahtapot", "fished_in", "zone:arrapago reef").attr("recommended") is True
    assert edge(edges, "item:ahtapot", "fished_in", "zone:talacca cove").attr("recommended") is None
