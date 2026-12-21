from graph_util import edge, ent, triples

from jarvis.graph import atlas_link

CATALOG = {
    "0": {"name": "Vana'diel", "filename": "", "points": [], "connections": {}},
    "12": {"name": "West Ronfaure", "filename": "w.png",
           "points": [[["npc"], "Aaveleon", 120.5, 80.25], [["npc"], "Nobody Known", 1, 2]],
           "connections": {"13": {"hover": "East Ronfaure"}, "multiple": {"hover": "x"}}},
    "13": {"name": "East Ronfaure", "filename": "e.png", "points": [], "connections": {}},
    "84": {"name": "Batallia Downs (S)", "filename": "b.png", "points": [], "connections": {}},
}
KNOWN = {"zone:west ronfaure", "zone:east ronfaure", "zone:batallia downs", "npc:aaveleon"}


def test_link_maps_markers_and_exits():
    ents, edges, unmatched = atlas_link.link(CATALOG, KNOWN.__contains__)
    assert ent(ents, "map:12").name == "West Ronfaure"
    assert not any(e.id == "map:0" for e in ents)
    assert ("zone:west ronfaure", "has_map", "map:12") in triples(edges)
    on = edge(edges, "npc:aaveleon", "on_map", "map:12")
    assert (on.attr("y"), on.attr("x")) == (120.5, 80.25)
    assert not any("nobody known" in e.src for e in edges)
    ex = edge(edges, "zone:west ronfaure", "exit_to", "zone:east ronfaure")
    assert ex.attr("source") == "atlas"
    assert "Batallia Downs (S)" in unmatched
    assert not any(e.src == "zone:batallia downs" for e in edges)


def test_dash_suffix_map_names_match_their_zone():
    cat = {"0": CATALOG["0"], "5": {"name": "West Ronfaure - Map 2", "filename": "x.png",
                                     "points": [], "connections": {}}}
    _, edges, unmatched = atlas_link.link(cat, KNOWN.__contains__)
    assert ("zone:west ronfaure", "has_map", "map:5") in triples(edges) and not unmatched
