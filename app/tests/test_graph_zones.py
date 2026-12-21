from graph_util import edge, ent, page, page_text, triples

from jarvis.graph import zones


def test_west_ronfaure_infobox_and_one_way_exit():
    ents, edges = zones.parse(page("West Ronfaure"))
    z = ent(ents, "zone:west ronfaure")
    assert z.attr("expansion") == "Final Fantasy XI" and z.attr("region") == "Ronfaure"
    assert z.attr("type") == "Outdoor"
    east = edge(edges, "zone:west ronfaure", "exit_to", "zone:east ronfaure")
    assert east.attr("cells") == ["J-7", "J-9"] and east.confidence == "extracted"
    assert edge(edges, "zone:east ronfaure", "exit_to", "zone:west ronfaure").confidence == "derived"
    oub = edge(edges, "zone:bostaunieux oubliette", "exit_to", "zone:west ronfaure")
    assert oub.attr("exit_only") is True and oub.attr("cells") == ["E-7"]
    assert ("zone:west ronfaure", "exit_to", "zone:bostaunieux oubliette") not in triples(edges)
    assert ("zone:west ronfaure", "exit_to", "zone:la theine plateau") in triples(edges)
    assert not any(e.dst == "zone:survival guide" or e.src == "zone:survival guide" for e in edges)


def test_tooltip_cells_in_connections():
    _, edges = zones.parse(page("Crawlers' Nest"))
    rf = edge(edges, "zone:crawlers' nest", "exit_to", "zone:rolanberry fields")
    assert rf.attr("cells") == ["M-7", "I-6"]


def test_same_mob_has_per_zone_levels_and_drops():
    _, w = zones.parse(page("West Ronfaure"))
    _, e = zones.parse(page("East Ronfaure"))
    lw = edge(w, "mob:tunnel worm", "located_in", "zone:west ronfaure")
    le = edge(e, "mob:tunnel worm", "located_in", "zone:east ronfaure")
    assert (lw.attr("level_min"), lw.attr("level_max")) == (1, 2)
    assert (le.attr("level_min"), le.attr("level_max")) == (1, 1)
    assert edge(w, "mob:tunnel worm", "drops", "item:copper ore").attr("zone") == "West Ronfaure"
    assert ("mob:tunnel worm", "drops", "item:copper ore") not in triples(e)
    assert ("mob:tunnel worm", "steal", "item:pebble") in triples(w)


def test_level_forms():
    assert zones.levels("50 & 55") == (50, 55)
    assert zones.levels("1") == (1, 1)
    assert zones.levels("?") == (None, None)


def test_npc_quest_and_mission_lines():
    ents, edges = zones.parse(page("West Ronfaure"))
    assert edge(edges, "npc:aaveleon", "located_in", "zone:west ronfaure").attr("cell") == "G-6"
    q = edge(edges, "quest:a sentry's peril", "starts_at", "npc:glenne")
    assert q.attr("zone") == "Southern San d'Oria" and q.attr("cell") == "F-8"
    assert ent(ents, "quest:a sentry's peril").attr("quest_type") == "General"
    m = ent(ents, "mission:smash the orcish scouts")
    assert m.attr("nation") == "San d'Oria"
    assert ("mission:smash the orcish scouts", "starts_at", "npc:san d'orian gate guard") in triples(edges)


def test_starter_dashes_give_no_edge():
    text = "{{TableQuestLine|Name=Q|Type=General|Starter=---|Zone=[[Z]]|Coordinates=}}"
    _, edges = zones.parse(page_text("Z", text))
    assert not any(e.rel == "starts_at" for e in edges)


def test_page_without_zone_data_gives_nothing():
    assert zones.parse(page_text("Guide", "prose only")) == ([], [])
