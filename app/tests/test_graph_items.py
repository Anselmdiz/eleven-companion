from graph_util import edge, ent, page, page_text, triples

from jarvis.graph import items


def test_gold_sword_stats_jobs_and_recipe():
    ents, edges = items.parse(page("Gold Sword"))
    sword = ent(ents, "item:gold sword")
    assert sword.name == "Gold Sword"
    assert sword.attr("damage") == 38 and sword.attr("delay") == 240 and sword.attr("level") == 62
    assert sword.attr("jobs") == ["WAR", "RDM", "PLD", "DRK"]          # RUN (soa span) dropped
    assert sword.attr("weapon_type") == "Sword"
    assert sword.attr("crafted_only") is True
    assert sword.attr("auction_category") == "Weapons > Swords"
    assert edge(edges, "item:gold sword", "equippable_by", "job:war").attr("level") == 62
    rec = "recipe:gold sword|goldsmithing|72"
    assert ("item:gold sword", "crafted_by", rec) in triples(edges)
    assert edge(edges, rec, "uses", "item:gold ingot").attr("quantity") == 2
    assert edge(edges, rec, "uses", "item:saber").attr("quantity") == 1
    r = ent(ents, rec)
    assert r.attr("craft") == "Goldsmithing" and r.attr("cap") == 72 and r.attr("crystal") == "Fire"
    assert r.attr("hq") == ["Gold Sword +1"]


def test_bamboo_rod_merchants_with_cells_and_toau_flag():
    _, edges = items.parse(page("Bamboo Fishing Rod"))
    gel = edge(edges, "item:bamboo fishing rod", "sold_by", "npc:gelzerio")
    assert gel.attr("zone") == "Bastok Mines" and gel.attr("cell") == "H-7"
    assert "486" in gel.attr("price")
    assert edge(edges, "item:bamboo fishing rod", "sold_by", "npc:wahnid").attr("expansion") == "toau"


def test_dropped_by_rowspan_keeps_mob_on_every_row():
    _, edges = items.parse(page("Bamboo Fishing Rod"))
    rows = [e for e in edges if e.rel == "dropped_by" and e.dst == "mob:goblin fisher"]
    assert sorted(e.attr("zone") for e in rows) == ["Dangruf Wadi", "East Sarutabaruta", "South Gustaberg"]
    assert {e.attr("level") for e in rows} == {"4-8", "5-8"}


def test_desynthesis_directions_and_sections():
    _, edges = items.parse(page("Bamboo Fishing Rod"))
    assert ("item:bamboo stick", "desynth_from", "item:bamboo fishing rod") in triples(edges)
    _, edges = items.parse(page("Moat Carp"))
    assert ("item:moat carp", "desynth_from", "item:goblin weel") in triples(edges)
    assert not any(e.rel == "used_in" and "goblin weel" in e.dst for e in edges)
    assert ("item:moat carp", "used_in", "recipe:slice of carp|cooking|17") in triples(edges)
    assert ("item:moat carp", "used_in", "quest:the competition") in triples(edges)
    assert {e.dst for e in edges if e.rel == "sold_by"} >= {"npc:graegham", "npc:mendoline"}


def test_alumine_haubert_recipe_subcrafts_and_tags():
    ents, edges = items.parse(page("Alumine Haubert"))
    rec = ent(ents, "recipe:alumine haubert|smithing|64")
    assert rec.attr("subcrafts") == [{"cap": 28, "craft": "Goldsmithing"},
                                     {"cap": 25, "craft": "Clothcraft"}]
    assert edge(edges, rec.id, "uses", "item:darksteel chain").attr("quantity") == 3
    assert ("item:silk thread", "desynth_from", "item:alumine haubert") in triples(edges)
    assert ent(ents, "item:alumine haubert").attr("slot") == "Body"


def test_page_without_item_statistics_gives_nothing():
    assert items.parse(page_text("Some Guide", "Just prose.")) == ([], [])


def test_resale_price():
    ents, _ = items.parse(page("Ahtapot"))
    assert ent(ents, "item:ahtapot").attr("resale_price") == "700-717"
    ents, _ = items.parse(page_text("Cheap", "{{Item Statistics}}\n{{Used In\n| resale price = {{Resale Price|26}}\n}}"))
    assert ent(ents, "item:cheap").attr("resale_price") == "26"
