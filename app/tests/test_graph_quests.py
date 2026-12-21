import sqlite3

from graph_util import edge, ent, page, page_text
from test_graph_build import _pages

from jarvis.graph import build, quests


def test_quest_header_ayame_and_kaede():
    ents, edges = quests.parse(page("Ayame and Kaede"))
    q = ent(ents, "quest:ayame and kaede")
    assert (q.attr("level_req"), q.attr("start_zone"), q.attr("start_cell")) == (30, "Port Bastok", "J-5")
    assert q.attr("start_npc") == "Kaede" and q.attr("repeatable") is False
    assert edge(edges, "quest:ayame and kaede", "starts_at", "npc:kaede").attr("cell") == "J-5"
    assert edge(edges, "quest:ayame and kaede", "requires", "key_item:strangely shaped coral")
    assert edge(edges, "quest:ayame and kaede", "requires", "key_item:airship pass for kazham")
    assert "Ninja" in q.attr("rewards")


def test_quest_header_tooltip_and_plus_level():
    ents, edges = quests.parse(page("Elder Memories"))
    q = ent(ents, "quest:elder memories")
    assert (q.attr("level_req"), q.attr("start_zone"), q.attr("start_cell")) == (18, "Selbina", "G-10")
    assert q.attr("start_npc") == "Isacio"
    assert edge(edges, "quest:elder memories", "requires", "item:damselfly worm")


def test_previous_quest_is_required():
    _, edges = quests.parse(page_text("Next One", "{{Quest Header\n|Start=[[Bob]]\n|Previous=[[First One]]\n}}"))
    assert edge(edges, "quest:next one", "requires", "quest:first one")


def test_key_item_infobox_keeps_its_params():
    ents, _ = quests.parse(page_text(
        "Airship Pass", "{{Infobox Key Item\n| description = Lets you board.\n| obtained = [[Some Quest]]\n}}"))
    k = ent(ents, "key_item:airship pass")
    assert k.attr("description") == "Lets you board." and k.attr("obtained") == "Some Quest"


def test_rewards_never_create_fake_items(tmp_path):
    pages = _pages(tmp_path, [("Carp Quest", "{{Quest Header\n|Start=[[Bob]]\n|Rewards=[[Moat Carp]]<br>[[Mog Wardrobe]]\n}}")])
    db = tmp_path / "graph.db"
    build.build_graph(pages, db)
    con = sqlite3.connect(db)
    rows = con.execute("select src from edge where rel='reward_of'").fetchall()
    stubs = con.execute("select id from entity where id in ('item:support job','item:mog wardrobe')").fetchall()
    con.close()
    assert ("item:moat carp",) in rows and stubs == []
    assert ("item:mog wardrobe",) not in rows


def test_key_item_infobox_with_name_and_url_params_does_not_fail():
    ents, _ = quests.parse(page_text(
        "Boarding Permit", "{{Infobox Key Item\n| name = Boarding Permit\n| image = x.png\n"
        "| url = elsewhere\n| rank = 3\n| kind = odd\n| horizon = oui\n| description = Lets you board.\n}}"))
    k = ent(ents, "key_item:boarding permit")
    assert k.name == "Boarding Permit" and k.kind == "key_item"
    assert k.attr("description") == "Lets you board."
