from graph_util import edge, ent, page

from jarvis.graph import mobs, zones
from jarvis.graph import wikitext as wt


def test_mob_page_levels_and_drops_per_zone():
    ents, edges = mobs.parse(page("Dancing Weapon"))
    mob = ent(ents, "mob:dancing weapon")
    assert mob.attr("family") == "Evil Weapons" and mob.attr("weaknesses") == ["Fire", "Light"]
    qufim = edge(edges, "mob:dancing weapon", "located_in", "zone:qufim island")
    assert (qufim.attr("level_min"), qufim.attr("level_max"), qufim.attr("aggressive")) == (28, 30, True)
    assert qufim.attr("source") == "mob_page"
    drop = edge(edges, "mob:dancing weapon", "drops", "item:kaiser sword")
    assert drop.attr("zone") == "Qufim Island" and drop.attr("rate") == 5.0


def test_mob_page_without_infobox_is_ignored():
    assert mobs.parse(page("Moat Carp")) == ([], [])


def test_drop_rate_and_aggro_helpers():
    assert wt.drop_rate("{{Hxi Drop Rate|asb=240/1000|0|0}}") == 24.0 and wt.drop_rate("") is None
    assert wt.aggro("A, H, M") and not wt.aggro("H") and not wt.aggro("")


def test_zone_mob_lines_flags():
    _, edges = zones.parse(page("East Ronfaure"))
    bomb = edge(edges, "mob:bomb", "located_in", "zone:east ronfaure")
    assert bomb.attr("aggressive") is True and bomb.attr("regular") is True
    assert edge(edges, "mob:cheval pugil", "located_in", "zone:east ronfaure").attr("fished_up") is True
    assert edge(edges, "mob:carrion worm", "located_in", "zone:east ronfaure").attr("aggressive") is False
