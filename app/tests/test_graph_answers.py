import pytest
from test_graph_facts import g  # noqa: F401  (module fixture: graph over the fixture pages)

from jarvis import graph_answers


@pytest.mark.parametrize("q,titles,intent,name", [
    ("Où est-ce que je peux pêcher la Moat Carp ?", ["Moat Carp"], "fish_where", "Moat Carp"),
    ("Ou est-ce que je peux pécher la mouhatt-carpe ?", [], "fish_where", "Moat Carp"),
    ("where can I get a Bamboo Fishing Rod", ["Bamboo Fishing Rod"], "obtain", "Bamboo Fishing Rod"),
    ("Où trouver une Bamboo Fishing Rod ?", [], "obtain", "Bamboo Fishing Rod"),
    ("Parle-moi de Gold Sword", ["Gold Sword"], "about", "Gold Sword"),
    ("Tell me about West Ronfaure", ["West Ronfaure"], "about", "West Ronfaure"),
    ("Est-ce que Ru'Aun Gardens est dangereux ?", [], "danger", "Ru'Aun Gardens"),
])
def test_understand(g, q, titles, intent, name):
    a = graph_answers.understand(q, "fr", g, titles, None)
    assert a is not None and (a.intent, a.entity_name) == (intent, name)


def test_list_places_follow_up(g):
    a = graph_answers.understand("Je peux me lister tous les endroits où on peut trouver des Moat Carp",
                                 "fr", g, ["Moat Carp"], None)
    assert (a.intent, a.entity_name) == ("list_places", "Moat Carp")
    b = graph_answers.understand("liste-moi tous les endroits", "fr", g, [], "Moat Carp")
    assert (b.intent, b.entity_name) == ("list_places", "Moat Carp")
    c = graph_answers.understand("and where else?", "en", g, [], "Moat Carp")
    assert (c.intent, c.entity_name) == ("list_places", "Moat Carp")


def test_a_new_name_wins_over_the_previous_one(g):
    a = graph_answers.understand("où trouver une Bamboo Fishing Rod", "fr", g, [], "Moat Carp")
    assert a.entity_name == "Bamboo Fishing Rod"


def test_route_between_two_zones(g):
    a = graph_answers.understand("comment aller de West Ronfaure à East Ronfaure", "fr", g, [], None)
    assert (a.intent, a.zone_from, a.zone_to) == ("route", "West Ronfaure", "East Ronfaure")
    assert graph_answers.understand("how do I get to East Ronfaure", "en", g, [], None) is None


@pytest.mark.parametrize("q", ["how does treasure hunter work", "what is treasure hunter",
                               "explique le skillchain", "c'est quoi le meilleur sort pour WHM",
                               "liste des quêtes de Bastok", "Quel est mon niveau ?",
                               "comment avoir le job Ninja"])
def test_not_captured(g, q):
    assert graph_answers.understand(q, "fr", g, [], None) is None


def test_about_needs_the_name_alone(g):
    assert graph_answers.understand("c'est quoi le meilleur endroit pour Gold Sword", "fr", g,
                                    ["Gold Sword"], None) is None


from jarvis.graph import facts, store  # noqa: E402


def _spot(g, zone):
    return next(s for s in facts.fishing_spots(g, "item:moat carp") if s.where == zone)


def test_dangerous_zone_ranks_after_every_safe_and_unknown_zone(g):
    p = graph_answers.Player(39, "WHM", {"WHM": 39}, {"Fishing": 12}, None)
    ranked = [s.where for s in graph_answers.rank_sources(g, facts.fishing_spots(g, "item:moat carp"), p)]
    assert ranked[0] == "West Ronfaure"  # open and safe beats unknown
    others = [z for z in ranked if z != "Ru'Aun Gardens"]
    assert ranked[-1] == "Ru'Aun Gardens" and len(others) == len(ranked) - 1


def test_danger_tiers(g):
    tier = graph_answers.danger_tier
    assert tier(g, "West Ronfaure", 39) == 0
    assert tier(g, "Davoi", 39) == 1             # no mob data: unknown
    assert tier(g, "Ru'Aun Gardens", 39) == 2
    assert tier(g, "Ru'Aun Gardens", 72) == 1    # 74 is within level + 5
    assert tier(g, "West Ronfaure", None) == 0 and tier(g, "Ru'Aun Gardens", None) == 1


def test_cap_warning_is_blocking_and_unknown_cap_is_said(g):
    asked = graph_answers.understand("où pêcher la Moat Carp", "fr", g, ["Moat Carp"], None)
    best = _spot(g, "West Ronfaure")
    w = graph_answers.checks(g, asked, best, graph_answers.Player(39, "WHM", {}, {"Fishing": 5}, None))
    assert w[0].key == "g_warn_cap" and w[0].blocking and w[0].values["cap"] == 11
    w = graph_answers.checks(g, asked, best, graph_answers.Player(39, "WHM", {}, {}, None))
    keys = [x.key for x in w]
    assert "g_warn_cap_unknown" in keys and "g_warn_danger" not in keys and "g_warn_horizon" not in keys


def test_danger_and_horizon_warnings(g):
    asked = graph_answers.understand("où pêcher la Moat Carp", "fr", g, ["Moat Carp"], None)
    p = graph_answers.Player(39, "WHM", {}, {"Fishing": 20}, None)
    assert [x.key for x in graph_answers.checks(g, asked, _spot(g, "Ru'Aun Gardens"), p)] == ["g_warn_danger"]
    assert [x.key for x in graph_answers.checks(g, asked, _spot(g, "Davoi"), p)] == ["g_warn_horizon"]


def test_level_rare_ex_and_budget_warnings(g):
    asked = graph_answers.understand("où trouver une Gold Sword", "fr", g, ["Gold Sword"], None)
    keys = [x.key for x in graph_answers.checks(g, asked, None, graph_answers.Player(39, "WAR", {}, {}, None))]
    assert keys[0] == "g_warn_level"
    asked = graph_answers.understand("où trouver une Bamboo Fishing Rod", "fr", g, [], None)
    shop = next(s for s in facts.sources_of(g, "item:bamboo fishing rod") if s.kind == "merchant")
    keys = [x.key for x in graph_answers.checks(g, asked, shop, graph_answers.Player(39, "WAR", {}, {}, 100))]
    assert "g_warn_budget" in keys
    keys = [x.key for x in graph_answers.checks(g, asked, shop, graph_answers.Player(39, "WAR", {}, {}, None))]
    assert "g_warn_budget" not in keys


def test_quest_access_warning(g):
    asked = graph_answers.Asked("about", "quest:ayame and kaede", "Ayame and Kaede", "quest")
    w = graph_answers.checks(g, asked, None, graph_answers.Player(20, "WAR", {}, {}, None))
    acc = [x for x in w if x.key == "g_warn_access"]
    assert acc and "30" in acc[0].values["need"] and "Strangely Shaped Coral" in acc[0].values["need"]


def _p(level=39, fishing=12, gil=None):
    return graph_answers.Player(level, "WHM", {}, {"Fishing": fishing} if fishing is not None else {}, gil)


def test_reply_fish_where_speaks_a_safe_zone_cap_and_gear(g):
    asked = graph_answers.understand("Où pêcher la Moat Carp ?", "fr", g, ["Moat Carp"], None)
    r = graph_answers.reply(g, asked, _p(), "fr")
    spoken = " ".join(r.say)
    assert "West Ronfaure" in r.say[0] and "Ru'Aun Gardens" not in r.say[0]
    assert "11" in spoken and "Little Worm" in spoken and len(r.say) == 2
    assert r.detail_md.count("\n- ") >= 25 and r.map_zone == "West Ronfaure" and r.entity == "Moat Carp"
    assert ("Moat Carp", "https://horizonffxi.wiki/Moat_Carp") in r.sources


def test_reply_blocking_warning_comes_first(g):
    asked = graph_answers.understand("Où pêcher la Moat Carp ?", "fr", g, ["Moat Carp"], None)
    r = graph_answers.reply(g, asked, _p(fishing=3), "fr")
    assert r.say[0].startswith("Careful") and "11" in r.say[0]
    r = graph_answers.reply(g, asked, _p(fishing=None), "fr")
    assert "fishing" in r.say[-1] and len(r.say) == 3  # unknown level said after the answer


def test_list_places_says_the_count(g):
    asked = graph_answers.understand("liste-moi tous les endroits", "fr", g, [], "Moat Carp")
    r = graph_answers.reply(g, asked, graph_answers.Player(), "fr")
    assert any(ch.isdigit() for ch in r.say[0]) and "West Ronfaure" in r.say[0]
    assert r.detail_md.count("\n- ") >= 25


def test_obtain_says_the_simplest_way(g):
    asked = graph_answers.understand("where can I get a Bamboo Fishing Rod", "en", g, [], None)
    r = graph_answers.reply(g, asked, graph_answers.Player(39), "en")
    assert r.say[0].startswith("The simplest way to get Bamboo Fishing Rod")
    assert "Woodworking" in r.detail_md and "Goblin Fisher" in r.detail_md


def test_about_zone(g):
    r = graph_answers.reply(g, graph_answers.understand("Tell me about West Ronfaure", "en", g,
                                                        ["West Ronfaure"], None), graph_answers.Player(), "en")
    assert "West Ronfaure" in r.say[0] and "1" in r.say[0]


@pytest.mark.parametrize("q,titles", [("tell me about Ayame and Kaede", ["Ayame and Kaede"]),
                                      ("tell me about Abraxas", ["Abraxas"]),
                                      ("parle-moi de Kaede", ["Kaede"])])
def test_lore_of_quests_mobs_and_npcs_stays_on_the_wiki_path(g, q, titles):
    assert graph_answers.understand(q, "en", g, titles, None) is None


def test_danger_and_route_replies(g):
    a = graph_answers.understand("Est-ce que Ru'Aun Gardens est dangereux ?", "fr", g, [], None)
    assert "dangerous" in graph_answers.reply(g, a, _p(), "fr").say[0]
    assert "fine at your level" in graph_answers.reply(g, a, _p(level=75), "fr").say[0]
    a = graph_answers.understand("comment aller de West Ronfaure à La Theine Plateau", "fr", g, [], None)
    r = graph_answers.reply(g, a, _p(), "fr")
    assert r is not None and "La Theine Plateau" in r.say[0]


def test_unknown_zone_danger_gives_no_reply(g):
    a = graph_answers.Asked("danger", "zone:davoi", "Davoi", "zone")
    assert graph_answers.reply(g, a, _p(), "fr") is None


def test_about_a_city_without_monsters(g):
    a = graph_answers.understand("Tell me about Lower Jeuno", "en", g, ["Lower Jeuno"], None)
    r = graph_answers.reply(g, a, graph_answers.Player(), "en")
    assert r is not None and "Lower Jeuno" in r.say[0]



@pytest.mark.parametrize("q,titles", [
    ("how do I get to Jeuno?", []), ("comment obtenir plus d'xp ?", []),
    ("where can I get experience points?", ["Experience Points"]),
    ("comment obtenir le Treasure Hunter ?", ["Treasure Hunter"]),
    ("quelles sont toutes les zones pour monter niveau 30 ?", []),
    ("how do I catch up on missions?", []), ("where can I fish krayfich?", [])])
def test_unrelated_question_never_inherits_the_previous_item(g, q, titles):
    assert graph_answers.understand(q, "en", g, titles, "Moat Carp") is None


def test_short_name_inside_a_phrase_does_not_win(g, tmp_path):
    from jarvis.graph.query import Graph
    from jarvis.graph.store import Entity, GraphWriter
    w = GraphWriter(tmp_path / "r.db")
    w.add([Entity.make("item", "Rod", page_title="Rod", level=22, auction_category="Weapons > Clubs")], [])
    w.finish({})
    small = Graph(tmp_path / "r.db")
    try:
        assert graph_answers.understand("how do I get a good fishing rod?", "en", small, [], None) is None
        assert graph_answers.understand("where can I get a Rod?", "en", small, [], None).entity_name == "Rod"
    finally:
        small.close()


def test_danger_close_or_unknown_level_is_never_called_fine(g):
    a = graph_answers.understand("Is Ru'Aun Gardens safe?", "en", g, [], None)
    assert "fine" not in graph_answers.reply(g, a, graph_answers.Player(), "en").say[0]
    assert "fine" not in graph_answers.reply(g, a, graph_answers.Player(72), "en").say[0]
    assert "fine" in graph_answers.reply(g, a, graph_answers.Player(75), "en").say[0]


def test_swap_uses_only_the_exact_new_name(g):
    q = "Ou est-ce que je peux pécher la mouhatt-carpe (Nosuchfish)?"
    assert graph_answers.understand(q, "fr", g, ["Nosuchfish"], None) is not None  # fuzzy: the old fish
    assert graph_answers.understand(q, "fr", g, ["Nosuchfish"], None, fuzzy=False) is None
    a = graph_answers.understand("Où pêcher la Crayfish ?", "fr", g, ["Crayfish"], None, fuzzy=False)
    assert a.entity_name == "Crayfish"


def test_rare_only_is_not_called_untradable(g):
    from jarvis.graph.store import Entity, GraphWriter  # noqa: F401
    asked = graph_answers.Asked("obtain", "item:gold sword", "Gold Sword", "item")
    keys = [w.key for w in graph_answers.checks(g, asked, None, graph_answers.Player(75))]
    ent = g.get("item:gold sword")
    if ent.attr("ex"):
        assert "g_warn_ex" in keys
    elif ent.attr("rare"):
        assert "g_warn_rare" in keys and "g_warn_ex" not in keys


def test_no_path_goes_back_to_the_wiki(g):
    a = graph_answers.Asked("route", "zone:ru'aun gardens", "Ru'Aun Gardens", "zone", "West Ronfaure", "Ru'Aun Gardens")
    assert graph_answers.reply(g, a, graph_answers.Player(), "en") is None


def test_about_a_regular_mob_answers_from_the_graph(g):
    a = graph_answers.understand("Parle-moi de Ruaun Test Warder", "fr", g, [], None)
    assert a is not None and a.kind == "mob"
    r = graph_answers.reply(g, a, _p(), "fr")
    assert "Ru'Aun Gardens" in r.say[0] and "aggressive" in r.say[0] and "level 70-75" in r.say[0]


@pytest.fixture()
def towns(tmp_path):
    from jarvis.graph.query import Graph
    from jarvis.graph.store import Entity, GraphWriter
    w = GraphWriter(tmp_path / "t.db")
    w.add([Entity.make("zone", "Selbina", page_title="Selbina", type="City"),
           Entity.make("zone", "Waughroon Shrine", page_title="Waughroon Shrine", type="Battlefield"),
           Entity.make("zone", "Nowhere Caves", page_title="Nowhere Caves", type="Dungeon")], [])
    w.finish({})
    gg = Graph(tmp_path / "t.db")
    yield gg
    gg.close()


def test_danger_of_a_town_and_an_arena(towns):
    a = graph_answers.Asked("danger", "zone:selbina", "Selbina", "zone")
    assert "town" in graph_answers.reply(towns, a, _p(), "fr").say[0]
    a = graph_answers.Asked("danger", "zone:waughroon shrine", "Waughroon Shrine", "zone")
    assert "battlefield" in graph_answers.reply(towns, a, _p(), "fr").say[0]
    a = graph_answers.Asked("danger", "zone:nowhere caves", "Nowhere Caves", "zone")
    assert graph_answers.reply(towns, a, _p(), "fr") is None  # unknown: the wiki path answers


@pytest.mark.parametrize("q,lang", [("Où se trouvent les Moat Carp ?", "fr"), ("Où est la Moat Carp ?", "fr"),
                                    ("Where are Moat Carp?", "en"), ("where is the moat carp", "en")])
def test_where_is_a_fish_gives_its_fishing_spots(g, q, lang):
    a = graph_answers.understand(q, lang, g, [], None)
    assert a is not None and a.intent == "fish_where" and a.entity_id == "item:moat carp"


def test_where_is_a_regular_mob(g):
    a = graph_answers.understand("Où se trouve Ruaun Test Warder ?", "fr", g, [], None)
    assert a is not None and a.entity_id == "mob:ruaun test warder"


def test_or_between_two_names_is_not_where(g):
    assert graph_answers.understand("Moat Carp ou Crayfish, laquelle est la meilleure ?", "fr", g, [], None) is None


@pytest.mark.parametrize("q", ["Moat Carp", "moat carp ?", "Et la Moat Carp ?"])
def test_a_name_alone_is_where_to_find_it(g, q):
    a = graph_answers.understand(q, "fr", g, [], None)
    assert a is not None and a.intent == "fish_where" and a.entity_id == "item:moat carp"


def test_a_name_inside_a_question_is_not_a_bare_name(g):
    assert graph_answers.understand("Moat Carp, c'est bon à manger ?", "fr", g, [], None) is None
