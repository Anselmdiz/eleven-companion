"""Tier 1: the AI translates a question into an intent and names; the code verifies the names."""
from test_graph_facts import g  # noqa: F401

from jarvis import understand as u
from jarvis.llm import estimate_tokens


class JsonLLM:
    def __init__(self, out):
        self.out, self.calls = out, []

    def chat_json(self, messages, schema, timeout_s=2.5, num_predict=120):
        self.calls.append((messages, schema, timeout_s))
        return self.out(messages) if callable(self.out) else self.out


FISH = {"intent": "fish_where", "self_topic": None, "names": ["Moat Carp"], "zone_from": None,
        "zone_to": None, "search": "moat carp fishing", "followup": False}


def test_translate_sends_short_prompt_with_player_and_previous_and_parses():
    llm = JsonLLM(FISH)
    got = u.Translator(llm).translate("c'est où qu'on choppe la moat carp", "fr",
                                      "Player: WAR 30, fishing 10", "Previous: Crayfish")
    assert got.intent == "fish_where" and got.names == ("Moat Carp",) and got.search == "moat carp fishing"
    msgs, schema, timeout = llm.calls[0]
    assert msgs[0]["role"] == "system" and estimate_tokens(msgs[0]["content"]) <= 250
    user = msgs[1]["content"]
    for part in ("choppe la moat carp", "Language: English", "WAR 30", "Crayfish"):
        assert part in user
    assert schema["properties"]["intent"]["enum"] == list(u.INTENTS) and timeout == 2.5


def test_translate_none_without_chat_json_or_on_bad_output():
    class Streamer:
        def stream(self, m, c):
            yield "x"
    assert u.Translator(Streamer()).translate("x", "en", None, None) is None
    assert u.Translator(JsonLLM(None)).translate("x", "en", None, None) is None
    assert u.Translator(JsonLLM({**FISH, "intent": "dance"})).translate("x", "en", None, None) is None
    assert u.Translator(JsonLLM({"names": "oops"})).translate("x", "en", None, None) is None


def test_translate_cache_hits_same_normalised_question():
    llm = JsonLLM(FISH)
    tr = u.Translator(llm)
    tr.translate("Moat Carp ?", "fr", None, None)
    tr.translate("moat carp", "fr", None, None)
    assert len(llm.calls) == 1
    tr.translate("moat carp", "en", None, None)
    assert len(llm.calls) == 2


def test_invented_name_is_ignored(g):
    assert u.verified_ids(g, ("Golden Moat Carp Deluxe",)) == []
    assert u.verified_ids(g, ("moat carp",)) == ["item:moat carp"]
    assert u.verified_ids(g, ("Mote Carp",)) == ["item:moat carp"]  # misheard, still the same name


def _und(**kw):
    return u.Understood(**{**dict(intent="fish_where", self_topic=None, names=("Moat Carp",),
                                  zone_from=None, zone_to=None, search="", followup=False, ms=0.0),
                           **kw})


def test_graph_asked_fish_where_requires_fished_in(g):
    a = u.graph_asked(g, _und())
    assert a.intent == "fish_where" and a.entity_id == "item:moat carp"
    # an item that is not fished: how to get it (the entity decides among "where" intents)
    assert u.graph_asked(g, _und(names=("Saber",))).intent == "obtain"


def test_graph_asked_obtain_and_about_regular_mob(g):
    assert u.graph_asked(g, _und(intent="obtain", names=("Saber",))).entity_id == "item:saber"
    assert u.graph_asked(g, _und(intent="about", names=("Forest Hare",))).kind == "mob"
    assert u.graph_asked(g, _und(intent="danger", names=("Saber",))) is None


def test_graph_asked_route_uses_two_zones(g):
    a = u.graph_asked(g, _und(intent="route", names=(), zone_from="West Ronfaure",
                              zone_to="East Ronfaure"))
    assert a is not None and a.zone_from == "West Ronfaure" and a.zone_to == "East Ronfaure"


def test_self_ok_refuses_another_players_question():
    assert u.self_ok("quel est mon job principale") and u.self_ok("what level am I")
    assert u.self_ok("combien ai-je de gil")
    assert not u.self_ok("quel est son niveau") and not u.self_ok("what level is Kaede")


import pytest as _pt


@_pt.mark.parametrize("q", ["Dis-moi le niveau de Bob", "Tell me Bob's level", "Je voudrais savoir les jobs de Bob",
                            "Quel est le niveau de mon ami Bob ?", "what level is his main job"])
def test_self_ok_refuses_other_players_even_with_me_words(q):
    assert not u.self_ok(q)


@_pt.mark.parametrize("q", ["dis voir à combien je suis monté", "combien j'ai de gils", "c'est quoi mon stuff",
                            "what's my level", "how much gil do I have", "dis-moi mon niveau"])
def test_self_ok_accepts_the_player(q):
    assert u.self_ok(q)


def test_location_intent_mixup_still_finds_the_right_answer(g):
    # the AI says fish_where for a monster, or list_places for a fish: the entity decides
    a = u.graph_asked(g, _und(intent="fish_where", names=("Forest Hare",)))
    assert a is not None and a.entity_id == "mob:forest hare" and a.intent == "about"
    b = u.graph_asked(g, _und(intent="obtain", names=("Moat Carp",)))
    assert b is not None and b.intent in ("obtain", "fish_where")
    c = u.graph_asked(g, _und(intent="about", names=("Saber",)))
    assert c is not None and c.entity_id == "item:saber"


def test_prompt_asks_for_zone_and_monster_names_and_exact_plus_one():
    p = u.PROMPT.lower()
    assert "zone" in p and "monster" in p and "+1" in p and "only a name" in p
