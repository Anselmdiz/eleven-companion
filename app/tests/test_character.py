"""Task 4c: player character context (public HorizonXI API, synthetic fixtures, no network)."""
import json
import threading
import time
from pathlib import Path

import httpx

from jarvis.answer import Answerer, Detail, Say
from jarvis.config import Config, load_config
from jarvis.knowledge.clean import Chunk
from jarvis.knowledge.index import Passage
from jarvis.prompts import build_messages
from jarvis.router import Route, route, self_question
from jarvis.texts import say
from jarvis.tools.character import (CharacterClient, CharacterInfo, character_context,
                                    check_character, equipment_name, parse_character)

FIX = Path(__file__).parent / "fixtures"
PROFILE = json.loads((FIX / "char_profile.json").read_text(encoding="utf-8"))
EQUIP = json.loads((FIX / "char_equip.json").read_text(encoding="utf-8"))


def api(calls=None, profile=PROFILE, equip=EQUIP):
    def handler(req: httpx.Request) -> httpx.Response:
        if calls is not None:
            calls.append(req)
        path = req.url.path
        if path.endswith("/chars/Testaroo/equip"):
            return httpx.Response(200, json=equip)
        if path.endswith("/chars/Testaroo"):
            return httpx.Response(200, json=profile)
        return httpx.Response(404, json={"error": "not found"})
    return httpx.Client(transport=httpx.MockTransport(handler))


def P():
    return Passage(Chunk("Moat Carp", "https://x/Moat_Carp", "Fishing", "Moat Carp is fished in Bastok Markets.", 1), 0.05)


def INFO(**kw):
    base = dict(name="Testaroo", main_job="WHM", main_level=39, sub_job="BLM", sub_level=19,
                jobs={"WAR": 1, "WHM": 39, "BLM": 31, "RDM": 8}, nation="San d'Oria",
                rank="Rank 3", equipment={"main": "Yew Wand +1", "body": "Baron's Saio"})
    base.update(kw)
    return CharacterInfo(**base)


class StubChar:
    """What Answerer needs from a CharacterClient."""

    def __init__(self, info, name="Testaroo"):
        self.name, self.info = name, info
        self.prefetched = 0

    def peek(self):
        return self.info

    def prefetch(self):
        self.prefetched += 1

    def get(self, timeout=2.0):
        return self.info


class NoLLM:
    calls = 0

    def stream(self, messages, cancel):
        NoLLM.calls += 1
        raise AssertionError("the LLM must not be called")


class EchoLLM:
    def __init__(self):
        self.messages = None

    def stream(self, messages, cancel):
        self.messages = messages
        yield "At your level, fish in West Ronfaure."


def run(a, q, lang="en"):
    return list(a.run(q, lang, threading.Event()))


def spoken(evs):
    return " ".join(e.text for e in evs if isinstance(e, Say))


# ---- parsing ---------------------------------------------------------------------
def test_parse_profile_and_equip():
    info = CharacterClient("Testaroo", client=api()).get()
    assert info is not None
    assert (info.name, info.main_job, info.main_level, info.sub_job, info.sub_level) == \
        ("Testaroo", "WHM", 39, "BLM", 19)
    assert info.jobs["BLM"] == 31 and info.jobs["RDM"] == 8 and "PLD" not in info.jobs
    assert info.nation == "San d'Oria" and info.rank == "Rank 3"
    assert info.equipment["main"] == "Yew Wand +1"
    assert "sub" not in info.equipment and "neck" not in info.equipment  # empty slots
    assert info.job_string == "WHM 39/BLM 19"


def test_parse_without_sub_job():
    p = dict(PROFILE, jobString="WHM 39")
    info = parse_character(p, None)
    assert info.sub_job is None and info.sub_level is None and info.equipment == {}


def test_equipment_snake_to_title():
    def match(name):  # what WikiIndex.match_title would give back (best fuzzy title)
        best = {"barons saio": "Baron's Saio", "san dorian ring": "San d'Orian Ring",
                "yew wand +1": "Yew Wand +1", "silver hairpin": "Silver Hairband"}
        return best.get(name.lower())

    assert equipment_name("barons_saio", match) == "Baron's Saio"
    assert equipment_name("san_dorian_ring", match) == "San d'Orian Ring"
    assert equipment_name("barons_saio") == "Barons Saio"
    assert equipment_name("ball_of_insect_paste") == "Ball of Insect Paste"
    # a different title that only looks alike is never used
    assert equipment_name("silver_hairpin", match) == "Silver Hairpin"


def test_offline_returns_none_fast():
    def down(req):
        raise httpx.ConnectError("offline", request=req)
    c = CharacterClient("Testaroo", client=httpx.Client(transport=httpx.MockTransport(down)))
    t0 = time.perf_counter()
    assert c.get() is None
    assert time.perf_counter() - t0 <= 2.2


def test_slow_api_returns_none_within_timeout():
    release = threading.Event()

    def slow(req):
        release.wait(5)
        return httpx.Response(200, json=PROFILE)
    import inspect
    # the brief's bound (<= 2.2 s) rests on this default; the wait itself is checked on a
    # short timeout with a wide margin, so a loaded machine cannot make it flaky
    assert inspect.signature(CharacterClient.get).parameters["timeout"].default == 2.0
    c = CharacterClient("Testaroo", client=httpx.Client(transport=httpx.MockTransport(slow)))
    t0 = time.perf_counter()
    try:
        assert c.get(timeout=0.2) is None  # the API never answered: no blocking past timeout
        assert time.perf_counter() - t0 < 1.0
        assert c._thread.is_alive()  # still waiting in the background, not on the caller
    finally:
        release.set()


def test_unknown_or_empty_name_is_none():
    assert CharacterClient("", client=api()).get() is None
    assert CharacterClient("Nobody", client=api()).get() is None
    calls = []
    assert CharacterClient("../crafts", client=api(calls)).get() is None
    assert calls == []  # never sent: not a character name


def test_cached_for_five_minutes():
    calls, now = [], [1000.0]
    c = CharacterClient("Testaroo", client=api(calls), clock=lambda: now[0])
    assert c.get() is not None
    n = len(calls)
    now[0] += 299
    assert c.get() is not None and len(calls) == n
    now[0] += 2
    assert c.get() is not None and len(calls) == 2 * n


def test_only_public_routes_and_user_agent():
    calls = []
    CharacterClient("Testaroo", client=api(calls)).get()
    paths = [r.url.path for r in calls]
    assert paths == ["/api/v1/chars/Testaroo", "/api/v1/chars/Testaroo/equip"]
    assert all(r.headers["user-agent"] == "JarvisHorizonLocal/0.1" for r in calls)
    assert all("authorization" not in r.headers for r in calls)


def test_check_character_gives_job_string():
    assert check_character("Testaroo", client=api()) == "WHM 39/BLM 19"
    assert check_character("Nobody", client=api()) is None


def test_character_context_jobs_only():
    """The LLM gets jobs and levels only: no gear, no nation (it attributed stats to them)."""
    ctx = character_context(INFO())
    lines = ctx.splitlines()
    assert len(lines) == 1
    assert lines[0] == "Player: WHM 39 / BLM 19 (support level only). Trained levels: BLM 31, RDM 8."
    assert "San d'Oria" not in ctx and "Yew Wand" not in ctx and "Equipped" not in ctx
    assert len(lines[0]) <= 200


def test_config_character_name(tmp_path):
    assert Config().character_name == ""
    p = tmp_path / "config.toml"
    p.write_text('character_name = "Testaroo"\n')
    assert load_config(p).character_name == "Testaroo"


# ---- router ----------------------------------------------------------------------
def test_self_questions_detected():
    for q, topic in [("What level am I?", "level"), ("what's my level", "level"),
                     ("What are my jobs?", "jobs"), ("What am I wearing?", "equip"),
                     ("Quel est mon niveau ?", "level"), ("mes jobs", "jobs"),
                     ("Mon équipement", "equip"), ("Jarvis, what is my gear?", "equip")]:
        assert self_question(q) == topic, q
    for q in ("What level do I need to wear the Scorpion Harness?",
              "What can I fight at my level?", "Where can I fish Moat Carp?",
              "Quel équipement pour un WHM 39 ?"):
        assert self_question(q) is None, q


def test_route_self_before_index():
    r = route("What level am I?", index=None)
    assert r.kind == "self" and r.item == "level"


def test_rodeur_is_a_job_name():
    class Ix:
        def match_title(self, *a, **k):
            return None

        def search(self, q, k=4):
            return []
    assert route("Quelle est la meilleure arme pour un rôdeur ?", Ix()).kind != "clarify"


# ---- answer ----------------------------------------------------------------------
def test_my_level_answered_without_llm():
    NoLLM.calls = 0
    a = Answerer(None, NoLLM(), Config(character_name="Testaroo"),
                 router=lambda q, ix, **kw: Route("self", "level"), character=StubChar(INFO()))
    evs = run(a, "What level am I?")
    assert NoLLM.calls == 0
    text = spoken(evs)
    assert "WHM" in text and "39" in text and "BLM" in text
    fr = spoken(run(a, "Quel est mon niveau ?", "fr"))
    assert "WHM 39" in fr and "You" in fr


def test_trained_job_level_and_support_followups():
    a = Answerer(None, NoLLM(), Config(character_name="Testaroo"), character=StubChar(INFO()))
    for q, lang in [("C'est quoi mon level de Black Mage ?", "fr"),
                    ("Je suis quel niveau en mage noir ?", "fr"),
                    ("What's my BLM level?", "en"), ("What level is my Black Mage?", "en"),
                    ("What level am I on BLM?", "en"), ("Mon BLM est niveau combien ?", "fr")]:
        result = spoken(run(a, q, lang))
        assert "Black Mage" in result and "31" in result and "19" not in result, (q, result)
    assert "19" in spoken(run(a, "Et en subjob ?", "fr"))
    assert "31" in spoken(run(a, "Et son vrai niveau ?", "fr"))
    assert "31" in spoken(run(a, "Et le BLM ?", "fr"))
    assert "31" in spoken(run(a, "C’est quoi le niveau de mon Black Mage ?", "fr"))
    assert "31" in spoken(run(a, "Mon Black Mage est quel level ?", "fr"))
    assert "8" in spoken(run(a, "Et mon RDM ?", "fr"))
    assert "1" in spoken(run(a, "And WAR?"))
    assert "19" in spoken(run(a, "What's my Black Mage level as a subjob?"))
    assert "31" in spoken(run(a, "What's my Black Mage's actual level?"))
    assert "31" in spoken(run(a, "C'est quoi mon niveau de B L M ?", "fr"))
    assert "Yew Wand" in spoken(run(a, "Et ma main hand ?", "fr"))
    assert "31" in spoken(run(a, "Et mon niveau en Black Mage ?", "fr"))


def test_absent_trained_level_never_inferred_from_support():
    a = Answerer(None, NoLLM(), Config(character_name="Testaroo"),
                 character=StubChar(INFO(jobs={"WHM": 39})))
    result = spoken(run(a, "Quel est mon niveau de BLM ?", "fr"))
    assert "Black Mage" in result and "19" not in result and "profile" in result


def test_job_lookup_leaves_advice_to_wiki():
    from jarvis.tools.character import job_lookup
    for q in ("What level do I need for Black Mage?", "How do I level my BLM?",
              "Quel niveau pour Ninja ?", "Mon BLM peut équiper quoi à mon niveau ?"):
        assert not job_lookup(q)


def test_my_jobs_and_equipment():
    a = Answerer(None, NoLLM(), Config(character_name="Testaroo"),
                 router=lambda q, ix, **kw: Route("self", "jobs"), character=StubChar(INFO()))
    jobs = spoken(run(a, "What are my jobs?"))
    assert "RDM 8" in jobs and "BLM 31" in jobs and "BLM 19" not in jobs
    assert "31" in spoken(run(a, "Et Black Mage ?", "fr"))
    a.router = lambda q, ix, **kw: Route("self", "equip")
    evs = run(a, "What am I wearing?")
    assert "Yew Wand +1" in spoken(evs)
    assert "(" not in spoken(evs) and "chat" not in spoken(evs)
    assert any(isinstance(e, Detail) and "Baron's Saio" in e.markdown for e in evs)


def test_no_name_says_character_missing():
    assert say("character_missing", "en") == "Set your character name in the settings first."
    assert say("character_missing", "fr") == \
        "Set your character name in the settings first."
    a = Answerer(None, NoLLM(), Config(), router=lambda q, ix, **kw: Route("self", "level"),
                 character=None)
    assert spoken(run(a, "What level am I?")) == say("character_missing", "en")
    a2 = Answerer(None, NoLLM(), Config(), router=lambda q, ix, **kw: Route("self", "level"),
                  character=StubChar(None, name=""))
    assert spoken(run(a2, "Quel est mon niveau ?", "fr")) == say("character_missing", "fr")


def test_character_unreachable_is_said():
    a = Answerer(None, NoLLM(), Config(character_name="Testaroo"),
                 router=lambda q, ix, **kw: Route("self", "level"), character=StubChar(None))
    assert spoken(run(a, "What level am I?")) == say("character_unavailable", "en")


def test_prompt_includes_player_context_when_available():
    from jarvis.prompts import SYSTEM_PROMPT
    msgs = build_messages("best sword?", "en", [P()], player=character_context(INFO()))
    assert msgs[0]["content"] == SYSTEM_PROMPT  # static: Ollama KV cache reuse
    assert "Player context" in SYSTEM_PROMPT and "never" in SYSTEM_PROMPT.lower()
    assert "Player context:\nPlayer: WHM 39 / BLM 19" in msgs[1]["content"]
    assert "Player context" not in build_messages("q", "en", [P()])[1]["content"]
    # through the Answerer: the cached info goes into the prompt, prefetch is started
    llm, ch = EchoLLM(), StubChar(INFO())
    seen = {}

    def router(q, ix, has_character_context=False):
        seen["ctx"] = has_character_context
        return Route("wiki", None, [P()])
    a = Answerer(None, llm, Config(character_name="Testaroo"), router=router, character=ch)
    run(a, "What is the best sword?")
    assert seen["ctx"] is True and ch.prefetched >= 1
    assert "Player: WHM 39 / BLM 19" in llm.messages[1]["content"]


def test_no_character_context_keeps_two_arg_router():
    llm = EchoLLM()
    a = Answerer(None, llm, Config(), router=lambda q, ix: Route("wiki", None, [P()]))
    assert "West Ronfaure" in spoken(run(a, "where to fish"))
    assert "Player context" not in llm.messages[1]["content"]


# ---- fix round 1 -------------------------------------------------------------------
SELF_CASES = {
    "rank": ["What's my rank?", "What rank am I?", "What's my nation rank?",
             "I mean, the rank, you know, like to do the missions and stuff, like what's my rank level?",
             "Quel est mon rang ?", "C'est quoi mon rank ?", "Je suis rang combien ?",
             "Quel est mon rang de nation ?", "What's my current rank number?"],
    "nation": ["What is my nation?", "Quelle est ma nation ?"],
    "level": ["What level am I?", "what lvl am i", "What's my level?", "whats my level",
              "what is my level", "my level?", "What level is my WHM?",
              "What level is my character?", "What's my main job level?",
              "what's my sub job level", "Quel est mon niveau ?", "quel est mon level",
              "mon lvl", "Mon niveau ?", "je suis quel niveau", "Je suis à quel niveau ?",
              "J'ai quel niveau ?", "Quel niveau suis-je ?", "C'est quoi mon niveau ?",
              "Jarvis, what level am I?", "Hey Jarvis what's my level", "Dis-moi mon niveau",
              "what level am I right now"],
    "jobs": ["What are my jobs?", "what is my job", "whats my job", "my jobs",
             "What jobs do I have?", "what's my sub job", "what's my subjob",
             "What is my main job?", "which jobs do I have", "list my jobs",
             "Quels sont mes jobs ?", "mes jobs", "c'est quoi mon job", "mon job",
             "Quel est mon job principal ?", "mes métiers", "quel est mon sub",
             "quel est mon job de soutien"],
    "equip": ["What am I wearing?", "what's my gear", "my gear", "my equipment",
              "What do I have equipped?", "what am I wearing right now", "Mon équipement",
              "mon stuff", "Qu'est-ce que je porte ?", "je porte quoi",
              "quel est mon équipement", "c'est quoi mon stuff"],
    "weapon": ["what weapon am I using", "What's my weapon?", "Quelle est mon arme ?",
               "mon arme"],
}
ADVICE = ["What level do I need to wear the Scorpion Harness?", "What can I fight at my level?",
          "Where can I fish Moat Carp?", "Quel équipement pour un WHM 39 ?",
          "my level is 30, where should I level?", "What gear should I buy at my level?",
          "Can I wear the Scorpion Harness at my level?", "Quel niveau pour Ninja ?",
          "mon niveau est 39, où xp ?", "Quel est mon niveau de pêche ?",
          "what's my fishing level", "What level is my fishing skill?",
          "what's my level of fame", "quel est mon niveau de fame en Bastok",
          "What's my Fishing rank?", "Which rank do I need?", "Mes jobs sont-ils bons pour Kuftal ?",
          "my gear sucks", "My equipment is broken", "what's my best job for soloing",
          "Mon stuff est-il bon ?", "Is my gear good?",
          "what level am I supposed to be for Qufim",
          "what level am I allowed to do Ayame and Kaede",
          "Is my body armor better than the Scorpion Harness?"]


def test_self_question_variants():
    for topic, qs in SELF_CASES.items():
        for q in qs:
            assert self_question(q) == topic, q
    for q in ADVICE:
        assert self_question(q) is None, q


def test_gear_all_slots_and_pair_followups_never_search():
    from jarvis.tools.character import SLOTS
    equipped = {slot: "Test " + slot for slot in SLOTS}
    char = StubChar(INFO(equipment=equipped))
    calls = []
    def reject(q, *args, **kwargs):
        calls.append(q)
        raise AssertionError("Profile reads must bypass the router")
    a = Answerer(None, NoLLM(), Config(character_name="Testaroo"), character=char, router=reject)
    assert "Test body" in spoken(run(a, "Bon ben je porte quoi comme équipement ?", "fr"))
    for q in ["C'est quoi que j'ai comme ring ?", "et mes bagues ?", "Quels anneaux je porte ?",
              "Et comme bagues, tu peux me dire ce que j'ai ?", "Bon, c'est quoi mes rings ?",
              "Which rings am I wearing?", "J’ai quoi comme rings actuellement ?"]:
        text = spoken(run(a, q, "fr"))
        assert "Test ring1" in text and "Test ring2" in text, q
    assert spoken(run(a, "Et le deuxième ?", "fr")) == "Your second ring is Test ring2."
    assert "Test ring1" in spoken(run(a, "Et l'autre ?", "fr"))
    for q in ["Et les earrings ?", "Quelles boucles d’oreilles j’ai ?", "What earrings do I have on?"]:
        text = spoken(run(a, q, "fr"))
        assert "Test ear1" in text and "Test ear2" in text, q
    for slot in SLOTS:
        assert equipped[slot] in spoken(run(a, f"J'ai quoi dans le slot {slot} ?", "fr")), slot
    for name, slot in [("bouclier","sub"), ("casque","head"), ("torse","body"), ("gants","hands"),
                       ("jambes","legs"), ("bottes","feet"), ("ceinture","waist"), ("cape","back"),
                       ("collier","neck"), ("munitions","ammo"), ("arme à distance","ranged"),
                       ("canne à pêche","ranged"), ("bague numéro 2","ring2"), ("première boucle d'oreille","ear1")]:
        assert equipped[slot] in spoken(run(a, f"Et comme {name} ?", "fr")), name
    char.info = INFO(equipment={"ring2": "Test Band"})
    assert "Test Band" in spoken(run(a, "c'est quoi mes rings ?", "fr"))
    assert "profil" in spoken(run(a, "Et ring 1 ?", "fr")).lower()
    assert "Test Band" in spoken(run(a, "Et la deuxième ?", "fr"))
    assert not calls


def test_ring_level_assessment_uses_current_job_and_wiki(tmp_path):
    from jarvis.knowledge.index import WikiIndex
    from tests.test_index import fake_embed
    def ring(title, level, jobs, value):
        return Chunk(title, "https://horizonffxi.wiki/" + title.replace(" ", "_"), "Statistics",
                     f"{title} - Statistics\ntype: Armor\nslot: Ring\nlevel: {level}\njobs: {jobs}\n"
                     f"stats: Mnd +{value}\nOther Uses:\nresale price: 100 gil", 1)
    ix = WikiIndex(tmp_path / "rings.db", fake_embed)
    ix.build([ring("Test Ring", 15, "WHM", 2), ring("Better Ring", 38, "WHM", 3),
              ring("Wrong Job Ring", 30, "BLM", 10)])
    char = StubChar(INFO(equipment={"ring1": "Test Ring", "ring2": "Unlisted Band"}))
    a = Answerer(ix, NoLLM(), Config(character_name="Testaroo"), character=char)
    run(a, "J'ai quoi comme ring ?", "fr")
    ev = run(a, "Et pour mon level, c’est bien ?", "fr")
    text = spoken(ev)
    assert "Test Ring" in text and "15" in text and "WHM" in text and "39" in text
    assert "Unlisted Band" in text and "Better Ring" in text and "Wrong Job Ring" not in text
    assert "Better Ring" in spoken(run(a, "Comment les améliorer ?", "fr"))
    char.info = INFO(main_level=10, equipment={"ring1": "Test Ring"})
    ev = run(a, "Is my first ring good for my level?")
    assert "10" in spoken(ev) and "15" in spoken(ev) and "Test Ring" in spoken(ev)
    assert "Better Ring" not in spoken(ev)


def test_gear_followup_scope():
    from jarvis import gear
    from jarvis.conversation import TurnRecord
    prior = TurnRecord("My main hand?", "en", "gear", entity="Test Wand", gear_slot="main")
    for q in ["How do I improve my fishing?", "Comment améliorer ma réputation ?", "Upgrade my job",
              "Can I equip this weapon?", "What is the best weapon?", "Is my weapon better than this?",
              "How can I upgrade my armor skill?", "What level is my weapon?", "How do I improve my crafting?"]:
        assert gear.request(q, prior) is None, q
    assert gear.request("How can I upgrade it?", None) is None
    for q in ["Comment l'améliorer ?", "Qu'est-ce que je peux faire pour améliorer ?", "How can I upgrade it?",
              "Et pour avoir mieux ?", "Donne-moi une route de progression", "What can I do to improve?"]:
        assert gear.request(q, prior) == ("main", True), q
    assert gear.request("Qu’est-ce que j’ai comme équipement ?", None) == ("all", False)
    assert gear.request("Qu'est-ce que j'ai en off hand ?", None) == ("sub", False)
    assert gear.request("Et mes bagues ?", None) == ("ring", False)
    assert gear.request("And my gloves?", None) == ("hands", False)
    assert gear.request("Et mon niveau en Black Mage ?", prior) is None


def test_equipped_slot_and_verified_progression(tmp_path):
    from jarvis.knowledge.index import WikiIndex
    from tests.test_index import fake_embed

    def item(name, lv, mnd, job="WHM", kind="Clubs", rank=1, bonus=""):
        slot = "slot: Body" if kind == "Body" else "weapon type: " + kind
        text = (f"{name} - Statistics\ntype: {'Armor' if kind == 'Body' else 'Weapon'}\n{slot}\n"
                f"stats: Mp +5 Mnd +{mnd} {bonus}\nlevel: {lv}\njobs: {job}\nOther Uses:\nresale price: 123 gil")
        return Chunk(name, "https://horizonffxi.wiki/" + name.replace(" ", "_"), "Statistics", text, rank)
    ix = WikiIndex(tmp_path / "gear.db", fake_embed)
    ix.build([item("Yew Wand +1", 18, 4, kind="Club"), item("New Wand", 32, 5),
              item("Future Wand", 48, 6), item("Next Wand", 62, 7, "All Jobs"),
              item("Wrong Job", 30, 20, "BLM"), item("Not Verified", 35, 18, ""),
              item("Other Type", 32, 22, kind="Staff"), item("Too High", 76, 19),
              item("Base Game", 34, 30, rank=2), item("Conditional", 20, 1, bonus="; Nighttime ; Mnd +55"),
              item("Baron's Saio", 20, 1, kind="Body"), item("Test Robe", 39, 3, kind="Body"),
              Chunk("New Wand", "https://horizonffxi.wiki/New_Wand", "Synthesis Recipes",
                    "New Wand - Synthesis Recipes\ncraft: Woodworking\ncap: 32\nresult: Test Wand\n"
                    "hq result: New Wand\ncrystal: Wind\ningredient: Test Lumber", 1)])
    char = StubChar(INFO())
    a = Answerer(ix, NoLLM(), Config(character_name="Testaroo"), character=char)
    for q in ["Qu'est-ce que j'ai dans ma main hand ?", "J’ai quoi en main hand ?", "What's in my main hand?",
              "What do I have equipped in my main-hand slot?", "Quel est mon équipement en main principale ?"]:
        assert "Yew Wand +1" in spoken(run(a, q, "fr")), q
    ev = run(a, "Qu’est-ce que je peux faire pour l’améliorer ?", "fr")
    assert "New Wand" in spoken(ev) and "WHM" in spoken(ev) and "39" in spoken(ev)
    d = next(e for e in ev if isinstance(e, Detail))
    assert [s.title for s in d.sources] == ["Yew Wand +1", "New Wand", "Future Wand", "Next Wand"]
    assert "MND" in d.markdown and "+1" in d.markdown and "48" in d.markdown and "62" in d.markdown
    assert "Test Robe" not in d.markdown
    assert "Woodworking" in d.markdown and "HQ" in d.markdown and "Test Wand" in d.markdown
    assert "Baron's Saio" in spoken(run(a, "What's in my body slot?"))
    assert "Test Robe" in spoken(run(a, "How can I upgrade it?"))
    assert "New Wand" in spoken(run(a, "What should I upgrade my main hand to?"))
    run(a, "Mon équipement", "fr")
    full = next(e.markdown for e in run(a, "Comment améliorer mon équipement ?", "fr") if isinstance(e, Detail))
    assert "New Wand" in full and "Test Robe" in full
    char.info = INFO(main_level=30)
    early = run(a, "How can I improve my weapon?")
    assert "32" in spoken(early) and "New Wand" in spoken(early)
    char.info = INFO(equipment={"main": "Unknown Wand"})
    assert "Unknown Wand" in spoken(run(a, "What is my main hand?"))
    assert "New Wand" not in spoken(run(a, "How can I improve it?"))
    char.info = INFO(equipment={})
    assert "profil" in spoken(run(a, "J'ai quoi dans ma main hand ?", "fr")).lower()


def test_my_weapon_from_main_slot():
    a = Answerer(None, NoLLM(), Config(character_name="Testaroo"),
                 router=lambda q, ix, **kw: Route("self", "weapon"), character=StubChar(INFO()))
    assert "Yew Wand +1" in spoken(run(a, "What's my weapon?"))
    assert "Yew Wand +1" in spoken(run(a, "Quelle est mon arme ?", "fr"))


def test_name_capitalized_and_fullmatch():
    assert CharacterClient("testaroo", client=api()).get().name == "Testaroo"
    calls = []
    assert CharacterClient("Testaroo\n", client=api(calls)).name == "Testaroo"
    assert CharacterClient("Testaroo/equip", client=api(calls)).get() is None
    assert calls == []


def test_unknown_character_vs_api_down():
    # the real API answers an unknown name with HTTP 200 and an empty body (probed 2026-12-20)
    empty = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, content=b"")))
    c = CharacterClient("Nobody", client=empty)
    assert c.get() is None and c.status == "not_found"
    def down(req):
        raise httpx.ConnectError("offline", request=req)
    d = CharacterClient("Testaroo", client=httpx.Client(transport=httpx.MockTransport(down)))
    assert d.get() is None and d.status == "down"
    e500 = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(503)))
    e = CharacterClient("Testaroo", client=e500)
    assert e.get() is None and e.status == "down"
    assert CharacterClient("Testaroo", client=api()).get() is not None


def test_character_not_found_is_said():
    assert say("character_not_found", "en") == "I can't find a character named {name}."
    assert say("character_not_found", "fr") == "I can't find a character named {name}."
    ch = StubChar(None, name="Nobody")
    ch.status = "not_found"
    a = Answerer(None, NoLLM(), Config(character_name="Nobody"),
                 router=lambda q, ix, **kw: Route("self", "level"), character=ch)
    assert spoken(run(a, "What level am I?")) == "I can't find a character named Nobody."
    assert spoken(run(a, "Quel est mon niveau ?", "fr")) == \
        "I can't find a character named Nobody."


def test_player_block_first_in_user_message():
    msgs = build_messages("q", "en", [P()], player="Player: WHM 39 / BLM 19.")
    user = msgs[1]["content"]
    assert user.startswith("Player context:\nPlayer: WHM 39 / BLM 19.")
    assert user.index("Player context:") < user.index("Sources:")


def test_rule_9_no_ownership_no_gear():
    from jarvis.prompts import SYSTEM_PROMPT
    rule = SYSTEM_PROMPT.split("9.")[1].lower()
    assert "only" in rule and "own" in rule and "comparison" in rule


def CH(title, text, section="Statistics"):
    return Passage(Chunk(title, "u", section, text, 1), 0.8)


HARNESS = CH("Scorpion Harness", "Scorpion Harness - Statistics\ntype: Armor\nslot: Body\n"
             "stats: DEF: 40 HP +15\nlevel: 57\njobs: WAR / MNK / RDM / THF / PLD / DRK /; BST\n")
NEST = CH("Crawlers' Nest", "Crawlers' Nest\nMonster levels: 40-63 (notorious monsters 45-68)\n"
          "Description: This web-filled cave...", "Crawlers' Nest")


def test_level_comparison_item():
    from jarvis.tools.character import level_comparison
    line = level_comparison(INFO(), "Can I wear the Scorpion Harness?", [HARNESS])
    assert line == ("Comparison: WHM cannot use Scorpion Harness at all: WHM is not among the "
                    "jobs that can equip it (it also requires level 57; your main job is WHM 39).")
    war = level_comparison(INFO(main_job="WAR"), "Can I wear the Scorpion Harness?", [HARNESS])
    assert war.startswith("Comparison: Scorpion Harness requires level 57; your main job "
                          "WAR 39 is 18 levels short, so you cannot wear it yet.")
    assert war.endswith("WAR is in its jobs list.")
    ok = level_comparison(INFO(main_job="WAR", main_level=60), "can I wear the scorpion harness",
                          [HARNESS])
    assert "meets the level" in ok
    # running text "Lv.57" is never a page level (round 3: Ninja's Yonin note gave "level 20")
    lv = CH("Scorpion Harness", "Body armor. DEF:45 Lv.57 All Jobs.")
    assert level_comparison(INFO(), "Can I wear a Scorpion Harness?", [lv]) is None


def test_level_comparison_zone_range():
    from jarvis.tools.character import level_comparison
    line = level_comparison(INFO(), "Je peux aller au Crawlers' Nest ?", [NEST])
    assert line == ("Comparison: Crawlers' Nest level range 40-63; your main job WHM 39 "
                    "is 1 level below it, so it is above your level.")
    rec = CH("Crawlers' Nest", "Recommended level range 40-55 for experience parties.")
    assert "matches your level" in level_comparison(INFO(main_level=45), "Is Crawler's Nest good for me?", [rec])
    assert "below your level" in level_comparison(INFO(main_level=70), "Is Crawlers Nest ok for me", [rec])


def test_level_comparison_only_when_named_and_about_player():
    from jarvis.tools.character import level_comparison
    assert level_comparison(INFO(), "What level is the Scorpion Harness?", [HARNESS]) is None
    assert level_comparison(INFO(), "Can I go to Garlaige Citadel?", [NEST]) is None
    assert level_comparison(INFO(), "Can I wear the Peacock Charm?", [HARNESS]) is None


def test_answer_adds_comparison_line():
    llm = EchoLLM()
    a = Answerer(None, llm, Config(character_name="Testaroo"),
                 router=lambda q, ix, **kw: Route("wiki", None, [HARNESS]),
                 character=StubChar(INFO()))
    run(a, "Should I buy a Scorpion Harness for my WHM?")  # advice: LLM + comparison
    user = llm.messages[1]["content"]
    assert user.startswith("Player context:\nPlayer: WHM 39 / BLM 19")
    assert "WHM cannot use Scorpion Harness" in user and "Equipped" not in user


def test_prompt_asks_for_exact_values():
    from jarvis.prompts import SYSTEM_PROMPT
    low = SYSTEM_PROMPT.lower()
    assert "exact values" in low and "around" in low and "approximating" in low


# ---- fix round 2 -------------------------------------------------------------------
HARNESS1 = CH("Scorpion Harness +1", "Scorpion Harness +1 - Statistics\nslot: Body\nlevel: 60\n"
              "jobs: All Jobs\n")
HARNESS_SET = CH("Scorpion Harness Set", "Scorpion Harness Set\nlevel: 70\n")


def test_exact_title_match_for_comparison():
    from jarvis.tools.character import compare_level, named_title
    # "+1" is named: the +1 page wins, never the base page
    c = compare_level(INFO(), "Can I wear the Scorpion Harness +1?", [HARNESS, HARNESS1])
    assert c.title == "Scorpion Harness +1" and c.need == 60
    # the base item is named: the +1 page is not it, and its level is ignored
    assert compare_level(INFO(), "Can I wear the Scorpion Harness?", [HARNESS1]) is None
    assert compare_level(INFO(), "Can I wear the Scorpion Harness +1?", [HARNESS]) is None
    # levels of other pages are ignored even when they come first
    c = compare_level(INFO(), "Can I wear the Scorpion Harness?", [HARNESS_SET, HARNESS])
    assert c.title == "Scorpion Harness" and c.need == 57
    assert named_title("Je peux aller au Crawler's Nest ?", ["Crawlers' Nest"]) == "Crawlers' Nest"
    assert named_title("can I wear scorpion harnesses", ["Scorpion Harness"]) is None


CAN_QS = ["Can I wear the Scorpion Harness?", "can i use a Yew Wand +1", "Could I go to Crawlers' Nest?",
          "Can I fight Argus?", "Je peux aller au Crawlers' Nest ?", "Puis-je porter le Scorpion Harness ?",
          "Est-ce que je peux utiliser la Yew Wand +1 ?", "Jarvis, can I enter Crawlers' Nest"]
NOT_CAN = ["What level do I need to wear the Scorpion Harness?", "Is Crawlers' Nest good for me?",
           "Where can I fish Moat Carp?", "Où est-ce que je peux pêcher la Moat Carp ?",
           "How can I wear the Scorpion Harness?"]


def test_can_question_detection():
    from jarvis.tools.character import can_question
    for q in CAN_QS:
        assert can_question(q), q
    for q in NOT_CAN:
        assert not can_question(q), q


def _cmp_answerer(passages):
    return Answerer(None, NoLLM(), Config(character_name="Testaroo"),
                    router=lambda q, ix, **kw: Route("wiki", None, passages),
                    character=StubChar(INFO()))


def test_can_i_wear_answered_without_llm_en_fr():
    NoLLM.calls = 0
    a = _cmp_answerer([HARNESS])
    evs = run(a, "Can I wear the Scorpion Harness?")
    assert spoken(evs) == "Scorpion Harness can't be used by WHM (needs level 57 anyway)."
    d = [e for e in evs if isinstance(e, Detail)][0]
    assert "level 57" in d.markdown and "WHM 39" in d.markdown and d.sources[0].url == "u"
    fr = spoken(run(a, "Puis-je porter le Scorpion Harness ?", "fr"))
    assert fr == ("Scorpion Harness can't be used by WHM "
                  "(needs level 57 anyway).")
    assert NoLLM.calls == 0


def test_can_i_go_zone_answered_without_llm_en_fr():
    NoLLM.calls = 0
    rec = CH("Crawlers' Nest", "Recommended level range 40-55 for experience parties.")
    a = _cmp_answerer([rec])
    assert spoken(run(a, "Can I go to Crawlers' Nest?")) == \
        "Crawlers' Nest is for levels 40 to 55; your WHM is 39, just below 40."
    assert spoken(run(a, "Je peux aller au Crawlers' Nest ?", "fr")) == \
        "Crawlers' Nest is for levels 40 to 55; your WHM is 39, just below 40."
    far = Answerer(None, NoLLM(), Config(character_name="Testaroo"),
                   router=lambda q, ix, **kw: Route("wiki", None, [rec]),
                   character=StubChar(INFO(main_level=20)))
    assert spoken(run(far, "Can I go to Crawlers' Nest?")) == \
        "Crawlers' Nest is for levels 40 to 55; your WHM is 20, 20 levels below."
    ok = Answerer(None, NoLLM(), Config(character_name="Testaroo"),
                  router=lambda q, ix, **kw: Route("wiki", None, [HARNESS1]),
                  character=StubChar(INFO(main_level=60)))
    assert spoken(run(ok, "Can I wear the Scorpion Harness +1?")) == \
        "Scorpion Harness +1 needs level 60; your WHM is 60, so you meet it."
    assert NoLLM.calls == 0


def test_can_i_without_comparison_uses_llm():
    llm = EchoLLM()
    a = Answerer(None, llm, Config(character_name="Testaroo"),
                 router=lambda q, ix, **kw: Route("wiki", None, [HARNESS1]),
                 character=StubChar(INFO()))
    run(a, "Can I wear the Scorpion Harness?")  # only the +1 page: no comparison
    assert llm.messages is not None and "Comparison" not in llm.messages[1]["content"]


def test_rank2_comparison_keeps_base_game_tag():
    p = Passage(Chunk("Scorpion Harness", "u", "Statistics", "slot: Body\nlevel: 57\njobs: All Jobs", 2), 0.8)
    out = spoken(run(_cmp_answerer([p]), "Can I wear the Scorpion Harness?"))
    assert out.endswith(say("base_game_tag", "en") + ".")


def test_ownership_never_left_to_llm():
    NoLLM.calls = 0
    for q in ("Do I already own a Scorpion Harness?", "Do I have a Scorpion Harness?",
              "Est-ce que j'ai déjà un Scorpion Harness ?"):
        assert self_question(q) == "own", q
    assert self_question("Do I have to finish Ayame and Kaede first?") is None
    a = Answerer(None, NoLLM(), Config(character_name="Testaroo"),
                 router=lambda q, ix, **kw: Route("self", "own"), character=StubChar(INFO()))
    assert spoken(run(a, "Do I already own a Scorpion Harness?")) == say("inventory_unknown", "en")
    assert spoken(run(a, "Do I have a Yew Wand +1?")) == "You have one equipped: Yew Wand +1."
    assert spoken(run(a, "Est-ce que j'ai déjà un Scorpion Harness ?", "fr")) == \
        say("inventory_unknown", "fr")
    assert NoLLM.calls == 0


def test_monster_table_row_is_not_the_zone_level():
    from jarvis.tools.character import compare_level
    rows = CH("Crawlers' Nest", "Name: Witch Hazel; Level: 50-52; Drop: Treant Bulb",
              "Regular Monsters Found Here")
    c = compare_level(INFO(), "Je peux aller au Crawlers' Nest ?", [rows, NEST])
    assert (c.lo, c.hi) == (40, 63)
    assert compare_level(INFO(), "Je peux aller au Crawlers' Nest ?", [rows]) is None
    quest = CH("Ayame and Kaede", "Requirements: Level 30; Access to Norg")
    assert compare_level(INFO(), "Can I do Ayame and Kaede?", [quest]).need == 30


# ---- add-on for the Personnage tab ---------------------------------------------------
def test_linkshell_and_equipment_ids_parsed():
    info = CharacterClient("Testaroo", client=api()).get()
    assert info.linkshell == "SampleShell"
    assert info.equipment_ids["main"] == 17140 and info.equipment_ids["body"] == 14447
    assert "sub" not in info.equipment_ids and "ls1" not in info.equipment_ids
    bare = parse_character(dict(PROFILE, lsname=None), {"equip": {"main": {"name": "yew_wand_+1"}}})
    assert bare.linkshell == "" and bare.equipment_ids == {} and bare.equipment["main"] == "Yew Wand +1"


def test_refresh_forces_a_new_fetch():
    calls, now = [], [1000.0]
    c = CharacterClient("Testaroo", client=api(calls), clock=lambda: now[0])
    assert c.get() is not None
    n = len(calls)
    assert c.get() is not None and len(calls) == n  # fresh: cached
    c.refresh()  # starts the background refresh at once
    c._thread.join(2.0)
    assert len(calls) == 2 * n
    # after a failure too (the 30 s back-off is skipped)
    def down(req):
        raise httpx.ConnectError("offline", request=req)
    flaky = {"down": True}
    def h(req):
        if flaky["down"]:
            return down(req)
        return httpx.Response(200, json=EQUIP if req.url.path.endswith("/equip") else PROFILE)
    d = CharacterClient("Testaroo", client=httpx.Client(transport=httpx.MockTransport(h)),
                        clock=lambda: now[0])
    assert d.get() is None and d.status == "down"
    flaky["down"] = False
    assert d.get() is None  # back-off: no new try yet
    d.refresh()
    d._thread.join(2.0)
    assert d.peek() is not None and d.status == "ok"



# ---- fix round 3 -------------------------------------------------------------------
NINJA = CH("Ninja", "Ninja - Job Abilities\nLevel | Name\n20 (Horizon change: learned at Lv.20 "
           "instead of Lv.40) | Yonin", "Job Abilities")
NINJA_ROLL = CH("Ninja's Roll", "Ninja's Roll\nlevel: 5\njob: Ninja\nrecast: 1:00", "Ninja's Roll")
AYAME = CH("Ayame and Kaede", "Ayame and Kaede\nStart: Kaede\nRequirements: Level 30; Access to "
           "Norg (Airship pass for Kazham)\nRewards: The Ninja job", "Ayame and Kaede")
NOJOBS = CH("Ageist", "Ageist - Statistics\nlevel: 1\nslot: Main", "Statistics")


def test_can_i_do_ninja_no_running_text_level():
    from jarvis.tools.character import compare_level
    assert compare_level(INFO(), "Can I do Ninja?", [NINJA, AYAME]) is None
    llm = EchoLLM()
    a = Answerer(None, llm, Config(character_name="Testaroo"),
                 router=lambda q, ix, **kw: Route("wiki", None, [NINJA, AYAME]),
                 character=StubChar(INFO()))
    out = spoken(run(a, "Can I do Ninja?"))
    assert llm.messages is not None and "20" not in out  # the LLM path, no "level 20"


def test_ability_job_line_full_name():
    from jarvis.tools.character import compare_level
    c = compare_level(INFO(), "Can I use Ninja's Roll?", [NINJA_ROLL])
    assert c.job_ok is False
    a = _cmp_answerer([NINJA_ROLL])
    assert spoken(run(a, "Can I use Ninja's Roll?")) == \
        "Ninja's Roll can't be used by WHM, whatever the level."
    assert spoken(run(a, "Je peux utiliser Ninja's Roll ?", "fr")) == \
        "Ninja's Roll can't be used by WHM, whatever the level."
    nin = Answerer(None, NoLLM(), Config(character_name="Testaroo"),
                   router=lambda q, ix, **kw: Route("wiki", None, [NINJA_ROLL]),
                   character=StubChar(INFO(main_job="NIN", main_level=10)))
    assert spoken(run(nin, "Can I use Ninja's Roll?")) == \
        "Ninja's Roll needs level 5; your NIN is 10, so you meet it."


def test_quest_requirements_spoken_in_full():
    NoLLM.calls = 0
    a = _cmp_answerer([AYAME])
    assert spoken(run(a, "Can I do Ayame and Kaede?")) == (
        "Ayame and Kaede requires: Level 30, Access to Norg (Airship pass for Kazham). "
        "Your WHM is 39: the level part is met.")
    assert spoken(run(a, "Je peux faire Ayame and Kaede ?", "fr")) == (
        "Ayame and Kaede requires: Level 30, Access to Norg (Airship pass for Kazham). "
        "Your WHM is 39: the level part is met.")
    low = Answerer(None, NoLLM(), Config(character_name="Testaroo"),
                   router=lambda q, ix, **kw: Route("wiki", None, [AYAME]),
                   character=StubChar(INFO(main_level=25, jobs={"WHM": 25, "BLM": 20})))
    assert spoken(run(low, "Can I do Ayame and Kaede?")).endswith(
        "Your WHM is 25: 5 levels short.")  # the highest job is WHM 25
    assert NoLLM.calls == 0


def test_no_job_list_no_meets_verdict():
    """An item level without a jobs list: no deterministic "you meet it"; LLM + Comparison."""
    llm = EchoLLM()
    a = Answerer(None, llm, Config(character_name="Testaroo"),
                 router=lambda q, ix, **kw: Route("wiki", None, [NOJOBS]),
                 character=StubChar(INFO()))
    run(a, "Can I equip Ageist?")
    assert llm.messages is not None and "Comparison: Ageist requires level 1" in llm.messages[1]["content"]


def test_all_jobs_counts_as_job_known():
    from jarvis.tools.character import compare_level
    p = CH("Peacock Charm", "slot: Neck\nlevel: 33\njobs: All Jobs")
    assert compare_level(INFO(), "Can I wear the Peacock Charm?", [p]).job_ok is True
    assert spoken(run(_cmp_answerer([p]), "Can I wear the Peacock Charm?")) == \
        "Peacock Charm needs level 33; your WHM is 39, so you meet it."


OWN_FALSE = ["Do I have the level for Crawlers' Nest?", "Do I have enough level for Crawlers' Nest?",
             "Do I have access to Norg?", "Do I have a chance to get Joyeuse?",
             "Do I have the subjob unlocked?", "Est-ce que j'ai le niveau pour le Crawlers' Nest ?",
             "Ai-je le niveau pour Crawlers' Nest ?", "Est-ce que j'ai accès à Norg ?",
             "Do I have the right job for Crawlers' Nest?"]


class TitleIx:
    TITLES = ["Scorpion Harness", "Crawlers' Nest", "Yew Wand +1"]

    def match_title(self, name, cutoff=None):
        from jarvis.tools.character import named_title
        return named_title(name, self.TITLES)

    def search(self, q, k=4):
        return [Passage(Chunk("Crawlers' Nest", "u", "x", "Monster levels: 40-63", 1), 0.9, 0.9)]


def test_own_item_false_positives():
    from jarvis.router import own_item
    for q in OWN_FALSE:
        assert own_item(q) is None, q
        assert route(q, TitleIx()).kind != "self", q
    # an unknown title is not an ownership question either (index given)
    assert route("Do I have a clue?", TitleIx()).kind != "self"
    assert route("Do I already own a Scorpion Harness?", TitleIx()).kind == "self"


LEVEL_FIT = ["Is Crawlers' Nest good for me?", "Is Crawlers' Nest for my level?",
             "Do I have the level for Crawlers' Nest?", "Do I have enough level for Crawlers' Nest?",
             "Le Crawlers' Nest est adapté à mon niveau ?", "Crawlers' Nest, c'est pour mon niveau ?",
             "Est-ce que j'ai le niveau pour le Crawlers' Nest ?", "Ai-je le niveau pour Crawlers' Nest ?"]


def test_level_fit_questions_are_deterministic():
    from jarvis.tools.character import level_question
    for q in LEVEL_FIT + CAN_QS:
        assert level_question(q), q
    for q in ["Is my body armor better than the Scorpion Harness?",
              "Should I buy a Scorpion Harness for my WHM?", "What can I fight at my level?",
              "Where can I fish Moat Carp?"]:
        assert not level_question(q), q
    NoLLM.calls = 0
    a = _cmp_answerer([NEST])
    for q in LEVEL_FIT:
        lang = "fr" if any(w in q for w in ("niveau", "Ai-je")) else "en"
        out = spoken(run(a, q, lang))
        assert "just below 40" in out, (q, out)
    assert NoLLM.calls == 0


# ---- fix round 4: job unlock -------------------------------------------------------
def _page(title, text, section=None, rank=1):
    return Passage(Chunk(title, f"https://w/{title.replace(' ', '_')}", section or title, text, rank),
                   0.5, 0.5)


NIN_PAGE = _page("Ninja", "Ninja\nname: Ninja\nshort: NIN\nexpansionpack: Rise of the Zilart\n"
                 "unlock: Ayame and Kaede\nStrict training in the forbidden arts... Available after "
                 "completing the quest Ayame and Kaede.")
NIN_ABIL = _page("Ninja", "Ninja - Job Abilities\nLevel | Name\n20 (Horizon change: learned at "
                 "Lv.20 instead of Lv.40) | Yonin", "Job Abilities")
AK_PAGE = _page("Ayame and Kaede", "Ayame and Kaede\nStart: Kaede\nStart Location: Port Bastok J-5\n"
                "Requirements: [[Level]] 30;  Access to [[Norg]] • (Airship pass for {{KI|Kazham}})\n"
                "Rewards: The Ninja job")
DRG_PAGE = _page("Dragoon", "Dragoon\nname: Dragoon\nshort: DRG\nA lancer of legend.")
WAR_PAGE = _page("Warrior", "Warrior\nname: Warrior\nshort: WAR\nWarrior is one of the six "
                 "starting jobs, available to every new character.")


class PagesIx:
    """A WikiIndex stand-in: exact titles, search returns the chunks of the titles named."""

    def __init__(self, *passages, retrieved=None):
        self.pages = {}
        for p in passages:
            self.pages.setdefault(p.chunk.page_title, []).append(p)
        self.retrieved = retrieved  # what the router search gives (default: nothing useful)
        self.searched = []

    def match_title(self, name, cutoff=None):
        from jarvis.tools.character import named_title
        t = named_title(name, list(self.pages))
        return t if t and _sq(t) == _sq(name) else None

    def search(self, q, k=4):
        self.searched.append(q)
        from jarvis.tools.character import named_title
        t = named_title(q, list(self.pages))
        return list(self.pages.get(t, []))[:k] if t else []


def _sq(s):
    import re as _re
    return _re.sub(r"[^a-z0-9+]", "", s.lower())


def test_job_unlock_question_detection():
    from jarvis.tools.character import job_unlock_question
    for q, job in [("Can I do Ninja?", "Ninja"), ("can i play NIN", "Ninja"),
                   ("How do I unlock Ninja?", "Ninja"), ("how do I get the Dragoon job", "Dragoon"),
                   ("Je peux faire Ninja ?", "Ninja"), ("Comment débloquer le chevalier dragon ?", "Dragoon"),
                   ("Puis-je jouer mage blanc ?", "White Mage"), ("comment débloquer ninja", "Ninja")]:
        assert job_unlock_question(q) == job, q
    for q in ("Can I do Ayame and Kaede?", "How do I unlock subjob?", "Comment débloquer le subjob ?",
              "Can I use Ninja's Roll?", "What level is Ninja?"):
        assert job_unlock_question(q) is None, q


def test_can_i_do_ninja_from_unlock_quest_no_llm():
    NoLLM.calls = 0
    ix = PagesIx(NIN_PAGE, NIN_ABIL, AK_PAGE)
    a = Answerer(ix, NoLLM(), Config(character_name="Testaroo"),
                 router=lambda q, i, **kw: Route("wiki", None, [NIN_ABIL]),  # quest page not retrieved
                 character=StubChar(INFO()))
    evs = run(a, "Can I do Ninja?")
    # 4e: verdict against the job unlock_verdict picks (the highest: WHM 39)
    assert spoken(evs) == ("To unlock Ninja: Ayame and Kaede, which requires Level 30, Access to "
                           "Norg, (Airship pass for Kazham). Your WHM is 39: the level part is met.")
    d = [e for e in evs if isinstance(e, Detail)][0]
    assert {s.title for s in d.sources} == {"Ninja", "Ayame and Kaede"}
    fr = spoken(run(a, "Je peux faire Ninja ?", "fr"))
    assert fr == ("To unlock Ninja: Ayame and Kaede, which requires Level 30, Access to "
                  "Norg, (Airship pass for Kazham). Your WHM is 39: the level part is met.")
    from jarvis.tools.character import job_unlock, unlock_verdict
    u = job_unlock(ix, "Ninja")
    two = INFO(main_job="WHM", main_level=20, jobs={"WHM": 20, "BLM": 40})
    assert unlock_verdict(u, two) == ("BLM", 40, True)  # for the Answerer owner to adopt
    assert NoLLM.calls == 0


def test_how_to_unlock_without_character():
    NoLLM.calls = 0
    ix = PagesIx(NIN_PAGE, AK_PAGE)
    a = Answerer(ix, NoLLM(), Config(), router=lambda q, i, **kw: Route("wiki", None, []))
    assert spoken(run(a, "How do I unlock Ninja?")) == (
        "To unlock Ninja: Ayame and Kaede, which requires Level 30, Access to Norg, "
        "(Airship pass for Kazham).")
    assert NoLLM.calls == 0


def test_job_already_unlocked_and_starting_job():
    ix = PagesIx(NIN_PAGE, AK_PAGE, WAR_PAGE)
    a = Answerer(ix, NoLLM(), Config(character_name="Testaroo"),
                 router=lambda q, i, **kw: Route("wiki", None, []),
                 character=StubChar(INFO(jobs={"WHM": 39, "BLM": 31, "NIN": 12})))
    assert spoken(run(a, "Can I do Ninja?")) == "You already have Ninja: your NIN is level 12."
    assert spoken(run(a, "Can I do Warrior?")) == \
        "Warrior is a starting job: every character has it from the start."


def test_unresolvable_job_goes_to_llm():
    llm = EchoLLM()
    ix = PagesIx(DRG_PAGE)
    a = Answerer(ix, llm, Config(character_name="Testaroo"),
                 router=lambda q, i, **kw: Route("wiki", None, [DRG_PAGE]),
                 character=StubChar(INFO()))
    run(a, "Can I do Dragoon?")
    assert llm.messages is not None and "Comparison" not in llm.messages[1]["content"]
    # a starting job whose page does not say so: LLM too
    llm2 = EchoLLM()
    bare_war = _page("Warrior", "Warrior\nname: Warrior\nshort: WAR\nA melee job.")
    a2 = Answerer(PagesIx(bare_war), llm2, Config(character_name="Testaroo"),
                  router=lambda q, i, **kw: Route("wiki", None, [bare_war]),
                  character=StubChar(INFO()))
    run(a2, "Can I do Warrior?")
    assert llm2.messages is not None


def test_requirements_wiki_formatting_normalised():
    from jarvis.tools.character import clean_requirements
    assert clean_requirements("[[Level]] 30;  Access to [[Norg]] • (Airship pass for {{KI|Kazham}})") \
        == "Level 30, Access to Norg, (Airship pass for Kazham)"
    assert clean_requirements("'''Level 18+''' ;; [[Support Job|subjob]] <br/>  ") == \
        "Level 18+, subjob"
    assert clean_requirements("Level 30; {{changes|Horizon}} Access to Norg.") == "Level 30, Access to Norg"


# ---- fix round 5 -------------------------------------------------------------------
def _req_cmp(line, info=None, title="Some Quest"):
    from jarvis.tools.character import compare_level
    p = _page(title, f"{title}\nStart: Someone\nRequirements: {line}\nRewards: Something")
    return compare_level(info or INFO(), f"Can I do {title}?", [p])


def test_req_bare_character_level_only():
    from jarvis.tools.character import bare_level
    assert bare_level("Bastok Fame Level 3, Rank 2") is None
    assert _req_cmp("Bastok Fame Level 3; Rank 2") is None  # no character level: no verdict
    assert bare_level("Fishing skill level 40, Level 20") == 20
    assert _req_cmp("Fishing skill level 40, Level 20").need == 20
    assert bare_level("Level 20 or Level 30") is None      # ambiguous
    c = _req_cmp("Level 20; Level 30")
    assert c is None or not c.decisive
    for q in ("Guild rank level 5", "Mission rank level 3", "Woodworking level 30",
              "Craft level 10", "Smithing skill level 20"):
        assert bare_level(q) is None, q


def test_req_compares_highest_or_named_job():
    two = INFO(main_job="WHM", main_level=20, sub_job="BLM", sub_level=10,
               jobs={"WHM": 20, "BLM": 40})
    c = _req_cmp("Level 30", two)
    assert (c.job, c.level, c.need) == ("BLM", 40, 30) and c.decisive
    assert spoken(run(_cmp_answerer_info([_page("Some Quest", "Some Quest\nRequirements: Level 30")], two),
                      "Can I do Some Quest?")).endswith("Your BLM is 40: the level part is met.")
    nin = _req_cmp("Level 30 Ninja", two)
    assert (nin.job, nin.level) == ("NIN", 0)
    anyj = _req_cmp("Level 75 on any job", two)
    assert (anyj.job, anyj.level) == ("BLM", 40)


def _cmp_answerer_info(passages, info):
    return Answerer(None, NoLLM(), Config(character_name="Testaroo"),
                    router=lambda q, ix, **kw: Route("wiki", None, passages),
                    character=StubChar(info))


def test_job_ok_only_on_item_pages_and_real_jobs():
    from jarvis.tools.character import compare_level
    npc = CH("Kaede", "Kaede\nrace: Hume\nzone: Port Bastok\nlevel: 30\njobs: NIN\n", "Kaede")
    c = compare_level(INFO(), "Can I fight Kaede?", [npc])
    assert c is None or (c.job_ok is None and not c.decisive)
    weird = CH("Old Gear", "Old Gear\ntype: Armor\nslot: Body\nlevel: 10\njobs: NPC only\n", "Statistics")
    c = compare_level(INFO(), "Can I wear the Old Gear?", [weird])
    assert c.job_ok is None and not c.decisive
    nomark = CH("Plain Thing", "Plain Thing\nlevel: 10\n", "Plain Thing")  # no item marker
    c = compare_level(INFO(), "Can I use the Plain Thing?", [nomark])
    assert c.job_ok is None and not c.decisive
    assert compare_level(INFO(), "Can I wear the Scorpion Harness?", [HARNESS]).job_ok is False


def test_clean_requirements_minors():
    from jarvis.tools.character import clean_requirements
    assert clean_requirements("Trade {{item|Moat Carp|2}} to Kaede") == "Trade 2 Moat Carp to Kaede"
    assert clean_requirements("Trade {{item|Moat Carp}}") == "Trade Moat Carp"
    assert clean_requirements("Have {{foo|Bar|baz}} done") == "Have Bar done"   # unknown: 1st arg
    assert clean_requirements("Talk to Baron's son; '''Level 30''' ''only''") == \
        "Talk to Baron's son, Level 30 only"
    assert clean_requirements("Kaede's quest") == "Kaede's quest"


def test_starting_negated():
    ix = PagesIx(_page("Warrior", "Warrior\nname: Warrior\nshort: WAR\nWarrior is not a starting "
                       "job on this server."))
    from jarvis.tools.character import job_unlock
    assert job_unlock(ix, "Warrior") is None


def test_job_detection_negatives():
    from jarvis.tools.character import job_unlock_question
    for q in ("how do I unlock Ninja's Roll", "can I do Maat fight", "je peux faire du craft",
              "Can I do the Ninja quest line?"):
        assert job_unlock_question(q) is None, q


def test_job_at_level_zero_is_not_already():
    ix = PagesIx(NIN_PAGE, AK_PAGE)
    a = Answerer(ix, NoLLM(), Config(character_name="Testaroo"),
                 router=lambda q, i, **kw: Route("wiki", None, []),
                 character=StubChar(INFO(jobs={"WHM": 39, "NIN": 0})))
    out = spoken(run(a, "Can I do Ninja?"))
    assert out.startswith("To unlock Ninja: Ayame and Kaede") and "already" not in out


def test_quest_without_requirements_falls_back_to_llm():
    from jarvis.tools.character import job_unlock
    ak = _page("Ayame and Kaede", "Ayame and Kaede\nStart: Kaede\nRewards: The Ninja job")
    assert job_unlock(PagesIx(NIN_PAGE, ak), "Ninja") is None
    llm = EchoLLM()
    a = Answerer(PagesIx(NIN_PAGE, ak), llm, Config(character_name="Testaroo"),
                 router=lambda q, i, **kw: Route("wiki", None, [NIN_PAGE]), character=StubChar(INFO()))
    run(a, "Can I do Ninja?")
    assert llm.messages is not None


def test_unlock_on_real_wikiindex(tmp_path):
    from jarvis.knowledge.index import WikiIndex
    from jarvis.tools.character import job_unlock
    from tests.test_index import fake_embed
    pad = " This line only makes the fixture chunk long enough for the index to keep it."
    chunks = [Chunk("Ninja", "https://w/Ninja", "Ninja", NIN_PAGE.chunk.text + pad, 1),
              Chunk("Ninja", "https://w/Ninja", "Job Abilities", NIN_ABIL.chunk.text + pad, 1),
              Chunk("Ayame and Kaede", "https://w/Ayame_and_Kaede", "Ayame and Kaede",
                    AK_PAGE.chunk.text + pad, 1),
              Chunk("Moat Carp", "https://w/Moat_Carp", "Fishing",
                    "Moat Carp can be fished in Bastok Markets." + pad, 1)]
    ix = WikiIndex(tmp_path / "w.db", fake_embed)
    ix.build(chunks)
    u = job_unlock(ix, "Ninja")
    assert u is not None and u.quest == "Ayame and Kaede"
    assert u.requirements == "Level 30, Access to Norg, (Airship pass for Kazham)"
    assert u.level_needed == 30


# --- controller fix after round 5 (review cap): post-qualifier levels, mob "job:" pages ---
import pytest as _pt


@_pt.mark.parametrize("line", ["Level 3 Bastok Fame", "Level 40 Fame", "Level 5 Bastok Mission",
                               "Rank 5 and level 3 Fame", "Level 40 Fishing",
                               "Level 3 Synergy furnace"])
def test_bare_level_rejects_qualifier_after_number(line):
    from jarvis.tools.character import bare_level
    assert bare_level(line) is None


@_pt.mark.parametrize("line,want", [("Level 20, Rank 2", 20), ("Level 30 Ninja", 30),
                                    ("Level 30, Access to Norg", 30)])
def test_bare_level_keeps_plain_level(line, want):
    from jarvis.tools.character import bare_level
    assert bare_level(line) == want


def test_job_ok_none_on_mob_page_with_only_job_line():
    from jarvis.tools.character import _job_ok, CharacterInfo
    import inspect
    params = inspect.signature(CharacterInfo).parameters
    kw = {k: None for k in params}
    kw.update({k: v for k, v in {"name": "Testaroo", "main_job": "WHM", "main_level": 39,
                                 "jobs": {"WHM": 39}}.items() if k in params})
    info = CharacterInfo(**kw)
    assert _job_ok(info, "level: 75\njob: Warrior\n") is None
    assert _job_ok(info, "slot: Body\nlevel: 57\njobs: WAR / PLD\n") is False


# --- PC run #1: "what's my name" was routed to the wiki ---
@_pt.mark.parametrize("q", ["what's my name?", "whats my name", "who am i?", "what is my character name",
                               "what's my character's name", "quel est mon nom ?", "c'est quoi mon pseudo",
                               "comment je m'appelle ?", "quel est le nom de mon personnage"])
def test_name_self_question(q):
    assert self_question(q) == "name"


def test_name_self_sentence_en_fr():
    from jarvis.answer import self_sentence
    info = INFO()
    en, _ = self_sentence(info, "name", "en")
    fr, _ = self_sentence(info, "name", "fr")
    assert en.startswith("Your character is Testaroo") and "WHM 39" in en
    assert fr.startswith("Your character is Testaroo") and "WHM 39" in fr


def test_personal_rank_from_profile_without_wiki():
    c = StubChar(INFO())
    bot = Answerer(None, NoLLM(), character=c)
    for q in SELF_CASES["rank"]:
        text = spoken(run(bot, q))
        assert "Rank 3" in text and "San d'Oria" in text and "39" not in text
    c.info = INFO(rank="5", nation="Bastok")
    assert "Rank 5" in spoken(run(bot, "mon rang ?", "fr"))
    assert "Bastok" in spoken(run(bot, "Quelle est ma nation ?", "fr"))
    c.info = INFO(rank="")
    assert "profile" in spoken(run(bot, "My rank?"))
    assert route("What's my rank?", None).item == "rank"


def test_gil_memory_and_budget(tmp_path):
    from jarvis.player_notes import PlayerNotes
    notes = PlayerNotes(tmp_path / "player_notes.json")
    bot = Answerer(None, NoLLM(), character=StubChar(INFO()), notes=notes)
    assert "12,345" in spoken(run(bot, "J'ai 12 345 gils.", "fr"))
    assert PlayerNotes(notes.path).get_gil("testaroo") == 12345
    assert notes.get_gil("Sample") is None
    assert "12,345" in spoken(run(bot, "How much gil do I have?"))
    assert "12,345" in spoken(run(bot, "Combien de guildes j'ai ?", "fr"))
    assert "345" in spoken(run(bot, "Can I afford 12,000 gil?"))
    assert "655" in spoken(run(bot, "Est-ce que je peux payer 13 000 gils ?", "fr"))
    assert notes.get_gil("Testaroo") == 12345
    notes.set_gil("Testaroo", 0)
    assert "0 gil" in spoken(run(bot, "What's my gil balance?"))
    assert self_question("How much gil do I have to pay for Moat Carp?") is None


def test_spoken_wallet_and_purchase_replay(tmp_path):
    from jarvis.player_notes import PlayerNotes
    notes = PlayerNotes(tmp_path / "player_notes.json")
    bot = Answerer(None, NoLLM(), character=StubChar(INFO()), notes=notes)
    for q, expected in [("I have 15k gil", 15000),
                        ("I just bought something for like 3000", 15000),
                        ("I had 15,000 gil, but then I bought an item for 3,000 gil.", 12000),
                        ("I spent 2k gil", 10000), ("I have zero gil, bro.", 0),
                        ("I have one gil.", 1), ("I have a hundred gil", 100),
                        ("I have two thousand five hundred gil.", 2500)]:
        reply = spoken(run(bot, q))
        assert ("12,000" if "like" in q else f"{expected:,}") in reply
        assert PlayerNotes(notes.path).get_gil("Testaroo") == expected
    assert "2,500" in spoken(run(bot, "How much gil do I have?"))
    assert "gil" in spoken(run(bot, "I have a hundred kill")).lower()
    assert "short" in spoken(run(bot, "I spent 3k gil"))
    assert notes.get_gil("Testaroo") == 2500


def test_wallet_does_not_guess(tmp_path):
    from jarvis.conversation import wallet_amount
    for text in ("If I have 100 gil", "I have zero gil?", "I spent 3000",
                 "I have 100 gil to spend", "I have one two gil", "I might spend 1 gil",
                 "I bought a staff for 100 gil?", "I have 100 kills", "I got 50 gil",
                 "I have -one gil", "I have one hundred and and two gil"):
        assert wallet_amount(text) is None


def test_acquisition_does_not_replace_resource_locations():
    from jarvis.knowledge import quick
    ix = ReplayIndex(_page("Moat Carp", "type: Fish\nSold on the Auction House (Fish)"))
    assert quick.lookup(ix, "Where can I get Moat Carp?", None) is None


class MissionsIndex(PagesIx):
    def titles(self):
        return list(self.pages)

    def page_chunks(self, title):
        return self.pages.get(title, [])


class ReplayIndex(MissionsIndex):
    def chunks_for_titles(self, titles):
        return {name: self.page_chunks(name) for name in titles}


def test_spoken_item_version_and_followup(tmp_path):
    from jarvis.player_notes import PlayerNotes
    notes = PlayerNotes(tmp_path / "player_notes.json")
    notes.set_craft("Fishing", 10)
    ix = ReplayIndex(
        _page("Trick Staff", "weapon type: Staff\nlevel: 1\ndamage: 1"),
        _page("Trick Staff II", 'weapon type: Staff\nlevel: 2\ndamage: 2\nstats: Hp +1 Mp +1 ; Enchantment "Warp"\n'
              'charges: 10\nSpecial Events:\nHarvest Festival 2023'),
        _page("Harvest Festival 2026 Guide", "Get yourself any kind of sweets such as Ginger Cookie and "
              "trade it to the special Treat NPC:\nTrick Bones\nwear Trick Staff -> get Trick Staff II",
              "Trick or Treat"),
        _page("Harvest Festival 2026 Guide", "If going for an item on the right (HQ item), "
              "wear ONLY THE CORRESPONDING item from the left.", "Trick or Treat"))
    bot = Answerer(ix, NoLLM(), character=StubChar(INFO()), notes=notes)
    for q in ("What is the Trick Staff too?", "And what is the version 2 of the Trick Staff?",
              "Trick Staff, Roman 2.", "Trick Staff II", "What's the Trick Staff two?"):
        answer = spoken(run(bot, q))
        assert "Trick Staff II" in answer and "Warp" in answer and "10 charges" in answer
    assert not spoken(run(bot, "stop talking"))
    for q in ("how do I unlock it ?", "I wanna get the Trick Staff II how do I do ?"):
        events = run(bot, q)
        answer = spoken(events)
        assert "Trick Staff II" in answer and "Ginger Cookie" in answer and "Trick Bones" in answer
        assert "Odin" not in answer and "Fishing" not in answer
        assert "Harvest Festival 2026 Guide" in [s.title for ev in events if isinstance(ev, Detail) for s in ev.sources]
    assert "level 1" in spoken(run(bot, "What is the Trick Staff?"))


def test_unknown_key_does_not_turn_into_a_door():
    ix = ReplayIndex(_page("Ornamental Door", "Use a different key."), _page("Bronze Key", "Other"))
    answer = spoken(run(Answerer(ix, NoLLM()), "What's the ornamental key?")).lower()
    assert "ornamental key" in answer and "door" not in answer and "bronze" not in answer


def test_level_advice_uses_main_level_and_confirmed_party_camp():
    ix = ReplayIndex(
        _page("EXP Camps", "15-20 | Other | (Other A-1) | Wrong", "Level 10-20"),
        _page("EXP Camps", "38-41 | Test Zone | (Test Zone E-9) | Unconfirmed", "Verify if viable"),
        _page("EXP Camps", "38-41 | Crawlers' Nest | (Crawlers' Nest G-9) | Nest Beetle (45-47) | Notes", "Level 30-40"))
    bot = Answerer(ix, NoLLM(), character=StubChar(INFO()))
    for q in ("what can i do at my level", "whats the best thing for me to do at my level ?"):
        answer = spoken(run(bot, q))
        assert "WHM 39" in answer and "Nest Beetle" in answer and "G-9" in answer
        assert "party" in answer and "Unconfirmed" not in answer
    assert "WHM 39" in spoken(run(bot, "What's my level?"))


def test_missions_from_current_profile_and_wiki():
    ix = MissionsIndex(
        _page("San d'Oria Mission 3-1", "Mission Name: Sample One\nStart: Sample Guard"),
        _page("San d'Oria Mission 3-3", "Mission Name: Sample Three\nRewards: Rank 4; 5,000 gil"),
        _page("Bastok Mission 3-1", "Mission Name: Other Nation"),
        _page("San d'Oria Mission 4-1", "Mission Name: Later"),
        _page("San d'Oria Mission 3-2", "Mission Name: Retail", rank=2))
    bot = Answerer(ix, NoLLM(), character=StubChar(INFO()))
    run(bot, "What rank am I?")
    ev = run(bot, "What's my next mission?")
    voice = spoken(ev)
    assert "Rank 3" in voice and "Sample One" in voice and "Sample Three" in voice
    assert "last" in voice.lower()
    assert len(next(e for e in ev if isinstance(e, Detail)).sources) == 2
    assert "Sample Guard" in spoken(run(bot, "Where do I start 3-1?"))
    assert "Sample Three" in spoken(run(bot, "Comment passer rang 4 ?", "fr"))
    assert "Later" not in spoken(run(bot, "Quelles missions pour mon rang ?", "fr"))


def test_last_completed_mission_uses_wiki_next():
    ix = MissionsIndex(
        _page("San d'Oria Mission 3-1", "Mission Name: Sample One\nNext: San d'Oria Mission 3-2Sample Two"),
        _page("San d'Oria Mission 3-2", "Mission Name: Sample Two\nStart: Sample Guard"))
    bot = Answerer(ix, NoLLM(), character=StubChar(INFO()))
    run(bot, "Quelle est ma prochaine mission ?", "fr")
    for q in ["J'ai fini la 3-1", "I completed mission 3-1"]:
        ev = run(bot, q)
        assert "Sample Two" in spoken(ev) and "Sample Guard" in spoken(ev)
        assert len(next(e for e in ev if isinstance(e, Detail)).sources) == 2


def test_mission_context_is_scoped():
    llm = EchoLLM()
    page = _page("Sample", "Talk to the gate guard.")
    bot = Answerer(None, llm, character=StubChar(INFO()),
                   router=lambda *args, **kw: Route("wiki", None, [page]))
    run(bot, "How do nation missions work?")
    msg = llm.messages[-1]["content"]
    assert "San d'Oria" in msg and "Rank 3" in msg and "Yew Wand" not in msg
    run(bot, "Where can I fish Moat Carp?")
    assert "Rank 3" not in llm.messages[-1]["content"]


@_pt.mark.parametrize("q", [
    "C'est quoi mon niveau actuellement ?", "Tu peux me dire mon niveau ?",
    "Je suis à quel niveau en ce moment ?", "Quel est le niveau de mon personnage ?",
    "Dis-moi mon niveau actuel s'il te plaît", "Jarvis, mon niveau c'est combien ?",
    "Can you tell me my current level?", "Je suis niveau combien ?",
    "Quel niveau est mon personnage ?"])
def test_level_question_said_differently(q):
    assert self_question(q) == "level"


@_pt.mark.parametrize("q", [
    "Quel est mon niveau de pêche ?", "mon niveau est 39, où xp ?", "Quel niveau pour Ninja ?",
    "Quel niveau faut-il pour Kuftal ?", "what level am I supposed to be for Qufim"])
def test_level_advice_is_not_a_self_question(q):
    assert self_question(q) is None


@_pt.mark.parametrize("q,topic", [
    ("Quel est mon job principale ?", "jobs"), ("C'est quoi mon job principal actuellement ?", "jobs"),
    ("Tu peux me dire mon sub job ?", "jobs"), ("Quel est mon métier principal ?", "jobs"),
    ("Can you tell me my main job?", "jobs"), ("Quel est le niveau de mon job principal ?", "level"),
    ("Dis-moi ce que je porte comme équipement", "equip"), ("C'est quoi mon arme actuelle ?", "weapon"),
    ("Tu peux me rappeler le nom de mon personnage ?", "name"), ("J'ai combien de gils en ce moment ?", "gil"),
    ("Tu peux me dire ma nation ?", "nation"), ("C'est quoi mon rang actuel ?", "rank")])
def test_self_question_said_any_way(q, topic):
    assert self_question(q) == topic


@_pt.mark.parametrize("q", [
    "Quel job principal pour soloter ?", "Mon arme est-elle bonne ?", "Quelle arme pour un WHM 39 ?",
    "Mon équipement est-il adapté à Kuftal ?", "Quel est mon job principal et où xp ?"])
def test_advice_said_with_self_words_is_not_a_self_question(q):
    assert self_question(q) is None


@_pt.mark.parametrize("q", ["Et quel est mon job principal uniquement ?", "Juste mon job principal",
                            "Just my main job please"])
def test_self_question_with_only_or_just(q):
    assert self_question(q) == "jobs"


@_pt.mark.parametrize("q", ["Combien j'ai de Gils enregistré ?", "combien ai-je de gil",
                            "combien j'ai d'argent", "combien de gils j'ai enregistrés",
                            "how much gil do I have saved"])
def test_gil_any_way(q):
    from jarvis.router import self_question
    assert self_question(q) == "gil"
