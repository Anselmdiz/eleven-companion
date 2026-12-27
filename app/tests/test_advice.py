"""End-to-end spoken requests, synthetic profile, local sources and market."""
from jarvis.answer import Answerer, Detail
from jarvis.knowledge.clean import Chunk
from jarvis.knowledge.index import WikiIndex
from jarvis.player_notes import PlayerNotes
from jarvis.tools.prices import PriceClient
from tests.test_character import INFO, NoLLM, StubChar, run, spoken
from tests.test_index import fake_embed


def page(title, text, section="Statistics"):
    return Chunk(title, "https://horizonffxi.wiki/" + title.replace(" ", "_"), section, text + "\nAdditional documented game information for this synthetic Horizon equipment and quest test entry.", 1)


def bot(tmp_path, market=None):
    ix = WikiIndex(tmp_path / "test.db", fake_embed)
    rows = [("Old Wand", "weapon type: Club", 1, 1, "WHM"),
            ("Good Wand", "weapon type: Club", 6, 25, "WHM"),
            ("Old Coat", "slot: Body", 1, 12, "WHM"),
            ("Fine Coat", "slot: Body", 3, 25, "WHM"),
            ("Great Coat", "slot: Body", 6, 26, "WHM"),
            ("Wrong Coat", "slot: Body", 12, 27, "WAR"),
            ("Future Coat", "slot: Body", 15, 50, "WHM"),
            ("Test Tunic", "slot: Body", 2, 19, "BLM"),
            ("Mage Gloves", "slot: Hands", 3, 28, "BLM")]
    ix.build([page(n, f"{n}\ntype: Armor\n{s}\nstats: MND +{x} INT +{x}\nlevel: {lv}\njobs: {job}")
              for n, s, x, lv, job in rows] + [
        page("Black Mage Equipment Guide", "Level 19: Test Tunic\nLevel 27: Wrong Coat", "Body"),
        page("Black Mage Equipment Guide", "Level 28: Mage Gloves", "Hands"),
        page("Sample Quest", "Start: Tester\nStart Location: Port Bastok J-5"),
        page("Sample Nest", "Name: Test Spider; Level: 35; Drop: Test Egg", "Notorious Monsters Found Here"),
        page("Good Wand", "Name | Level | Zone\nTest Bird | 20-21 | Test Woods", "Dropped From")])
    return Answerer(ix, NoLLM(), character=StubChar(INFO(equipment={"body": "Old Coat", "main": "Old Wand"})),
                    notes=PlayerNotes(tmp_path / "notes.json"), prices=market)


def test_wallet_speech(tmp_path):
    a = bot(tmp_path)
    run(a, "I have 50,000 gil.")
    assert "48,700" in spoken(run(a, "Okay, I spent a thousand and three hundred gil."))
    assert a.conversation.notes.get_gil("Testaroo") == 48700
    assert "36,700" in spoken(run(a, "Okay, I just bought something for 12k gil, do the math."))
    run(a, "I spent about 300 gil")
    assert a.conversation.notes.get_gil("Testaroo") == 36700


def test_blm_guide_and_scope(tmp_path):
    a = bot(tmp_path)
    for q in ["I want some new gear for my Black Mage",
              "Can you pull out the Black Mage equipment guide from the wiki?"]:
        events = run(a, q)
        assert "31" in spoken(events) and "Test Tunic" in spoken(events)
        assert any(s.title == "Black Mage Equipment Guide" for e in events if isinstance(e, Detail) for s in e.sources)
    assert "Mage Gloves" in spoken(run(a, "And for my hands?"))
    answer = spoken(run(a, "What can I have for Black Mage at level 19 gearwise?"))
    assert "Test Tunic" in answer and "Mage Gloves" not in answer and "19" in answer


def test_price_ranking_and_slot(tmp_path, monkeypatch):
    market = PriceClient(token="test")
    data = [dict(itemId=i, itemName=n, ah=dict(currentStock=1, single=dict(median=m)))
            for i, (n, m) in enumerate([("Wrong Coat", 10), ("Future Coat", 20), ("Good Wand", 400),
                                        ("Fine Coat", 650), ("Great Coat", 2000), ("Fine Coat +1", 1)])]
    monkeypatch.setattr(market, "_market", lambda timeout: data)
    a = bot(tmp_path, market)
    run(a, "I have 50,000 gil")
    answer = spoken(run(a, "What is the cheapest upgrade I could get for my character?"))
    assert "Good Wand" in answer and "400" in answer and "Old Wand" in answer
    assert a.conversation.notes.get_gil("Testaroo") == 50000
    answer = spoken(run(a, "What can I upgrade for cheap on my body?"))
    assert "Fine Coat" in answer and "650" in answer and "Great Coat" not in answer
    data[3]["ah"]["currentStock"] = 0
    assert "Great Coat" in spoken(run(a, "Cheapest upgrade for my body?"))
    assert "Good Wand" in spoken(run(a, "What gear could I have better in my hand?"))
    assert "Great Coat" in spoken(run(a, "And for the body?"))


def test_no_prices(tmp_path):
    answer = spoken(run(bot(tmp_path), "What can I upgrade for cheap?"))
    assert "cheapest" in answer and "can't" in answer


def test_direct_questions(tmp_path):
    a = bot(tmp_path)
    a.answer_length = "long"
    for q, expected in [("What does the Fine Coat do?", "MND +3"),
                        ("Where can I start Sample Quest?", "Port Bastok J-5"),
                        ("Which notorious monsters are in Sample Nest?", "Test Spider"),
                        ("What level do I need to wear the Fine Coat?", "25"),
                        ("How do I get Good Wand?", "20-21")]:
        assert expected in spoken(run(a, q)), q


def test_voice_and_craft(tmp_path):
    from jarvis.conversation import clean_disfluency
    assert clean_disfluency("How to get to Juno from Sandoria") == "How to get to Jeuno from San d'Oria"
    assert "San d'Oria" in clean_disfluency("Tell me more about San Dryad lorewise")
    a = bot(tmp_path)
    for q, value in [("My fishing craft level is at level 10", 10), ("Change my fishing level to level 11", 11)]:
        assert str(value) in spoken(run(a, q))
        assert a.conversation.crafts()["Fishing"] == value


def test_explicit_item_before_guide(tmp_path):
    a = bot(tmp_path)
    assert "25" in spoken(run(a, "What level do I need to wear the Fine Coat?"))
    assert "25" in spoken(run(a, "What level do I need to wear the Fine Coat?"))
    assert "Good Wand" in spoken(run(a, "Can I upgrade my weapon?"))
    assert "Fine Coat" in spoken(run(a, "What does Fine Coat do?"))


def test_new_question_escapes_slot_and_guide(tmp_path):
    from jarvis.knowledge.advice import request
    a = bot(tmp_path)
    run(a, "What can I upgrade on my body?")
    last = a.conversation.last()
    assert request("What can I upgrade for cheap?", last).slot == "all"
    assert request("And for cheap?", last).slot == "body"
    assert request("And where can I get it?", last) is None
    assert request("And how do I get it?", last) is None
    assert request("How do I upgrade the app?", last) is None
    assert request("What is the cheapest upgrade for my character?", last).slot == "all"
    assert request("How much is my armor worth?", last) is None
    assert request("How do I upgrade my weapon skill?", last) is None
    assert request("What can I improve on my hands?", last).slot == "hands"
    assert request("What is my new gear?", last) is None


def test_stat_isolation_and_provenance(tmp_path):
    from jarvis import gear
    from jarvis.agent import run_agent
    import threading

    class Unsupported:
        def chat_tools(self, *args, **kwargs):
            return {"content": "The mythical sword is best."}

    assert run_agent(Unsupported(), "best sword?", "en", None, None, threading.Event()) is None
    item = gear._item(page("Test Helm", "slot: Head\nlevel: 2\nstats: Ranged Accuracy +8 Magic Attack +9"))
    assert "ACCURACY" not in item.stats and "ATTACK" not in item.stats
    answer = spoken(run(Answerer(None, NoLLM()), "What is the best sword in the game?"))
    assert "job" in answer and "level" in answer


def test_no_unverified_prices_or_borrowed_loadout(tmp_path, monkeypatch):
    market = PriceClient(token="test")
    data = [dict(itemName="Great Coat +1", ah=dict(single=dict(median=10))),
            dict(itemName="Fine Coat", ah=dict(stack=dict(median=10)))]
    monkeypatch.setattr(market, "_market", lambda timeout: data)
    a = bot(tmp_path, market)
    assert "can't" in spoken(run(a, "Cheapest upgrade on my body?"))
    assert "active job" in spoken(run(a, "Cheapest gear upgrade for my Black Mage?"))
    assert "75" in spoken(run(a, "Black Mage equipment guide at level 99?"))


def test_exclusive_battle_never_directed_to_auction(tmp_path):
    a = bot(tmp_path)
    a.index.upsert_pages({"Test Boots": [
        page("Test Boots", "type: Armor\ntags: RareExclusive\nslot: Feet\nlevel: 5\njobs: WHM"),
        page("Test Boots", "Name | Zone | Level | Time | Members\nSample Battle | Example Woods | Level 30 | 15 minutes | 3 members", "BCNM")]})
    a.answer_length = "long"
    result = spoken(run(a, "How do I get Test Boots?"))
    assert "Sample Battle" in result and "Example Woods" in result and "trade" in result


def test_restricted_items_and_whole_set(tmp_path):
    a = bot(tmp_path)
    a.index.upsert_pages({"Restricted Coat": [page("Restricted Coat",
        "type: Armor\nslot: Body\nraces: Mithra\njobs: WHM\nlevel: 10\nstats: MND +40")]})
    result = run(a, "What should I upgrade throughout my entire gear?")
    detail = next(e.markdown for e in result if isinstance(e, Detail))
    assert "Good Wand" in detail and "Great Coat" in detail and "Restricted Coat" not in detail
    assert "Great Coat" in spoken(run(a, "What can I upgrade for my body?"))
    assert "Good Wand" in spoken(run(a, "And my hand?"))


def test_priced_followups(tmp_path, monkeypatch):
    market = PriceClient(token="test")
    data = [dict(itemName="Good Wand", ah=dict(single=dict(median=500))),
            dict(itemName="Great Coat", ah=dict(single=dict(median=1200)))]
    monkeypatch.setattr(market, "_market", lambda timeout: data)
    a = bot(tmp_path, market)
    run(a, "I have 50,000 gil")
    assert "48,700" in spoken(run(a, "Okay, I spent a thousand and three hundred gil."))
    assert "48,200" in spoken(run(a, "What's my cheapest upgrade?"))
    assert "47,500" in spoken(run(a, "What about the body?"))
    assert a.conversation.notes.get_gil("Testaroo") == 48700
    assert "Good Wand" in spoken(run(a, "What can I upgrade for cheap?"))
    assert "1,200" in spoken(run(a, "Which body gear can I upgrade for under 1,000 gil?"))


def test_wallet_short_followup_and_safe_values(tmp_path):
    a = bot(tmp_path)
    run(a, "Okay, I have fifty thousand gil.")
    assert "50,000" in spoken(run(a, "How many I have?"))
    assert "48,700" in spoken(run(a, "I spent 1,300 gil."))
    assert "48,700" in spoken(run(a, "How much do I have left?"))
    assert "48,700" in spoken(run(a, "How many gil I have?"))
    for q in ["Okay, if I spent 400 gil", "I spent a thousand and three hundred gil?", "I spent roughly 200 gil"]:
        run(a, q)
        assert a.conversation.notes.get_gil("Testaroo") == 48700


def test_no_live_forecast_from_static_wiki(tmp_path):
    from jarvis.texts import say
    a = bot(tmp_path)
    assert say("not_found") in spoken(run(a, "What's the weather in a real town today?"))


def test_reuse_explicit_equipment_slot(tmp_path):
    a = bot(tmp_path)
    assert "Old Wand" in spoken(run(a, "What's in my main hand?"))
    result = run(a, "How can I upgrade it?")
    detail = next(e.markdown for e in result if isinstance(e, Detail))
    assert "Good Wand" in detail and "Great Coat" not in detail
