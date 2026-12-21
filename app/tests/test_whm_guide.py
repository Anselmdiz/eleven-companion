"""The supplied Classic WHM guide is advice. Horizon is authoritative for equipment."""
import json
from pathlib import Path

import pytest

from jarvis.knowledge.clean import Chunk
from jarvis.knowledge.index import WikiIndex
from tests.test_index import fake_embed
from tests.test_character import INFO, NoLLM, Config, Answerer, StubChar, run, spoken, Detail


def test_snapshot_includes_each_table_and_ships_with_the_app():
    app = Path(__file__).parents[1]
    guide = json.loads((app / "data/whm_guide.json").read_text(encoding="utf-8"))
    assert guide["url"] == "https://classicffxi.fandom.com/wiki/White_Mage:_Guide_to_Weapons_and_Armor"
    assert len(guide["tables"]) == 28
    assert sum(len(t["rows"]) for t in guide["tables"]) == 539
    assert "whm_guide.json" in (app.parent / "packaging/jarvis.spec").read_text(encoding="utf-8")


@pytest.fixture
def companion(tmp_path):
    def item(name, level, stats, slot="main", jobs="WHM"):
        kind = "weapon type: Club" if slot == "main" else "slot: " + slot
        return Chunk(name, "https://horizonffxi.wiki/" + name.replace(" ", "_"), "Statistics",
                     f"{name}\ntype: Weapon\n{kind}\nlevel: {level}\njobs: {jobs}\nstats: {stats}\nOther Uses:\nresale price: none", 1)
    ix = WikiIndex(tmp_path / "guide.db", fake_embed)
    ix.build([item("Yew Wand +1", 18, "MND +4"),
              item("Cure Clogs", 59, "Cure spellcasting time -15%", "Feet"),
              item("Dark Staff", 51, "HMP +10"),
              item("Justice Badge", 7, "MND +3", "Neck"),
              item("Holy Phial", 26, "MP +9 MND +3", "Neck"),
              item("Apollo's Staff", 51, "Cure Potency +10%"),
              item("Aspir Wand", 39, "Cure Potency +99%"),
              item("Templar Mace", 71, "Coming soon! Cure Potency +95%"),
              Chunk("Solid Wand", "https://horizonffxi.wiki/Solid_Wand", "Synthesis Recipes",
                    "Solid Wand - Synthesis Recipes\ncraft: Woodworking\ncap: 32\nresult: Chestnut Wand\nhq result: Solid Wand\ncrystal: Wind", 1),
              item("Solid Wand", 32, "MND +5"),
              item("Dia Wand", 41, "Enhances Cure Potency"),
              item("Light Staff", 51, "Cure Potency +10%"),
              item("Holy Maul", 38, "STR +3"),
              item("Pilgrim's Wand", 10, "MP recovered while healing +2"),
              item("Forbidden Wand", 10, "MND +99"),
              item("Rose Wand", 28, "MND +99", jobs="WAR"),
              item("Willow Wand", 80, "MND +99"),
              item("Saintly Ring", 10, "MND +2", "Ring"),
              item("Solace Ring", 36, "MND +3", "Ring", jobs=""),
              item("Geist Earring", 38, "MND +1", "Ear")])
    char = StubChar(INFO(equipment={"main": "Yew Wand +1", "ring1": "Saintly Ring"}))
    return Answerer(ix, NoLLM(), Config(character_name="Testaroo"), character=char)


def detail(ev):
    return next(e for e in ev if isinstance(e, Detail))


def test_profile_guide_upgrade_and_horizon_disagreement(companion):
    ev = run(companion, "What weapon should I use on my White Mage?")
    reply = spoken(ev)
    assert "Solid Wand" in reply and "Yew Wand +1" in reply and "39" in reply
    assert "base game info, may differ on Horizon" in reply
    card = detail(ev)
    assert "Dia Wand" in card.markdown and "41" in card.markdown
    assert all(x not in card.markdown for x in ("Rose Wand", "Willow Wand", "Forbidden Wand"))
    assert any(s.rank == 2 and "classicffxi.fandom.com" in s.url for s in card.sources)
    assert any(s.rank == 1 and s.title == "Solid Wand" for s in card.sources)
    assert "Holy Maul" in spoken(run(companion, "And for melee?"))
    assert "Pilgrim's Wand" in spoken(run(companion, "And for resting?"))
    assert "Light Staff" in spoken(run(companion, "How about curing at 51?"))
    assert "31" in spoken(run(companion, "What's my Black Mage level?"))


def test_next_slot_and_item_followups(companion):
    run(companion, "What does the WHM weapon guide recommend for my level?")
    later = spoken(run(companion, "And after that?"))
    assert "41" in later and "Dia Wand" in later
    assert "Solace Ring" in spoken(run(companion, "What about rings?"))
    assert "Saintly Ring" in spoken(run(companion, "What ring am I wearing?"))
    assert "Geist Earring" in spoken(run(companion, "What earrings does the White Mage guide suggest?"))


def test_guide_without_profile_and_no_invented_eligibility(companion):
    companion.character = None
    ev = run(companion, "What rings does the WHM guide recommend at level 39?")
    assert "Solace Ring" in spoken(ev) and "confirm" in spoken(ev)
    assert "level" in spoken(run(companion, "What does the White Mage guide recommend for weapons at my level?")).lower()
    assert "Cure Potency" in spoken(run(companion, "What stats should I prioritize for healing as a WHM?"))
    ev = run(companion, "What does the WHM guide say about Ceres' Spica?")
    assert "Horizon" in spoken(ev) and "43" not in spoken(ev)


def test_overview_and_no_hijacking(companion):
    ev = run(companion, "What gear should I get as a level 39 White Mage?")
    assert all(x in detail(ev).markdown for x in ("Solid Wand", "Solace Ring", "Geist Earring"))
    assert "Yew Wand +1" in spoken(run(companion, "What do I have in my main hand?"))
    assert "39" in spoken(run(companion, "What's my White Mage level?"))


def test_trained_level_when_whm_is_equipped_as_support(companion):
    companion.character.info = INFO(main_job="BLM", main_level=50, jobs={"WHM": 39, "BLM": 50},
                                    sub_job="WHM", sub_level=25, equipment={"main": "Other Wand"})
    ev = run(companion, "What weapon should I use as WHM?")
    assert "Solid Wand" in spoken(ev) and "Other Wand" not in detail(ev).markdown


def test_guide_answers_why_and_references_previous_slot(companion):
    run(companion, "Which weapon should I use on WHM?")
    why = spoken(run(companion, "Why that one?"))
    assert "Solid Wand" in why and "MND" in why
    assert "41" in spoken(run(companion, "What's next?"))
    assert "51" in spoken(run(companion, "And after that?"))
    assert "Solid Wand" in spoken(run(companion, "How about at my level?"))


def test_guide_does_not_replace_an_absent_or_unrelated_subject(companion):
    from jarvis.knowledge import whm
    for q in ["How should I level White Mage?", "What's my main job as a WHM?",
              "Where can I get a Solid Wand?", "What weapon skill should I unlock for WHM?",
              "What is the best fishing rod for WHM?", "What gear should I get for my Black Mage?"]:
        assert whm.request(q, None) is None, q
    ev = run(companion, "What does the WHM gear guide say about Test Hat?")
    assert "couldn’t" in spoken(ev) and "Solid Wand" not in spoken(ev)


def test_guide_handles_role_without_profile_then_level_and_subsequent_slot(companion):
    companion.character = None
    run(companion, "Which weapon should I get for WHM?")
    assert "Solid Wand" in spoken(run(companion, "39"))
    assert "Solace Ring" in spoken(run(companion, "And my rings?"))
    assert "75" in spoken(run(companion, "At level 99?"))


def test_no_unreleased_or_latent_cure_bonus(companion):
    from jarvis.knowledge import whm
    from jarvis import gear
    latent = gear._item(Chunk("Medicine Ring", "https://example.org", "Statistics",
                              "slot: Ring\nlevel: 50\nstats: Latent effect: Cure potency +10%", 1))
    assert not whm._benefit(latent, "party", "")[1]
    run(companion, "What should I wear on White Mage at level 39?")
    assert "Solace Ring" in spoken(run(companion, "What about my rings?"))

def test_acquisition_and_guide_swap_notes(companion):
    run(companion, "Which weapon should I use on WHM?")
    obtain = spoken(run(companion, "How do I get it?"))
    assert "Chestnut Wand" in obtain and "Woodworking" in obtain
    ev = run(companion, "What does the WHM guide say about Cure Clogs?")
    assert "before" in spoken(ev).lower()
    why = spoken(run(companion, "Why that one?"))
    assert "for ." not in why and "before" in why.lower()
    ev = run(companion, "What does the WHM guide recommend for healing at level 51?")
    assert "Light Staff" in spoken(ev) and "Repose" in detail(ev).markdown
    assert "Dark Staff" in spoken(run(companion, "What about resting?"))
    ev = run(companion, "And healing at 75?")
    assert "Templar Mace" not in detail(ev).markdown


def test_a_named_guide_item_is_not_an_unrelated_gear_recommendation(companion):
    ev = run(companion, "Should I keep Light Staff for my White Mage?")
    assert "Repose" in spoken(ev) and "51" in spoken(ev)
    assert "Solid Wand" not in spoken(ev)


def test_full_guide_and_fresh_role_after_melee(companion):
    assert "Holy Maul" in spoken(run(companion, "Which WHM weapon should I use for melee?"))
    ev = run(companion, "What does the White Mage guide to weapons and armor recommend at 39?")
    assert "Solid Wand" in spoken(ev)
    assert "Geist Earring" in detail(ev).markdown
    assert "Holy Maul" not in detail(ev).markdown


def test_same_mind_prefers_extra_mp(companion):
    assert "Holy Phial" in spoken(run(companion, "Which neck piece should I get for WHM?"))


def test_level_followup_is_not_stored_as_player_level(companion):
    run(companion, "Which weapon should I get for WHM?")
    run(companion, "What's next?")
    assert "39" in spoken(run(companion, "What about my rings?"))
    assert "39" in spoken(run(companion, "What is my White Mage level?"))
