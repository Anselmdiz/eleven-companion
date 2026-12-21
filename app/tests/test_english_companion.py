"""Anonymized regressions from the December English voice sessions."""
from pathlib import Path

import numpy as np
import pytest

from jarvis import conversation, gear, prompts, router
from jarvis.settings import load_settings, validate, SettingsError
from jarvis.stt import Transcriber
from jarvis.tools.character import job_lookup
from jarvis.consistency import _wiki_flags
from jarvis.knowledge.clean import Chunk
from jarvis.knowledge.index import WikiIndex
from tests.test_index import fake_embed
from tests.test_character import INFO, NoLLM, Config, Answerer, StubChar, run, spoken, Detail


def test_legacy_config_and_ui_are_english(tmp_path):
    p = tmp_path / "config.toml"
    p.write_text('language = "fr"\ntts_volume = 0.6\n')
    assert load_settings(p)["language"] == "en"
    assert load_settings(p)["tts_volume"] == 0.6
    with pytest.raises(SettingsError):
        validate({"language": "fr"})
    ui = Path(__file__).parents[1] / "jarvis/ui/static"
    page = (ui / "index.html").read_text(encoding="utf-8")
    assert '<html lang="en">' in page and 'data-key="language"' not in page
    assert all(x in page for x in ("Settings", "Companion", "Character", "Knowledge base"))
    assert '<option value="auto">Automatic</option>' in page
    assert "French" not in prompts.SYSTEM_PROMPT


def test_whisper_skips_language_detection():
    class Model:
        def transcribe(self, audio, **kw):
            assert kw["language"] == "en"
            return [], None
    tr = Transcriber(device="cpu", model_factory=lambda *a: Model())
    assert tr.transcribe(np.ones(1000)).lang == "en"


def test_spoken_job_variants():
    for q in ("What's my job level for Black Mage?", "What level am I as Black Mage?",
              "I mean the job Black Mage is what level?", "What's my actual BLM level?"):
        assert job_lookup(q) == ("BLM", False)


def test_exclusive_auction_marker():
    assert _wiki_flags("tags: RareExclusive\nSold on the Auction House (Exclusive)")["ah"] is False


def test_followup_never_turns_verbs_into_items(tmp_path):
    ix = WikiIndex(tmp_path / "wiki.db", fake_embed)
    ix.build([Chunk(t, "https://horizonffxi.wiki/" + t, "", t + "\nDescription: " + "A sample item in the test wiki. " * 3, 1)
              for t in ("Hanger", "Searcher")])
    assert not conversation.named_titles("Can you search for the lore?", ix)
    assert not conversation.named_titles("Should I change the ring?", ix)


def test_short_and_long_term_ring_advice(tmp_path):
    ix = WikiIndex(tmp_path / "wiki.db", fake_embed)
    def ring(name, level, stats, jobs=""):
        return Chunk(name, "https://horizonffxi.wiki/" + name, "Statistics",
                     f"{name}\ntype: Armor\nslot: Ring\nlevel: {level}\nstats: {stats}\n{jobs}\nOther Uses:\nresale price: none\nHow to Obtain:", 1)
    ix.build([ring("Test Ring", 1, "MND +1 DEF +2"), ring("Candidate Ring", 36, "MND +3"),
              ring("Later Ring", 69, "MND +2", "jobs: WHM"),
              ring("Wrong Ring", 20, "MND +8", "jobs: WAR"),
              ring("Mana Ring", 32, "MP +15", "jobs: WHM"),
              ring("Wizard Ring", 30, "INT +4", "jobs: BLM")])
    char = StubChar(INFO(equipment={"ring1": "Test Ring", "ring2": "Unknown Band"}))
    a = Answerer(ix, NoLLM(), Config(character_name="Testaroo"), character=char)
    assert "Test Ring" in spoken(run(a, "What do I wear like for ring?"))
    for q in ("What would be a better ring for my level?", "So I should keep it until level 69?",
              "Is it good for my level?", "Which ring should I change?", "So you don't recommend changing the ring?"):
        ev = run(a, q)
        ans = spoken(ev)
        assert "Candidate Ring" in ans and "confirm" in ans and "Wrong Ring" not in ans, (q, ans)
        assert "Mana Ring" in next(e.markdown for e in ev if isinstance(e, Detail))
    assert "31" in spoken(run(a, "What's my job level for Black Mage?"))
    response = spoken(run(a, "What about rings for my Black Mage?"))
    assert "Wizard Ring" in response and "31" in response and "WHM" not in response


def test_lore_with_spoken_alias_and_followup(tmp_path):
    ix = WikiIndex(tmp_path / "wiki.db", fake_embed)
    ix.build([Chunk("San d'Oria", "https://horizonffxi.wiki/San_d'Oria", "",
                    "San d'Oria\nThe kingdom was built on the ashes of a civil war. Two orders of knights guard the city. The city has a castle.", 1),
              Chunk("San d'Oria", "https://horizonffxi.wiki/San_d'Oria", "Culture",
                    "San d'Oria - Culture\nThe kingdom has long been known for its skilled bladesmiths. They forge swords for both orders of knights.", 1)])
    a = Answerer(ix, NoLLM(), Config())
    for q in ("Can you tell me a little bit about the lore of Sandoria?",
              "So, can you, like, I don't know, search for the lore?"):
        ev = run(a, q)
        assert ("civil war" if "Sandoria" in q else "bladesmiths") in spoken(ev)
        assert next(e.sources[0].title for e in ev if isinstance(e, Detail)) == "San d'Oria"


def test_local_item_summary_and_topic_switch(tmp_path):
    ix = WikiIndex(tmp_path / "wiki.db", fake_embed)
    ix.build([Chunk("Test Ring", "https://horizonffxi.wiki/Test_Ring", "Statistics",
                    "Test Ring - Statistics\ntype: Armor\nslot: Ring\nlevel: 10\nstats: MND +2\njobs: WHM\nOther Uses:\nresale price: none", 1)])
    a = Answerer(ix, NoLLM(), Config())
    ev = run(a, "Tell me about Test Ring")
    assert "MND +2" in spoken(ev) and "10" in spoken(ev)
    assert next(e.sources[0].title for e in ev if isinstance(e, Detail)) == "Test Ring"


def test_intent_model_only_selects_a_known_action():
    import httpx
    import json
    import threading
    from jarvis.llm import LLM
    def respond(request):
        body = json.loads(request.content)
        assert body["stream"] is False
        assert "upgrade" in body["format"]["properties"]["intent"]["enum"]
        return httpx.Response(200, json={"message": {"content": json.dumps({"intent": result})}})
    model = LLM("http://127.0.0.1:11434", "test", transport=httpx.MockTransport(respond))
    for result in ("upgrade", "invented advice"):
        action = model.gear_intent("Would you hang onto those?", threading.Event())
        assert action == ("upgrade" if result == "upgrade" else "")


def test_unusual_gear_followup_checks_the_sheet_again():
    class IntentModel(NoLLM):
        def gear_intent(self, question, cancel):
            return "read"
    char = StubChar(INFO(equipment={"ring1": "First Ring"}))
    a = Answerer(None, IntentModel(), Config(character_name="Testaroo"), character=char)
    run(a, "What rings am I wearing?")
    char.info = INFO(equipment={"ring1": "New Ring"})
    assert "New Ring" in spoken(run(a, "What were those called again?"))


def test_exp_ring_from_comparison_page(tmp_path):
    ix = WikiIndex(tmp_path / "wiki.db", fake_embed)
    ix.build([Chunk("Exp Rings", "https://horizonffxi.wiki/Exp_Rings", "Comparison of Rings",
                    "Exp Rings - Comparison of Rings\nThese example rings increase experience for a limited time.\nAttribute | Sample Band | Second Band\nEXP Bonus | +25% | +10%", 1)])
    a = Answerer(ix, NoLLM(), Config())
    ev = run(a, "Tell me about Second Band")
    assert "experience" in spoken(ev) and "Second Band" in spoken(ev)
    assert next(e.sources[0].title for e in ev if isinstance(e, Detail)) == "Exp Rings"


def test_gear_price_compares_single_median_only_with_exact_match(tmp_path):
    from jarvis.tools.prices import PriceInfo
    class Market:
        name = "New Ring"
        def available(self):
            return True

        def lookup(self, item, timeout):
            assert item == "New Ring"
            return PriceInfo(self.name, 4600, 10000, None, "https://example.org/item")

    ix = WikiIndex(tmp_path / "wiki.db", fake_embed)
    ix.build([Chunk(name, "https://horizonffxi.wiki/" + name, "Statistics",
                    f"{name}\ntype: Armor\nslot: Ring\nlevel: 10\njobs: WHM\nstats: MND +{value}\nOther Uses:\nresale price: none", 1)
              for name, value in [("Old Ring", 1), ("New Ring", 3)]])
    char = StubChar(INFO(equipment={"ring1": "Old Ring"}))
    market = Market()
    a = Answerer(ix, NoLLM(), Config(character_name="Testaroo"), character=char, prices=market)
    ev = run(a, "Which ring should I change under 5,000 gil?")
    assert "4,600" in spoken(ev) and "400 gil under" in spoken(ev)
    assert any(s.url == "https://example.org/item" for e in ev if isinstance(e, Detail) for s in e.sources)
    assert "600 gil over" in spoken(run(a, "What about a budget of 4k gil?"))
    market.name = "New Ring +1"
    assert "4,600" not in spoken(run(a, "Which ring should I change under 5,000 gil?"))
