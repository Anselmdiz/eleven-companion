from jarvis.answer import Answerer, Detail, MapMarks
from jarvis.config import Config
from jarvis.knowledge.clean import Chunk
from jarvis.knowledge.index import WikiIndex
from jarvis.knowledge.wiki_fetch import save_page
from tests.test_character import run, spoken, NoLLM
from tests.test_index import fake_embed


def assistant(tmp_path):
    ix = WikiIndex(tmp_path / "directions.db", fake_embed)
    pages = {
        "Northern San d'Oria": """[[West Ronfaure]]: {{Tooltip-Connection-Map|blip=GreenBlip|text=C-8|x=1}}
        <!-- [[Selbina]]: {{Position|Northern San d'Oria|A-1}} -->
        [[Selbina]]: {{Position|Northern San d'Oria|B-2}} (Exit only)
        [[Selbina]] via Teleport {{Position|Northern San d'Oria|B-3}}""",
        "West Ronfaure": "*[[La Theine Plateau]] {{Position|West Ronfaure|F-12}}",
        "La Theine Plateau": "[[Selbina]]: ({{Location Tooltip|area=La Theine Plateau|pos=I-13}})",
        "Selbina": "[[West Ronfaure]]: (limited access) {{Position|Selbina|D-3}}",
    }
    for zone, data in pages.items():
        save_page(tmp_path / "wiki", zone, "| Connections =\n" + data +
                  "\n| Type = Outdoor\n| Requirements = None\n", "wiki", "")
    ix.build([Chunk(z, f"https://horizonffxi.wiki/{i}", "",
                    f"{z}\nDescription: A test zone with a walking route.\nConnections: {pages[z]}", 1)
              for i, z in enumerate(pages)])
    return Answerer(ix, NoLLM(), Config(data_dir=tmp_path))


def test_walk_and_atlas_use_same_exits(tmp_path):
    a = assistant(tmp_path)
    ev = run(a, "Comment aller de Northern San d'Oria à Selbina ?", "fr")
    text = spoken(ev)
    assert "C-8" in text and "West Ronfaure" in text and "F-12" in text and "I-13" in text
    detail = next(e for e in ev if isinstance(e, Detail))
    assert len(detail.sources) == 3
    assert [(p["zone"], p["cells"]) for p in detail.places] == [
        ("Northern San d'Oria", ["C-8"]), ("West Ronfaure", ["F-12"]), ("La Theine Plateau", ["I-13"])]
    assert [e.cells for e in ev if isinstance(e, MapMarks)] == [["C-8"]]
    assert "F-12" in spoken(run(a, "Et depuis West Ronfaure ?", "fr"))


def test_clarify_start_and_never_reverse_exits(tmp_path):
    a = assistant(tmp_path)
    assert "?" in spoken(run(a, "How do I get to Selbina?"))
    assert "F-12" in spoken(run(a, "West Ronfaure"))
    ev = run(a, "How do I get to West Ronfaure from Selbina?")
    assert "can't confirm" in spoken(ev) and not any(isinstance(e, MapMarks) for e in ev)


def test_directions_use_stated_location(tmp_path):
    a = assistant(tmp_path)
    run(a, "I'm in West Ronfaure.")
    assert "F-12" in spoken(run(a, "Comment je vais à Selbina ?", "fr"))


def test_wiki_variations_never_use_other_zone_or_restricted_cells():
    from jarvis.directions import _exits
    data = """[[West]]: : ({{Location Tooltip| area = Zone| pos = F-9}})
    [[East]]: [[:File:Zone.png|H-4]]
    [[South]]: (J-7)
    [[North]]: (E-3) (Exit only)
    [[Hidden]]: [[:File:Other.png|I-8]]
    [[Missing]]: {{Position|Other|I-9}}"""
    assert list(_exits("Zone", data)) == [("West", "F-9"), ("East", "H-4"), ("South", "J-7")]


def test_directions_keep_english_for_a_bare_start_and_reject_wrong_target(tmp_path):
    a = assistant(tmp_path)
    assert "?" in spoken(run(a, "Comment aller à Selbina ?", "fr"))
    assert "take the exit" in spoken(run(a, "West Ronfaure", "en"))
    assert a.directions.find(a.index, tmp_path / "wiki",
                             "How do I get to the guild in Selbina?", None, "West Ronfaure") is None


def test_travel_to_previous_fishing_zone(tmp_path):
    from jarvis.conversation import TurnRecord
    a = assistant(tmp_path)
    a.conversation.record(TurnRecord("Où pêcher ?", "fr", "locations",
                                     entity="Moat Carp", zone="West Ronfaure"))
    ev = run(a, "Et comment j’y vais depuis Northern San d’Oria ?", "fr")
    assert "C-8" in spoken(ev) and "West Ronfaure" in spoken(ev)
