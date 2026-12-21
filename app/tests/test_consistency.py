import json
import time
from pathlib import Path

from jarvis.consistency import (Conflict, check_item, conflict_warning, precedence_key,
                                source_tag, sort_by_precedence)
from jarvis.knowledge.clean import Chunk


def ch(text, rank=1, url="https://horizonffxi.wiki/Item", title="Item"):
    return Chunk(title, url, "Statistics", text, rank)


def real(key):
    data = json.loads((Path(__file__).parent / "fixtures" / "consistency_chunks.json").read_text())
    return [Chunk(c["page_title"], c["url"], c["section"], c["text"], c["rank"]) for c in data[key]]


FACTS = {"rare": False, "ex": False, "stackable": True, "ah": True}


def test_check_item_detects_rare_mismatch():
    out = check_item(FACTS, [ch("tags: RareExclusive\nSold on the Auction House (Armor)")])
    fields = {c.field: c for c in out}
    assert fields["rare"] == Conflict("rare", False, True, "https://horizonffxi.wiki/Item")
    assert fields["ex"].official is False and fields["ex"].other is True
    assert "ah" not in fields


def test_no_conflict_when_equal():
    facts = {"rare": True, "ex": True, "stackable": 12, "ah": False}
    chunks = [ch("tags: RareExclusive\nstackable: 12\nSold on the Auction House (Undeliverable Exclusive)")]
    assert check_item(facts, chunks) == []


def test_real_ex_item_no_conflict_when_official_agrees():
    facts = {"name": "Adaman Sollerets", "rare": True, "ex": True, "stackable": False, "ah": False}
    assert check_item(facts, real("adaman_sollerets")) == []


def test_real_ex_item_official_ah_true_conflicts():
    facts = {"name": "Adaman Sollerets", "rare": True, "ex": True, "ah": True}
    assert [c.field for c in check_item(facts, real("adaman_sollerets"))] == ["ah"]


def test_real_moat_carp_agrees_and_disagrees():
    facts = {"name": "Moat Carp", "rare": False, "ex": False, "stackable": 12, "ah": True}
    assert check_item(facts, real("moat_carp")) == []
    out = check_item({**facts, "stackable": False}, real("moat_carp"))
    assert [(c.field, c.official, c.other) for c in out] == [("stackable", False, True)]


def test_rare_only_case():
    facts = {"name": "Peacock Charm", "rare": True, "ex": False, "ah": True}
    assert check_item(facts, real("rare_only")) == []
    out = check_item({**facts, "rare": False}, real("rare_only"))
    assert [c.field for c in out] == ["rare"]


def test_not_stackable_case():
    facts = {"name": "Silver Ring", "stackable": False}
    assert check_item(facts, real("not_stackable")) == []
    out = check_item({"name": "Silver Ring", "stackable": 12}, real("not_stackable"))
    assert [(c.field, c.official, c.other) for c in out] == [("stackable", True, False)]


def test_chunks_of_other_items_ignored():
    facts = {"name": "Moat Carp", "rare": False}
    other = [Chunk("Peacock Charm", "u", "s", "tags: Rare", 1)]
    assert check_item(facts, other) == []


def test_silent_wiki_is_not_a_conflict():
    assert check_item({"rare": True, "ex": True, "stackable": False, "ah": False},
                      [ch("A plain description with nothing about flags.")]) == []


def test_rank2_chunks_ignored():
    assert check_item(FACTS, [ch("tags: RareExclusive", rank=2, url="https://www.bg-wiki.com/x")]) == []


def test_missing_official_fields_skipped():
    assert check_item({}, [ch("tags: RareExclusive")]) == []


def test_passages_ordered_and_tagged_by_precedence():
    a = ch("a", 2, "https://www.bg-wiki.com/a")
    b = ch("b", 1, "https://www.reddit.com/r/HorizonXI/x")
    c = ch("c", 1, "https://horizonffxi.wiki/c")
    d = ch("d", 1, "https://api.horizonxi.com/items/1")
    assert [source_tag(x) for x in (d, c, b, a)] == [
        "[official]", "[Horizon wiki]", "[Horizon forum]", "[base game]"]
    assert sort_by_precedence([(a, 9), (b, 1), (c, 1), (d, 0), (c, 5)], key=lambda p: p[0],
                              score=lambda p: p[1]) == [(d, 0), (c, 5), (c, 1), (b, 1), (a, 9)]
    assert precedence_key(d) < precedence_key(c) < precedence_key(b) < precedence_key(a)


def test_detail_contains_conflict_warning():
    cs = check_item(FACTS, [ch("tags: Rare")])
    en = conflict_warning(cs, "en")
    assert "⚠ Sources disagree" in en and "the wiki says" in en
    assert "the official HorizonXI data says" in en and "Rare" in en
    assert "Sources disagree" in conflict_warning(cs, "fr")
    assert conflict_warning([], "en") == ""


def test_check_item_is_fast():
    chunks = [ch("tags: RareExclusive\nstackable: 12\nSold on the Auction House (X) " + "lorem ipsum " * 60) for _ in range(4)]
    t = time.perf_counter()
    for _ in range(20):
        check_item(FACTS, chunks)
    assert (time.perf_counter() - t) / 20 < 0.005
