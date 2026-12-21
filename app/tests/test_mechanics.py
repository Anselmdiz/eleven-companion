"""Task 4d ingestion: BG-Wiki mechanics pages and FFXI lore pages (rank 2, tagged)."""
import json
import tomllib
from pathlib import Path

import httpx
import numpy as np
import pytest

from jarvis.knowledge import bgwiki_mechanics as bm
from jarvis.knowledge import ffwiki_lore as fl
from jarvis.knowledge.clean import Page, to_chunks
from jarvis.knowledge.index import WikiIndex, build_from_dir, load_pages
from jarvis.knowledge.wiki_fetch import USER_AGENT, save_page
from tests.test_index import fake_embed

DATA = Path(__file__).parent.parent / "data"

WT = """'''Skillchain''' is a chain of weapon skills used in sequence within a short time window, which deals extra magic damage to the target and opens a magic burst window for casters.

==Timing==
After a weapon skill you have a window of about eight seconds to continue the chain with the next weapon skill, so coordinate the order with your party members.

==Job Points==
Skillchain damage bonus from Job Points gifts at the Job Point level 99 cap is a post seventy five system.

===Gifts===
Gifts are given for job points spent on a job after Seekers of Adoulin, in this subsection only.

==Seekers of Adoulin==
Ambuscade and Sortie content is described here for level 99 characters only, which is not on the server.

==Community notes==
Players commonly open with a light weapon skill and close with a fusion or fragmentation weapon skill from the party.
"""


def test_post75_sections_dropped():
    kept, dropped = bm.filter_post75(WT)
    assert "weapon skills used in sequence" in kept
    assert "Timing" in kept and "Community notes" in kept  # "Community" is not "Unity"
    for gone in ("Job Point level 99", "Gifts are given", "Ambuscade and Sortie"):
        assert gone not in kept
    assert dropped == ["Job Points", "Gifts", "Seekers of Adoulin"]


@pytest.mark.parametrize("h,exp", [
    ("Job Points", True), ("Rhapsody", True), ("Rhapsody Key Items", True),
    ("Ultimate Skillchains", True), ("Wings of the Goddess", False), ("Master Levels", True), ("Unity Concord", True), ("Reives", True),
    ("Abyssea", True), ("Voidwatch", True), ("Item Level", True), ("iLvl", True),
    ("Level 99", True), ("Rhapsodies of Vana'diel", True), ("Odyssey", True), ("Sortie", True),
    ("Ambuscade", True), ("Gifts", True), ("Seekers of Adoulin", True),
    ("Community", False), ("Timing", False), ("Merit Points", False), ("Level Correction", False)])
def test_is_post75_heading(h, exp):
    assert bm.is_post75_heading(h) is exp


def test_dropped_headings_are_logged(caplog):
    with caplog.at_level("INFO"):
        bm.filter_post75(WT, page="Skillchain")
    assert "Skillchain" in caplog.text and "Seekers of Adoulin" in caplog.text


def _handler(pages, missing=(), calls=None):
    def h(req: httpx.Request) -> httpx.Response:
        assert req.headers["user-agent"] == USER_AGENT == "JarvisHorizonLocal/0.1"
        p = req.url.params
        if calls is not None:
            calls.append(dict(p))
        out = []
        for t in p["titles"].split("|"):
            if t in missing:
                out.append({"title": t, "missing": True})
            else:
                out.append({"title": t, "pageid": 1, "revisions": [{
                    "revid": 10, "timestamp": "2026-01-01T00:00:00Z",
                    "slots": {"main": {"content": pages.get(t, WT)}}}]})
        return httpx.Response(200, json={"query": {"pages": out}})
    return h


def _client(h):
    return httpx.Client(transport=httpx.MockTransport(h))


def test_mechanics_pages_rank2(tmp_path):
    out = tmp_path / "wiki"
    calls = []
    r = bm.fetch_mechanics(["Skillchain", "Magic Burst", "Nope Page"], out,
                           client=_client(_handler({}, missing={"Nope Page"}, calls=calls)),
                           delay=0, sleep=lambda s: None)
    assert r.fetched == ["Skillchain", "Magic Burst"] and r.missing == ["Nope Page"]
    pages = list(load_pages(out))
    assert len(pages) == 2
    for p in pages:
        assert p.rank == 2 and p.tag == "mechanics" and p.source == "bgwiki"
        assert p.title.endswith(" (BG-Wiki)")
        assert p.url == "https://www.bg-wiki.com/ffxi/" + p.title[:-len(" (BG-Wiki)")].replace(" ", "_")
        assert "Seekers of Adoulin" not in p.text_wiki
    chunks = [c for p in pages for c in to_chunks(p)]
    assert chunks and all(c.rank == 2 and c.tag == "mechanics" for c in chunks)
    assert len(calls) == 1  # one batched request, not one per page
    assert calls[0]["redirects"] == "1"


def test_batches_and_polite_delay(tmp_path):
    titles = [f"P{i}" for i in range(bm.BATCH + 3)]
    sleeps, calls = [], []
    bm.fetch_mechanics(titles, tmp_path / "w", client=_client(_handler({}, calls=calls)),
                       delay=30, sleep=sleeps.append)
    assert len(calls) == 2
    assert sleeps and all(s >= 30 for s in sleeps)  # bg-wiki robots.txt: Crawl-Delay 30


def test_incremental_update(tmp_path):
    out = tmp_path / "w"
    calls = []
    kw = dict(delay=0, sleep=lambda s: None)
    bm.fetch_mechanics(["Skillchain"], out, client=_client(_handler({}, calls=calls)), **kw)
    n = len(calls)
    # less than 24 h later: nothing is requested
    r = bm.fetch_mechanics(["Skillchain"], out, client=_client(_handler({}, calls=calls)), **kw)
    assert len(calls) == n and r.skipped
    # older than 24 h but same revision: only a revision-id check, no content
    st = json.loads((out / "_mechanics_state.json").read_text())
    st["last_update"] = "2020-01-01T00:00:00Z"
    (out / "_mechanics_state.json").write_text(json.dumps(st))
    calls.clear()
    r = bm.fetch_mechanics(["Skillchain"], out, client=_client(_handler({}, calls=calls)), **kw)
    assert len(calls) == 1 and calls[0]["prop"] == "revisions" and "content" not in calls[0]["rvprop"]
    assert r.fetched == []


def test_collision_with_horizon_page_gets_distinct_title(tmp_path):
    out = tmp_path / "w"
    save_page(out, "Skillchain", "Horizon text", "wiki", "2026")
    bm.fetch_mechanics(["Skillchain"], out, client=_client(_handler({})), delay=0,
                       sleep=lambda s: None)
    titles = sorted(p.title for p in load_pages(out))
    assert titles == ["Skillchain", "Skillchain (BG-Wiki)"]
    # a rank-2 page never has a Horizon title, even when no Horizon page exists
    out2 = tmp_path / "w2"
    bm.fetch_mechanics(["Skillchain"], out2, client=_client(_handler({})), delay=0,
                       sleep=lambda s: None)
    assert [p.title for p in load_pages(out2)] == ["Skillchain (BG-Wiki)"]
    assert next(p for p in load_pages(out) if p.title == "Skillchain").rank == 1


def test_horizon_beats_bgwiki_on_same_topic(tmp_path):
    out = tmp_path / "w"
    save_page(out, "Skillchain", WT.replace("weapon skills", "weapon skills (Horizon rule)"),
              "wiki", "2026")
    bm.fetch_mechanics(["Skillchain"], out, client=_client(_handler({})), delay=0,
                       sleep=lambda s: None)
    ix = build_from_dir(out, tmp_path / "w.db", fake_embed)  # both pages, as ensure_index does
    top = ix.search("skillchain weapon skills sequence", k=8, cap=8)
    assert top[0].chunk.rank == 1
    assert any(p.chunk.rank == 2 and p.chunk.page_title == "Skillchain (BG-Wiki)" for p in top)


def test_import_into_index_tags_and_upserts(tmp_path):
    out = tmp_path / "w"
    bm.fetch_mechanics(["Skillchain"], out, client=_client(_handler({})), delay=0,
                       sleep=lambda s: None)
    ix = WikiIndex(tmp_path / "w.db", fake_embed)
    ix.build([])  # empty index
    n = bm.import_into_index(ix, out)
    assert n >= 1
    ps = ix.page_chunks("Skillchain (BG-Wiki)")
    assert ix.page_chunks("Skillchain") == []  # exact title: only a Horizon page answers
    assert ps and all(p.chunk.tag == "mechanics" and p.chunk.rank == 2 for p in ps)
    m = ix.search("skillchain", tags=("mechanics",))
    assert m and all(p.chunk.tag == "mechanics" for p in m)
    n2 = bm.import_into_index(ix, out)  # idempotent
    assert len(ix.page_chunks("Skillchain (BG-Wiki)")) == len(ps) and n2 == n


def test_mechanics_list_is_curated():
    cfg = tomllib.loads((DATA / "mechanics_pages.toml").read_text(encoding="utf-8"))
    pages = cfg["pages"]
    assert 40 <= len(pages) <= 70 and len(set(pages)) == len(pages)
    for must in ("Skillchain", "Magic Burst", "Enmity", "Level Correction", "Treasure Hunter"):
        assert must in pages
    assert "Campaign" not in pages  # not on Horizon
    assert bm.load_titles(DATA / "mechanics_pages.toml") == pages


# ---- lore ----------------------------------------------------------------
LORE = """{{Infobox location|name=Crawlers' Nest}}
The '''Crawlers' Nest''' is an area in the Quicksand Caves region, home to the Quadav beastmen tribe and their vermin.

==Gameplay==
Players level here with a party of six at level 20 to 30 with trusts and more words.

==History==
The Quadav of the Crawlers' Nest were once a mining people who dug beneath the Gustaberg region before the war of the beastmen and the kingdoms of the Middle Lands.

==Trivia==
The music is called a very long name and plays in the area that nobody has ever cared about.
"""


def test_lore_keeps_story_sections_only():
    kept = fl.keep_lore_sections(LORE)
    assert "mining people" in kept and "home to the Quadav" in kept
    assert "Players level here" not in kept and "music is called" not in kept


def test_lore_pages_rank2_lore_tag(tmp_path):
    out = tmp_path / "w"
    r = fl.fetch_lore(["Crawlers' Nest", "Ghost Page"], out,
                      client=_client(_handler({"Crawlers' Nest": LORE}, missing={"Ghost Page"})),
                      delay=0, sleep=lambda s: None)
    assert r.fetched == ["Crawlers' Nest"] and r.missing == ["Ghost Page"]
    (p,) = list(load_pages(out))
    assert p.rank == 2 and p.tag == "lore" and p.source == "ffwiki"
    assert p.title == "Crawlers' Nest (FF Wiki)"
    assert p.url == "https://finalfantasy.fandom.com/wiki/Crawlers'_Nest"
    cs = to_chunks(p)
    assert cs and all(c.tag == "lore" and c.rank == 2 for c in cs)


def test_lore_skips_disambiguation(tmp_path):
    dis = "'''Jeuno''' may refer to:\n*The [[Grand Duchy of Jeuno]]\n\n{{disambig}}"
    r = fl.fetch_lore(["Jeuno"], tmp_path / "w", client=_client(_handler({"Jeuno": dis})),
                      delay=0, sleep=lambda s: None)
    assert r.fetched == [] and r.missing == ["Jeuno"]


def test_lore_title_does_not_replace_zone_page(tmp_path):
    out = tmp_path / "w"
    save_page(out, "Crawlers' Nest", "Horizon zone page", "wiki", "2026")
    fl.fetch_lore(["Crawlers' Nest"], out, client=_client(_handler({"Crawlers' Nest": LORE})),
                  delay=0, sleep=lambda s: None)
    titles = sorted(p.title for p in load_pages(out))
    assert titles == ["Crawlers' Nest", "Crawlers' Nest (FF Wiki)"]


def test_lore_list_is_curated():
    cfg = tomllib.loads((DATA / "lore_pages.toml").read_text(encoding="utf-8"))
    pages = cfg["pages"]
    assert 30 <= len(pages) <= 45 and len(set(pages)) == len(pages)
    for must in ("Crawlers' Nest", "Quadav", "Grand Duchy of Jeuno"):
        assert must in pages


def test_refs_and_comments_stripped_before_cleaning(tmp_path):
    from jarvis.knowledge.mw_pages import strip_refs
    assert strip_refs("above<ref>\"a note\" - 2013 update</ref> them<ref name=a/> ok<!-- x -->") \
        == "above them ok"


def test_migrate_titles_of_saved_pages(tmp_path):
    from jarvis.knowledge.mw_pages import migrate_titles
    save_page(tmp_path, "Skillchain", "x", "bgwiki", "2026")
    (f,) = tmp_path.glob("*.json")
    f.rename(tmp_path / ("bgwiki_" + f.name))
    assert migrate_titles(tmp_path, "bgwiki", "(BG-Wiki)") == 1
    assert migrate_titles(tmp_path, "bgwiki", "(BG-Wiki)") == 0
    assert [p.title for p in load_pages(tmp_path)] == ["Skillchain (BG-Wiki)"]


SAHAGIN = """{{infobox race|name=Sahagin}}
The '''Sahagin''' are a race of fish-like beastmen of Vana'diel who live in the sea caves.

==Appearances==
===''[[Final Fantasy V]]''===
Sahagin appear as enemies in the fifth game, a story long and unrelated to Vana'diel at all.
====''[[Final Fantasy V Advance]]''====
Another long sentence about the advance version of that other game and its monsters.
===''[[Final Fantasy XI]]''===
In the eleventh game the Sahagin are a beastman tribe living around the Sea Serpent Grotto.
===''[[Final Fantasy XIV]]''===
Online realm reborn words that are the Sahagin of that world, unrelated here.
===''[[Final Fantasy Tactics]]''===
Tactics words that do not belong to Vana'diel in any way, shape or form.

==Story==
The Sahagin worship their god Sekhmet in the Sea Serpent Grotto and raid fishermen nearby.
===''[[Final Fantasy XII: Revenant Wings]]''===
Revenant words about another game entirely.
"""


def test_lore_keeps_only_ffxi_content_sahagin():
    kept = fl.keep_lore_sections(SAHAGIN)
    assert "fish-like beastmen" in kept and "worship their god" in kept
    assert "eleventh game" in kept  # the FFXI subsection survives under "Appearances"
    for other in ("fifth game", "advance version", "realm reborn", "Tactics words",
                  "Revenant words"):
        assert other not in kept


def test_lore_tight_keep_regex_drops_generic_sections():
    wt = "Lead sentence about the place.\n==Appearance==\nA looks-like paragraph.\n==Relations==\nSome relations.\n"
    kept = fl.keep_lore_sections(wt)
    assert "Lead sentence" in kept and "looks-like" not in kept and "Some relations" not in kept


# ---- post-clean pass ------------------------------------------------------
from jarvis.knowledge import refclean
from jarvis.knowledge.clean import Chunk

TABLE = Chunk("Magic Burst (BG-Wiki)", "u", "Gear", (
    "Magic Burst (BG-Wiki) - Gear\n"
    'BGCOLOR="#CEE0F2" | Archmage\'s Gloves +3 | +20% | 99 | 119\n'
    'BGCOLOR="#CEE0F2" | Errant Hpl. | +10% | 75 | 119\n'
    'BGCOLOR="#CEE0F2" | Genbu\'s Kabuto | +10% | 70 | 1\n'
    'BGCOLOR="#CEE0F2" style="color:#fff;" | Dusk Gloves | +5% damage on magic bursts | 60 | 1\n'
    "Magic burst damage rises with skill. At level 99 it is capped by Job Points. "
    "The window opens after the skillchain and lasts a few seconds before closing."), 2, "mechanics")


def test_clean_pass_strips_residue_and_post75_rows():
    c = refclean.clean_chunk(TABLE)
    assert c is not None
    for bad in ("BGCOLOR", "style=", "Job Points", "level 99"):
        assert bad not in c.text
    assert "Archmage's Gloves +3" in c.text  # no Lv header in this chunk: a row is kept
    assert "Genbu's Kabuto | +10% | 70 | 1" in c.text and "Dusk Gloves" in c.text
    assert "The window opens after the skillchain" in c.text
    assert c.rank == 2 and c.tag == "mechanics"


def test_clean_pass_drops_mostly_residue_chunk():
    junk = Chunk("X (BG-Wiki)", "u", "s", "X (BG-Wiki) - s\n" + "\n".join(
        f'BGCOLOR="#CCCCFF" style="color:#FFFFFF;" colspan="2" | a{i}' for i in range(8)),
        2, "mechanics")
    assert refclean.clean_chunk(junk) is None


@pytest.mark.parametrize("term", ["level 99", "Rhapsody", "Seekers of Adoulin", "job points",
                                  "Abyssea", "item level", "iLvl", "Augment", "Master Level",
                                  "Unity", "Geas Fete", "Reives", "Domain Invasion", "Ambuscade",
                                  "Odyssey", "Sortie", "Voidwatch"])
def test_clean_pass_drops_post75_sentences(term):
    c = Chunk("T (BG-Wiki)", "u", "s",
              "T (BG-Wiki) - s\nPlain 75-era sentence that must stay in the text for the player to read. "
              f"This one talks about {term} content only. Another sentence of the old era stays as well.",
              2, "mechanics")
    out = refclean.clean_chunk(c)
    assert out and term not in out.text and "must stay" in out.text and "stays as well" in out.text


def test_chunks_from_dir_applies_clean_pass_to_tagged_pages_only(tmp_path):
    from jarvis.knowledge.index import chunks_from_dir
    d = {"title": "Foo (BG-Wiki)", "url": "u", "source": "bgwiki", "rank": 2, "updated": "",
         "tag": "mechanics",
         "text_wiki": "Foo is a thing.\nThe level 99 cap is irrelevant here, said a sentence that is long.\n"
                      "The old cap of seventy five applies to every monster and every player in the world, always."}
    (tmp_path / "a.json").write_text(json.dumps(d))
    texts = " ".join(c.text for c in chunks_from_dir(tmp_path))
    assert "level 99" not in texts and "old cap" in texts


PAD = " Filler: this sentence only makes the fixture long enough to be indexed (min 80 chars)."


def test_include_titles_are_normalised(tmp_path):
    ix = WikiIndex(tmp_path / "w.db", fake_embed)
    ix.build([Chunk("Crawlers' Nest", "u", "s", "Crawlers' Nest\nquadav zone" + PAD, 1),
              Chunk("Quadav (FF Wiki)", "u", "s", "Quadav (FF Wiki)\nquadav tribe" + PAD, 2, "lore")])
    got = {p.chunk.page_title for p in ix.search("quadav", tags=("lore",),
                                                  include_titles=("crawler's nest",))}
    assert got == {"Crawlers' Nest", "Quadav (FF Wiki)"}


def test_rank2_title_names_the_page_when_no_horizon_page(tmp_path):
    ix = WikiIndex(tmp_path / "w.db", fake_embed)
    ix.build([Chunk("Enmity (BG-Wiki)", "u", "s", "Enmity (BG-Wiki)\nhate list" + PAD, 2, "mechanics")])
    assert ix._norm_titles.get("enmity") == "Enmity (BG-Wiki)"


# ---- tables: real 75-era data must survive the clean pass -------------------
FIXD = Path(__file__).parent / "fixtures"


def _chunks_of(title, wikitext):
    from jarvis.knowledge.clean import Chunk as K  # noqa: F401
    page = Page(title=title, url="u", text_wiki=bm.filter_post75(
        refclean.flatten_tables(wikitext), title)[0], source="bgwiki", rank=2, updated="",
        tag="mechanics")
    return refclean.clean_chunks(to_chunks(page))


def test_treasure_hunter_table_survives():
    cs = _chunks_of("Treasure Hunter (BG-Wiki)", (FIXD / "bg_treasure_hunter_table.wiki").read_text())
    text = "\n".join(c.text for c in cs)
    assert "0 | 24.00% | 15.00% | 10.00% | 5.00% | 1.00% | 0.50% | 0.10%" in text
    assert "TH Level | Very Common" in text
    for bad in ("BGCOLOR", "style=", "{{", "}}", "Category:", "tier", "blu=yes", "THF90"):
        assert bad not in text


def test_skillchain_grid_survives_and_high_level_rows_dropped():
    cs = _chunks_of("Skillchain (BG-Wiki)", (FIXD / "bg_skillchain_tables.wiki").read_text())
    text = "\n".join(c.text for c in cs)
    assert "Fusion | - | Light" in text  # empty cell kept as "-", columns stay aligned
    assert "Property | Gravitation | Fusion" in text  # "Gravi<br>tation" rejoined
    assert "Errant Hpl. | +10% | 75" in text  # level column <= 75 kept
    assert "Archmage" not in text  # Lv column 99 dropped
    assert "BGCOLOR" not in text


def test_value_rows_without_level_header_are_kept():
    wt = "{|\n! Tier !! Points !! Reward\n|-\n| 10 || 104 || 25,000 gil, which is a real value\n|}\n"
    flat = refclean.flatten_tables(wt)
    assert "10 | 104 | 25,000 gil" in flat


@pytest.mark.parametrize("line", [
    "Some gear (Lv. 99) is strong and the rest of this sentence stays long enough to count.",
    "Gear (lv. 99-119 augmented) has bonuses, said the page about the item in a long line.",
    "Gear Level: 99 appears in the template form of this line of text used by gear pages.",
    "Gear Level:119 appears in the template form of this line of text used by gear pages.",
])
def test_clean_pass_drops_lv_abbreviation_and_colon_forms(line):
    c = Chunk("T (BG-Wiki)", "u", "s", "T (BG-Wiki) - s\nOld era sentence that stays in the chunk for the reader to see. "
              + line + "\nAnother old era line that is kept in the chunk as well, long enough.", 2, "mechanics")
    out = refclean.clean_chunk(c)
    assert out and "99" not in out.text and "119" not in out.text and "Old era sentence" in out.text


def test_clean_pass_strips_template_residue():
    c = Chunk("T (BG-Wiki)", "u", "s", "T (BG-Wiki) - s\nReal text about the mechanic which is kept for the player, long enough.\n"
              ":Category:Sambas\nCategory:Steps\nTable Flex }} mtier=I blu=yes\n{{ stray words follow here to keep the chunk long enough to be kept", 2, "mechanics")
    out = refclean.clean_chunk(c)
    for bad in ("Category", "Table Flex", "mtier", "blu=yes", "{{", "}}"):
        assert bad not in out.text
    assert "Real text" in out.text


def test_real_cached_pages_keep_their_tables():
    th = _chunks_of("Treasure Hunter (BG-Wiki)", (FIXD / "bg_treasure_hunter_cached.wiki").read_text(encoding="utf-8"))
    text = "\n".join(c.text for c in th)
    assert "24.00%" in text and "TH Level | Very Common" in text
    assert "BGCOLOR" not in text and "style=" not in text
    sc = _chunks_of("Skillchain (BG-Wiki)", (FIXD / "bg_skillchain_cached.wiki").read_text(encoding="utf-8"))
    text = "\n".join(c.text for c in sc)
    assert "Fusion" in text and "Light" in text and "Gravitation" in text
    assert any("Fusion |" in ln and "Light" in ln for ln in text.splitlines())
    assert "Gravi | tation" not in text and "BGCOLOR" not in text
