"""Task 4b: retrieval quality (synonyms, normalisation, title boost, relevance gate)."""
import sqlite3
import zlib

import numpy as np

from jarvis.answer import Answerer, Say
from jarvis.config import Config
from jarvis.knowledge import index as idx
from jarvis.knowledge.clean import Chunk, Page, to_chunks
from jarvis.knowledge.index import Passage, WikiIndex, normalize_text
from jarvis.knowledge.synonyms import expand
from jarvis.llm import split_sentences
from jarvis import prompts, router
from jarvis.router import Route, route
from jarvis.texts import say


def fake_embed(texts):
    out = np.zeros((len(texts), 256), dtype=np.float32)
    for i, t in enumerate(texts):
        t = f"  {t.lower()}  "
        for j in range(len(t) - 2):
            out[i, zlib.crc32(t[j:j + 3].encode()) % 256] += 1
    return out


def C(title, text, section="Overview", rank=1):
    head = title if section == title else f"{title} - {section}"
    return Chunk(title, f"https://x/{title.replace(' ', '_')}", section, f"{head}\n{text}", rank)


SUPPORT = C("Support Job", "In order to gain the ability to equip a Support Job, a character must first "
            "reach Level 18 in a job, then complete one of the following quests: Elder Memories, "
            "from Isacio, at Selbina G-10, or The Old Lady, from Vera, at Mhaura G-10.",
            section="How To Obtain")
BST = C("BST Subjob Solo Leveling Guide",
        "Subjob leveling as BST: how to level your subjob solo. Charm a pet at level 35 and stay "
        "more than 25 yalms from your pet. Subjob level 20 to 30 in Crawler's Nest, the crawlers "
        "there are easy prey for a level 60+ beastmaster leveling a subjob.", section="Leveling")
NEST = C("Crawlers' Nest", "Dungeon in Derfland. Regular monsters: Blazer Beetle level 52-54, "
         "Death Jacket level 40-42, Doom Scorpion level 45-47, Crawler Hunter level 60-62.",
         section="Regular Monsters Found Here")
CARP = C("Moat Carp", "Moat Carp can be fished in Bastok Markets, West Ronfaure and Davoi with "
         "insect paste as bait.", section="Fishing")


def make(tmp_path, chunks, name="w.db"):
    ix = WikiIndex(tmp_path / name, fake_embed)
    ix.build(chunks)
    return ix


# ---- synonyms ------------------------------------------------------------------
def test_synonyms_expand():
    assert "Support Job" in expand("how do I unlock subjob")
    assert "Support Job" in expand("sub job")
    assert "obtain" in expand("how do I unlock subjob").lower()
    assert "Ninja" in expand("how to unlock nin")
    assert "Beastmaster" in expand("bst leveling")
    assert "level" in expand("what lvl").lower()
    e = expand("Comment débloquer le subjob, où pêcher, quel niveau ?").lower()
    assert "unlock" in e and "fish" in e and "level" in e and "where" in e


def test_normalize_possessives_and_plurals():
    assert normalize_text("Crawler's") == normalize_text("Crawlers'") == normalize_text("crawlers")
    assert normalize_text("Moat Carps") == normalize_text("moat carp")
    assert normalize_text("F-8 1,000") == "f-8 1,000"


# ---- search --------------------------------------------------------------------
def test_subjob_finds_support_job(tmp_path):
    ix = make(tmp_path, [BST, SUPPORT, NEST, CARP])
    assert ix.search("how do I unlock subjob")[0].chunk.page_title == "Support Job"


def test_possessive_crawlers_nest(tmp_path):
    ix = make(tmp_path, [BST, SUPPORT, NEST, CARP])
    assert ix.search("what level is Crawler's Nest")[0].chunk.page_title == "Crawlers' Nest"


def test_title_boost(tmp_path):
    same = "a shared paragraph about leveling and fishing in the old days, long enough to be indexed"
    ix = make(tmp_path, [C("Alpha Guide", same + " alpha"), C("Selbina", same + " selbina"),
                         C("Beta Notes", same + " beta")])
    assert ix.search("tell me about selbina leveling and fishing")[0].chunk.page_title == "Selbina"


def test_search_returns_at_most_4(tmp_path):
    chunks = [C(f"Fish {i}", f"Fish number {i} is caught in Bastok Markets with a lure.") for i in range(10)]
    ix = make(tmp_path, chunks)
    assert len(ix.search("fish caught in bastok markets")) <= 4
    assert len(ix.search("fish caught in bastok markets", k=10)) <= 4


def test_short_chunks_skipped(tmp_path):
    ix = make(tmp_path, [C("Peacock Charm", "Peacock Charm", section="Peacock Charm"), CARP])
    assert all(p.chunk.page_title != "Peacock Charm" for p in ix.search("peacock charm"))


def test_relevance_field(tmp_path):
    assert Passage(CARP, 0.1).relevance == 0.0  # old constructors still work
    ix = make(tmp_path, [BST, SUPPORT, NEST, CARP])
    top = ix.search("where can I fish moat carp")[0]
    assert top.chunk.page_title == "Moat Carp" and top.relevance == 1.0  # title match
    r = ix.search("who won the world cup in 2022")
    assert r and all(p.relevance < 0.55 for p in r)


def test_schema_version_wipes_old_index(tmp_path):
    db = tmp_path / "old.db"
    con = sqlite3.connect(db)
    con.executescript("""
        CREATE TABLE chunks(id INTEGER PRIMARY KEY, page_title TEXT, url TEXT, section TEXT,
          text TEXT, rank INTEGER);
        CREATE VIRTUAL TABLE chunks_fts USING fts5(text);
        INSERT INTO chunks VALUES(1,'X','u','s','X - s\nsome old text that was indexed before',1);
        INSERT INTO chunks_fts(rowid,text) VALUES(1,'X - s some old text');""")
    con.commit()
    con.close()
    ix = WikiIndex(db, fake_embed)
    assert ix.needs_rebuild and ix._count() == 0
    ix.build([CARP])
    assert not ix.needs_rebuild
    assert not WikiIndex(db, fake_embed).needs_rebuild


def test_ensure_index_builds_when_needed(tmp_path):
    d = tmp_path / "pages"
    d.mkdir()
    import json
    page = dict(title="Moat Carp", url="u", source="wiki", rank=1, updated="2026",
                text_wiki="==Fishing==\nMoat Carp can be fished in Bastok Markets and West Ronfaure with a lure or insect paste.")
    (d / "a.json").write_text(json.dumps(page))
    ix = idx.ensure_index(d, tmp_path / "e.db", fake_embed)
    assert ix.search("moat carp")[0].chunk.page_title == "Moat Carp"


# ---- router --------------------------------------------------------------------
def test_relevance_gate_sends_offtopic_to_web(tmp_path):
    ix = make(tmp_path, [BST, SUPPORT, NEST, CARP])
    assert route("who won the world cup", ix).kind == "web"
    assert route("where can I fish moat carp", ix).kind == "wiki"
    assert not hasattr(router, "WEB_THRESHOLD")
    assert 0 < router.RELEVANCE_MIN < 1


# ---- prompt --------------------------------------------------------------------
def test_prompt_has_no_tag_rule():
    sp = prompts.SYSTEM_PROMPT
    assert say("base_game_tag", "en") not in sp and say("base_game_tag", "fr") not in sp
    assert "3 or 4" in sp and "how many more" in sp


# ---- speech --------------------------------------------------------------------
def test_long_sentence_flushed_at_comma():
    zones = ", ".join(["Bastok Markets", "West Ronfaure", "Davoi", "Jugner Forest", "Dragon's Aery",
                       "East Sarutabaruta", "Eastern Altepa Desert", "Boyahda Tree", "Al Zahbi",
                       "Lufaise Meadows", "Misareaux Coast", "Batallia Downs"])
    text = f"You can fish Moat Carp at F-8 in {zones}, and many more places with 1,000 gil bait."
    toks = [text[i:i + 7] for i in range(0, len(text), 7)]
    out = list(split_sentences(iter(toks)))
    assert len(out) >= 2
    assert out[0].endswith(",") and len(out[0]) <= 175
    assert " ".join(out) == text
    assert all("F-" not in o or "F-8" in o for o in out)
    assert not any(o.endswith("1,") for o in out)


def test_comma_fragments_count_toward_sentence_budget():
    # review fix round 1: a comma fragment is spoken audio too, it counts toward the 3
    long = ("Moat Carp bites in " + ", ".join(f"zone number {i} near the lake" for i in range(8))
            + ". It needs insect paste. Skill cap is 11. Use a Willow Fishing Rod.")
    toks = [long[i:i + 9] for i in range(0, len(long), 9)]

    class LLM:
        def stream(self, messages, cancel):
            yield from toks

    a = Answerer(None, LLM(), Config(),
                 router=lambda q, ix: Route("wiki", None, [Passage(CARP, 0.1, 1.0)]))
    import threading
    said = [e.text for e in a.run("q", "en", threading.Event()) if isinstance(e, Say)]
    assert len(said) == 3 and said[0].endswith(",")


# ---- cleaning: templates that carry the answer -------------------------------------
def _text(title, wiki):
    return "\n".join(c.text for c in to_chunks(Page(title, "https://horizonffxi.wiki/X", wiki, "wiki", 1, "")))


def test_clean_quest_header_kept():
    t = _text("Ayame and Kaede", "{{Quest Header\n|Start=[[Kaede]]\n|Start Location = {{location|Port Bastok|J-5}}"
              "\n|Requirements=Level 30<br>Access to [[Norg]]\n|Rewards=The [[Ninja]] job\n}}\n==Walkthrough==\nTalk to Kaede.")
    assert "Rewards: The Ninja job" in t and "Requirements: Level 30" in t and "Port Bastok J-5" in t


def test_clean_mob_table_lines_kept():
    t = _text("Crawlers' Nest", "==Regular Monsters Found Here==\n{{TableMobHeader-Regular}}\n"
              "{{TableMobLine-Regular | Name= Blazer Beetle| Spawn=| Lvl= 52-54| Drop= [[Insect Wing]]<br>[[Beetle Jaw]]"
              "| Steal= | Family= Beetles | NumSpawns= 12<br>Respawn: 5 min| Note= A, L}}\n")
    assert "Blazer Beetle" in t and "52-54" in t and "Insect Wing" in t


def test_clean_stats_and_changes_kept():
    t = _text("Peacock Charm", "==Statistics==\n{{Item Statistics\n| slot = Neck\n"
              "| stats = {{stat|dark|-10}} {{stat|Accuracy|+10}}\n| level = 33\n}}\n"
              "== Horizon Changes {{changes}} ==\n{{HorizonChangesBox|Obtainable from [[Argus]] only.}}\n"
              "==Job Abilities==\n20 {{Changes|learned at Lv.20 instead of Lv.40}} Yonin\n")
    assert "Accuracy +10" in t and "level: 33" in t
    assert "Obtainable from Argus only." in t and "learned at Lv.20 instead of Lv.40" in t


def test_clean_job_infobox_unlock_kept():
    t = _text("Ninja", "{{Job Infobox\n| name = Ninja\n| short = NIN\n| unlock = [[Ayame and Kaede]]\n}}\n"
              "Strict training in the forbidden arts of the Far East.")
    assert "unlock: Ayame and Kaede" in t


def test_small_sections_merged_not_lost():
    wiki = ("==Statistics==\n{{Item Statistics\n| slot = Neck\n| level = 33\n| jobs = All Jobs\n}}\n"
            "==Dropped From==\n{| class=\"horizon-table\"\n! Name\n! Level\n! Zone\n|-\n| [[Argus]] (NM)\n| 36-37\n"
            "| [[Maze of Shakhrami]]\n|}\n")
    chunks = to_chunks(Page("Peacock Charm", "u", wiki, "wiki", 1, ""))
    joined = "\n".join(c.text for c in chunks)
    assert "Maze of Shakhrami" in joined and "level: 33" in joined
    assert all(idx.real_len(c) >= 80 for c in chunks) or len(chunks) == 1


def test_clean_infobox_inside_div_and_no_image_junk():
    t = _text("Ninja", '__NOTOC__\n<div class="flex-container">\n<div class="flex-container-item-2">\n'
              "{{Job Infobox\n| name = Ninja\n| unlock = [[Ayame and Kaede]]\n}}\n</div>\n"
              "[[File:Mandy NIN.png|center|x313px|alt=cartoon mandragora]]\n</div>\n"
              "[[Image:Norg.png|thumb|100px|Norg]]\nStrict training in the forbidden arts of the Far East.")
    assert "unlock: Ayame and Kaede" in t
    assert "px" not in t and "NOTOC" not in t and "mandragora" not in t


# ---- after eval run 1 -------------------------------------------------------------
SWORD = C("??? Sword", "An unappraised sword found in Assault; appraisal gives one of several swords "
          "such as the Princely Sword or the Gold Sword.", section="Appraisal Results")


def test_single_word_is_not_fuzzy_matched_to_a_title(tmp_path):
    # "world" ~ "sword" (ratio 80): a single short word must not pull in a page title
    ix = make(tmp_path, [SWORD, CARP, SUPPORT])
    assert all(p.relevance < 1.0 for p in ix.search("who won the world cup in 2022"))
    assert ix.search("where can I fish mode carp")[0].chunk.page_title == "Moat Carp"


def test_level_synonym_both_ways():
    assert "lvl" in expand("what level is it").lower().split()


def test_mob_level_key_spelled_out():
    t = _text("Crawlers' Nest", "==Regular Monsters Found Here==\n"
              "{{TableMobLine-Regular | Name= Blazer Beetle| Lvl= 52-54| Family= Beetles}}\n")
    assert "Level: 52-54" in t


def test_router_drops_unrelated_passages(tmp_path):
    ix = make(tmp_path, [BST, SUPPORT, NEST, CARP])
    r = route("where can I fish moat carp", ix)
    assert r.kind == "wiki" and all(p.relevance >= router.RELEVANCE_MIN for p in r.passages)


def test_list_capped_to_four_items_with_count():
    from jarvis.answer import cap_lists
    zones = ["Al Zahbi", "Bastok Markets", "Boyahda Tree", "Davoi", "Dragon's Aery", "Jugner Forest",
             "Korroloka Tunnel", "Rabao"]
    whole = "You can fish Moat Carp in " + ", ".join(zones[:-1]) + ", and " + zones[-1] + "."
    assert cap_lists([whole], "en") == ["You can fish Moat Carp in Al Zahbi, Bastok Markets, Boyahda Tree, "
                                        "Davoi, and 4 more."]
    fr = "Tu peux la pêcher à " + ", ".join(zones[:-1]) + " et " + zones[-1] + "."
    assert cap_lists([fr], "fr")[-1].endswith("Davoi, and 4 more.")
    # streamed in comma fragments: frag1 holds 5 items (not over the cap yet, spoken whole);
    # the rest is counted and said at the end
    frag1 = "You can fish Moat Carp in " + ", ".join(zones[:5]) + ","
    frag2 = ", ".join(zones[5:7]) + ", and Rabao."
    out = cap_lists([frag1, frag2, "Use insect paste."], "en")
    assert out == [frag1, "and 3 more.", "Use insect paste."]
    short = "It drops a Crawler Egg, Royal Jelly, Silk Thread and a Tiphia Sting."
    assert cap_lists([short], "en") == [short]
    prose = "To unlock a subjob, reach level 18, then do Elder Memories in Selbina or The Old Lady in Mhaura."
    assert cap_lists([prose], "en") == [prose]


def test_fuzzy_title_needs_same_word_shape(tmp_path):
    # misheard names keep their words ("mode carp" ~ "Moat Carp"); "selbina fish" is not
    # "Selbina Milk" and "for fishing" is not "Norg/Fishing"
    milk = C("Selbina Milk", "A bottle of milk sold in Selbina by the general store, a cooking ingredient.")
    norg = C("Norg/Fishing", "Fishing in Norg: Moat Carp is not here, but Cobalt Jellyfish and Bastore Sardine are.")
    ix = make(tmp_path, [milk, norg, CARP, SUPPORT])
    assert "Selbina Milk" not in ix._titles_named("can I fish in selbina fish fishing")
    assert "Norg/Fishing" not in ix._titles_named("what bait should I use for fishing")
    assert "Moat Carp" in ix._titles_named("where can I fish mode carp")


# ---- after eval run 2 -------------------------------------------------------------
def test_zone_monster_level_range_summarised():
    wiki = ("{{Zone Infobox\n| Region = Derfland\n| Type = Dungeon\n| Requirements = None\n}}\n"
            "==Notorious Monsters Found Here==\n"
            "{{TableMobLine-NM | Name= Awd Goggie| Lvl= 68| Family= Crawlers}}\n"
            "{{TableMobLine-NM | Name= Drone Crawler| Lvl= 50 & 55| Family= Crawlers}}\n"
            "==Regular Monsters Found Here==\n"
            "{{TableMobLine-Regular | Name= Death Jacket| Lvl= 40-42| Family= Bees}}\n"
            "{{TableMobLine-Regular | Name= Knight Crawler| Lvl= 60-63| Family= Crawlers}}\n"
            "{{TableMobLine-Regular | Name= Den Beetle| Lvl= ~56| Family= Beetles}}\n"
            "{{TableMobLine-Regular | Name= Frank| Lvl= {{Information Needed}}| Family= Scorpions}}\n")
    first = to_chunks(Page("Crawlers' Nest", "u", wiki, "wiki", 1, ""))[0].text
    assert "Monster levels: 40-63 (notorious monsters 50-68)" in first


def test_elemental_stat_is_a_resistance():
    t = _text("Peacock Charm", "==Statistics==\n{{Item Statistics\n| slot = Neck\n"
              "| stats = {{stat|dark|-10}} {{stat|Accuracy|+10}}\n| level = 33\n}}\n")
    assert "Dark resistance -10" in t and "Accuracy +10" in t


# ---- review fix round 1 ------------------------------------------------------------
FILL = " Filler so that this chunk is long enough to be indexed by the wiki index."


def _generic(title, n, body):
    return [C(title, f"{body} part {i}." + FILL, section=f"S{i}") for i in range(n)]


def test_generic_fishing_page_does_not_flood(tmp_path):
    carp = C("Moat Carp", "Moat Carp is fished in Davoi and Rabao with an insect ball." + FILL, section="Fishing")
    ix = make(tmp_path, _generic("Fishing", 6, "General fishing skill section") + [carp])
    r = route("Où pêcher la carpe ?", ix)
    assert "Moat Carp" in [p.chunk.page_title for p in r.passages] or r.kind == "web"
    assert not any(p.chunk.page_title == "Fishing" and p.relevance == 1.0
                   for p in ix.search("Où pêcher la carpe ?"))


def test_quests_page_does_not_flood(tmp_path):
    carp = C("Moat Carp", "Moat Carp is fished in Davoi and Rabao with an insect ball." + FILL, section="Fishing")
    ix = make(tmp_path, _generic("Quests", 6, "List of quests") + [carp])
    r = ix.search("how do I unlock the airship")
    assert not any(p.relevance == 1.0 for p in r)  # "quest" is a synonym, not the player's word


def test_subgram_ninja_not_named_when_ninja_tekko(tmp_path):
    chunks = _generic("Ninja", 6, "Ninja section about job traits and history")
    chunks.append(C("Ninja Tekko", "Ninja Tekko: hands armor, level 74, DEF 10, Evasion +3." + FILL,
                    section="Statistics"))
    ix = make(tmp_path, chunks)
    assert ix._titles_named("what level is ninja tekko") == {"Ninja Tekko"}
    r = ix.search("what level is ninja tekko")
    assert r[0].chunk.page_title == "Ninja Tekko"
    assert all(p.relevance < 1.0 for p in r if p.chunk.page_title == "Ninja")


def test_named_page_only_boosts_retrieved_chunks(tmp_path):
    # a named page with many chunks contributes its retrieved chunks + at most its first one
    chunks = _generic("Selbina", 12, "Selbina town notes about merchants and the ferry")
    chunks += [C(f"Other {i}", f"Selbina is mentioned here, other page {i}." + FILL) for i in range(3)]
    ix = make(tmp_path, chunks)
    r = ix.search("tell me about selbina")
    assert len(r) <= 4 and r[0].chunk.page_title == "Selbina"


def test_list_cap_never_invents_an_item():
    a = "You can fish it in Al Zahbi, Bastok Markets, Davoi, Rabao and Norg."
    assert cap_lists_([a]) == [a]
    six = "You can fish it in Al Zahbi, Bastok Markets, Davoi, Rabao, Norg and Selbina."
    assert cap_lists_([six]) == ["You can fish it in Al Zahbi, Bastok Markets, Davoi, Rabao, and 2 more."]


def test_list_cap_keeps_instructions():
    b = "Reach level 18, talk to Isacio, go to Selbina G-10, finish Elder Memories, and come back."
    assert cap_lists_([b]) == [b]


def test_list_cap_speaks_the_non_list_tail():
    text = ("You can fish Moat Carp in " + ", ".join(f"Zone Name {i}" for i in range(14))
            + ", and many more places with 1,000 gil bait.")
    pieces = list(split_sentences(iter([text[i:i + 7] for i in range(0, len(text), 7)])))
    out = " ".join(cap_lists_(pieces))
    assert "Zone Name 0" in out and "Zone Name 3" in out and "Zone Name 5" not in out
    assert "1,000 gil bait." in out and "more" in out


def test_list_cap_last_held_item_is_spoken_not_counted():
    frag1 = "You can fish it in Al Zahbi, Bastok Markets, Davoi, Rabao, Norg,"
    out = cap_lists_([frag1, "and Selbina."])
    assert out == [frag1, "and Selbina."]


def cap_lists_(pieces, lang="en"):
    from jarvis.answer import cap_lists
    return cap_lists(pieces, lang)


def test_norm_titles_swapped_atomically(tmp_path):
    ix = make(tmp_path, [CARP, SUPPORT])
    before = ix._norm_titles
    ix._refresh_titles()
    assert ix._norm_titles is not before  # a new dict, never mutated in place
    assert before  # the old snapshot is still complete for a search in flight


def test_relevance_min_from_config(tmp_path):
    assert Config().relevance_min == 0.60
    from jarvis.config import load_config
    p = tmp_path / "c.toml"
    p.write_text("relevance_min = 0.99\n")
    assert load_config(p).relevance_min == 0.99
    ix = make(tmp_path, [BST, SUPPORT, NEST, CARP])
    q = "what does a beastmaster do with a pet"
    assert route(q, ix, relevance_min=0.0).kind == "wiki"
    assert route(q, ix, relevance_min=0.999).kind == "web"


def test_answerer_passes_relevance_min_to_default_router(tmp_path, monkeypatch):
    seen = {}

    def fake_route(q, ix, relevance_min=None):
        seen["min"] = relevance_min
        return Route("wiki", None, [])

    import jarvis.answer as ans
    monkeypatch.setattr(ans, "default_route", fake_route)
    import dataclasses
    a = ans.Answerer(None, object(), dataclasses.replace(Config(), relevance_min=0.42))
    import threading
    list(a.run("q", "en", threading.Event()))
    assert seen["min"] == 0.42


def test_ensure_index_survives_ollama_down(tmp_path):
    import json

    def down(texts):
        raise RuntimeError("Ollama injoignable")

    d = tmp_path / "pages"
    d.mkdir()
    page = dict(title="Moat Carp", url="u", source="wiki", rank=1, updated="2026",
                text_wiki="==Fishing==\nMoat Carp can be fished in Bastok Markets and West Ronfaure with a lure or insect paste.")
    (d / "a.json").write_text(json.dumps(page))
    ix = idx.ensure_index(d, tmp_path / "down.db", down)
    assert ix.needs_rebuild  # vectors missing: rebuild when Ollama is back
    assert ix.search("moat carp")[0].chunk.page_title == "Moat Carp"  # FTS only


def test_rank2_only_answer_speaks_base_game_tag():
    p2 = Passage(Chunk("Moat Carp", "https://www.bg-wiki.com/ffxi/Moat_Carp", "Fishing",
                       "Moat Carp - Fishing\nFished in Davoi.", 2), 0.1, 0.9)

    class LLM:
        def stream(self, messages, cancel):
            yield from ["Fish it ", "in Davoi."]

    import threading
    a = Answerer(None, LLM(), Config(), router=lambda q, ix: Route("wiki", None, [p2]))
    said = [e.text for e in a.run("q", "en", threading.Event()) if isinstance(e, Say)]
    assert said == ["Fish it in Davoi.", say("base_game_tag", "en") + "."]


def test_monster_levels_only_on_zone_pages():
    wiki = ("==Spawns==\n{{TableMobLine-Regular | Name= Death Jacket| Lvl= 40-42| Family= Bees}}\n"
            "Text about where this item drops from, long enough to make a real chunk here.")
    first = to_chunks(Page("Some Guide", "u", wiki, "wiki", 1, ""))[0].text
    assert "Monster levels" not in first


def test_horizon_changes_box_labelled():
    t = _text("Peacock Charm", "== Horizon Changes {{changes}} ==\n"
              "{{HorizonChangesBox|Obtainable from [[Argus]] only.}}\n")
    assert "Horizon change: Obtainable from Argus only." in t


def test_exact_title_wins_normalised_collision(tmp_path):
    # "??? Sword" and "Sword" both normalise to "sword": the player saying "sword" names "Sword"
    sword = C("Sword", "Swords are one-handed weapons used by many jobs; see the list of swords." + FILL)
    ix = make(tmp_path, [SWORD, sword, CARP])
    assert ix._titles_named("what is the best sword") == {"Sword"}


def test_unspeakable_title_is_never_named(tmp_path):
    # "??? Sword" cannot be said aloud: "sword" must not name it
    ix = make(tmp_path, [SWORD, CARP])
    assert ix._titles_named("what is the best sword") == set()


# ---- review fix round 2 ------------------------------------------------------------
class _NoLLM:
    calls = 0

    def stream(self, messages, cancel):
        _NoLLM.calls += 1
        yield "should not be called."


def _sword_ix(tmp_path):
    hub = C("Sword", "Swords are one-handed weapons: Joyeuse, Excalibur, Gold Sword and many more." + FILL)
    return make(tmp_path, [hub, CARP, SUPPORT])


def test_superlative_without_context_asks_job_and_level(tmp_path):
    import threading
    ix = _sword_ix(tmp_path)
    for q, lang in (("What is the best sword in the game?", "en"), ("quelle est la meilleure épée ?", "fr")):
        assert route(q, ix).kind == "clarify"
        _NoLLM.calls = 0
        a = Answerer(ix, _NoLLM(), Config())
        said = [e.text for e in a.run(q, lang, threading.Event()) if isinstance(e, Say)]
        assert said == [say("clarify_job_level", lang)] and _NoLLM.calls == 0
    assert say("clarify_job_level", "en") == "For which job and level?"
    assert say("clarify_job_level", "fr") == "For which job and level?"


def test_superlative_with_context_or_method_routes_normally(tmp_path):
    ix = _sword_ix(tmp_path)
    assert route("best sword for a level 30 paladin", ix).kind != "clarify"
    assert route("meilleure épée pour un PLD niv 30", ix).kind != "clarify"
    assert route("best place to fish Moat Carp", ix).kind != "clarify"
    assert route("what is the best way to unlock subjob", ix).kind != "clarify"
    assert route("What is the best sword in the game?", ix, has_character_context=True).kind != "clarify"


def test_single_word_title_uses_cosine_relevance(tmp_path):
    weather = C("Weather", "Weather in Vana'diel: fire, ice, wind, earth, thunder, water, light and dark "
                "weather change elemental damage and spawn elementals." + FILL)
    ix = make(tmp_path, [weather, CARP, SUPPORT])
    r = ix.search("what's the weather in Paris today")
    w = [p for p in r if p.chunk.page_title == "Weather"]
    assert w and all(p.relevance < 1.0 for p in w)  # boosted, but not "named for sure"
    # multi-word and misheard names keep 1.0
    assert ix.search("where can I fish moat carp")[0].relevance == 1.0
    assert ix.search("where can I fish mode carp")[0].relevance == 1.0


# ---- review fix round 3 ------------------------------------------------------------
class _StubIndex:
    def __init__(self, passages):
        self.passages = passages

    def search(self, q, k=4):
        return list(self.passages)

    def match_title(self, name, cutoff=None):
        return None


def _P(title, rel):
    return Passage(C(title, "Some text long enough for a chunk of the wiki index here." + FILL), 0.03, rel)


def test_category_only_passages_are_discounted_at_gate():
    ix = _StubIndex([_P("Category:Weather", 0.643), _P("Category:Weather", 0.62), _P("Lower Jeuno", 0.45)])
    assert route("what's the weather in Paris today", ix, relevance_min=0.60).kind == "web"


def test_item_page_single_word_passes_gate():
    ix = _StubIndex([_P("Joyeuse", 0.652), _P("Category:Swords", 0.64), _P("Lower Jeuno", 0.45)])
    r = route("where does Joyeuse drop", ix, relevance_min=0.60)
    assert r.kind == "wiki"
    assert [p.chunk.page_title for p in r.passages] == ["Joyeuse", "Category:Swords"]


def test_top_is_not_a_superlative():
    from jarvis.router import needs_clarify
    assert not needs_clarify("what is on the top floor of Delkfutt's Tower")
    assert needs_clarify("which sword is better")
