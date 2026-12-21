import sqlite3

from jarvis.knowledge.clean import Chunk
from jarvis.knowledge.index import WikiIndex
from tests.test_index import fake_embed

PAD = " Filler: this sentence only makes the fixture long enough to be indexed (min 80 chars)."


def C(title, text, rank=2, tag="", section="Overview"):
    return Chunk(title, f"https://x/{title}", section, f"{title}\n{text}{PAD}", rank, tag)


def make(tmp_path, chunks, embed=fake_embed):
    ix = WikiIndex(tmp_path / "w.db", embed)
    ix.build(chunks)
    return ix


def test_tag_roundtrip_and_default(tmp_path):
    ix = make(tmp_path, [C("Skillchain", "weapon skills in sequence", tag="mechanics"),
                         C("Moat Carp", "a fish", rank=1)])
    got = {p.chunk.page_title: p.chunk.tag for p in ix.search("skillchain weapon skills")}
    assert got["Skillchain"] == "mechanics"
    assert Chunk("a", "u", "s", "t", 1).tag == ""


def test_old_index_without_tag_column_opens(tmp_path):
    db = tmp_path / "w.db"
    ix = WikiIndex(db, fake_embed)
    ix.build([C("Moat Carp", "a fish lives in the moat", rank=1)])
    ix._db.close()
    con = sqlite3.connect(db)  # simulate an index created before the tag column
    con.execute("DROP INDEX chunks_tag")
    con.execute("ALTER TABLE chunks DROP COLUMN tag")
    con.commit()
    con.close()
    ix2 = WikiIndex(db, fake_embed)
    assert not ix2.needs_rebuild
    assert ix2.search("moat carp")[0].chunk.tag == ""
    ix2.upsert_pages({"Skillchain": [C("Skillchain", "weapon skills", tag="mechanics")]})
    assert ix2.page_chunks("Skillchain")[0].chunk.tag == "mechanics"


def test_search_filtered_by_tag_with_zone_page(tmp_path):
    ix = make(tmp_path, [
        C("Quadav", "The Quadav are a beastman tribe living in the Crawlers' Nest.", tag="lore"),
        C("Crawlers' Nest", "A zone full of quadav monsters, level range 20 to 30.", rank=1),
        C("Quadav Helm", "A quadav helm dropped by quadav monsters.", rank=1),
    ])
    titles = {p.chunk.page_title for p in ix.search("quadav", tags=("lore",))}
    assert titles == {"Quadav"}
    titles = {p.chunk.page_title for p in
              ix.search("quadav", tags=("lore",), include_titles=("Crawlers' Nest",))}
    assert titles == {"Quadav", "Crawlers' Nest"}


def test_page_chunks_exact_normalised(tmp_path):
    ix = make(tmp_path, [
        C("Fishing", "skill ups and fatigue", section="Skill"),
        C("Fishing", "baits and rods and more text", section="Bait"),
        C("Fishing Guild", "a guild"),
    ])
    got = ix.page_chunks("fishing")
    assert [p.chunk.page_title for p in got] == ["Fishing", "Fishing"]
    assert ix.page_chunks("Crawler's Nest") == []
    assert ix.page_chunks("") == []


def test_embedding_lru(tmp_path):
    calls = []

    def counting(texts):
        calls.append(list(texts))
        return fake_embed(texts)

    ix = make(tmp_path, [C("Skillchain", "weapon skills in sequence")], counting)
    calls.clear()
    ix.search("how do skillchains work")
    n = len(calls)
    assert n == 1
    ix.search("how do skillchains work")
    assert len(calls) == n  # second identical query: no embed call
    ix.search("another question about weapon skills")
    assert len(calls) == n + 1


def test_embedding_lru_bounded_and_failures_not_cached(tmp_path):
    from jarvis.knowledge import index as idx
    ix = make(tmp_path, [C("Skillchain", "weapon skills in sequence")])
    assert idx.EMBED_LRU_SIZE == 512
    ix._embed_cache.clear()
    for i in range(idx.EMBED_LRU_SIZE + 5):
        ix._embed_query(f"query {i}")
    assert len(ix._embed_cache) == idx.EMBED_LRU_SIZE
    boom = {"on": True}

    def flaky(texts):
        if boom["on"]:
            raise RuntimeError("down")
        return fake_embed(texts)

    ix.embed = flaky
    assert ix.search("weapon skills")  # FTS only, no crash
    boom["on"] = False
    assert ix._embed_query("weapon skills") is not None


def test_concurrent_open_of_old_db(tmp_path):
    import threading
    db = tmp_path / "w.db"
    ix = WikiIndex(db, fake_embed)
    ix.build([C("Moat Carp", "a fish lives in the moat", rank=1)])
    ix._db.close()
    con = sqlite3.connect(db)
    con.execute("DROP INDEX chunks_tag")
    con.execute("ALTER TABLE chunks DROP COLUMN tag")
    con.commit()
    con.close()
    errors, barrier = [], threading.Barrier(8)

    def opener():
        try:
            barrier.wait()
            WikiIndex(db, fake_embed)
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    ts = [threading.Thread(target=opener) for _ in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert errors == []


def test_embedding_lru_returns_copies(tmp_path):
    ix = make(tmp_path, [C("Skillchain", "weapon skills in sequence")])
    a = ix._embed_query("weapon skills")
    a[:] = 0
    assert ix._embed_query("weapon skills").any()


def test_titles_snapshot_and_chunks_for_titles(tmp_path):
    ix = make(tmp_path, [C("Fishing", "skill ups", section="A"), C("Fishing", "baits and rods", section="B"),
                         C("Haste", "a status effect")])
    ts = ix.titles()
    assert sorted(ts) == ["Fishing", "Haste"]
    ts.append("X")
    assert "X" not in ix.titles()  # a copy
    got = ix.chunks_for_titles(["Fishing", "Haste", "Nope"])
    assert [p.chunk.section for p in got["Fishing"]] == ["A", "B"]
    assert len(got["Haste"]) == 1 and got["Nope"] == []
    assert ix.chunks_for_titles([]) == {}


def test_page_chunks_fast_on_25k_titles(tmp_path):
    import time
    ix = make(tmp_path, [C("Skillchain", "weapon skills in sequence")])
    titles = [f"Synthetic Page {i}" for i in range(25000)]
    with ix._lock:
        ix._db.executemany(
            "INSERT INTO chunks(page_title,url,section,text,rank,tag) VALUES(?,?,?,?,?,?)",
            [(t, "u", "s", t + " text", 1, "") for t in titles])
        ix._db.commit()
    ix._refresh_titles()
    assert len(ix.titles()) == 25001
    ix.page_chunks("Skillchain")
    t0 = time.perf_counter()
    for _ in range(20):
        got = ix.page_chunks("synthetic page 12345")
    per_call = (time.perf_counter() - t0) / 20
    assert len(got) == 1 and per_call < 0.005, per_call


def test_mentions_is_fts_only_and_excludes_self(tmp_path):
    state = {"armed": False}

    def embed(texts):
        if state["armed"]:
            raise AssertionError("mentions() must not call the embedder")
        return fake_embed(texts)

    ix = make(tmp_path, [
        C("Moat Carp", "The Moat Carp is a fish found in the moat.", rank=1),
        C("Crayfish", "Use a Moat Carp as bait? No, but a moat carp is a fish too.", rank=1),
        C("Fishing", "Catch the moat and the carp separately, never together here.", rank=1),
        C("Bastok Markets", "A merchant sells the Moat Carp near the fountain.", rank=1),
    ], embed)
    state["armed"] = True
    got = ix.mentions("Moat Carp")
    assert {p.chunk.page_title for p in got} == {"Crayfish", "Bastok Markets"}  # phrase, not self
    assert ix.mentions("Moat Carp", k=1) and len(ix.mentions("Moat Carp", k=1)) == 1
    assert ix.mentions("") == [] and ix.mentions("zzz unknown") == []
