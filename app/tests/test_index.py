import json
import time
import zlib

import httpx
import numpy as np

from jarvis.knowledge.clean import Chunk
from jarvis.knowledge import index as idx
from jarvis.knowledge.index import WikiIndex, ollama_embedder


def fake_embed(texts):
    out = np.zeros((len(texts), 256), dtype=np.float32)
    for i, t in enumerate(texts):
        t = f"  {t.lower()}  "
        for j in range(len(t) - 2):
            out[i, zlib.crc32(t[j:j + 3].encode()) % 256] += 1
    return out


def C(title, text, rank=1, section="Fishing"):
    return Chunk(title, f"https://x/{title.replace(' ', '_')}", section, f"{title} - {section}\n{text} Filler: this sentence only makes the fixture long enough to be indexed (min 80 chars).", rank)


def make(tmp_path, chunks):
    ix = WikiIndex(tmp_path / "w.db", fake_embed)
    ix.build(chunks)
    return ix


BASE = [
    C("Moat Carp", "Moat Carp can be fished in Bastok Markets with a lure at the moat."),
    C("Crayfish", "Crayfish is caught with sinking minnow in Sarutabaruta."),
    C("Goblin Mask", "Dropped by goblins in Valkurm Dunes.", section="Drops"),
    C("Bastok Markets", "A zone of Bastok with many merchants.", section="Overview"),
    C("Rabbit Hide", "Dropped by rabbits.", section="Drops"),
]


def test_search_finds_exact_title(tmp_path):
    ix = make(tmp_path, BASE)
    assert ix.search("where to fish moat carp")[0].chunk.page_title == "Moat Carp"


def test_match_title_misheard(tmp_path):
    ix = make(tmp_path, BASE)
    assert ix.match_title("mode carp") == "Moat Carp"
    assert ix.match_title("zzzzqqq") is None


def test_rank1_before_rank2_on_tie(tmp_path):
    ix = make(tmp_path, [
        C("Alpha Fish", "shared description of silver trout", rank=2),
        C("Beta Fish", "shared description of silver trout", rank=1),
    ])
    r = ix.search("silver trout")
    assert [p.chunk.rank for p in r] == [1, 2]


def test_upsert_replaces_old_chunks(tmp_path):
    ix = make(tmp_path, BASE)
    ix.upsert_pages({"Crayfish": [C("Crayfish", "Now only found with zebrafoo bait.")]})
    assert not any("sinking minnow" in p.chunk.text for p in ix.search("sinking minnow crayfish"))
    assert ix.search("zebrafoo")[0].chunk.page_title == "Crayfish"
    assert ix._vecs.shape[0] == len(ix._ids) == ix._count()


def test_persist_and_reload(tmp_path):
    make(tmp_path, BASE)
    ix2 = WikiIndex(tmp_path / "w.db", fake_embed)
    assert ix2.search("moat carp")[0].chunk.page_title == "Moat Carp"


def test_empty_and_weird_queries(tmp_path):
    ix = WikiIndex(tmp_path / "e.db", fake_embed)
    assert ix.search("anything") == []
    ix = make(tmp_path, BASE)
    assert ix.search("") == []
    ix.search('"(*) AND OR NEAR ^ - \' : ;')  # must not raise


def test_vocabulary(tmp_path):
    v = make(tmp_path, BASE).vocabulary(5)
    assert "Bastok" in v


def test_build_from_dir_skips_bad(tmp_path):
    d = tmp_path / "pages"
    d.mkdir()
    page = dict(title="Moat Carp", url="u", text_wiki="Moat carp is a freshwater fish.\n==Fishing==\nIn Bastok Markets, West Ronfaure and Davoi, with insect paste as bait.",
                source="wiki", rank=1, updated="2026")
    (d / "a.json").write_text(json.dumps(page))
    (d / "bad.json").write_text("{nope")
    (d / "_state.json").write_text("{}")
    assert [p.title for p in idx.load_pages(d)] == ["Moat Carp"]
    ix = idx.build_from_dir(d, tmp_path / "b.db", fake_embed)
    assert ix.search("moat carp")[0].chunk.page_title == "Moat Carp"


def test_ollama_embedder_mock():
    def handler(req):
        body = json.loads(req.content)
        assert req.url.path == "/api/embed" and body["model"] == "m"
        return httpx.Response(200, json={"embeddings": [[1.0, 0.0]] * len(body["input"])})
    emb = ollama_embedder("http://x", "m", transport=httpx.MockTransport(handler))
    assert emb(["a", "b"]).shape == (2, 2)


def test_search_under_50ms(tmp_path):
    chunks = [C(f"Item{i % 500} Thing", f"synthetic text number {i} about fishing zone{i % 37} drops") for i in range(5000)]
    chunks.append(C("Moat Carp", "carp at the moat"))
    ix = make(tmp_path, chunks)
    ix.search("moat carp")
    t0 = time.perf_counter()
    for _ in range(20):
        ix.search("where to fish moat carp")
    assert (time.perf_counter() - t0) / 20 < 0.05


def test_concurrent_search_and_upsert_threads(tmp_path):
    import threading
    ix = make(tmp_path, BASE)
    errors = []

    def searcher():
        try:
            for _ in range(30):
                ix.search("where to fish moat carp")
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    def writer():
        try:
            for i in range(10):
                ix.upsert_pages({"Crayfish": [C("Crayfish", f"Crayfish revision {i}.")]})
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    ts = [threading.Thread(target=searcher), threading.Thread(target=searcher), threading.Thread(target=writer)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(10)
    assert errors == []
    assert ix.search("where to fish moat carp")[0].chunk.page_title == "Moat Carp"


def test_ollama_embedder_sends_keep_alive():
    seen = []

    def handler(req):
        body = json.loads(req.content)
        seen.append(body)
        return httpx.Response(200, json={"embeddings": [[1.0, 0.0]] * len(body["input"])})
    ollama_embedder("http://x", "m", transport=httpx.MockTransport(handler), keep_alive=-1)(["a"])
    ollama_embedder("http://x", "m", transport=httpx.MockTransport(handler))(["a"])
    assert seen[0]["keep_alive"] == -1 and "keep_alive" not in seen[1]
