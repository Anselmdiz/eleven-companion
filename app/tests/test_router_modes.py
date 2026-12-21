"""Wave 2: explain / lore answer modes (Task 4d answer half)."""
import zlib

import numpy as np
import pytest

from jarvis.knowledge.clean import Chunk
from jarvis.knowledge.index import WikiIndex
from jarvis.router import answer_mode, lore_subject, per_page, route


def fake_embed(texts):
    out = np.zeros((len(texts), 256), dtype=np.float32)
    for i, t in enumerate(texts):
        t = f"  {t.lower()}  "
        for j in range(len(t) - 2):
            out[i, zlib.crc32(t[j:j + 3].encode()) % 256] += 1
    return out


def C(title, text, rank=1, section="Overview", tag=""):
    return Chunk(title, f"https://x/{title.replace(' ', '_')}/{section}", section,
                 f"{title} - {section}\n{text} Filler text so the chunk is long enough to index.",
                 rank, tag=tag)


@pytest.mark.parametrize("q,mode", [
    ("How do skillchains work?", "explain"), ("Comment marche le magic burst ?", "explain"),
    ("Why do I keep losing hate to the BLM?", "explain"), ("C'est quoi le TP ?", "explain"),
    ("What does level correction do?", "explain"), ("explique-moi l'enmity", "explain"),
    ("à quoi sert le Treasure Hunter ?", "explain"), ("How does HQ crafting work?", "explain"),
    ("What happens if I fight a too-high-level monster?", "explain"),
    ("Pourquoi je rate mes synthèses ?", "explain"),
    ("Where can I fish Moat Carp?", None), ("How much is a Fly Lure?", None),
])
def test_explain_route_detection_en_fr(q, mode):
    assert answer_mode(q) == mode


@pytest.mark.parametrize("q,subject", [
    ("What's the lore of the Crawlers' Nest?", "crawlers' nest"),
    ("C'est quoi l'histoire de Jeuno ?", "jeuno"),
    ("Who are the Quadav?", "quadav"), ("Qui sont les Orcs ?", "orcs"),
    ("Tell me the history of Bastok", "bastok"), ("What happened in Tavnazia?", "tavnazia"),
])
def test_lore_route_detection_en_fr(q, subject):
    assert answer_mode(q) == "lore"
    assert lore_subject(q) == subject


def test_lore_is_not_explain_and_plain_stays_plain():
    assert answer_mode("Who drops Joyeuse?") is None
    assert answer_mode("give me the coordinates") is None


@pytest.fixture(scope="module")
def ix(tmp_path_factory):
    w = WikiIndex(tmp_path_factory.mktemp("m") / "w.db", fake_embed)
    chunks = [C("Skillchain (BG-Wiki)", f"Skillchain rule {i}: weapon skills in sequence within the "
                f"window open a skillchain.", rank=2, section=f"S{i}", tag="mechanics")
              for i in range(6)]
    chunks += [C("Magic Burst (BG-Wiki)", f"Magic burst rule {i}: cast during the skillchain window.",
                 rank=2, section=f"M{i}", tag="mechanics") for i in range(4)]
    chunks += [C("Weapon Skill (BG-Wiki)", f"Weapon skill note {i}: TP and skillchain properties.",
                 rank=2, section=f"W{i}", tag="mechanics") for i in range(6)]
    chunks += [C("Jeuno (FF Wiki)", "Jeuno history: the grand duchy built the bridges and rose in "
                 "the Crystal War.", rank=2, section="History", tag="lore"),
               C("Quadav (FF Wiki)", "The Quadav are a beastman race living near Bastok.", rank=2,
                 section="History", tag="lore"),
               C("Jeuno", "Description: A city at the crossroads. History of the merchants.",
                 section="Jeuno"),
               C("Moat Carp", "History of the moat carp fishing in Jeuno ponds.", section="Fishing")]
    w.build(chunks)
    return w


def test_explain_k8_max2_per_page(ix):
    r = route("How do skillchains work?", ix, relevance_min=0.0)
    assert r.kind == "wiki" and r.mode == "explain"
    assert len(r.passages) <= 8
    from collections import Counter
    assert max(Counter(p.chunk.page_title for p in r.passages).values()) <= 2
    assert len({p.chunk.page_title for p in r.passages}) >= 3


def test_lore_restricted_to_lore_chunks_and_zone_page(ix):
    r = route("C'est quoi l'histoire de Jeuno ?", ix, relevance_min=0.0)
    assert r.mode == "lore"
    titles = {p.chunk.page_title for p in r.passages}
    assert "Moat Carp" not in titles and "Jeuno (FF Wiki)" in titles
    assert titles <= {"Jeuno (FF Wiki)", "Quadav (FF Wiki)", "Jeuno"}


def test_top_mechanics_page_switches_to_explain(ix):
    r = route("skillchain window weapon skills", ix, relevance_min=0.0)
    assert r.mode == "explain"


def test_per_page():
    ps = [type("P", (), {"chunk": type("K", (), {"page_title": t})()})() for t in "aaabba"]
    assert [p.chunk.page_title for p in per_page(ps)] == ["a", "a", "b", "b"]


# ---- fix round 1: lore false positives, explain word boundaries ----------------------------
@pytest.mark.parametrize("q", ["Who are the NPCs that sell Fly Lures?", "Which NPCs sell Fly Lures?",
                               "Qui sont les PNJ qui vendent des Fly Lure ?",
                               "What happened to my Fly Lure?", "Who are the best merchants in Jeuno?"])
def test_weak_lore_cue_needs_a_lore_subject(q):
    assert answer_mode(q) is None


def test_weak_lore_cue_with_lore_title_from_index(ix):
    assert answer_mode("Who are the Quadav?") == "lore"
    assert answer_mode("Qui sont les Orcs ?") == "lore"
    assert answer_mode("What happened to Jeuno?", ix) == "lore"
    r = route("Who are the NPCs that sell Fly Lures?", ix, relevance_min=0.0)
    assert r.mode == "plain"


@pytest.mark.parametrize("q", ["How does the Workshop in Bastok look?",
                               "how is the workforce in Windurst",
                               "how fast is the linkshell network",
                               "how does the linkshell network look",
                               "how long is the Mog House homework",
                               "how is your homework"])
def test_explain_word_boundaries(q):
    assert answer_mode(q) is None


def test_explain_k8_spans_more_than_4_pages(tmp_path):
    w = WikiIndex(tmp_path / "w.db", fake_embed)
    w.build([C(f"Skillchain Topic {n} (BG-Wiki)", f"Skillchain rule {i} of topic {n}: weapon "
               f"skills in sequence within the window.", rank=2, section=f"S{i}", tag="mechanics")
             for n in range(7) for i in range(4)])
    r = route("How do skillchains work?", w, relevance_min=0.0)
    from collections import Counter
    c = Counter(p.chunk.page_title for p in r.passages)
    assert len(r.passages) == 8 and max(c.values()) <= 2 and len(c) >= 4
