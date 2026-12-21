import zlib

import numpy as np
import pytest

from jarvis.knowledge.clean import Chunk
from jarvis.knowledge.index import WikiIndex
from jarvis import router
from jarvis.router import route


def fake_embed(texts):
    out = np.zeros((len(texts), 256), dtype=np.float32)
    for i, t in enumerate(texts):
        t = f"  {t.lower()}  "
        for j in range(len(t) - 2):
            out[i, zlib.crc32(t[j:j + 3].encode()) % 256] += 1
    return out


def C(title, text, rank=1, section="Overview"):
    return Chunk(title, f"https://x/{title.replace(' ', '_')}", section, f"{title} - {section}\n{text} Filler: this sentence only makes the fixture long enough to be indexed (min 80 chars).", rank)


@pytest.fixture
def ix(tmp_path):
    w = WikiIndex(tmp_path / "w.db", fake_embed)
    w.build([
        C("Moat Carp", "Moat Carp can be fished in Bastok Markets with a lure at the moat.", section="Fishing"),
        C("Rat", "Rats are weak monsters found everywhere.", section="Monster"),
        C("Rat Tail", "Rat Tail is dropped by rats.", section="Drops"),
        C("Bastok Markets", "A zone of Bastok with many merchants."),
        C("Crayfish", "Crayfish is caught with sinking minnow in Sarutabaruta.", section="Fishing"),
    ])
    return w


def test_route_price_fr(ix):
    r = route("combien coûte une Moat Carp", ix)
    assert r.kind == "price"
    assert r.item == "Moat Carp"


@pytest.mark.parametrize("q", [
    "what's the price of a moat carp",
    "how much is the Moat Carp",
    "how much does a mode carp cost?",
    "prix du Moat Carp",
    "combien vaut la moat carp ?",
])
def test_route_price_variants(ix, q):
    r = route(q, ix)
    assert (r.kind, r.item) == ("price", "Moat Carp")


def test_rats_not_price(ix):
    r = route("how do i farm rats", ix)
    assert r.kind != "price"
    assert r.item != "Rat"


def test_price_word_without_item_is_not_price(ix):
    r = route("how much damage does a crit do", ix)
    assert r.kind != "price"


def test_wiki_route(ix):
    r = route("where do I fish moat carp", ix)
    assert r.kind == "wiki"
    assert r.passages and r.passages[0].chunk.page_title == "Moat Carp"


def test_web_route_when_weak(ix, monkeypatch):
    monkeypatch.setattr(router, "RELEVANCE_MIN", 1.01)
    assert route("where do I fish moat carp", ix).kind == "web"


def test_web_route_when_empty_index(tmp_path):
    w = WikiIndex(tmp_path / "e.db", fake_embed)
    assert route("anything at all", w).kind == "web"


def test_match_title_cutoff_param(ix):
    assert ix.match_title("mode carp") == "Moat Carp"
    assert ix.match_title("mode carp", cutoff=95) is None


# ---- 4c handover: "do I have Ninja?" is a job question, not an owned item ----
@pytest.mark.parametrize("q,job", [("Do I have Ninja?", "Ninja"), ("J'ai déjà Ninja ?", "Ninja"),
                                   ("do I have NIN", "Ninja"), ("est-ce que j'ai mage rouge ?", "Red Mage")])
def test_do_i_have_job_is_job_question(q, job):
    from jarvis.router import own_item, own_job
    assert own_item(q) is None
    assert own_job(q) == job


def test_do_i_have_item_still_own():
    from jarvis.router import own_item, own_job
    assert own_item("do I have a scorpion harness") == "scorpion harness"
    assert own_job("do I have a scorpion harness") is None


# --- PC run #1: price questions while the Horizon wiki is still downloading ---
@pytest.fixture
def ix_rank2_only(tmp_path):
    """First launch: only BG-Wiki / FF Wiki reference pages are indexed so far."""
    w = WikiIndex(tmp_path / "r2.db", fake_embed)
    w.build([C("Skillchain (BG-Wiki)", "Weapon skills chained in sequence make a skillchain.", rank=2)])
    return w


@pytest.mark.parametrize("q,want", [("how much is a Moat Carp?", "Moat Carp"),
                                    ("combien coûte une Moat Carp ?", "Moat Carp"),
                                    ("price of fire crystal", "Fire Crystal")])
def test_price_routes_before_horizon_wiki_exists(ix_rank2_only, q, want):
    r = route(q, ix_rank2_only)
    assert r.kind == "price" and r.item.lower() == want.lower()


def test_price_unknown_name_still_not_forced_once_wiki_exists(ix):
    # with the Horizon wiki present, an unresolvable name keeps the old behaviour
    assert route("what's the price of happiness?", ix).kind != "price"
