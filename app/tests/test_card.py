"""Task 9e: the Recherche tab (suggestions + instant cards, no LLM).

The fixture index is a real WikiIndex built from a few eval pages (one item, one zone, one
monster, one quest) plus a handful of small made-up chunks: a BG-Wiki twin, a lore page,
an item that a drop links to. Character names are made up."""
from __future__ import annotations

import glob
import json
import re
import shutil
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from jarvis import card
from jarvis.knowledge.clean import Chunk, Page, to_chunks
from jarvis.knowledge.index import WikiIndex
from jarvis.tools.character import CharacterInfo
from jarvis.ui.server import PublishBus, UiHooks, create_app
from tests.test_index import fake_embed
from tests.test_ui import TEST_HOSTS, cfg  # noqa: F401  (cfg is a fixture)

APP = Path(__file__).resolve().parent.parent
EVAL = APP / "data" / "eval_pages"
APP_JS = APP / "jarvis" / "ui" / "static" / "app.js"
PAD = " This sentence only pads the fixture chunk so the index keeps it (80 chars minimum)."


def _eval_chunks(stem: str) -> list[Chunk]:
    f = sorted(glob.glob(str(EVAL / f"{stem}_*.json")))[0]
    return to_chunks(Page(**json.loads(Path(f).read_text(encoding="utf-8"))))


def _extra() -> list[Chunk]:
    lore = ("Kingdom of San d'Oria\nThe Kingdom of San d'Oria is a large and powerful monarchy in "
            "Final Fantasy XI. It has been ruled by King Destin R d'Oraguille for over thirty years. "
            "His sons, Prince Trion and Prince Pieuje, vie for his attention as he has yet to select an "
            "heir. A fourth sentence that must not be shown.")
    return [
        Chunk("Moat Carp (BG-Wiki)", "https://www.bg-wiki.com/ffxi/Moat_Carp", "Moat Carp",
              "Moat Carp (BG-Wiki)\nMoat Carp is a fish found in many freshwater zones." + PAD, 2, ""),
        Chunk("Kingdom of San d'Oria", "https://finalfantasy.fandom.com/wiki/Kingdom_of_San_d'Oria",
              "Kingdom of San d'Oria", lore, 2, "lore"),
        Chunk("Kaiser Sword", "https://horizonffxi.wiki/Kaiser_Sword", "Statistics",
              "Kaiser Sword - Statistics\ntype: Sword\nslot: Main\nlevel: 30\njobs: WAR / RDM / PLD\n"
              "How to Obtain:\nSold on the Auction House (Weapons / Swords)" + PAD, 1, ""),
        Chunk("Cheval Salmon", "https://horizonffxi.wiki/Cheval_Salmon", "Statistics",
              "Cheval Salmon - Statistics\ntype: Fish\nstackable: 12\nHow to Obtain:\n"
              "Sold on the Auction House (Food / Fish)" + PAD, 1, ""),
        Chunk("Moat Crab Notes", "https://horizonffxi.wiki/Moat_Crab_Notes", "Moat Crab Notes",
              "Moat Crab Notes\nA made-up page whose title is close to Moat Carp." + PAD, 1, ""),
        Chunk("The Competition", "https://horizonffxi.wiki/The_Competition", "The Competition",
              "The Competition\nStart: Joulet - Port San d'Oria Port San d'Oria H-9\n"
              "Requirements: None\nItems Needed: Moat Carp\nRewards: Lu Shang's Fishing Rod" + PAD, 1, ""),
    ]


@pytest.fixture(scope="module")
def ix(tmp_path_factory):
    chunks = []
    for stem in ("Moat_Carp", "West_Ronfaure", "Dancing_Weapon", "The_Old_Lady", "Slice_of_Carp"):
        chunks += _eval_chunks(stem)
    chunks += _extra()
    index = WikiIndex(tmp_path_factory.mktemp("ix") / "w.db", fake_embed)
    index.build(chunks)
    return index


@pytest.fixture(scope="module")
def src(ix):
    return card.CardSource(ix)


def INFO(level=20, job="WAR"):
    return CharacterInfo(name="Testaroo", main_job=job, main_level=level, sub_job=None, sub_level=None,
                         jobs={job: level})


def _walk(o):
    if isinstance(o, dict):
        for v in o.values():
            yield v
            yield from _walk(v)
    elif isinstance(o, list):
        for v in o:
            yield v
            yield from _walk(v)


# ---- suggestions -----------------------------------------------------------------------
def test_suggest_prefix_then_fuzzy(src):
    out = card.suggest(src, "s")
    titles = [s["title"] for s in out]
    assert 0 < len(out) <= 8
    assert titles[0] == "Slice of Carp"  # exact prefix first
    # "carp": no title starts with it; word-prefix titles come first, rank-2 after the Horizon pages
    out = card.suggest(src, "carp")
    titles = [s["title"] for s in out]
    assert set(titles[:2]) == {"Moat Carp", "Slice of Carp"}
    assert titles.index("Moat Carp (BG-Wiki)") > titles.index("Moat Carp")
    bg = next(s for s in out if s["title"] == "Moat Carp (BG-Wiki)")
    assert bg["rank"] == 2 and bg["badge"] == "BG-Wiki"
    assert all(set(s) >= {"title", "kind", "rank"} for s in out)
    assert next(s for s in out if s["title"] == "Moat Carp")["kind"] == "item"
    # prefix beats word-prefix beats fuzzy
    out = card.suggest(src, "moat c")
    assert [s["title"] for s in out][:2] == ["Moat Carp", "Moat Crab Notes"]


def test_suggest_misspelling(src):
    assert card.suggest(src, "moat crap")[0]["title"] == "Moat Carp"
    assert card.suggest(src, "chevol salmon")[0]["title"] == "Cheval Salmon"
    assert card.suggest(src, "") == []


def test_best_match_for_free_text(src):
    assert card.best_title(src, "moat crap") == "Moat Carp"
    assert card.best_title(src, "MOAT CARP") == "Moat Carp"
    assert card.best_title(src, "zzzzqqq") is None


# ---- cards --------------------------------------------------------------------------------
def test_card_item_sections_from_fixture_page(src):
    c = card.build_card(src, "Moat Carp")
    assert c["kind"] == "item" and c["title"] == "Moat Carp"
    assert c["url"] == "https://horizonffxi.wiki/Moat_Carp"
    labels = {s["label"] for s in c["sources"]}
    assert {"Horizon", "BG-Wiki"} <= labels
    assert c["item"]["stackable"] == "12"
    how = {g["how"]: g for g in c["item"]["obtain"]}
    zones = [p["zone"] for p in how["fishing"]["places"]]
    assert "West Ronfaure" in zones and "Bastok Markets" in zones
    shop = {p["zone"]: p for p in how["shop"]["places"]}
    assert shop["Port Windurst"]["cells"] == ["C-8"] and "Babubu" in shop["Port Windurst"]["note"]
    assert "91-198" in how["shop"]["detail"]
    assert "used_in" not in c["item"]  # its own request: the card never searches
    lst = card.used_in(src, "Moat Carp")
    used = {u["title"]: u for u in lst}
    assert "Slice of Carp" in used and used["Slice of Carp"]["kind"] == "recipe"
    assert "The Competition" in used and used["The Competition"]["kind"] == "quest"
    assert len(lst) <= 8
    assert card.used_in(src, "No Such Page") is None
    assert c["ask"] == {"en": "Tell me about Moat Carp"}


def test_card_equipment_level_jobs_stats(src):
    c = card.build_card(src, "Kaiser Sword")
    assert c["kind"] == "item"
    assert c["item"]["level"] == 30 and c["item"]["jobs"] == ["WAR", "RDM", "PLD"]


def test_card_zone_has_map_and_level_range(src):
    c = card.build_card(src, "West Ronfaure")
    z = c["zone"]
    assert c["kind"] == "zone"
    assert z["level_range"] == "1-15" and "9-15" in z["nm_levels"]
    assert z["map"] == {"zone": "West Ronfaure"}  # no cell: the key is omitted
    conns = {x["name"]: x for x in z["connections"]}
    assert "Northern San d'Oria" in conns and "La Theine Plateau" in conns
    assert conns["Bostaunieux Oubliette"]["note"] == "Exit only" and conns["La Theine Plateau"]["known"] is False
    assert any(m["name"] == "Jaggedy-Eared Jack" and m["level"] == "9-10" for m in z["monsters"])
    lore = z["lore"]
    assert lore["text"].startswith("The Kingdom of San d'Oria is a large")
    assert "fourth sentence" not in lore["text"]
    assert len(re.findall(r"[.!?](?:\s|$)", lore["text"])) <= 3
    assert lore["url"].startswith("https://finalfantasy.fandom.com/")


def test_lore_excerpt_is_spoiler_safe():
    text = ("Title\nThe city stands by the sea. At the end of the mission the king dies in the "
            "final battle. Merchants trade fish there. Guards watch the gate. Ships sail at dawn.")
    out = card.lore_excerpt(text)
    assert "dies" not in out and out.count(".") <= 3
    assert out.startswith("The city stands by the sea.")


def test_card_monster_drops_link_to_items(src):
    c = card.build_card(src, "Dancing Weapon")
    m = c["monster"]
    assert c["kind"] == "monster"
    zones = {z["zone"]: z for z in m["zones"]}
    assert zones["Qufim Island"]["level"] == "28 - 30"
    drops = {d["title"]: d for d in m["drops"]}
    assert drops["Kaiser Sword"]["rate"] == "5%"
    assert drops["Kaiser Sword"]["known"] is True  # a card exists: the window links it
    assert m["aggro"] is True


def test_card_quest_requirements_and_verdict(src):
    c = card.build_card(src, "The Old Lady", info=INFO(20))
    q = c["quest"]
    assert c["kind"] == "quest"
    assert q["requirements"] == "Level 18+"
    assert q["start"] == {"npc": "Vera", "zone": "Mhaura", "cells": ["G-10"]}
    assert "Ability to use Support Job" in q["rewards"]
    assert {"title": "Dhalmel Saliva", "known": False} in q["items_needed"]
    assert q["verdict"] == {"job": "WAR", "level": 20, "need": 18, "met": True}
    low = card.build_card(src, "The Old Lady", info=INFO(10))
    assert low["quest"]["verdict"]["met"] is False
    # "Requirements: None": no level, so never a verdict
    assert "verdict" not in card.build_card(src, "The Competition", info=INFO(10))["quest"]


def test_card_omits_unknown_sections(src):
    c = card.build_card(src, "Moat Carp")
    assert "level" not in c["item"] and "jobs" not in c["item"]
    assert None not in list(_walk(c)) and "" not in list(_walk(c))
    m = card.build_card(src, "Dancing Weapon")["monster"]
    assert "links" not in m  # the page never says it links
    assert "verdict" not in card.build_card(src, "The Old Lady")["quest"]  # no character
    assert card.build_card(src, "No Such Page") is None


def test_card_rank2_only_page_has_base_game_note(src):
    c = card.build_card(src, "Kingdom of San d'Oria")
    assert c["rank"] == 2 and c["kind"] == "other"
    assert c["note"] == "Base game info, may differ on Horizon"
    assert c["other"]["text"]


# ---- endpoints ---------------------------------------------------------------------------
class FakePrices:
    def __init__(self, token):
        self.token = token
        self.calls = []

    def available(self):
        return bool(self.token)

    def lookup(self, item, timeout):
        self.calls.append(item)
        return SimpleNamespace(item=item, median=1200, stack_median=9000, last_sale_iso="2026-12-19T10:00:00Z",
                               url="https://www.psxi.gg/items/4401")


def _client(cfg, ix, **kw):
    app = create_app(UiHooks(), PublishBus(), config_path=cfg, keepalive_s=0.2, allowed_hosts=TEST_HOSTS,
                     wiki_index=ix, **kw)
    return TestClient(app, headers={"X-Jarvis-Token": app.state.ui_token}), app


def test_mission_search_and_complete_guide(tmp_path, cfg):
    title = "San d'Oria Mission 1-1"
    name = "Smash the Orcish Scouts"
    second = "San d'Oria Mission 1-2"
    def page(t, body, section=""):
        return Chunk(t, "https://horizonffxi.wiki/" + t.replace(" ", "_"), section or t,
                     t + (" - " + section if section else "") + "\n" + body, 1, "")
    chunks = [
        page(title, f"Mission Name: {name}\nStart: Any San d'Oria Gate Guard\nDescription: Hunt Orcs.\n"
             f"Items Needed: Orcish Axe\nRepeatable: Yes\nNext: {second}Bat Hunt\nRewards: Rank Points"),
        page(title, "Speak to a guard.\nHead to East Ronfaure and find Orcish Fodder." + PAD, "Walkthrough"),
        page(title, "Return with the axe." + PAD + "\nCategory:Missions", "Walkthrough"),
        page(title, "This is an additional note." + PAD, "Notes"),
        page(second, f"Mission Name: Bat Hunt\nPrevious: {title}{name}\nStart: Any Gate Guard\nLevel: 10 (recommended)"),
        page("East Ronfaure", "Region: Ronfaure\nConnections: West Ronfaure" + PAD),
        page("Orcish Axe", "type: Weapon\nlevel: 1" + PAD, "Statistics"),
    ]
    index = WikiIndex(tmp_path / "mission.db", fake_embed)
    index.build(chunks)
    client, _ = _client(cfg, index)
    for q in (name, "orcish scouts", "Sandorian Mission", "San d'Oria Missions", "sandoria 1-1", "1-1"):
        hits = client.get("/search/suggest", params={"q": q, "kind": "quest"}).json()
        assert hits[0]["title"] == title and hits[0]["name"] == name, q
    assert client.get("/search/suggest", params={"q": name}).json()[0]["title"] == title
    guide = client.get("/card", params={"title": name}).json()["quest"]
    assert guide["name"] == name and guide["description"] == "Hunt Orcs."
    assert guide["repeatable"] == "Yes" and guide["rewards"] == ["Rank Points"]
    assert guide["items_needed"] == [{"title": "Orcish Axe", "known": True}]
    assert guide["next"] == {"title": second, "name": "Bat Hunt"}
    assert [g["heading"] for g in guide["guide"]] == ["Walkthrough", "Notes"]
    assert guide["guide"][0]["lines"][-1].startswith("Return with")
    assert "Category:" not in str(guide)
    assert guide["zones"] == ["East Ronfaure"]
    other = client.get("/card", params={"title": second}).json()["quest"]
    assert other["previous"]["title"] == title and other["level"] == "10 (recommended)"


def test_shared_nation_guides_and_rank_filter(tmp_path):
    def page(title, section, text):
        return Chunk(title, "https://horizonffxi.wiki/" + title.replace(" ", "_"), section or title,
                     title + "\n" + text + (PAD if section else "Rewards: Rank Points" + PAD), 1, "")
    first, second = "San d'Oria Mission 4-1", "San d'Oria Mission 5-1"
    index = WikiIndex(tmp_path / "guides.db", fake_embed)
    index.build([
        page(first, "", "Mission Name: Magicite\nStart: Embassy\nNext: " + second + "\n"),
        page("Nation Mission 4-1", "Davoi", "underline: none\nGo to Davoi."),
        page(second, "", "Mission Name: The Ruins of Fei'Yin\nStart: Gate Guard\n"),
        page(second, "Walkthrough", "Speak to Halver.\nFinishing the Mission:\nReturn to Halver."),
        page("Nation Mission 5-1", "Walkthrough", "Talk to the respective NPC in your home nation."),
        page("Nation Mission 5-1", "Preparations", "Form a party."),
        page("Nation Mission 5-1", "The BCNM", "Enter the battlefield.\nFinishing the Mission:\nReturn to your NPC."),
    ])
    src = card.CardSource(index)
    assert [r["title"] for r in card.suggest(src, "Sandorian Mission 5", kind="quest")] == [second]
    c = card.build_card(src, first)
    assert c["quest"]["guide"][0]["lines"][0].startswith("Go to Davoi")
    assert c["sources"][-1]["title"] == "Nation Mission 4-1"
    assert [g["heading"] for g in card.build_card(src, second)["quest"]["guide"]] == [
        "Walkthrough", "Preparations", "The BCNM", "Finishing the Mission"]
    index.upsert_pages({first: [page(first, "", "Mission Name: Updated Name\nStart: Embassy\n")]})
    assert src.resolve("Updated Name") == [first]


def test_search_endpoints_basic(cfg, ix):
    client, _ = _client(cfg, ix)
    r = client.get("/search/suggest", params={"q": "moat crap"})
    assert r.status_code == 200 and r.json()[0]["title"] == "Moat Carp"
    assert client.get("/card", params={"title": "Moat Carp"}).json()["kind"] == "item"
    assert client.get("/card", params={"title": "Nope Nope"}).status_code == 404
    assert client.get("/card", params={"title": ""}).status_code == 400
    # same middleware: a foreign Host is refused
    assert client.get("/card", params={"title": "Moat Carp"}, headers={"host": "evil.example"}).status_code == 403


def test_search_unavailable_without_index(cfg):
    app = create_app(UiHooks(), PublishBus(), config_path=cfg, keepalive_s=0.2, allowed_hosts=TEST_HOSTS)
    assert TestClient(app).get("/search/suggest", params={"q": "x"}).status_code == 503


def test_card_endpoint_is_fast(cfg, ix):
    client, _ = _client(cfg, ix)
    client.get("/card", params={"title": "Moat Carp"})  # warm-up (TestClient start, caches)
    for title in ("Moat Carp", "West Ronfaure", "Dancing Weapon", "The Old Lady"):
        t = time.perf_counter()
        r = client.get("/card", params={"title": title})
        dt = time.perf_counter() - t
        assert r.status_code == 200
        assert dt < 0.150, (title, dt)
    t = time.perf_counter()
    client.get("/search/suggest", params={"q": "moat crap"})
    assert time.perf_counter() - t < 0.150


FORBIDDEN = ("crafts", "ah", "listings", "auction-detail", "inventory", "delivery-box", "currencies",
             "balance", "battlefield-keys")


def test_prices_endpoint_never_calls_401_routes(cfg, ix):
    from jarvis.tools.horizon_api import HorizonApi
    from jarvis.tools.prices import PriceClient
    seen = []
    item = json.loads((APP / "tests" / "fixtures" / "item_moat_carp.json").read_text(encoding="utf-8"))
    bazaar = json.loads((APP / "tests" / "fixtures" / "bazaar_sample.json").read_text(encoding="utf-8"))

    def handler(req: httpx.Request):
        seen.append(req.url)
        if req.url.host == "api.horizonxi.com":
            if req.url.path.endswith("/items/bazaar"):
                return httpx.Response(200, json=bazaar)
            if req.url.path.endswith("/items/Moat_Carp"):
                return httpx.Response(200, json=item)
            return httpx.Response(401, json={})
        return httpx.Response(200, json={"data": [{"itemId": 4401, "itemName": "Moat Carp",
                                                   "ah": {"single": {"median": 1200}, "stack": {"median": 9000}}}]})

    http = httpx.Client(transport=httpx.MockTransport(handler))
    client, _ = _client(cfg, ix, horizon_api=HorizonApi(client=http),
                        price_client=PriceClient(token="tok-fake-123", client=http))
    r = client.get("/card/prices", params={"title": "Moat Carp"})
    assert r.status_code == 200
    d = r.json()
    assert d["facts"]["id"] == 4401 and d["facts"]["stackable"] is True and d["facts"]["rare"] is False
    assert d["bazaar"]["price"] == 450 and d["bazaar"]["online"] is True  # cheapest seller online now
    assert d["ah"]["status"] == "ok" and d["ah"]["median"] == 1200
    assert d["conflict"] == []
    assert seen
    for u in seen:
        if u.host == "api.horizonxi.com":
            rest = u.path.split("/api/v1/", 1)[1]
            assert rest in ("items/bazaar", "items/Moat_Carp"), u
            assert not any(seg in FORBIDDEN for seg in rest.split("/")), u


def test_prices_no_token_says_so(cfg, ix):
    client, _ = _client(cfg, ix, price_client=FakePrices(""))
    d = client.get("/card/prices", params={"title": "Moat Carp"}).json()
    assert d["ah"] == {"status": "no_token"}
    assert d["bazaar"] is None and d["facts"] is None and d["conflict"] == []


def test_prices_conflict_reported(cfg, ix):
    api = SimpleNamespace(item_facts=lambda name, timeout=2.0: {"id": 4401, "name": "Moat Carp", "rare": False,
                                                                 "ex": False, "stackable": False},
                          bazaar_offers=lambda name, timeout=2.0: [])
    client, _ = _client(cfg, ix, horizon_api=api, price_client=FakePrices(""))
    d = client.get("/card/prices", params={"title": "Moat Carp"}).json()
    assert d["conflict"] and "stackable" in d["conflict"][0]


def test_token_never_in_card_json(cfg, ix, monkeypatch):
    """No real network: the PSXI client built from the saved token gets a mock transport."""
    import jarvis.tools.prices as prices_mod
    secret = "SECRETTOKEN-card-98765"
    seen_auth = []

    def handler(req):
        seen_auth.append(req.headers.get("authorization", ""))
        return httpx.Response(200, json={"data": [{"itemId": 4401, "itemName": "Moat Carp",
                                                   "ah": {"single": {"median": 1200}}}]})
    real_init = prices_mod.PriceClient.__init__

    def fake_init(self, token=None, client=None):
        real_init(self, token=token, client=httpx.Client(transport=httpx.MockTransport(handler)))
    monkeypatch.setattr(prices_mod.PriceClient, "__init__", fake_init)
    api = SimpleNamespace(item_facts=lambda name, timeout=2.0: {"id": 4401, "name": "Moat Carp", "rare": False},
                          bazaar_offers=lambda name, timeout=2.0: [])
    client, _ = _client(cfg, ix, horizon_api=api)
    assert client.post("/settings", json={"psxi_token": secret}).status_code == 200
    bodies = [client.get("/card", params={"title": t}).text for t in ("Moat Carp", "The Old Lady")]
    bodies.append(client.get("/search/suggest", params={"q": "moat"}).text)
    r = client.get("/card/prices", params={"title": "Moat Carp"})
    assert r.json()["ah"]["status"] == "ok"
    bodies.append(r.text)
    bodies.append(client.get("/card/used", params={"title": "Moat Carp"}).text)
    assert seen_auth == [f"Bearer {secret}"]  # the token went to PSXI only
    for b in bodies:
        assert secret not in b


# ---- escape-first rendering under node ------------------------------------------------------
RUNNER = """
const fs = require('fs'), vm = require('vm');
const el = () => new Proxy(function(){}, { get: (t, k) => k === 'content' ? '' : k === 'classList' ? {toggle(){},add(){},remove(){},contains(){return false}} : el(), apply: () => el(), set: () => true });
const ctx = { window: {}, document: { querySelector: () => el(), getElementById: () => el(), querySelectorAll: () => [], createElement: () => el(), addEventListener() {} },
  location: { hash: '' }, fetch: async () => ({ ok: false }), navigator: {}, console, setTimeout, clearTimeout, EventSource: function () { return el(); }, getSelection: () => el(),
  localStorage: { getItem: () => null, setItem() {} } };
ctx.window = ctx; vm.createContext(ctx);
try { vm.runInContext(fs.readFileSync(process.argv[2], 'utf8'), ctx); } catch (e) { /* DOM wiring may fail on stubs */ }
const data = JSON.parse(process.argv[3]);
console.log(JSON.stringify(ctx.jarvisRenderCard(data.card) + ctx.jarvisRenderSuggest(data.sugg, 0) + ctx.jarvisRenderPrices(data.prices) + ctx.jarvisRenderUsed(data.used)));
"""


def _tags(html: str) -> list[tuple[str, list]]:
    from html.parser import HTMLParser
    out = []

    class P(HTMLParser):
        def handle_starttag(self, tag, attrs):
            out.append((tag, attrs))
    P().feed(html)
    return out


@pytest.mark.skipif(shutil.which("node") is None, reason="node absent")
def test_card_text_is_escaped(tmp_path, src):
    evil = '<img src=x onerror=alert(1)>"\'><script>alert(2)</script>'
    real = card.build_card(src, "Moat Carp")

    def poison(o):
        if isinstance(o, dict):
            return {k: (("javascript:alert(3)" if k == "url" else evil + v) if isinstance(v, str) and k not in ("kind", "how")
                        else poison(v)) for k, v in o.items()}
        if isinstance(o, list):  # lists of strings too: stats, rewards, jobs, cells, ingredients...
            return [evil + v if isinstance(v, str) else poison(v) for v in o]
        return o

    c = poison(real)
    c["title"] = evil
    c["item"].update({"stats": [evil], "jobs": [evil], "obtain": [{"how": "craft", "label": evil, "recipes": [
        {"label": evil, "ingredients": [evil], "crystal": evil}]}, {"how": "shop", "label": evil, "detail": evil,
        "places": [{"zone": evil, "cells": [evil], "note": evil}]}]})
    c["quest"] = {"requirements": evil, "rewards": [evil], "items_needed": [{"title": evil, "known": True}],
                  "name": evil, "description": evil, "level": evil, "zones": [evil],
                  "guide": [{"heading": evil, "lines": [evil]}], "next": {"title": evil, "name": evil},
                  "start": {"npc": evil, "zone": evil, "cells": [evil]}}
    c["monster"] = {"detection": [evil], "drops": [{"title": evil, "rate": evil, "known": True}], "aggro": True}
    c["sources"].append({"label": evil, "url": "data:text/html,x", "title": evil})
    for kind_card in (c, poison(card.build_card(src, "West Ronfaure")), poison(card.build_card(src, "Dancing Weapon")),
                      poison(card.build_card(src, "The Old Lady", info=INFO()))):
        runner = tmp_path / "run.js"
        runner.write_text(RUNNER, encoding="utf-8")
        data = {"card": kind_card, "sugg": [{"title": evil, "kind": "item", "rank": 2, "badge": evil}],
                "prices": {"ah": {"status": "ok", "median": 1200, "url": "javascript:alert(4)", "last_sale": evil},
                           "bazaar": {"online": True, "price": 450, "quantity": evil, "zone": evil}},
                "used": poison(card.used_in(src, "Moat Carp"))}
        out = subprocess.run(["node", str(runner), str(APP_JS), json.dumps(data)], capture_output=True, text=True,
                             timeout=30)
        assert out.returncode == 0, out.stderr
        html = json.loads(out.stdout)
        assert html.strip()
        assert "&lt;img src=x onerror=alert(1)&gt;" in html
        assert "<script" not in html and "<img src=x" not in html
        tags = _tags(html)  # parsed like a browser would: no handler attribute, no script, no js: link
        assert all(not a.startswith("on") for _, attrs in tags for a, _ in attrs)
        assert all(t not in ("script", "iframe", "object") for t, _ in tags)
        assert all(not (v or "").lower().startswith("javascript") for _, attrs in tags for _, v in attrs)
        assert sum(1 for t, _ in tags if t == "img") <= 1  # only the card's own icon slot
        assert "javascript:" not in html


def test_suggest_lore_page_badge(src):
    out = card.suggest(src, "kingdom")
    k = next(s for s in out if s["title"] == "Kingdom of San d'Oria")
    assert k["rank"] == 2 and k["badge"] == "Lore"


def test_card_text_bad_url_is_plain_text():
    js = APP_JS.read_text(encoding="utf-8")
    assert "const extLink" in js and 'attr(safeUrl(' not in js  # no link to "#" for a bad URL


def test_input_resets_stale_suggestions():
    """Enter right after typing must never open a suggestion of the previous text."""
    js = APP_JS.read_text(encoding="utf-8")
    handler = js.split('$("search-input").addEventListener("input", () => {', 1)[1].split("});", 1)[0]
    reset = handler.index("sugg = []; suggActive = -1; drawSugg();")
    assert reset < handler.index("setTimeout(() => fetchSugg(q)")


def test_card_fast_with_cold_embedder(cfg, tmp_path):
    """/card stays under 150 ms when the embedder takes 1 s (Ollama cold): it never embeds."""
    slow = {"on": False}

    def embed(texts):
        if slow["on"]:
            time.sleep(1.0)
        return fake_embed(texts)
    chunks = []
    for stem in ("Moat_Carp", "West_Ronfaure", "The_Old_Lady", "Slice_of_Carp"):
        chunks += _eval_chunks(stem)
    index = WikiIndex(tmp_path / "slow.db", embed)
    index.build(chunks)
    slow["on"] = True
    client, _ = _client(cfg, index)
    client.get("/search/suggest", params={"q": "w"})  # warm-up (TestClient start, title tables)
    for title in ("Moat Carp", "West Ronfaure", "The Old Lady"):
        t = time.perf_counter()
        assert client.get("/card", params={"title": title}).status_code == 200
        assert time.perf_counter() - t < 0.150, title
    t = time.perf_counter()
    client.get("/search/suggest", params={"q": "moat crap"})
    assert time.perf_counter() - t < 0.150


def test_prices_and_used_unknown_title_404(cfg, ix):
    client, _ = _client(cfg, ix, price_client=FakePrices(""))
    assert client.get("/card/prices", params={"title": "Nope Nope"}).status_code == 404
    assert client.get("/card/used", params={"title": "Nope Nope"}).status_code == 404
    r = client.get("/card/used", params={"title": "moat carp"})
    assert r.status_code == 200 and r.json()["title"] == "Moat Carp"
    assert any(u["title"] == "Slice of Carp" for u in r.json()["used_in"])


def test_suggest_rank_split_before_cut(tmp_path):
    """40 short rank-2 titles match first in prefix order; the Horizon page still leads."""
    chunks = [Chunk(f"Carp {i:02d}", f"https://www.bg-wiki.com/ffxi/Carp_{i}", "S", f"Carp {i:02d}\n" + PAD, 2, "")
              for i in range(40)]
    chunks.append(Chunk("Carp Fishing Spots Of Vanadiel", "https://horizonffxi.wiki/Carp_Fishing", "S",
                        "Carp Fishing Spots Of Vanadiel\n" + PAD, 1, ""))
    index = WikiIndex(tmp_path / "split.db", fake_embed)
    index.build(chunks)
    out = card.suggest(card.CardSource(index), "carp")
    assert out[0]["title"] == "Carp Fishing Spots Of Vanadiel"
    assert len(out) == 8 and all(s["rank"] == 2 for s in out[1:])
