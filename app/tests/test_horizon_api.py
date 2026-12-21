import json
import threading
import time
from pathlib import Path

import httpx

from jarvis.tools.horizon_api import BazaarOffer, HorizonApi

FIX = Path(__file__).parent / "fixtures"
BAZAAR = (FIX / "bazaar_sample.json").read_text()
ITEM = (FIX / "item_moat_carp.json").read_text()


def make(handler):
    calls = []

    def h(req):
        calls.append(req)
        return handler(req)

    return HorizonApi(client=httpx.Client(transport=httpx.MockTransport(h))), calls


def ok(req):
    if req.url.path.endswith("/items/bazaar"):
        return httpx.Response(200, text=BAZAAR)
    return httpx.Response(200, text=ITEM)


def test_bazaar_parse_and_sort_online_first():
    api, calls = make(ok)
    offers = api.bazaar_offers("moat carp")
    assert [o.price for o in offers] == [450, 500, 300]
    assert [o.online for o in offers] == [True, True, False]
    assert offers[0] == BazaarOffer(price=450, quantity=12, zone="Port Jeuno", online=True)
    assert calls[0].headers["user-agent"] == "JarvisHorizonLocal/0.1"
    assert str(calls[0].url) == "https://api.horizonxi.com/api/v1/items/bazaar"


def test_bazaar_zone_pretty():
    api, _ = make(ok)
    assert api.bazaar_offers("Moat Carp")[0].zone == "Port Jeuno"


def test_bazaar_fuzzy_and_no_match_and_cache():
    api, calls = make(ok)
    assert api.bazaar_offers("bunch of san dorian grapez")  # ratio >= 90
    assert api.bazaar_offers("Excalibur") == []
    assert len(calls) == 1  # whole list cached


def test_single_flight_concurrent():
    def slow(req):
        time.sleep(0.2)
        return ok(req)

    api, calls = make(slow)
    res = []
    ts = [threading.Thread(target=lambda: res.append(api.bazaar_offers("moat carp", timeout=2))) for _ in range(5)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert len(calls) == 1 and all(len(r) == 3 for r in res)


def test_item_facts_and_cache():
    api, calls = make(ok)
    f = api.item_facts("Moat Carp")
    assert f["id"] == 4401 and "freshwater" in f["desc"]
    assert api.item_facts("Moat Carp") == f
    assert len(calls) == 1
    assert calls[0].url.path == "/api/v1/items/Moat_Carp"


def test_never_calls_forbidden_routes():
    api, calls = make(ok)
    api.bazaar_offers("moat carp")
    api.item_facts("Moat Carp")
    for c in calls:
        assert not any(x in c.url.path for x in ("crafts", "/ah", "auction-detail"))
    assert "authorization" not in calls[0].headers


def test_errors_return_empty():
    api, _ = make(lambda r: httpx.Response(401, text="{}"))
    assert api.bazaar_offers("moat carp") == []
    assert api.item_facts("Moat Carp") is None
    api, _ = make(lambda r: httpx.Response(200, text="not json"))
    assert api.bazaar_offers("x") == [] and api.item_facts("x") is None
    api, _ = make(lambda r: httpx.Response(404, text="{}"))
    assert api.item_facts("Nope") is None


def test_offline_fast():
    def boom(req):
        raise httpx.ConnectError("offline")

    api, _ = make(boom)
    t = time.monotonic()
    assert api.bazaar_offers("moat carp", timeout=2.0) == []
    assert api.item_facts("Moat Carp", timeout=2.0) is None
    assert time.monotonic() - t < 2.0


def test_timeout_gives_up():
    def slow(req):
        time.sleep(1.0)
        return ok(req)

    api, _ = make(slow)
    t = time.monotonic()
    assert api.bazaar_offers("moat carp", timeout=0.2) == []
    assert time.monotonic() - t < 0.9


def test_fuzzy_rejects_different_items():
    rows = [
        {"quantity": 1, "charname": "Fake", "name": n, "bazaar": 100, "itemid": 1, "zone": "Bastok_Mines", "online_flag": 1}
        for n in ("scorpion_harness_+1", "scorpion_harness_+2", "iron_swords", "moat_crab")
    ]
    api, _ = make(lambda r: httpx.Response(200, text=json.dumps(rows)))
    assert api.bazaar_offers("Scorpion Harness") == []
    assert api.bazaar_offers("Iron Sword") == []
    assert api.bazaar_offers("Moat Carp") == []
    assert len(api.bazaar_offers("Scorpion Harness +1")) == 1  # exact still works
    assert len(api.bazaar_offers("Iron Swords")) == 1


def test_item_db_source_link_uses_the_api_item_route():
    from jarvis.answer import item_db_passage
    from jarvis.tools.horizon_api import item_url
    assert item_url("Moat Carp") == "https://api.horizonxi.com/api/v1/items/Moat_Carp"
    p = item_db_passage({"id": 4401, "desc": "A fish."}, "Moat Carp")
    assert p.chunk.url == item_url("Moat Carp")
