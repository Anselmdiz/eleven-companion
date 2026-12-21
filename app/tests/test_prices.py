import json
import time
from pathlib import Path

import httpx

from jarvis.tools.prices import PriceClient

FIX = Path(__file__).parent / "fixtures" / "market_sample.json"


def mk(handler, token="psxi_test"):
    return PriceClient(token=token, client=httpx.Client(transport=httpx.MockTransport(handler)))


def ok(request):
    return httpx.Response(200, json=json.loads(FIX.read_text()))


def test_parse_sample():
    c = mk(ok)
    p = c.lookup("moat carp", timeout=3)
    assert (p.item, p.median, p.stack_median) == ("Moat Carp", 1200, 14000)
    assert p.last_sale_iso == "2026-12-20T09:12:00Z"
    assert "4401" in p.url or "psxi.gg" in p.url


def test_fuzzy_match():
    assert mk(ok).lookup("Moat Carpp", timeout=3).item == "Moat Carp"


def test_unknown_item_none():
    assert mk(ok).lookup("Zzzzz Qqqq", timeout=3) is None


def test_cached_single_request():
    n = []

    def h(r):
        n.append(r.headers["authorization"])
        return ok(r)

    c = mk(h)
    c.lookup("Moat Carp", 3)
    c.lookup("Copper Ore", 3)
    assert n == ["Bearer psxi_test"]


def test_timeout_returns_none():
    def slow(r):
        time.sleep(5)
        return ok(r)

    t = time.monotonic()
    assert mk(slow).lookup("Moat Carp", timeout=3) is None
    assert time.monotonic() - t <= 3.2


def test_no_token_unavailable():
    called = []
    c = PriceClient(token=None, client=httpx.Client(transport=httpx.MockTransport(lambda r: called.append(1) or ok(r))))
    assert c.available() is False
    assert c.lookup("Moat Carp", 3) is None and not called


def test_401_none():
    assert mk(lambda r: httpx.Response(401, json={})).lookup("Moat Carp", 3) is None


def test_no_stats_item():
    p = mk(ok).lookup("Rabbit Mantle", 3)
    assert p.median is None and p.stack_median is None


def test_stock_and_category_from_snapshot():
    def handler(request):
        return httpx.Response(200, json={"data": [{
            "itemId": 1, "itemName": "Fly Lure", "categorySlug": "fishing-gear",
            "ah": {"currentStock": 7, "single": {"median": 90}, "stack": None}}]})
    p = mk(handler).lookup("fly lure", timeout=3)
    assert p.stock == 7 and p.category == "Fishing Gear"
    q = mk(ok).lookup("moat carp", timeout=3)
    assert q.stock is None or isinstance(q.stock, int)


def _wait(pred, t=3.0):
    end = time.monotonic() + t
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.01)
    return False


def test_late_fetch_still_fills_cache():
    calls = []

    def slow(r):
        calls.append(1)
        time.sleep(0.4)
        return ok(r)

    c = mk(slow)
    assert c.lookup("Moat Carp", timeout=0.1) is None  # caller gives up
    assert _wait(lambda: c._cache is not None)  # ...but the fetch finished and was cached
    assert c.lookup("Moat Carp", timeout=0.1).item == "Moat Carp"
    assert len(calls) == 1


def test_single_fetch_in_flight():
    import threading
    calls = []

    def slow(r):
        calls.append(1)
        time.sleep(0.3)
        return ok(r)

    c = mk(slow)
    ts = [threading.Thread(target=c.lookup, args=("Moat Carp", 1.0)) for _ in range(4)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert len(calls) == 1


def test_non_dict_json_is_handled():
    c = mk(lambda r: httpx.Response(200, json=["not", "a", "dict"]))
    assert c.lookup("Moat Carp", timeout=1) is None
    c2 = mk(lambda r: httpx.Response(200, json={"data": ["junk", {"itemName": "Moat Carp"}]}))
    assert c2.lookup("Moat Carp", timeout=1).item == "Moat Carp"
    c3 = mk(lambda r: httpx.Response(200, json={"data": {"oops": 1}}))
    assert c3.lookup("Moat Carp", timeout=1) is None


def test_warm_fetches_in_background_without_token_does_nothing():
    calls = []

    def h(r):
        calls.append(1)
        return ok(r)

    c = mk(h)
    c.warm()
    assert _wait(lambda: c._cache is not None)
    assert len(calls) == 1
    none = mk(h, token="")
    none.warm()
    time.sleep(0.05)
    assert len(calls) == 1
