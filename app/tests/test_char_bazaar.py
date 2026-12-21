import json

import httpx

from jarvis.tools.char_bazaar import CharBazaar

BODY = {"rows": [
    {"name": "moat_carp", "itemid": 4401, "quantity": 12, "bazaar": 450},
    {"name": "bunch_of_san_dorian_grapes", "itemid": 4431, "quantity": 4, "bazaar": 10},
], "itemNames": {"4401": "Moat Carp"}}


def make(handler, clock=None):
    calls = []
    def h(req):
        calls.append(str(req.url))
        return handler(req)
    c = httpx.Client(transport=httpx.MockTransport(h))
    return CharBazaar(client=c, clock=clock or (lambda: 0.0)), calls


def test_rows_parsed_and_named():
    b, calls = make(lambda r: httpx.Response(200, json=BODY))
    res = b.get("Testaroo")
    assert res.status == "ok"
    assert calls == ["https://api.horizonxi.com/api/v1/chars/Testaroo/bazaar"]
    assert [(r.name, r.itemid, r.quantity, r.price) for r in res.rows] == [
        ("Moat Carp", 4401, 12, 450), ("Bunch Of San Dorian Grapes", 4431, 4, 10)]


def test_empty_bazaar():
    b, _ = make(lambda r: httpx.Response(200, json={"rows": [], "itemNames": {}}))
    res = b.get("Testaroo")
    assert res.status == "ok" and res.rows == []


def test_cached_two_minutes_and_force():
    t = [0.0]
    b, calls = make(lambda r: httpx.Response(200, json=BODY), clock=lambda: t[0])
    b.get("Testaroo"); t[0] = 100; b.get("Testaroo")
    assert len(calls) == 1
    t[0] = 125; b.get("Testaroo")
    assert len(calls) == 2
    b.get("Testaroo", force=True)
    assert len(calls) == 3


def test_down_keeps_last_rows():
    state = {"ok": True}
    def handler(r):
        return httpx.Response(200, json=BODY) if state["ok"] else httpx.Response(500)
    t = [0.0]
    b, _ = make(handler, clock=lambda: t[0])
    b.get("Testaroo")
    state["ok"] = False; t[0] = 500
    res = b.get("Testaroo")
    assert res.status == "down" and len(res.rows) == 2


def test_bad_name_makes_no_request():
    b, calls = make(lambda r: httpx.Response(200, json=BODY))
    assert b.get("../etc").status == "not_found"
    assert calls == []


def test_empty_body_is_not_found():
    b, _ = make(lambda r: httpx.Response(200, content=b""))
    assert b.get("Testaroo").status == "not_found"


def test_negative_or_bad_itemid_dropped():
    body = {"rows": [{"name": "moat_carp", "itemid": -5, "quantity": 1, "bazaar": 5},
                     {"name": "moat_carp", "itemid": "x", "quantity": 1, "bazaar": 5}], "itemNames": {}}
    b, _ = make(lambda r: httpx.Response(200, json=body))
    assert [r.itemid for r in b.get("Testaroo").rows] == [None, None]
