import io
import json
import time
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from jarvis.player_notes import PlayerNotes
from jarvis.tools.character import CharacterInfo
from jarvis.tools.char_bazaar import CharBazaar
from jarvis.ui.icons import IconStore
from jarvis.ui.server import PublishBus, UiHooks, create_app

HOSTS = ("127.0.0.1", "localhost", "testserver")
INFO = CharacterInfo(name="Testaroo", main_job="WHM", main_level=39, sub_job="BLM", sub_level=19,
                     jobs={"WHM": 39, "BLM": 31, "WAR": 1, "RDM": 8}, nation="San d'Oria",
                     rank="Rank 3", equipment={"main": "Yew Wand +1", "ranged": "Yew Fishing Rod"})


class FakeChar:
    def __init__(self, info=INFO, status="ok", name="Testaroo"):
        self.name, self.info, self.status = name, info, status
        self.forced = 0

    def peek(self):
        return self.info

    def get(self, timeout=2.0):
        return self.info

    def prefetch(self):
        pass

    def refresh(self):
        self.forced += 1


class FakeApi:
    IDS = {"Yew Wand +1": 17140, "Yew Fishing Rod": 17390}

    def item_facts(self, name, timeout=2.0):
        if name not in self.IDS:
            return None
        return {"id": self.IDS[name], "name": name, "desc": "A test item.", "rare": False,
                "ex": True, "ah": False, "key": name.lower().replace(" ", "_")}


def sprite_fixture():
    """3 cols x 2 rows, cell 36, icon 32, gutter 2; each icon a flat distinct colour."""
    sheet = Image.new("RGBA", (3 * 36, 2 * 36), (0, 0, 0, 0))
    colours = {(1, 1): (200, 10, 10, 255), (0, 0): (10, 200, 10, 255)}
    for (cx, cy), col in colours.items():
        sheet.paste(Image.new("RGBA", (32, 32), col), (cx * 36 + 2, cy * 36 + 2))
    buf = io.BytesIO(); sheet.save(buf, "PNG")
    index = {"cols": 3, "iconSize": 32, "cellSize": 36, "gutter": 2,
             "sprites": {"100": ["items-0", 1, 1], "101": ["items-0", 0, 0]}}
    return index, buf.getvalue()


def icon_store(tmp_path, clock=None, counter=None):
    index, png = sprite_fixture()
    def handler(req):
        if counter is not None:
            counter.append(str(req.url))
        if req.url.path.endswith("/items/sprites"):
            return httpx.Response(200, json=index)
        if req.url.path == "/sprites/items-0.png":
            return httpx.Response(200, content=png)
        return httpx.Response(404)
    c = httpx.Client(transport=httpx.MockTransport(handler))
    return IconStore(tmp_path / "icons", client=c, clock=clock or time.time)


def make(tmp_path, char="default", cfg_text='hotkey = "f9"\ncharacter_name = "Testaroo"\n', **kw):
    cfg = tmp_path / "config.toml"
    cfg.write_text(cfg_text, encoding="utf-8")
    app = create_app(kw.pop("hooks", UiHooks()), PublishBus(), config_path=cfg, allowed_hosts=HOSTS,
                     character_client=FakeChar() if char == "default" else char,
                     horizon_api=kw.pop("horizon_api", FakeApi()),
                     icon_store=kw.pop("icon_store", None) or icon_store(tmp_path),
                     player_notes=kw.pop("player_notes", None) or PlayerNotes(tmp_path / "pn.json"),
                     bazaar_client=kw.pop("bazaar_client", None) or CharBazaar(
                         client=httpx.Client(transport=httpx.MockTransport(
                             lambda r: httpx.Response(200, json={"rows": [], "itemNames": {}})))),
                     **kw)
    return TestClient(app, headers={"X-Jarvis-Token": app.state.ui_token})


def test_companion_summary(tmp_path):
    from dataclasses import replace
    c = make(tmp_path, char=FakeChar(info=replace(INFO, avatar="Hm1b")))
    c.put("/crafts", json={"name": "Fishing", "level": 0})
    c.put("/crafts", json={"name": "Cooking", "level": 6})
    data = c.get("/companion").json()
    assert data["character"]["main_job"] == "WHM"
    assert data["character"]["avatar"] == "Hm1b"
    assert data["crafts"]["Fishing"] == 0
    assert data["crafts"]["Cooking"] == 6
    assert data["crafts"] == c.get("/character").json()["crafts"]
    assert not data["equipment"] and not data["services"]


def test_companion_summary_carries_the_portrait(tmp_path):
    from dataclasses import replace
    c = make(tmp_path, char=FakeChar(info=replace(INFO, avatar="Hm1b")))
    assert c.get("/companion").json()["character"]["avatar"] == "Hm1b"


def test_gil_is_local_and_bound_to_the_displayed_character(tmp_path):
    c = make(tmp_path)
    assert c.get("/companion").json()["gil"] is None
    for bad in (-1, 0.1, True, "2", 10**30):
        assert c.put("/gil", json={"name": "Testaroo", "gil": bad}).status_code == 400
    assert c.put("/gil", json={"name": "Sample", "gil": 100}).status_code == 409
    for amount in (12000, 0, None):
        assert c.put("/gil", json={"name": "Testaroo", "gil": amount}).status_code == 200
        assert c.get("/character").json()["gil"] == amount
        assert c.get("/companion").json()["gil"] == amount


def test_public_character_fields(tmp_path):
    from jarvis.tools.character import parse_character
    info = parse_character(dict(name="Testaroo", jobs={"WHM": 39}, online=0, mentor=1, avatar="Hm1b",
                                seacom_message="Looking for party", lscolor="rgb(255, 255, 31)"), None)
    ch = make(tmp_path, char=FakeChar(info=info)).get("/character").json()["character"]
    assert ch["online"] is False and ch["mentor"] is True
    assert ch["avatar"] == "Hm1b"
    assert ch["search_comment"] == "Looking for party"
    assert ch["linkshell_color"] == "rgb(255, 255, 31)"


def test_character_portrait(tmp_path):
    seen = []
    def handler(req):
        seen.append(req.url.path)
        sheet = Image.new("RGB", (50, 50))
        sheet.paste((50, 120, 25), (10, 0, 20, 10))
        buf = io.BytesIO()
        sheet.save(buf, "WEBP", lossless=True)
        return httpx.Response(200, content=buf.getvalue())

    store = IconStore(tmp_path / "icons", client=httpx.Client(transport=httpx.MockTransport(handler)))
    client = make(tmp_path, icon_store=store)
    assert client.get("/portraits/invalid.png").status_code == 404
    face = Image.open(io.BytesIO(client.get("/portraits/Hm1b.png").content))
    assert face.size == (10, 10) and face.getpixel((5, 5))[:3] == (50, 120, 25)
    assert seen == ["/sprites/faces-Hm.webp"]


def test_get_character_no_name(tmp_path):
    c = make(tmp_path, char=None, cfg_text='hotkey = "f9"\n')
    d = c.get("/character").json()
    assert d["status"] == "no_name"
    assert d["character"] is None


def test_get_character_ok_layout(tmp_path):
    d = make(tmp_path).get("/character").json()
    assert d["status"] == "ok" and d["offline"] is False
    ch = d["character"]
    assert (ch["name"], ch["main_job"], ch["main_level"], ch["sub_job"]) == ("Testaroo", "WHM", 39, "BLM")
    assert [e["slot"] for e in d["equipment"]] == [
        "main", "sub", "ranged", "ammo", "head", "neck", "ear1", "ear2", "body", "hands",
        "ring1", "ring2", "back", "waist", "legs", "feet"]
    eq = {e["slot"]: e for e in d["equipment"]}
    assert eq["main"]["name"] == "Yew Wand +1" and eq["main"]["itemid"] == 17140
    assert eq["sub"]["name"] is None
    jobs = {j["job"]: j for j in d["jobs"]}
    assert len(jobs) == 18
    assert jobs["WHM"]["unlocked"] and jobs["WHM"]["main"] and jobs["BLM"]["sub"]
    assert jobs["RDM"]["unlocked"]
    assert not jobs["WAR"]["unlocked"] and not jobs["PLD"]["unlocked"]  # level 1 / absent
    assert d["updated_ago_s"] is not None


def test_get_character_cached_offline(tmp_path):
    c = make(tmp_path, char=FakeChar(status="down"))
    d = c.get("/character").json()
    assert d["status"] == "down" and d["offline"] is True
    assert d["character"]["name"] == "Testaroo"  # last cached sheet still shown


def test_get_character_down_without_cache(tmp_path):
    d = make(tmp_path, char=FakeChar(info=None, status="down")).get("/character").json()
    assert d["status"] == "down" and d["character"] is None and d["offline"] is False


def test_get_character_not_found(tmp_path):
    d = make(tmp_path, char=FakeChar(info=None, status="not_found")).get("/character").json()
    assert d["status"] == "not_found"


def test_refresh_forces_client(tmp_path):
    fc = FakeChar()
    c = make(tmp_path, char=fc)
    r = c.post("/character/refresh")
    assert r.status_code == 200 and fc.forced == 1 and r.json()["status"] == "ok"
    assert TestClient(c.app).post("/character/refresh").status_code == 403  # needs the token


def test_icon_crop_from_fixture_sprite(tmp_path):
    c = make(tmp_path)
    r = c.get("/icons/100.png")
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    im = Image.open(io.BytesIO(r.content)).convert("RGBA")
    assert im.size == (32, 32)
    assert im.getpixel((16, 16)) == (200, 10, 10, 255)
    assert im.getpixel((0, 0)) == (200, 10, 10, 255)  # the crop starts after the gutter
    im2 = Image.open(io.BytesIO(c.get("/icons/101.png").content)).convert("RGBA")
    assert im2.getpixel((5, 5)) == (10, 200, 10, 255)


def test_icon_unknown_placeholder(tmp_path):
    c = make(tmp_path)
    r = c.get("/icons/999999.png")
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    assert r.headers.get("x-jarvis-icon") == "placeholder"
    assert Image.open(io.BytesIO(r.content)).size == (32, 32)


def test_icon_bad_id(tmp_path):
    assert make(tmp_path).get("/icons/abc.png").status_code == 404


def test_icons_fetch_at_most_weekly(tmp_path):
    t = [1_000_000.0]
    calls = []
    store = icon_store(tmp_path, clock=lambda: t[0], counter=calls)
    assert store.icon_png(100) and store.icon_png(101) and store.icon_png(4) is None
    first = len(calls)
    assert first == 2  # one index + one sheet
    t[0] += 6 * 86400
    store.icon_png(100)
    assert len(calls) == first
    # a new process reads the disk cache
    store2 = icon_store(tmp_path, clock=lambda: t[0], counter=calls)
    store2.icon_png(100)
    assert len(calls) == first
    t[0] += 2 * 86400  # 8 days: refresh
    store2.icon_png(100)
    assert len(calls) == first + 2


def test_icons_offline_uses_stale_and_backs_off(tmp_path):
    t = [0.0]
    calls = []
    store = icon_store(tmp_path, clock=lambda: t[0], counter=calls)
    store.icon_png(100)
    down = httpx.Client(transport=httpx.MockTransport(lambda r: (calls.append("x"), httpx.Response(500))[1]))
    store2 = IconStore(tmp_path / "icons", client=down, clock=lambda: t[0])
    t[0] += 9 * 86400
    assert store2.icon_png(100) is not None  # stale cache still serves
    n = len(calls)
    store2.icon_png(100)
    assert len(calls) == n  # no retry storm


def test_item_detail_with_facts(tmp_path):
    d = make(tmp_path).get("/item", params={"name": "Yew Wand +1"}).json()
    assert d["name"] == "Yew Wand +1" and d["itemid"] == 17140
    assert d["facts"]["desc"] == "A test item."
    d2 = make(tmp_path).get("/item", params={"name": "Nothing"}).json()
    assert d2["facts"] is None


def test_craft_levels_edit_persist(tmp_path):
    pn = PlayerNotes(tmp_path / "pn.json")
    c = make(tmp_path, player_notes=pn)
    d = c.get("/crafts").json()
    assert d["crafts"]["Fishing"] is None and len(d["crafts"]) == 9
    assert c.put("/crafts", json={"name": "Fishing", "level": 10}).status_code == 200
    assert PlayerNotes(tmp_path / "pn.json").get_crafts() == {"Fishing": 10}
    assert c.get("/crafts").json()["crafts"]["Fishing"] == 10
    assert c.get("/character").json()["crafts"]["Fishing"] == 10
    assert c.put("/crafts", json={"name": "Fishing", "level": None}).status_code == 200
    assert pn.get_crafts() == {}
    assert c.put("/crafts", json={"name": "Fishing", "level": 500}).status_code == 400
    assert c.put("/crafts", json={"name": "Nope", "level": 5}).status_code == 400
    assert TestClient(c.app).put("/crafts", json={"name": "Fishing", "level": 5}).status_code == 403


def test_bazaar_route(tmp_path):
    body = {"rows": [{"name": "moat_carp", "itemid": 4401, "quantity": 12, "bazaar": 450}],
            "itemNames": {"4401": "Moat Carp"}}
    calls = []
    def h(r):
        calls.append(1)
        return httpx.Response(200, json=body)
    bz = CharBazaar(client=httpx.Client(transport=httpx.MockTransport(h)))
    c = make(tmp_path, bazaar_client=bz)
    d = c.get("/character/bazaar").json()
    assert d["status"] == "ok"
    assert d["rows"] == [{"name": "Moat Carp", "itemid": 4401, "quantity": 12, "price": 450}]
    c.get("/character/bazaar")
    assert len(calls) == 1  # cached
    c.post("/character/refresh")
    assert len(calls) == 2  # refresh button includes the bazaar


def test_bazaar_no_name(tmp_path):
    c = make(tmp_path, char=None, cfg_text='hotkey = "f9"\n')
    assert c.get("/character/bazaar").json()["status"] == "no_name"


def test_html_tab_order_and_subtabs():
    from jarvis.ui.server import STATIC_DIR
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    order = [html.index(f'data-tab="{t}"') for t in ("assistant", "character", "settings", "diag")]
    assert order == sorted(order)
    for label in ("Profile", "My bazaar", "Crafts", "Refresh", "Equipment", "Jobs"):
        assert label in html


# ---- fix round 1 ------------------------------------------------------------------------
def _store(tmp_path, handler, clock=None):
    c = httpx.Client(transport=httpx.MockTransport(handler))
    return IconStore(tmp_path / "icons", client=c, clock=clock or time.time)


def test_oversized_index_refused_with_backoff(tmp_path):
    calls = []
    def h(req):
        calls.append(req.url.path)
        return httpx.Response(200, content=b"{" + b" " * (5 * 1024 * 1024 + 10) + b"}")
    st = _store(tmp_path, h)
    assert st.icon_png(100) is None
    assert st.icon_png(100) is None
    assert len(calls) == 1  # backed off for an hour
    assert not (tmp_path / "icons" / "sprites.json").exists()


def test_oversized_sheet_refused(tmp_path):
    index, png = sprite_fixture()
    def h(req):
        if req.url.path.endswith("/items/sprites"):
            return httpx.Response(200, json=index)
        return httpx.Response(200, content=b"\x89PNG" + b"0" * (8 * 1024 * 1024 + 10))
    st = _store(tmp_path, h)
    assert st.icon_png(100) is None
    assert not (tmp_path / "icons" / "items-0.png").exists()


def test_sheet_with_huge_dimensions_refused(tmp_path):
    index, _ = sprite_fixture()
    big = io.BytesIO()
    Image.new("L", (3000, 40)).save(big, "PNG")
    def h(req):
        if req.url.path.endswith("/items/sprites"):
            return httpx.Response(200, json=index)
        return httpx.Response(200, content=big.getvalue())
    st = _store(tmp_path, h)
    assert st.icon_png(100) is None


def test_sheet_failure_backs_off_whole_host(tmp_path):
    index, png = sprite_fixture()
    index["sprites"]["200"] = ["items-1", 0, 0]
    calls = []
    def h(req):
        calls.append(req.url.path)
        if req.url.path.endswith("/items/sprites"):
            return httpx.Response(200, json=index)
        return httpx.Response(500)
    t = [0.0]
    st = _store(tmp_path, h, clock=lambda: t[0])
    assert st.icon_png(100) is None
    n = len(calls)
    assert st.icon_png(200) is None  # another sheet: still no request within 5 min
    assert len(calls) == n


def test_slow_sheet_does_not_block_cached_sheet(tmp_path):
    import threading
    index, png = sprite_fixture()
    index["sprites"]["200"] = ["items-1", 0, 0]
    release = threading.Event()
    started = threading.Event()
    def h(req):
        if req.url.path.endswith("/items/sprites"):
            return httpx.Response(200, json=index)
        if req.url.path.endswith("items-1.png"):
            started.set()
            release.wait(5)
        return httpx.Response(200, content=png)
    st = _store(tmp_path, h)
    assert st.icon_png(100)  # items-0 is cached now
    t = threading.Thread(target=lambda: st.icon_png(200), daemon=True)
    t.start()
    assert started.wait(3)
    t0 = time.monotonic()
    assert st.icon_png(101)  # served from the cached sheet while items-1 is downloading
    assert time.monotonic() - t0 < 1.0
    release.set(); t.join(3)


def test_crop_and_sheet_lru_bounded(tmp_path):
    from jarvis.ui import icons
    index, png = sprite_fixture()
    index["sprites"] = {str(i): [f"items-{i % 4}", 0, 0] for i in range(600)}
    def h(req):
        return httpx.Response(200, json=index) if req.url.path.endswith("/sprites") else httpx.Response(200, content=png)
    st = _store(tmp_path, h)
    for i in range(600):
        st.icon_png(i)
    assert len(st._crops) <= 512 and len(st._sheets) <= 2


def test_icon_id_unicode_digit_is_404(tmp_path):
    c = make(tmp_path)
    assert c.get("/icons/%C2%B2.png").status_code == 404
    assert c.get("/icons/12345678.png").status_code == 404


def test_job_level_falls_back_to_main_sub(tmp_path):
    info = CharacterInfo(name="Testaroo", main_job="PLD", main_level=20, sub_job="NIN", sub_level=10,
                         jobs={}, equipment={})
    d = make(tmp_path, char=FakeChar(info=info)).get("/character").json()
    jobs = {j["job"]: j for j in d["jobs"]}
    assert jobs["PLD"]["level"] == 20 and jobs["NIN"]["level"] == 10 and jobs["NIN"]["unlocked"]



def test_sheet_uses_equipment_ids_before_item_facts(tmp_path):
    import dataclasses

    class CountingApi(FakeApi):
        def __init__(self):
            self.asked = []

        def item_facts(self, name, timeout=2.0):
            self.asked.append(name)
            return super().item_facts(name, timeout)
    info = dataclasses.replace(INFO, equipment_ids={"main": 17141})
    api = CountingApi()
    d = make(tmp_path, char=FakeChar(info=info), horizon_api=api).get("/character").json()
    eq = {e["slot"]: e for e in d["equipment"]}
    assert eq["main"]["itemid"] == 17141  # from the equip API, not item_facts (17140)
    assert "Yew Wand +1" not in api.asked
    assert eq["ranged"]["itemid"] == 17390 and "Yew Fishing Rod" in api.asked  # fallback
