import json

import pytest
from fastapi.testclient import TestClient

from jarvis import pins as pinmod
from jarvis.knowledge import extract
from jarvis.pins import PinError, PinStore, cell_of
from jarvis.texts import say
from jarvis.ui.server import PublishBus, UiHooks, create_app

from tests.test_extract import db  # noqa: F401  (fixture: facts.db with Moat Carp & co)


@pytest.fixture
def store(tmp_path):
    return PinStore(tmp_path / "pins.json")


def test_add_and_for_zone(store, tmp_path):
    p = store.add("West Ronfaure", 0.4, 0.5, "Moat Carp", "south pond")
    store.add("Konschtat Highlands", 0.1, 0.1, "Other")
    assert [x.id for x in store.for_zone("west ronfaure")] == [p.id]
    assert p.note == "south pond" and p.created
    assert PinStore(tmp_path / "pins.json").for_zone("West Ronfaure")[0].label == "Moat Carp"  # persisted


def test_cell_of_roundtrip_with_cell_rect():
    for ref in ("A-1", "F-8", "O-15", "H-3"):
        x0, y0, x1, y1 = extract.cell_rect("West Ronfaure", ref)
        assert cell_of("West Ronfaure", (x0 + x1) / 2, (y0 + y1) / 2) == ref
    assert cell_of("West Ronfaure", 0.0, 0.0) is None  # inside the frame, off-grid


def test_search_pin_label_fuzzy_with_guard(store):
    store.add("West Ronfaure", 0.4, 0.5, "Moat Carp")
    assert [p.label for p in store.search("where can I fish moat carp")] == ["Moat Carp"]
    assert [p.label for p in store.search("mode carp")] == ["Moat Carp"]
    assert store.search("rock lobster") == []
    store.add("West Ronfaure", 0.1, 0.2, "Forest Hare")
    store.add("West Ronfaure", 0.2, 0.2, "Forest Hair")
    assert store.search("forest haro") == []  # two plausible labels: no pin beats a wrong pin
    assert [p.label for p in store.search("forest hare")] == ["Forest Hare"]  # exact still wins


def test_lookup_prefers_pin(db, store):  # noqa: F811
    lookup = extract.make_map_lookup(db, pins=store)
    wiki = lookup("where can I fish moat carp")
    assert not getattr(wiki, "pins", ())
    p = store.add("West Ronfaure", 0.4, 0.5, "Moat Carp")
    marks = lookup("where can I fish moat carp")
    assert marks.zone == "West Ronfaure" and [x.id for x in marks.pins] == [p.id]
    assert marks.cells[0] == cell_of("West Ronfaure", 0.4, 0.5)
    assert marks.wiki == wiki  # other zone: the wiki mark stays as secondary
    same = store.add(wiki.zone, 0.5, 0.5, "Moat Carp")  # a pin in the wiki's own zone
    store.delete(p.id)
    marks = lookup("where can I fish moat carp")
    assert marks.cells[0] == cell_of(wiki.zone, 0.5, 0.5) and set(wiki.cells) <= set(marks.cells)
    assert marks.wiki is None and [x.id for x in marks.pins] == [same.id]
    assert not getattr(lookup("where is forest hare"), "pins", ())  # unrelated entity: wiki only
    assert say("map_ready_pin", "en") == "Map is ready, with your pin."
    assert say("map_ready_pin", "fr") == "Map is ready, with your pin."


def test_lookup_pin_only_without_wiki_entry(db, store):  # noqa: F811
    lookup = extract.make_map_lookup(db, pins=store)
    store.add("Konschtat Highlands", 0.5, 0.5, "Secret Spot")
    assert lookup("where is the secret spot").zone == "Konschtat Highlands"


def make_client(tmp_path, store):
    cfg = tmp_path / "config.toml"
    cfg.write_text('hotkey = "f9"\n', encoding="utf-8")
    app = create_app(UiHooks(), PublishBus(), config_path=cfg, pins_store=store,
                     allowed_hosts=("127.0.0.1", "localhost", "testserver"))
    return TestClient(app, headers={"X-Jarvis-Token": app.state.ui_token}), app


def test_pins_api_crud(tmp_path, store):
    c, app = make_client(tmp_path, store)
    r = c.post("/pins", json={"zone": "West Ronfaure", "x": 0.4, "y": 0.5, "label": "Moat Carp"})
    assert r.status_code == 200
    pin = r.json()
    assert pin["cell"] == cell_of("West Ronfaure", 0.4, 0.5)
    assert c.get("/pins", params={"zone": "West Ronfaure"}).json()["pins"][0]["id"] == pin["id"]
    r = c.patch(f"/pins/{pin['id']}", json={"label": "Carp", "note": "n"})
    assert r.status_code == 200 and r.json()["label"] == "Carp"
    assert c.patch("/pins/nope", json={"label": "x"}).status_code == 404
    assert c.delete(f"/pins/{pin['id']}").status_code == 200
    assert c.delete(f"/pins/{pin['id']}").status_code == 404
    assert c.get("/pins").json()["pins"] == []
    # writes need the token
    anon = TestClient(app, headers={})
    assert anon.post("/pins", json={"zone": "Z", "x": 0.1, "y": 0.1, "label": "a"}).status_code == 403


@pytest.mark.parametrize("bad", [
    {"x": 1.5}, {"x": -0.1}, {"y": float("nan")}, {"x": "0.5"}, {"label": ""}, {"label": "a" * 81},
    {"label": "bad\x07"}, {"note": "n" * 501}, {"note": "a\nb"}, {"zone": ""},
])
def test_pins_api_rejects_invalid(tmp_path, store, bad):
    c, _ = make_client(tmp_path, store)
    body = {"zone": "West Ronfaure", "x": 0.4, "y": 0.5, "label": "ok", **bad}
    r = c.post("/pins", content=json.dumps(body), headers={"Content-Type": "application/json"})
    assert r.status_code in (400, 422)
    assert store.all() == []


def test_label_is_stored_verbatim_not_html_escaped(store):
    p = store.add("Z", 0.1, 0.1, "<img src=x onerror=alert(1)>")
    assert p.label == "<img src=x onerror=alert(1)>"  # escaping is the page's job (textContent)


def test_export_import_roundtrip(tmp_path, store):
    store.add("West Ronfaure", 0.4, 0.5, "Moat Carp", "n")
    store.add("Konschtat Highlands", 0.2, 0.3, "Fat Spot")
    data = store.export()
    other = PinStore(tmp_path / "other.json")
    assert other.import_(data) == 2
    assert sorted(p.label for p in other.all()) == ["Fat Spot", "Moat Carp"]
    assert other.import_(data) == 0  # same ids: no duplicates


def test_import_rejects_whole_batch_on_one_bad_entry(tmp_path, store):
    good = {"id": "a1", "zone": "Z", "x": 0.1, "y": 0.1, "label": "ok", "note": "", "created": "2026-12-20"}
    bad = dict(good, id="a2", x=2.0)
    with pytest.raises(PinError):
        store.import_(json.dumps({"pins": [good, bad]}))
    assert store.all() == []
    c, _ = make_client(tmp_path, store)
    assert c.post("/pins/import", json={"pins": [good, bad]}).status_code == 400
    assert c.post("/pins/import", json={"pins": [good]}).json()["imported"] == 1
    assert c.get("/pins/export").json()["pins"][0]["label"] == "ok"
    many = [dict(good, id=f"p{i}") for i in range(pinmod.MAX_PINS + 1)]
    assert c.post("/pins/import", json={"pins": many}).status_code == 400


def test_short_pin_label_does_not_override_longer_wiki_entity(db, store):  # noqa: F811
    lookup = extract.make_map_lookup(db, pins=store)
    wiki = lookup("where do I fish moat carp")
    store.add("Elsewhere", 0.5, 0.5, "Carp")
    marks = lookup("where do I fish moat carp")
    assert (marks.zone, marks.cells) == (wiki.zone, wiki.cells) and not getattr(marks, "pins", ())
    sec = store.add(wiki.zone, 0.5, 0.5, "Carp")  # same zone: attached as secondary
    marks = lookup("where do I fish moat carp")
    assert marks.zone == wiki.zone and marks.cells[:len(wiki.cells)] == wiki.cells
    assert [p.id for p in marks.pins] == [sec.id]


def test_pin_with_same_span_wins(db, store):  # noqa: F811
    lookup = extract.make_map_lookup(db, pins=store)
    p = store.add("West Ronfaure", 0.4, 0.5, "Moat Carp")
    marks = lookup("where do I fish moat carp")
    assert marks.zone == "West Ronfaure" and [x.id for x in marks.pins] == [p.id]


def test_failed_write_leaves_memory_equal_to_disk(store, monkeypatch):
    p = store.add("Z", 0.1, 0.1, "keep")

    def boom(*a, **k):
        raise PermissionError("locked")
    monkeypatch.setattr(pinmod, "_atomic_write", boom)
    entry = {"id": "n1", "zone": "Z", "x": 0.2, "y": 0.2, "label": "new", "note": "", "created": "t"}
    for op in (lambda: store.add("Z", 0.2, 0.2, "x"), lambda: store.update(p.id, label="y"),
               lambda: store.delete(p.id), lambda: store.import_({"pins": [entry]})):
        with pytest.raises(PermissionError):
            op()
        assert [(q.id, q.label) for q in store.all()] == [(p.id, "keep")]
    monkeypatch.undo()
    assert [q.label for q in PinStore(store.path).all()] == ["keep"]


def test_body_limits_and_nesting(tmp_path, store):
    c, _ = make_client(tmp_path, store)
    big = json.dumps({"zone": "Z", "x": 0.1, "y": 0.1, "label": "a", "note": "n" * (2 * 1024 * 1024)})
    assert c.post("/pins", content=big, headers={"Content-Type": "application/json"}).status_code == 413
    assert c.post("/pins/import", content=big, headers={"Content-Type": "application/json"}).status_code == 413
    deep = "[" * 100000 + "]" * 100000
    assert c.post("/pins/import", content=deep, headers={"Content-Type": "application/json"}).status_code == 400
    assert c.post("/pins", content="{nope", headers={"Content-Type": "application/json"}).status_code == 400


def test_patch_unknown_key_and_bad_calibration(tmp_path, store, monkeypatch):
    c, _ = make_client(tmp_path, store)
    pin = c.post("/pins", json={"zone": "Z", "x": 0.4, "y": 0.5, "label": "a"}).json()
    assert c.patch(f"/pins/{pin['id']}", json={"id": "hack"}).status_code == 400
    assert c.patch(f"/pins/{pin['id']}", json={"x": 0.9, "zone": "Y"}).json()["zone"] == "Y"
    for bad in ({"cols": 0}, {"rows": 0}, {"x1": 0.0, "x0": 0.5}):
        monkeypatch.setattr(extract, "grid_config", lambda z, c=None, b=bad: {
            "cols": 15, "rows": 15, "x0": 0.0, "y0": 0.0, "x1": 1.0, "y1": 1.0, **b})
        assert cell_of("Z", 0.5, 0.5) is None
