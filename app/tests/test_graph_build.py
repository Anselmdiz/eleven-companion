import json
import shutil
import sqlite3

import pytest
from graph_util import FIX

from jarvis.graph import build, store


def _pages(tmp_path, extra=()):
    d = tmp_path / "wiki"
    d.mkdir()
    for f in FIX.glob("*.json"):
        shutil.copy(f, d / f.name)
    for i, (title, text) in enumerate(extra):
        (d / f"extra_{i}.json").write_text(json.dumps(
            {"title": title, "url": "u", "text_wiki": text, "source": "wiki", "rank": 1,
             "updated": "2026-12-21"}), encoding="utf-8")
    (d / "_state.json").write_text("{}", encoding="utf-8")
    return d


def _q(db, sql, *a):
    con = sqlite3.connect(db)
    try:
        return con.execute(sql, a).fetchall()
    finally:
        con.close()


def test_build_over_fixtures(tmp_path):
    pages = _pages(tmp_path, [("Some Cargo Page", "{{#cargo_query:tables=x}}"),
                              ("Broken", None)])
    db = tmp_path / "graph.db"
    rep = build.build_graph(pages, db)
    for kind in ("item", "mob", "npc", "zone", "recipe", "quest", "mission"):
        assert rep.entities.get(kind, 0) > 0, kind
    assert rep.edges["exit_to"] > 0 and rep.edges["fished_in"] > 0
    assert _q(db, "select horizon from entity where id='zone:west ronfaure'") == [("oui",)]
    assert _q(db, "select horizon from entity where id='mob:tunnel worm'") == [("oui",)]
    assert "Some Cargo Page" in rep.cargo_pages
    assert store.read_version(db) == store.FORMAT_VERSION
    report = json.loads((tmp_path / "graph_report.json").read_text(encoding="utf-8"))
    assert report["error"] is None and report["pages"] == rep.pages
    assert isinstance(report["unknown_templates"], list)


def test_broken_page_is_reported_not_fatal(tmp_path, monkeypatch):
    pages = _pages(tmp_path)
    from jarvis.graph import items
    real = items.parse

    def boom(page):
        if page.title == "Gold Sword":
            raise ValueError("bad page")
        return real(page)
    monkeypatch.setattr(items, "parse", boom)
    rep = build.build_graph(pages, tmp_path / "graph.db")
    assert "Gold Sword" in rep.failed


def test_failed_build_keeps_old_graph_and_reports_error(tmp_path, monkeypatch):
    pages = _pages(tmp_path)
    db = tmp_path / "graph.db"
    build.build_graph(pages, db)
    before = db.read_bytes()

    def fail(self, meta):
        raise RuntimeError("disk full")
    monkeypatch.setattr(store.GraphWriter, "finish", fail)
    with pytest.raises(RuntimeError):
        build.build_graph(pages, db)
    assert db.read_bytes() == before
    report = json.loads((tmp_path / "graph_report.json").read_text(encoding="utf-8"))
    assert "disk full" in report["error"] and report["failed_at"]
    assert report["entities"]                      # previous counts kept


def test_atlas_catalog_is_linked(tmp_path):
    pages = _pages(tmp_path)
    cat = tmp_path / "catalog-v1.json"
    cat.write_text(json.dumps({"0": {"name": "World"}, "12": {
        "name": "West Ronfaure", "filename": "w.png", "points": [[["npc"], "Aaveleon", 1, 2]],
        "connections": {}}}), encoding="utf-8")
    db = tmp_path / "graph.db"
    build.build_graph(pages, db, atlas_catalog=cat)
    assert _q(db, "select dst from edge where src='npc:aaveleon' and rel='on_map'") == [("map:12",)]


def _zone_pages(tmp_path, pages):
    d = tmp_path / "wiki"
    d.mkdir()
    for i, (title, conns) in enumerate(pages):
        text = "{{Zone Infobox\n| Connections =\n" + conns + "\n| Expansion = Final Fantasy XI\n}}"
        (d / f"z_{i}.json").write_text(json.dumps(
            {"title": title, "url": "u", "text_wiki": text, "source": "wiki", "rank": 1,
             "updated": "2026-12-21"}), encoding="utf-8")
    return d


def test_exit_only_is_not_reopened_by_the_partner_page(tmp_path):
    from jarvis.graph.query import Graph
    pages = _zone_pages(tmp_path, [
        ("Zone A", "*[[Zone B]]: {{Position|Zone A|E-7}} ''(Exit only)''\n*[[Zone C]]: {{Position|Zone A|F-1}}"),
        ("Zone B", "*[[Zone A]]: {{Position|Zone B|H-2}}"),
    ])
    db = tmp_path / "graph.db"
    build.build_graph(pages, db)
    g = Graph(db)
    try:
        assert g.route("Zone B", "Zone A") == ["Zone B", "Zone A"]
        assert g.route("Zone A", "Zone B") is None
        assert g.route("Zone C", "Zone A") == ["Zone C", "Zone A"]   # Zone C has no page
    finally:
        g.close()


def test_atlas_exits_only_fill_zones_without_their_own_page(tmp_path):
    from jarvis.graph.query import Graph
    pages = _zone_pages(tmp_path, [
        ("Zone A", "*[[Zone B]]: {{Position|Zone A|E-7}} ''(Exit only)''"),
        ("Zone B", "*[[Zone D]]: {{Position|Zone B|H-2}}"),
    ])
    cat = tmp_path / "catalog-v1.json"
    cat.write_text(json.dumps({"0": {"name": "World"},
                               "1": {"name": "Zone A", "points": [], "connections": {"2": {"hover": "B"}}},
                               "2": {"name": "Zone B", "points": [], "connections": {}}}),
                   encoding="utf-8")
    db = tmp_path / "graph.db"
    build.build_graph(pages, db, atlas_catalog=cat)
    g = Graph(db)
    try:
        assert g.route("Zone A", "Zone B") is None
    finally:
        g.close()


def test_each_page_text_is_parsed_once(tmp_path, monkeypatch):
    import mwparserfromhell
    pages = _pages(tmp_path)
    texts = {json.loads(f.read_text(encoding="utf-8"))["text_wiki"] for f in pages.glob("[!_]*.json")}
    seen = []
    real = mwparserfromhell.parse

    def spy(text, *a, **k):
        if text in texts:
            seen.append(text)
        return real(text, *a, **k)
    monkeypatch.setattr(mwparserfromhell, "parse", spy)
    build.build_graph(pages, tmp_path / "graph.db")
    assert len(seen) == len(texts)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    from jarvis.graph.query import Graph
    tmp = tmp_path_factory.mktemp("built")
    db = tmp / "graph.db"
    build.build_graph(_pages(tmp), db)
    g = Graph(db)
    yield g
    g.close()


def test_horizon_changes_on_the_page_entity(built):
    assert built.get("item:9999's broken collar").horizon == "oui"
    assert "Anniversary 2025" in built.get("mob:abraxas").attr("horizon_changes")


def test_ruaun_test_zone_is_open_and_has_aggressive_mobs(built):
    assert built.get("zone:ru'aun gardens").horizon == "oui"
    assert any(d.attr("aggressive") for d in built.inc("zone:ru'aun gardens", "located_in"))


def test_format_version_is_2():
    assert store.FORMAT_VERSION == 2
