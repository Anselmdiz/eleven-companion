import json
import sqlite3
from pathlib import Path

import pytest

from jarvis.answer import MapMarks
from jarvis.knowledge import extract
from jarvis.knowledge.clean import Page

FIX = Path(__file__).parent / "fixtures"


def _page(title: str, fixture: str) -> Page:
    return Page(title=title, url="https://horizonffxi.wiki/" + title.replace(" ", "_"),
                text_wiki=(FIX / fixture).read_text(encoding="utf-8"),
                source="wiki", rank=1, updated="2026-12-20")


@pytest.fixture()
def db(tmp_path):
    pages = tmp_path / "wiki"
    pages.mkdir()
    for i, (t, f) in enumerate([("Moat Carp", "page_moat_carp.wikitext"),
                                ("Forest Hare", "page_forest_hare.wikitext"),
                                ("Babubu", "page_babubu.wikitext"),
                                ("West Ronfaure", "page_west_ronfaure.wikitext"),
                                ("West Ronfaure/Maps", "page_west_ronfaure_maps.wikitext")]):
        (pages / f"{t.replace('/', '_')}_{i}.json").write_text(
            json.dumps(_page(t, f).__dict__), encoding="utf-8")
    (pages / "_state.json").write_text("{}", encoding="utf-8")
    path = tmp_path / "facts.db"
    assert extract.build_facts(pages, path) > 0
    return path


def test_find_grid_refs():
    assert extract.find_grid_refs("Fish at (F-8) and G-9") == ["F-8", "G-9"]


def test_ignores_non_grid():
    assert extract.find_grid_refs("Q-20 and HP-10") == []
    assert extract.find_grid_refs("Q-20") == []
    assert extract.find_grid_refs("HP-10") == []


def test_moat_carp_facts(db):
    rows = sqlite3.connect(db).execute(
        "SELECT zone, cells FROM fishing WHERE fish='Moat Carp'").fetchall()
    assert rows
    assert ("West Ronfaure", "") in rows
    assert ("Temple of Uggalepih", "I-8") in rows


def test_drops_npc_and_maps(db):
    con = sqlite3.connect(db)
    assert con.execute("SELECT zone FROM drops WHERE item='Rabbit Hide' AND mob='Forest Hare'"
                       " AND zone='West Ronfaure'").fetchone()
    assert con.execute("SELECT zone, cells FROM npc WHERE name='Babubu'").fetchone() == (
        "Port Windurst", "C-8")
    assert con.execute("SELECT cells FROM npc WHERE name='Vilatroire' AND zone='West Ronfaure'"
                       ).fetchone() == ("H-5",)
    zm = con.execute("SELECT zone, map_index, image_url FROM zone_maps").fetchall()
    assert zm == [("West Ronfaure", "Map 1",
                   "https://horizonffxi.wiki/Special:FilePath/West_Ronfaure.png")]


def test_lookup_misheard(db):
    m = extract.lookup("where do I fish mode carp", db)
    assert isinstance(m, MapMarks)
    assert m.zone == "Temple of Uggalepih" and m.cells == ["I-8"]


def test_lookup_npc_and_none(db):
    m = extract.lookup("où trouver Babubu ?", db)
    assert m == MapMarks("Port Windurst", ["C-8"], targets=("Babubu",))
    assert m.message() == {"type": "map", "zone": "Port Windurst", "cells": ["C-8"], "targets": ["Babubu"]}
    assert extract.lookup("where can I find Rabbit Hide", db).targets == ("Forest Hare",)
    assert extract.lookup("what is the weather like today", db) is None
    assert extract.lookup("tell me about the cat", db) is None


def test_make_map_lookup(db):
    f = extract.make_map_lookup(db)
    assert f("where to find babubu").zone == "Port Windurst"
    assert f("hello there") is None


def test_cell_rect_grid_override(tmp_path):
    cal = tmp_path / "cal.json"
    cal.write_text(json.dumps({"default": {"cols": 15, "rows": 15, "x0": 0, "y0": 0, "x1": 1, "y1": 1},
                               "Odd Zone": {"cols": 10, "rows": 10}}))
    x0, y0, x1, y1 = extract.cell_rect("Odd Zone", "B-2", cal)
    assert (round(x0, 3), round(y0, 3), round(x1, 3), round(y1, 3)) == (0.1, 0.1, 0.2, 0.2)
    x0, y0, x1, y1 = extract.cell_rect("West Ronfaure", "A-1", cal)
    assert (x0, y0) == (0, 0) and round(x1, 4) == round(1 / 15, 4)
    assert extract.cell_rect("West Ronfaure", "P-1", cal) is None  # outside a 15-col grid


def _mini_db(tmp_path, fish=(), npcs=()):
    path = tmp_path / "mini.db"
    con = sqlite3.connect(path)
    con.executescript("CREATE TABLE fishing(fish,zone,cells); CREATE TABLE drops(item,mob,zone,cells);"
                      "CREATE TABLE npc(name,zone,cells); CREATE TABLE zone_maps(zone,map_index,image_url);")
    con.executemany("INSERT INTO fishing VALUES (?,?,?)", fish)
    con.executemany("INSERT INTO npc VALUES (?,?,?)", npcs)
    con.commit()
    con.close()
    return path


def test_maps_respect_requested_and_spoken_zone(tmp_path):
    path = _mini_db(tmp_path, fish=[("Moat Carp", "Al Zahbi", "F-7"),
                                    ("Moat Carp", "West Ronfaure", "H-11"),
                                    ("Moat Carp", "Northern San d'Oria", "")])
    lookup = extract.make_map_lookup(path)
    assert lookup("Moat Carp in West Ronfaure") == MapMarks("West Ronfaure", ["H-11"])
    assert lookup("Moat Carp in Northern San d’Oria").zone == "Northern San d'Oria"
    assert lookup("Moat Carp", spoken="Try West Ronfaure at H-11.").zone == "West Ronfaure"
    assert lookup("Moat Carp", spoken="I don't know.") is None
    assert lookup("Moat Carp", zone="East Ronfaure") is None


def test_lookup_from_other_thread(db):
    import threading
    f = extract.make_map_lookup(db)
    out = []
    t = threading.Thread(target=lambda: out.append(f("where to find babubu")))
    t.start()
    t.join()
    assert isinstance(out[0], MapMarks) and out[0].zone == "Port Windurst"


def test_moat_crab_not_matched_to_moat_carp_when_both_exist(tmp_path):
    p = _mini_db(tmp_path, fish=[("Moat Carp", "West Ronfaure", ""), ("Moat Crab", "Selbina", "")])
    assert extract.lookup("where to fish moat crab", p).zone == "Selbina"
    # only Carp exists but Crab is a known name word elsewhere: refuse rather than guess
    p2 = _mini_db(tmp_path / "x" if (tmp_path / "x").mkdir() is None else tmp_path,
                  fish=[("Moat Carp", "West Ronfaure", ""), ("Tree Crab", "Selbina", "")])
    assert extract.lookup("where to fish moat crab", p2) is None


def test_ambiguous_returns_none(tmp_path):
    p = _mini_db(tmp_path, fish=[("Rock Salt", "A Zone", ""), ("Lock Salt", "B Zone", "")])
    assert extract.lookup("where to find xock salt", p) is None
    assert extract.lookup("where to find rock salt", p).zone == "A Zone"  # exact always wins


def _rebuild_while_reading(db, monkeypatch):
    """Rebuild the facts DB while an open lookup connection keeps answering."""
    live = extract.make_map_lookup(db)
    seen = []
    real = extract.load_pages

    def pages(d):
        for p in real(d):
            seen.append(live("where to find babubu"))
            yield p
    monkeypatch.setattr(extract, "load_pages", pages)
    assert extract.build_facts(db.parent / "wiki", db) > 0
    return seen


def test_rebuild_never_empties_the_live_db(db, monkeypatch):
    seen = _rebuild_while_reading(db, monkeypatch)
    assert seen and all(m is not None and m.zone == "Port Windurst" for m in seen)
    assert extract.make_map_lookup(db)("where to find babubu").zone == "Port Windurst"
    assert not list(db.parent.glob("facts.db.*"))  # no temp file left


def test_rebuild_when_replace_is_refused_like_windows(db, monkeypatch):
    import os

    def refuse(a, b):
        raise PermissionError("file in use")
    monkeypatch.setattr(os, "replace", refuse)
    seen = _rebuild_while_reading(db, monkeypatch)
    assert all(m is not None for m in seen)
    assert extract.make_map_lookup(db)("where to find babubu").zone == "Port Windurst"
    assert not list(db.parent.glob("facts.db.*"))
