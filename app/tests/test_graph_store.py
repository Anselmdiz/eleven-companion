import json
import os
import sqlite3

from jarvis.graph import store
from jarvis.knowledge import dbswap


def test_eid_separates_kinds_and_normalises():
    assert store.eid("item", "Moat  Carp") == "item:moat carp"
    assert store.eid("mob", "Moat Carp") != store.eid("item", "Moat Carp")
    assert store.eid("npc", "[[Gelzerio]]") == "npc:gelzerio"
    assert store.eid("zone", "Bostaunieux Oubliette") == store.eid("zone", "bostaunieux   oubliette")
    assert store.eid("zone", "Crawlers’ Nest") == "zone:crawlers' nest"
    assert store.norm("Éclair") == "eclair"


def test_attr_returns_lists_and_objects_stay_hashable():
    e = store.Edge.make("zone:a", "exit_to", "zone:b", "A", cells=["J-7", "J-9"])
    assert e.attr("cells") == ["J-7", "J-9"]
    assert len({e, store.Edge.make("zone:a", "exit_to", "zone:b", "A", cells=["J-7", "J-9"])}) == 1
    ent = store.Entity.make("item", "Gold Sword", jobs=["WAR", "PLD"], damage=38)
    assert ent.id == "item:gold sword" and ent.attr("jobs") == ["WAR", "PLD"]
    assert ent.attr("missing") is None
    hash(ent)


def test_writer_merges_rank1_over_rank2_and_dedupes_edges(tmp_path):
    w = store.GraphWriter(tmp_path / "g.db")
    w.add([store.Entity.make("item", "Gold Sword", rank=2, damage=30),
           store.Entity.make("item", "Gold Sword", rank=1, damage=38, delay=240)], [])
    e = store.Edge.make("item:gold sword", "crafted_by", "recipe:gold sword|goldsmithing|72",
                        "Gold Sword", cells=["A-1"])
    w.add([], [e, e])                             # list attr must not break hashing
    w.add([], [store.Edge.make("mob:tunnel worm", "drops", "item:copper ore", "West Ronfaure",
                               src_name="Tunnel Worm", dst_name="Copper Ore")])
    w.add([store.Entity.make("item", "Copper Ore", page_title="Copper Ore")], [])
    assert w.finish({"pages": 1}) == (4, 2)      # sword, recipe stub, worm stub, copper ore
    con = sqlite3.connect(tmp_path / "g.db")
    attrs = json.loads(con.execute("select attrs from entity where id='item:gold sword'").fetchone()[0])
    assert attrs == {"damage": 38, "delay": 240}
    assert con.execute("select rank from entity where id='item:gold sword'").fetchone()[0] == 1
    assert con.execute("select name from entity where id='item:copper ore'").fetchone()[0] == "Copper Ore"
    assert con.execute("select name, kind from entity where id='mob:tunnel worm'").fetchone() == (
        "Tunnel Worm", "mob")
    assert con.execute("select kind from entity where id like 'recipe:%'").fetchone()[0] == "recipe"
    con.close()
    assert store.read_version(tmp_path / "g.db") == store.FORMAT_VERSION


def test_read_version_missing_or_broken(tmp_path):
    assert store.read_version(tmp_path / "none.db") is None
    bad = tmp_path / "bad.db"
    bad.write_bytes(b"not a db")
    assert store.read_version(bad) is None


def _db(path, value):
    con = sqlite3.connect(path)
    con.execute("create table t(v)")
    con.execute("insert into t values (?)", (value,))
    con.commit()
    con.close()


def test_swap_in_replaces(tmp_path):
    tmp, dst = tmp_path / "x.tmp", tmp_path / "x.db"
    _db(tmp, "new")
    _db(dst, "old")
    dbswap.swap_in(tmp, dst)
    assert not tmp.exists()
    assert sqlite3.connect(dst).execute("select v from t").fetchone()[0] == "new"


def test_swap_in_falls_back_to_backup_when_replace_refused(tmp_path, monkeypatch):
    tmp, dst = tmp_path / "x.tmp", tmp_path / "x.db"
    _db(tmp, "new")
    _db(dst, "old")

    def refuse(*a, **k):
        raise PermissionError("in use")
    monkeypatch.setattr(os, "replace", refuse)
    dbswap.swap_in(tmp, dst)
    assert not tmp.exists()
    assert sqlite3.connect(dst).execute("select v from t").fetchone()[0] == "new"


def test_swap_in_with_an_open_graph_reader(tmp_path, monkeypatch):
    from jarvis.graph.query import Graph
    dst, tmp = tmp_path / "graph.db", tmp_path / "graph.db.tmp"
    w = store.GraphWriter(dst)
    w.add([store.Entity.make("item", "Old Thing")], [])
    w.finish({})
    reader = Graph(dst)
    w2 = store.GraphWriter(tmp)
    w2.add([store.Entity.make("item", "New Thing")], [])
    w2.finish({})

    def refuse(*a, **k):
        raise PermissionError("in use")      # what Windows does while the reader is open
    monkeypatch.setattr(os, "replace", refuse)
    try:
        dbswap.swap_in(tmp, dst)
        assert reader.get("item:new thing") is not None
        assert reader.get("item:old thing") is None
    finally:
        reader.close()
