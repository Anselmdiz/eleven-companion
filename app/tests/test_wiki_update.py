"""wiki_update: first build (fresh / interrupted / dump fallback), refresh durability, staleness,
and the index's atomic vector files. Network parts are fakes (wiki_update.Net)."""
from __future__ import annotations

import json
import zlib
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from jarvis import wiki_update as wu
from jarvis.knowledge.index import WikiIndex
from jarvis.knowledge.wiki_fetch import save_page, slug

LONG = ("Moat Carp can be caught in West Ronfaure at F-8 with a Willow Fishing Rod and "
        "Insect Paste; it is a common fish sold to the guild for a few gil each.")


def fake_embed(texts):
    out = np.zeros((len(texts), 64), dtype=np.float32)
    for i, t in enumerate(texts):
        t = f"  {t.lower()}  "
        for j in range(len(t) - 2):
            out[i, zlib.crc32(t[j:j + 3].encode()) % 64] += 1
    return out


def broken_embed(texts):
    raise RuntimeError("Ollama down")


def ref_page(pages: Path, prefix: str, title: str, tag: str, suffix: str) -> None:
    data = {"title": f"{title} {suffix}", "url": f"https://ref/{title}", "rank": 2, "tag": tag,
            "text_wiki": f"== Overview ==\n{title} explained. " + LONG.replace("Moat Carp", title),
            "source": prefix, "updated": "2026-01-01T00:00:00Z"}
    (pages / f"{prefix}_{slug(title)}.json").write_text(json.dumps(data), encoding="utf-8")


class Calls(list):
    pass


def make_net(calls: Calls, *, wiki_fails=False, dump=False, changed=("Moat Carp",),
             ref_fetched=0, graph_fails=False):
    def fetch_all(api, out, save_state=True):
        calls.append("fetch_all")
        assert save_state is False  # state is written by wiki_update after indexing
        if wiki_fails:
            raise RuntimeError("wiki down")
        save_page(out, "Moat Carp", "== Fishing ==\n" + LONG, "wiki", "2026-12-01T00:00:00Z")
        save_page(out, "West Ronfaure", "== Zone ==\n" + LONG.replace("Moat Carp", "Ronfaure"),
                  "wiki", "2026-12-01T00:00:00Z")
        return 2

    def resume(api, out):
        calls.append("resume")
        save_page(out, "West Ronfaure", "== Zone ==\n" + LONG, "wiki", "2026-12-01T00:00:00Z")
        return 1

    def import_dump(data_dir, pages):
        calls.append("dump")
        if not dump:
            raise FileNotFoundError("no dump")
        save_page(pages, "Moat Carp", "== Fishing ==\n" + LONG, "dump", "2025-01-01T00:00:00Z")
        return 1

    def fetch_site(pages):
        calls.append("site")
        save_page(pages, "HorizonXI Rules", "Rules text. " + LONG, "site", "2026-12-01T00:00:00Z",
                  url="https://horizonxi.com/rules")
        return 1

    def fetch_reference(pages):
        calls.append("reference")
        ref_page(pages, "bgwiki", "Treasure Hunter", "mechanics", "(BG-Wiki)")
        ref_page(pages, "lore", "San d'Oria", "lore", "(FF Wiki)")
        return ref_fetched

    def import_reference(index, pages):
        calls.append("import_reference")
        return 1

    def fetch_changed(api, out, since, save_state=True):
        calls.append("fetch_changed")
        assert save_state is False
        for t in changed:
            save_page(out, t, "== Fishing ==\n" + LONG + " Updated.", "wiki", "2026-12-20T00:00:00Z")
        return list(changed)

    def build_facts(pages, db):
        calls.append("facts")
        Path(db).write_bytes(b"")
        return 0

    def build_graph(pages, db, catalog):
        calls.append("graph")
        calls.graph_args = (pages, db, catalog)
        if graph_fails:
            raise RuntimeError("graph broke")
        Path(db).write_bytes(b"")
        return None

    return wu.Net(fetch_all=fetch_all, resume=resume, fetch_changed=fetch_changed,
                  import_dump=import_dump, fetch_site=fetch_site, fetch_reference=fetch_reference,
                  import_reference=import_reference, build_facts=build_facts,
                  build_graph=build_graph, api_url="https://w/api")


def chunks_by(ix: WikiIndex) -> tuple[set, set]:
    rows = ix._db.execute("SELECT rank, tag FROM chunks").fetchall()
    return {r for r, _ in rows}, {t for _, t in rows}


def test_first_build_fresh_gives_rank1_and_reference_chunks(tmp_path):
    calls = Calls()
    ix = WikiIndex(tmp_path / "wiki.db", fake_embed)
    stages = []
    res = wu.first_build(ix, tmp_path, tmp_path / "facts.db", make_net(calls),
                         progress=lambda st, txt: stages.append(st))
    assert calls == ["fetch_all", "site", "reference", "facts", "graph"]
    assert stages == ["wiki", "site", "reference", "index", "facts", "graph"]
    pages, gdb, catalog = calls.graph_args
    assert gdb == tmp_path / "graph.db" and catalog == tmp_path / "atlas" / "catalog-v1.json"
    ranks, tags = chunks_by(ix)
    assert 1 in ranks and 2 in ranks
    assert {"mechanics", "lore"} <= tags
    titles = set(ix.titles())
    assert {"Moat Carp", "West Ronfaure", "HorizonXI Rules", "Treasure Hunter (BG-Wiki)",
            "San d'Oria (FF Wiki)"} <= titles
    assert wu.last_update(tmp_path / "wiki") is not None  # complete: state written at the end
    assert not ix.needs_rebuild and res["source"] == "wiki"


def test_first_build_wiki_down_uses_dump_and_keeps_state_unwritten(tmp_path):
    calls = Calls()
    ix = WikiIndex(tmp_path / "wiki.db", fake_embed)
    res = wu.first_build(ix, tmp_path, tmp_path / "f.db", make_net(calls, wiki_fails=True, dump=True))
    assert calls[:2] == ["fetch_all", "dump"] and res["source"] == "dump"
    assert "Moat Carp" in ix.titles()
    assert wu.last_update(tmp_path / "wiki") is None  # next launch resumes against the wiki
    assert wu.wiki_state(tmp_path / "wiki") == "incomplete"


def test_first_build_wiki_down_no_dump_no_pages_raises(tmp_path):
    with pytest.raises(RuntimeError, match="no dump"):
        wu.first_build(WikiIndex(tmp_path / "w.db", fake_embed), tmp_path, tmp_path / "f.db",
                       make_net(Calls(), wiki_fails=True))


def test_interrupted_first_fetch_resumes(tmp_path):
    pages = tmp_path / "wiki"
    save_page(pages, "Moat Carp", "== Fishing ==\n" + LONG, "wiki", "x")  # no _state.json
    ref_page(pages, "bgwiki", "Accuracy", "mechanics", "(BG-Wiki)")
    assert wu.wiki_state(pages) == "incomplete"
    calls = Calls()
    ix = WikiIndex(tmp_path / "wiki.db", fake_embed)
    res = wu.first_build(ix, tmp_path, tmp_path / "f.db", make_net(calls))
    assert calls[0] == "resume" and "fetch_all" not in calls and res["mode"] == "resume"
    assert {"Moat Carp", "West Ronfaure"} <= set(ix.titles())
    assert wu.wiki_state(pages) == "complete"


def test_reference_pages_alone_count_as_fresh(tmp_path):
    pages = tmp_path / "wiki"
    pages.mkdir()
    ref_page(pages, "bgwiki", "Accuracy", "mechanics", "(BG-Wiki)")
    assert wu.wiki_state(pages) == "fresh"


def test_first_build_without_embedder_is_fts_only_and_flagged(tmp_path):
    ix = WikiIndex(tmp_path / "wiki.db", broken_embed)
    wu.first_build(ix, tmp_path, tmp_path / "f.db", make_net(Calls()))
    assert "Moat Carp" in ix.titles()
    assert ix.needs_rebuild  # vectors rebuilt at a later launch, in the background


def _complete(tmp_path, when="2026-12-01T00:00:00Z"):
    ix = WikiIndex(tmp_path / "wiki.db", fake_embed)
    wu.first_build(ix, tmp_path, tmp_path / "f.db", make_net(Calls()))
    from jarvis.knowledge.wiki_fetch import write_state
    write_state(tmp_path / "wiki", when)
    return ix


def test_refresh_embed_failure_keeps_last_update(tmp_path):
    ix = _complete(tmp_path)
    ix.embed = broken_embed
    calls = Calls()
    with pytest.raises(RuntimeError):
        wu.refresh(ix, tmp_path, tmp_path / "f.db", make_net(calls))
    assert wu.last_update(tmp_path / "wiki") == "2026-12-01T00:00:00Z"  # retried next run
    ix.embed = fake_embed
    calls2 = Calls()
    res = wu.refresh(ix, tmp_path, tmp_path / "f.db", make_net(calls2))
    assert res["pages"] == 1 and calls2[:2] == ["fetch_changed", "facts"]
    assert wu.last_update(tmp_path / "wiki") > "2026-12-01T00:00:00Z"
    text = ix._db.execute("SELECT text FROM chunks WHERE page_title='Moat Carp'").fetchone()[0]
    assert "Updated." in text


def test_refresh_reimports_reference_only_when_fetched(tmp_path):
    ix = _complete(tmp_path)
    calls = Calls()
    wu.refresh(ix, tmp_path, tmp_path / "f.db", make_net(calls, changed=(), ref_fetched=0))
    assert "import_reference" not in calls and "facts" not in calls
    calls = Calls()
    wu.refresh(ix, tmp_path, tmp_path / "f.db", make_net(calls, changed=(), ref_fetched=3))
    assert calls[-1] == "import_reference"


def test_refresh_never_fetched_runs_first_build(tmp_path):
    calls = Calls()
    wu.refresh(WikiIndex(tmp_path / "w.db", fake_embed), tmp_path, tmp_path / "f.db",
               make_net(calls))
    assert calls[0] == "fetch_all"


def test_is_stale():
    now = datetime(2026, 12, 20, 12, tzinfo=timezone.utc)
    iso = lambda d: d.strftime("%Y-%m-%dT%H:%M:%SZ")  # noqa: E731
    assert not wu.is_stale(None, 24, now)  # never fetched: the first build's job
    assert not wu.is_stale(iso(now - timedelta(hours=2)), 24, now)
    assert wu.is_stale(iso(now - timedelta(hours=25)), 24, now)
    assert wu.is_stale("garbage", 24, now)


def test_last_update_unreadable(tmp_path):
    (tmp_path / "_state.json").write_text("{torn", encoding="utf-8")
    assert wu.last_update(tmp_path) is None


# ---- index persistence (Task 10b item 13) -----------------------------------------------------
def test_index_save_is_atomic_and_torn_npy_marks_rebuild(tmp_path):
    ix = _complete(tmp_path)
    assert not list(tmp_path.glob("*.tmp"))
    n = len(ix.titles())
    (tmp_path / "wiki.npy").write_bytes(b"\x93NUMPY torn")
    ix2 = WikiIndex(tmp_path / "wiki.db", fake_embed)
    assert ix2.needs_rebuild  # survives, FTS only until rebuilt
    assert len(ix2.titles()) == n


def test_index_ids_out_of_sync_marks_rebuild(tmp_path):
    ix = _complete(tmp_path)
    np.save(tmp_path / "wiki.ids.npy", np.zeros(1, dtype=np.int64))  # vectors kept, ids stale
    ix2 = WikiIndex(tmp_path / "wiki.db", fake_embed)
    assert ix2.needs_rebuild


def test_refresh_writes_state_after_facts(tmp_path):
    ix = _complete(tmp_path)
    net = make_net(Calls())
    seen = []
    inner = net.build_facts

    def facts(pages, db):
        seen.append(wu.last_update(pages))
        return inner(pages, db)

    net.build_facts = facts
    wu.refresh(ix, tmp_path, tmp_path / "f.db", net)
    assert seen == ["2026-12-01T00:00:00Z"]  # state still old while facts are rebuilt
    assert wu.last_update(tmp_path / "wiki") > "2026-12-01T00:00:00Z"


def test_resolved_net_keeps_build_graph():
    from jarvis.graph import build
    assert wu.Net().resolved().build_graph is build.build_graph
    fake = lambda *a: None  # noqa: E731
    assert wu.Net(build_graph=fake).resolved().build_graph is fake


def test_graph_failure_does_not_fail_first_build(tmp_path):
    ix = WikiIndex(tmp_path / "wiki.db", fake_embed)
    calls = Calls()
    res = wu.first_build(ix, tmp_path, tmp_path / "facts.db", make_net(calls, graph_fails=True))
    assert "graph" in calls and res["source"] == "wiki"


def test_refresh_rebuilds_graph_only_when_needed(tmp_path):
    ix = _complete(tmp_path)              # first build wrote graph.db (fake)
    calls = Calls()
    wu.refresh(ix, tmp_path, tmp_path / "f.db", make_net(calls, changed=()))
    assert "graph" not in calls           # nothing changed, graph newer than catalog
    cat = tmp_path / "atlas" / "catalog-v1.json"
    cat.parent.mkdir()
    cat.write_text("{}", encoding="utf-8")
    import os
    import time
    later = time.time() + 5
    os.utime(cat, (later, later))
    calls = Calls()
    wu.refresh(ix, tmp_path, tmp_path / "f.db", make_net(calls, changed=()))
    assert "graph" in calls               # newer Atlas catalog
    (tmp_path / "graph.db").unlink()
    calls = Calls()
    wu.refresh(ix, tmp_path, tmp_path / "f.db", make_net(calls, changed=()))
    assert "graph" in calls               # missing graph
