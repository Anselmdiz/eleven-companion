import json

from jarvis.ui.history import HistoryStore


def turn(i, **kw):
    t = {"question": f"q{i}", "lang": "en", "spoken": f"s{i}", "detail_md": "d", "sources": [],
         "map": None, "route": "wiki", "interrupted": False}
    t.update(kw)
    return t


def test_history_append_trim_300(tmp_path):
    p = tmp_path / "history.jsonl"
    h = HistoryStore(p)
    for i in range(310):
        h.add(turn(i))
    h.flush()
    assert len(p.read_text(encoding="utf-8").splitlines()) == 310  # trimmed in batches only
    for i in range(310, 335):
        h.add(turn(i))
    h.flush()
    lines = p.read_text(encoding="utf-8").splitlines()
    assert 300 <= len(lines) < 330  # went past 330 once: rewritten to 300, then appended
    assert json.loads(lines[-1])["question"] == "q334"
    mem = [t["question"] for t in h.page(300)["turns"]]
    assert len(mem) == 300 and mem[0] == "q35" and mem[-1] == "q334"
    assert [t["question"] for t in HistoryStore(p).page(300)["turns"]] == mem
    assert not list(tmp_path.glob("*.tmp"))


def test_history_survives_restart(tmp_path):
    p = tmp_path / "history.jsonl"
    h = HistoryStore(p)
    a = h.add(turn(1))
    b = h.add(turn(2))
    h.flush()
    h2 = HistoryStore(p)
    got = h2.page(10)["turns"]
    assert [t["question"] for t in got] == ["q1", "q2"]
    c = h2.add(turn(3))
    assert c["id"] > b["id"] > a["id"]
    assert set(c) >= {"id", "ts", "lang", "question", "spoken", "detail_md", "sources", "map",
                      "route", "interrupted"}


def test_history_no_secrets(tmp_path):
    p = tmp_path / "history.jsonl"
    h = HistoryStore(p, secrets=lambda: ["PSXI-SECRET-123"])
    h.add(turn(1, question="my token PSXI-SECRET-123", detail_md="x PSXI-SECRET-123 y",
               token="PSXI-SECRET-123", sources=[{"title": "t", "url": "https://a.b/PSXI-SECRET-123",
                                                   "badge": "horizon", "extra": "z"}]))
    h.flush()
    raw = p.read_text(encoding="utf-8")
    assert "PSXI-SECRET-123" not in raw
    saved = json.loads(raw)
    assert "token" not in saved and "extra" not in saved["sources"][0]


def test_history_corrupt_line_skipped_and_clear(tmp_path):
    p = tmp_path / "history.jsonl"
    p.write_text('not json\n{"id": 5, "question": "ok"}\n', encoding="utf-8")
    h = HistoryStore(p)
    assert [t["id"] for t in h.page(10)["turns"]] == [5]
    h.clear()
    h.flush()
    assert h.page(10)["turns"] == []
    assert HistoryStore(p).page(10)["turns"] == []


def test_torn_last_line_gets_newline_guard(tmp_path):
    p = tmp_path / "history.jsonl"
    p.write_text('{"id": 1, "question": "a"}\n{"id": 2, "quest', encoding="utf-8")
    h = HistoryStore(p)
    h.add(turn(9))
    h.flush()
    lines = p.read_text(encoding="utf-8").splitlines()
    assert json.loads(lines[-1])["question"] == "q9"
    assert [t["id"] for t in HistoryStore(p).page(10)["turns"]] == [1, 2]


def test_page_skips_non_int_ids(tmp_path):
    p = tmp_path / "history.jsonl"
    p.write_text('{"id": "x", "question": "bad"}\n{"id": 4, "question": "ok"}\n', encoding="utf-8")
    assert [t["id"] for t in HistoryStore(p).page(10)["turns"]] == [4]


def test_add_and_clear_do_not_wait_for_disk(tmp_path):
    import time
    h = HistoryStore(tmp_path / "history.jsonl")
    h._do_append = lambda line: time.sleep(0.5)
    h._do_rewrite = lambda turns: time.sleep(0.5)
    t0 = time.monotonic()
    h.add(turn(1))
    h.clear()
    assert time.monotonic() - t0 < 0.25


def test_close_flushes_pending_writes_and_stops_writer(tmp_path):
    import time
    p = tmp_path / "history.jsonl"
    h = HistoryStore(p)
    real = h._do_append
    h._do_append = lambda line: (time.sleep(0.2), real(line))
    h.add(turn(1))
    h.add(turn(2))
    h.close()
    assert len(p.read_text(encoding="utf-8").splitlines()) == 2
    assert h._writer is None
    h.close()  # idempotent
