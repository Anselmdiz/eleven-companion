"""First-launch setup events in the window, map grid default (Task 10b follow-ups)."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from jarvis.settings import SCHEMA, load_settings
from jarvis.ui.server import REPLAY_TYPES, PublishBus

STATIC = Path(__file__).resolve().parent.parent / "jarvis/ui/static"


def test_map_grid_default_is_15(tmp_path):
    assert SCHEMA["map_grid_cols"].default == 15 and SCHEMA["map_grid_rows"].default == 15
    cfg = tmp_path / "config.toml"
    cfg.write_text("", encoding="utf-8")
    s = load_settings(cfg)
    assert s["map_grid_cols"] == 15 and s["map_grid_rows"] == 15


def test_setup_events_are_replayed():
    assert "setup" in REPLAY_TYPES
    bus = PublishBus()
    bus.publish({"type": "setup", "step": "wiki", "status": "running"})
    sub = bus.subscribe(replay=True)
    got = [sub.get_nowait()["type"] for _ in range(3)]
    assert got == ["replay_start", "setup", "replay_end"]


def test_setup_box_and_handler_present():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    assert 'id="setup"' in html
    assert "setup: onSetup" in js
    body = js.split("function renderSetup(", 1)[1].split("window.jarvisRenderSetup", 1)[0]
    assert "innerHTML" not in body  # pure: the caller sets innerHTML once
    for field in ("ev.text", "ev.name", "ev.step"):
        assert re.search(r"esc\([^)]*" + re.escape(field), body), field


@pytest.mark.skipif(shutil.which("node") is None, reason="node absent")
def test_setup_renderer_escapes_under_node(tmp_path):
    state = {"model|x": {"step": "model", "name": "<img src=x onerror=alert(1)>", "status": "running",
                         "text": "<script>alert(1)</script>", "completed": 50, "total": 200},
             "wiki|": {"step": "<b>wiki</b>", "status": "error", "text": "\"><svg onload=1>"},
             "voices|v": {"step": "voices", "name": "v", "status": "done", "completed": "1e9\" onload=\"x"}}
    runner = tmp_path / "run.js"
    runner.write_text("""
const fs = require('fs'), vm = require('vm');
const el = () => new Proxy(function(){}, { get: (t, k) => k === 'content' ? '' : k === 'classList' ? {toggle(){},add(){},remove(){},replace(){}} : el(), apply: () => el(), set: () => true });
const ctx = { window: {}, document: { querySelector: () => el(), getElementById: () => el(), querySelectorAll: () => [], createElement: () => el(), addEventListener() {} },
  location: { hash: '' }, fetch: async () => ({ ok: false }), navigator: {}, console, setTimeout, EventSource: function () { return el(); }, getSelection: () => el() };
ctx.window = ctx; vm.createContext(ctx);
try { vm.runInContext(fs.readFileSync(process.argv[2], 'utf8'), ctx); } catch (e) {}
console.log(JSON.stringify(ctx.jarvisRenderSetup(JSON.parse(process.argv[3]))));
""", encoding="utf-8")
    out = subprocess.run(["node", str(runner), str(STATIC / "app.js"), json.dumps(state)],
                         capture_output=True, encoding="utf-8", timeout=30)
    assert out.returncode == 0, out.stderr
    html = json.loads(out.stdout)
    assert "<img" not in html and "<script" not in html and "<svg" not in html and "<b>" not in html
    assert "&lt;script&gt;" in html
    assert 'value="25"' in html and "25 %" in html  # 50 / 200
    assert 'value="100"' in html  # done
    assert "failed" in html


@pytest.mark.skipif(shutil.which("node") is None, reason="node absent")
def test_provenance_label_parsed_as_text_under_node(tmp_path):
    md = ("Answer.\n\n**Sources**\n- [Moat Carp](https://horizonffxi.wiki/Moat_Carp) (Horizon wiki, 2026-11)\n"
          "- [Evil](https://x/e) (<img src=x onerror=alert(1)>)\n- [NoLabel](https://x/n)\n")
    runner = tmp_path / "prov.js"
    runner.write_text("""
const fs = require('fs'), vm = require('vm');
const el = () => new Proxy(function(){}, { get: (t, k) => k === 'content' ? '' : k === 'classList' ? {toggle(){},add(){},remove(){},replace(){}} : el(), apply: () => el(), set: () => true });
const ctx = { window: {}, document: { querySelector: () => el(), getElementById: () => el(), querySelectorAll: () => [], createElement: () => el(), addEventListener() {} },
  location: { hash: '' }, fetch: async () => ({ ok: false }), navigator: {}, console, setTimeout, EventSource: function () { return el(); }, getSelection: () => el() };
ctx.window = ctx; vm.createContext(ctx);
try { vm.runInContext(fs.readFileSync(process.argv[2], 'utf8'), ctx); } catch (e) {}
console.log(JSON.stringify(ctx.jarvisProvenance(process.argv[3])));
""", encoding="utf-8")
    out = subprocess.run(["node", str(runner), str(STATIC / "app.js"), md], capture_output=True,
                         text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    labels = json.loads(out.stdout)
    assert labels["https://horizonffxi.wiki/Moat_Carp"] == "Horizon wiki, 2026-11"
    assert "https://x/n" not in labels
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    # shown through el(..., text) = textContent: never parsed as HTML
    assert 'el("span", "prov muted small", " (" + prov[s.url] + ")")' in js


def test_second_detail_replaces_first():
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    line = [l for l in js.splitlines() if l.strip().startswith("detail: liveEvent(")][0]
    assert "t.detail_md = String(ev.markdown" in line and "+=" not in line
    from jarvis.ui.history import HistoryStore, TurnRecorder
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        store = HistoryStore(Path(d) / "h.jsonl")
        saved = []
        rec = TurnRecorder(store, on_turn=saved.append)
        for ev in ({"type": "question", "text": "q", "lang": "en"},
                   {"type": "detail", "markdown": "first", "sources": []},
                   {"type": "detail", "markdown": "⚠ Sources disagree. second", "sources": []},
                   {"type": "done"}):
            rec.feed(ev)
        store.close()
        assert saved[0]["detail_md"] == "⚠ Sources disagree. second"
