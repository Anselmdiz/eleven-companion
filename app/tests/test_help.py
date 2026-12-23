import re
from pathlib import Path

from tests.test_ui import cfg, make_client  # noqa: F401  (cfg is a fixture)
from jarvis.ui.server import PublishBus, UiHooks, create_app
from fastapi.testclient import TestClient

HELP_DOC = Path(__file__).resolve().parent.parent / "docs" / "help.md"
SECTIONS = [
    "Quick start", "Find your way around", "Asking questions", "Search", "Reading answers", "Maps and pins",
    "Character", "Achievements", "Prices", "Discord and sound", "AI model", "Updating the wiki",
    "App updates", "Troubleshooting", "Privacy", "Shortcuts and settings", "Credits",
]


def test_help_served(cfg):
    client, _ = make_client(cfg, token=False)  # GET needs no token
    r = client.get("/help")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/markdown")
    assert r.headers.get("x-content-type-options") == "nosniff"
    assert r.text == HELP_DOC.read_text(encoding="utf-8")


def test_help_has_all_sections():
    text = HELP_DOC.read_text(encoding="utf-8")
    headings = [m.group(1).strip() for m in re.finditer(r"^## (.+)$", text, re.M)]
    assert headings == SECTIONS


def test_help_no_html_injection(cfg, tmp_path):
    evil = tmp_path / "help.md"
    evil.write_text("## T\n<script>alert(1)</script> <img src=x onerror=alert(1)>\n", encoding="utf-8")
    app = create_app(UiHooks(), PublishBus(), config_path=cfg, keepalive_s=0.2,
                     allowed_hosts=("testserver",), help_path=evil)
    r = TestClient(app).get("/help")
    assert r.headers["content-type"].startswith("text/markdown")  # never text/html
    assert "<script>" in r.text  # served as raw text; the window escapes it before rendering
    js = (Path(__file__).resolve().parent.parent / "jarvis/ui/static/app.js").read_text(encoding="utf-8")
    assert "function renderHelp" in js and "esc(" in js


def test_help_missing_file_is_404(cfg, tmp_path):
    app = create_app(UiHooks(), PublishBus(), config_path=cfg, keepalive_s=0.2,
                     allowed_hosts=("testserver",), help_path=tmp_path / "nope.md")
    r = TestClient(app).get("/help")
    assert r.status_code == 404


def test_help_tab_is_last():
    html = (Path(__file__).resolve().parent.parent / "jarvis/ui/static/index.html").read_text(encoding="utf-8")
    tabs = re.findall(r'data-tab="(\w+)"', html)
    assert tabs[-1] == "help" and 'id="tab-help"' in html


# ---- renderer under node (I1) -----------------------------------------------------------
import json
import shutil
import subprocess

import pytest

APP_JS = Path(__file__).resolve().parent.parent / "jarvis/ui/static/app.js"
INDEX = Path(__file__).resolve().parent.parent / "jarvis/ui/static/index.html"


def test_inline_starts_with_esc():
    js = APP_JS.read_text(encoding="utf-8")
    body = js.split("function inline(", 1)[1].split("}", 1)[0]
    assert re.search(r"=\s*esc\(s\)", body.split("\n", 2)[1]), "inline() must escape first"


@pytest.mark.skipif(shutil.which("node") is None, reason="node absent: renderer not run (source check above applies)")
def test_help_renderer_inert_under_node(tmp_path):
    evil = ("## T\n<script>alert(1)</script> <img src=x onerror=alert(1)> [x](javascript:alert(1)) "
            "[y](#help-t)\n| a | b |\n|---|---|\n| <b onerror=1> | `<i>` |\n```\n<script>x</script>\n```\n")
    runner = tmp_path / "run.js"
    runner.write_text("""
const fs = require('fs'), vm = require('vm');
const el = () => new Proxy(function(){}, { get: (t, k) => k === 'content' ? '' : k === 'classList' ? {toggle(){},add(){},remove(){}} : el(), apply: () => el(), set: () => true });
const ctx = { window: {}, document: { querySelector: () => el(), getElementById: () => el(), querySelectorAll: () => [], createElement: () => el(), addEventListener() {} },
  location: { hash: '' }, fetch: async () => ({ ok: false }), navigator: {}, console, setTimeout, EventSource: function () { return el(); }, getSelection: () => el() };
ctx.window = ctx; vm.createContext(ctx);
try { vm.runInContext(fs.readFileSync(process.argv[2], 'utf8'), ctx); } catch (e) { /* DOM wiring may fail on stubs */ }
const r = ctx.jarvisRenderHelp(JSON.parse(process.argv[3]));
console.log(JSON.stringify(r.intro + r.sections.map(s => s.html).join('')));
""", encoding="utf-8")
    out = subprocess.run(["node", str(runner), str(APP_JS), json.dumps(evil)], capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    html = json.loads(out.stdout)
    assert "&lt;script&gt;" in html
    assert not re.search(r"<[^>]*\bonerror=", html)
    assert "<script" not in html and "<img" not in html
    assert "javascript:" not in re.sub(r"\[x\]\(javascript:alert\(1\)\)", "", html)
    assert 'href="javascript' not in html


# ---- drift guard (I3) -------------------------------------------------------------------
# Labels that do not come from index.html / app.js: spoken phrases (texts.py), tray menu, other UIs.
ALLOW = {"Scroll Lock", "Push to Mute", "Official", "Base game", "Horizon", "Forum", "Pause", "Resume"}


def _ui_labels(md: str) -> set[str]:
    out = set()
    for m in re.finditer(r"\*\*([^*]+)\*\*", md):
        t = m.group(1).strip().rstrip(".:")
        if len(t) < 3 or t.endswith("?") or t.startswith("«") or " : " in t:
            continue
        out.add(t)
    return out


def test_help_ui_labels_exist():
    src = INDEX.read_text(encoding="utf-8") + APP_JS.read_text(encoding="utf-8")
    src += APP_JS.with_name("achievements.js").read_text(encoding="utf-8")
    src = src.replace("&amp;", "&")
    text = HELP_DOC.read_text(encoding="utf-8")
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    missing = sorted(l for l in _ui_labels(text) if l.strip() not in ALLOW and l not in src)
    assert not missing, f"labels in help.md not found in the UI: {missing}"
    for label in ["Companion", "Character", "Settings", "Diagnostics", "Help", "Quick check", "Full check",
                  "Copy report", "Refresh", "Update wiki", "Clear cache", "Clear history",
                  "Export pins", "Import pins…", "Remove selected model…", "Download", "Save", "Check",
                  "Send", "Normal (8B)", "Detailed (14B)", "Character name", "PSXI token", "Map grid",
                  "Start with Windows", "Always on top", "Lower game volume while Eleven Companion speaks",
                  "Use communications device", "Read reply aloud", "Type a question…", "Get a free token",
                  "Ask Eleven Companion", "Search"]:
        assert label in src, label
