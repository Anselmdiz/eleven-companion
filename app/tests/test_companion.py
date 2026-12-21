from pathlib import Path
import re
import shutil
import subprocess

import pytest

STATIC = Path(__file__).parents[1] / "jarvis" / "ui" / "static"


def test_mission_without_reward_is_searchable_as_quest():
    from jarvis.card import detect_kind
    from jarvis.knowledge.clean import Chunk
    mission = Chunk("Sample Mission 1-1", "", "", "Mission Name: Sample\nExpansion: Sample", 1)
    assert detect_kind([mission]) == "quest"


def test_companion_navigation_and_live_panels():
    html = (Path(__file__).parents[1] / "jarvis/ui/static/index.html").read_text(encoding="utf-8")
    ids = re.findall(r' id="([^"]+)"', html)
    assert len(set(ids)) == len(ids)
    assert {"profile-name", "profile-main", "profile-sub", "profile-crafts", "profile-portrait", "voice-orb",
            "map", "ask-input", "btn-ask", "ask-speak", "craft-grid"} <= set(ids)
    tabs = set(re.findall(r'data-tab="([^"]+)"', html))
    assert {"assistant", "character", "atlas", "search", "settings", "diag", "help"} <= tabs
    assert all("tab-" + tab in ids for tab in tabs)
    assert 'data-shortcut="crafts"' not in html and 'data-sub="crafts"' not in html
    assert 'data-shortcut="equip"' not in html and 'data-tab="equip"' not in html
    data = html.split('id="settings-data"')[1].split("</fieldset>")[0]  # Settings > Game data
    assert all(f'id="{key}"' in data for key in ("btn-wiki2", "btn-graph", "graph-state", "wiki-date2"))
    assert html.count('id="btn-graph"') == 1
    assert 'id="btn-chat-clear"' in html.split('id="chat"')[0]  # on the Companion page, above the chat
    assert 'id="profile-portrait"' in html      # the real character picture on the home card
    assert 'id="profile-crafts"' in html    # every craft the player filled in, not only Fishing
    sheet = html.split('id="sub-sheet"')[1].split('id="sub-bazaar"')[0]
    assert all(f'id="{key}"' in sheet for key in ("equip-grid", "job-grid", "craft-grid", "job-progress"))


@pytest.mark.skipif(shutil.which("node") is None, reason="Node unavailable")
def test_companion_crafts_refresh():
    js = (Path(__file__).parents[1] / "jarvis/ui/static/app.js").read_text(encoding="utf-8")
    render = js[js.index("function profileCrafts("):js.index("function profileSheet(")]
    script = """
const assert = require("node:assert/strict");
const el = (tag, cls, text) => ({tag, text, children: [],
  append(...nodes) { this.children.push(...nodes); },
  replaceChildren(...nodes) { this.children = nodes; },
  setAttribute() {}});
const root = el("button"), $ = () => root;
const bars = node => node.tag === "progress" ? [node.value] : node.children.flatMap(bars);
""" + render + """
profileCrafts({Fishing:10, Cooking:6, Smithing:0, Alchemy:null});
assert.deepEqual(bars(root), [10,6,0]);
profileCrafts({Fishing:10, Cooking:null, Smithing:2});
assert.deepEqual(bars(root), [10,2]);
profileCrafts({});
assert.deepEqual(bars(root), []);
"""
    out = subprocess.run(["node", "-e", script], capture_output=True, encoding="utf-8", timeout=10)
    assert out.returncode == 0, out.stderr


def test_home_lists_every_filled_craft():
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    body = js.split("function profileCrafts(crafts)")[1].split("\n  }\n")[0]
    assert "profile-crafts" in body and "Object.entries(crafts" in body


def test_home_crafts_have_a_progress_bar_each():
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    body = js.split("function profileCrafts(crafts)")[1].split("\n  }\n")[0]
    assert '"progress"' in body


def test_wiki_status_shows_the_running_step_on_home():
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    body = js.split("function wikiStatus(ev)")[1].split("\n  }\n")[0]
    assert "ev.text" in body and "service-wiki" in body


def test_ask_jarvis_buttons_speak_in_english():
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    assert 'speak: true' in js and 'askAbout(selectedItem)' in js
    assert '"Tell me about " + title' in js


def test_answer_map_button_opens_the_interactive_atlas():
    atlas = (STATIC / "atlas.js").read_text(encoding="utf-8")
    app = (STATIC / "app.js").read_text(encoding="utf-8")
    assert "window.jarvisAtlas = {open, prepare}" in atlas
    assert "if (loading) return" in atlas and "if (answer && visible()) locate()" in atlas
    assert "openDestination(t.map)" in app and 'showTab("atlas", null, destination)' in app
    assert "jarvisAtlas.open(false, destination)" in app
    assert '$("atlas-local").click()' in atlas and "showMap(destination)" in app


@pytest.mark.skipif(shutil.which("node") is None, reason="Node unavailable")
def test_new_turn_follows_stream_after_scrolling_up_and_while_hidden():
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    scroll = js[js.index("const chat ="):js.index('chat().addEventListener("scroll"')]
    script = """
const assert = require("node:assert/strict");
const box = {offsetParent:{}, clientHeight:300, scrollHeight:1000, top:0,
  set scrollTop(y) { this.top = Math.min(y, this.scrollHeight - this.clientHeight); },
  get scrollTop() { return this.top; }};
const $ = id => id === "chat" ? box : {};
const replaying = false;
""" + scroll + """
wantBottom = false;
keepScroll(() => box.scrollHeight += 90);
assert.equal(box.scrollTop, 790);
keepScroll(() => box.scrollHeight += 600);
assert.equal(box.scrollTop, 1390);
box.scrollTop = 0;
wantBottom = false;
box.offsetParent = null;
keepScroll(() => box.scrollHeight += 200);
assert.equal(box.scrollTop, 0);
box.offsetParent = {};
if (wantBottom) revealLatest();
assert.equal(box.scrollTop, 1590);
"""
    out = subprocess.run(["node", "-e", script], capture_output=True, encoding="utf-8", timeout=10)
    assert out.returncode == 0, out.stderr


def test_profile_emblems_cover_all_jobs_and_gil():
    import re
    from xml.etree import ElementTree

    js = (STATIC / "app.js").read_text(encoding="utf-8")
    jobs = set(re.findall(r'([A-Z]{3}):"', js.split("const jobs = {")[1].split("};")[0]))
    icons = ElementTree.parse(STATIC / "jobs.svg")
    assert len(jobs) == 18
    assert jobs | {"unknown", "gil"} <= {node.get("id") for node in icons.getroot()}
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    assert all(f'id="profile-{key}-icon"' in html for key in ("main", "sub"))
    assert "/static/jobs.svg#gil" in html
