import json
import shutil
import subprocess
from pathlib import Path

import httpx
import pytest

from jarvis.ui.atlas import Atlas, parse_maps


@pytest.mark.skipif(shutil.which("node") is None, reason="Node unavailable")
def test_answer_destinations():
    js = Path(__file__).parents[1] / "jarvis/ui/static/atlas-target.js"
    script = js.read_text(encoding="utf-8") + """
const assert = require("node:assert/strict");
const page = {name:"Sample", bounds:[[-160,-160],[160,160]], points:[[["NPC"],"Guard",10,7]]};
const maps = {1:page, 2:{...page,name:"Cave: Map 1",points:[]}, 3:{...page,name:"Cave: Map 2"}};
const resolve = (zone,cells=[],targets=[]) => atlasDestination(maps, {zone,cells,targets});
const d = resolve("sample", ["H-8", "a-1", "H-8", "P-16", "G-0"]);
assert.equal(d.id, "1");
assert.deepEqual(d.cells, [{ref:"H-8",box:[[-10,-10],[10,10]]},{ref:"A-1",box:[[130,-150],[150,-130]]}]);
assert.deepEqual(resolve("Cave").choices, ["2","3"]);
assert.equal(resolve("Cave",[],["Guard"]).id, "3");
assert.deepEqual(resolve("Cave: Map 2",[],["Guard"]).points, [0]);
assert.deepEqual(resolve("Sample",[],["Guar"]).points, []);
assert.deepEqual(resolve("Unknown").choices, []);
assert.equal(resolve("Sample",["P-16"]).cells.length, 0);
assert.deepEqual(resolve("Sample",["A-1"],["Guard"]).points, []);
const west = {name:"West Ronfaure", filename:"west_ronfaure.png", bounds:[[-1024,0],[0,1024]], points:[]};
const lake = atlasDestination({204:west}, {zone:west.name,cells:["G-10","H-11"],targets:["Knightwell"]});
assert.equal(lake.landmark.name, "Knightwell");
assert.deepEqual(lake.landmark.position, [-673,475]);
"""
    out = subprocess.run(["node", "-e", script], capture_output=True, encoding="utf-8", timeout=10)
    assert out.returncode == 0, out.stderr


def test_map_event_queues_instead_of_switching_tabs():
    js = (Path(__file__).parents[1] / "jarvis/ui/static/app.js").read_text(encoding="utf-8")
    handler = js.split("map: (ev) => {")[1].split("\n    },", 1)[0]
    assert "openDestination(" not in handler and "showTab(" not in handler
    assert "jarvisAtlas.prepare(" in handler


def module():
    page = {"name": "Sample", "filename": "test.png", "bounds": [[-5, -2], [4, 3]],
            "connections": {"0": {"hover": [[0, 0], [1, 0], [1, 1]], "pulse": [[1, 1]]}},
            "entities": [[["NPC"], "Sample Guard", 2, 55, -1], [["NPC"], "Outside", 7, 0, 3]],
            "mobSpawns": [[["Enemies"], "Crab", 0, 1, 2, 3, 5]]}
    return 'unused();' + json.dumps({"mapdata/json/maps/0.json": {"name": "World Map", "filename": ""},
                                    "mapdata/json/maps/1.json": page, "mapdata/json/maps/2.json": {},
                                    "mapdata/json/maps/3.json": dict(page, filename="../bad.png")})


def test_atlas_data_only():
    maps = parse_maps(module())
    assert set(maps) == {"0", "1"}
    assert maps["1"]["bounds"] == [[-2, -5], [3, 4]]
    assert maps["1"]["points"] == [[["NPC"], "Sample Guard", -1, 2], [["Enemies"], "Crab", 2, 0, 3, 5]]
    assert maps["1"]["connections"]["0"]["pulse"] == [[1, 1]]
    with pytest.raises(ValueError):
        parse_maps("not a map")


def test_atlas_cached_and_restricted(tmp_path):
    seen = []
    def handler(req):
        assert req.headers["User-Agent"] == "JarvisHorizonLocal/0.1"
        seen.append(req.url.path)
        return httpx.Response(200, text=module())
    atlas = Atlas(tmp_path, httpx.Client(transport=httpx.MockTransport(handler)))
    assert atlas.maps()["1"]["name"] == "Sample"
    assert Atlas(tmp_path).maps()["1"]["name"] == "Sample"
    for path in ["../bad.png", "zones/unknown.png", "tiles/1/9/0.jpeg", "//example.com"]:
        with pytest.raises(ValueError):
            atlas.image(path)
    assert seen == ["/w/load.php"]


def test_image_cache_and_crawl_delay(tmp_path):
    from jarvis.ui.atlas import RetryLater
    seen = []

    def handler(req):
        seen.append(req.url.path)
        return httpx.Response(200, content=b"\xff\xd8\xffimage")

    atlas = Atlas(tmp_path, httpx.Client(transport=httpx.MockTransport(handler)))
    assert atlas.image("tiles/1/1/0.jpeg") == atlas.image("tiles/1/1/0.jpeg")
    with pytest.raises(RetryLater):
        atlas.image("tiles/1/0/0.jpeg")
    assert seen == ["/w/extensions/FFXIMap/maps/tiles/1/1/0.jpeg"]


def test_prefetch_world_tiles_once_and_respect_the_crawl_delay(tmp_path):
    from jarvis.ui.atlas import RetryLater
    seen, waits = [], []

    def handler(req):
        seen.append(req.url.path)
        return httpx.Response(200, content=b"\xff\xd8\xffimage")
    atlas = Atlas(tmp_path, httpx.Client(transport=httpx.MockTransport(handler)))
    real = atlas._fetch

    def fetch(url, limit):  # no real 10 s wait in the test: count the waits instead
        atlas._next = 0.0
        return real(url, limit)
    atlas._fetch = fetch
    n = atlas.prefetch_world(max_zoom=2, sleep=waits.append)
    assert n == 1 + 4 + 16 and len(seen) == 21
    assert atlas.prefetch_world(max_zoom=2, sleep=waits.append) == 0   # cached on disk


def test_prefetch_steps_aside_while_the_player_browses(tmp_path):
    def handler(req):
        return httpx.Response(200, content=b"\xff\xd8\xffimage")
    atlas = Atlas(tmp_path, httpx.Client(transport=httpx.MockTransport(handler)))
    atlas.last_view = float("inf")   # the player is on the Atlas right now
    waits = []
    stop_after = iter([False, True])
    n = atlas.prefetch_world(max_zoom=1, sleep=waits.append, stopped=lambda: next(stop_after, True))
    assert n == 0 and waits
