"""English voice previews are local and never change the selected voice."""
import io
from pathlib import Path
import shutil
import subprocess
import wave

import numpy as np
import pytest

from jarvis import tts, voices
from jarvis.config import load_config
from jarvis.ui.server import UiHooks
from test_ui import cfg, make_client  # noqa: F401


def test_complete_us_catalog_and_speaker_selection(cfg, monkeypatch):
    rendered, changed = [], []
    def synth(self, text, lang, length_scale):
        rendered.append((self.voices[lang], self.speaker_id))
        return np.ones(512, dtype=np.float32), 22050

    monkeypatch.setattr(voices, "download_voice", lambda *args: None)
    monkeypatch.setattr(tts.PiperSynth, "__call__", synth)
    key = "en_US-libritts-high"
    client, _ = make_client(cfg, UiHooks(set_voice=lambda *args: changed.append(args)))
    with client:
        before = cfg.read_bytes()
        catalog = client.get("/settings").json()["voices"]
        assert all(k.startswith("en_US-") for k in catalog)
        piper = {k for k, v in catalog.items() if v["engine"] == "Piper"}
        assert len(piper) == 29
        assert {"en_US-" + n + "-medium" for n in
                ("john", "joe", "amy", "sam", "mike", "norman", "kristin", "kathleen")} <= piper
        assert len(catalog[key]["speakers"]) == 904
        assert catalog[key]["speakers"][0] == "p3922"
        assert len(catalog["en_US-arctic-medium"]["speakers"]) == 18
        for speaker in [0, 903, 0]:
            r = client.post("/voices/preview", json={"voice_en": key, "voice_speaker": speaker})
            assert r.status_code == 200
        assert cfg.read_bytes() == before and not changed
        assert rendered == [(key, 0), (key, 903)]
        for speaker in [903, 11]:
            r = client.post("/settings", json={"voice_en": key, "voice_speaker": speaker})
            assert r.status_code == 200 and not r.json()["restart_required"]
            assert changed[-1] == ("en", key, 1.0, 1.0, speaker)
            assert load_config(cfg).voice_speaker == speaker
        assert client.post("/settings", json={"voice_en": "en_US-ryan-high"}).status_code == 200
        assert load_config(cfg).voice_speaker == 0


@pytest.mark.parametrize("route", ["/voices/preview", "/settings"])
def test_invalid_speaker_rejected_before_download(cfg, monkeypatch, route):
    monkeypatch.setattr(voices, "download_voice", lambda *args: pytest.fail("unexpected download"))
    before = cfg.read_bytes()
    client, _ = make_client(cfg)
    with client:
        for name, sid in [("libritts-high", 904), ("ryan-high", 1), ("arctic-medium", -1),
                          ("arctic-medium", True), ("arctic-medium", "4"), ("kokoro-heart", 1)]:
            r = client.post(route, json={"voice_en": "en_US-" + name, "voice_speaker": sid})
            assert r.status_code == 400
        assert client.post("/settings", json={"voice_speaker": 2}).status_code == 400
        assert cfg.read_bytes() == before


def test_piper_passes_speaker_to_runtime(tmp_path, monkeypatch):
    from types import SimpleNamespace
    ids = []
    def fake_synth(text, cfg):
        ids.append(cfg.speaker_id)
        return []
    piper = tts.PiperSynth(tmp_path, {"en": "en_US-libritts-high"}, speaker_id=903)
    fake = SimpleNamespace(config=SimpleNamespace(sample_rate=22050, length_scale=1.0), synthesize=fake_synth)
    monkeypatch.setattr(piper, "voice", lambda lang: fake)
    piper("Welcome back.", "en")
    assert ids == [903]


def test_kokoro_live_switch_reuses_model_and_keeps_game_text(tmp_path, monkeypatch):
    from types import SimpleNamespace
    calls = []

    def create(text, **opts):
        calls.append((text, opts))
        return np.full(12000, .2, np.float32), 24000

    monkeypatch.setattr(tts, "_kokoro", lambda root: SimpleNamespace(create=create))
    speaker = tts.Speaker("en_US-kokoro-heart", voices_dir=tmp_path)
    monkeypatch.setattr(speaker, "prerender", lambda: None)
    try:
        audio, rate = speaker.synth("WHM at G-10.", "en", 0.8)
        assert rate == 24000 and len(audio) >= 12000
        assert calls[0][0] == "White Mage at G 10."
        assert calls[0][1]["voice"] == "af_heart" and calls[0][1]["lang"] == "en-us"
        assert calls[0][1]["speed"] == 1.25
        speaker.set_voices("en_GB-kokoro-george")
        speaker.synth("Welcome back.", "en", 1.0)
        assert calls[1][1]["voice"] == "bm_george" and calls[1][1]["lang"] == "en-gb"
    finally:
        speaker.close()


def test_kokoro_voices_share_one_download(tmp_path, monkeypatch):
    from contextlib import contextmanager
    urls = []

    @contextmanager
    def stream(method, url, **kw):
        urls.append(url)
        class Response:
            def raise_for_status(self): pass
            def iter_bytes(self, size): yield b"test"
        yield Response()

    monkeypatch.setattr(voices.httpx, "stream", stream)
    monkeypatch.setattr(voices, "KOKORO_FILES", {"kokoro-v1.0.onnx": 4, "voices-v1.0.bin": 4})
    voices.download_voice("en_US-kokoro-heart", tmp_path)
    voices.download_voice("en_GB-kokoro-george", tmp_path)
    assert len(urls) == 2 and all("model-files-v1.0/" in u for u in urls)
    assert voices.installed("en_US-kokoro-michael", tmp_path)
    (tmp_path / "kokoro" / "voices-v1.0.bin").write_bytes(b"bad")
    assert not voices.installed("en_GB-kokoro-emma", tmp_path)


def test_kokoro_preview_and_selection(cfg, monkeypatch):
    events = []
    monkeypatch.setattr(voices, "download_voice", lambda name, path: None)
    monkeypatch.setattr(tts, "_kokoro", lambda root: type("Engine", (), {
        "create": lambda self, text, **kw: (np.ones(1000, dtype=np.float32), 24000)})())
    client, _ = make_client(cfg, UiHooks(set_voice=lambda *args: events.append(args)))
    key = "en_US-kokoro-heart"
    with client:
        assert client.get("/settings").json()["voices"][key]["engine"] == "Kokoro"
        r = client.post("/voices/preview", json={"voice_en": key})
        with wave.open(io.BytesIO(r.content)) as w:
            assert w.getframerate() == 24000
        assert not events
        assert client.post("/settings", json={"voice_en": key}).status_code == 200
        assert events[0][1] == key == load_config(cfg).voice_en


def test_compare_and_apply(cfg, monkeypatch):
    rendered, changes = [], []
    def synth(self, text, lang, length_scale):
        rendered.append((self.voices[lang], text, length_scale))
        return np.full(800, 0.25, dtype=np.float32), 22050

    monkeypatch.setattr(voices, "download_voice", lambda name, path: None)
    monkeypatch.setattr(tts.PiperSynth, "__call__", synth)
    name = "en_US-ryan-high"
    client, _ = make_client(cfg, UiHooks(set_voice=lambda *args: changes.append(args)))
    with client:
        before = cfg.read_bytes()
        choices = client.get("/settings").json()["voices"]
        assert name in choices and all(k.startswith("en_") for k in choices)
        for key in ("en_GB-alan-medium", name, name):
            res = client.post("/voices/preview", json={"voice_en": key})
            assert res.status_code == 200 and res.headers["content-type"] == "audio/wav"
            with wave.open(io.BytesIO(res.content)) as w:
                assert w.getframerate() == 22050 and w.getnframes() == 800
        assert cfg.read_bytes() == before and not changes
        assert [x[0] for x in rendered] == ["en_GB-alan-medium", name]
        assert rendered[0][1] == rendered[1][1]
        assert client.post("/settings", json={"voice_en": name}).status_code == 200
        assert changes == [("en", name, 1.0, 1.0, 0)]
        assert load_config(cfg).voice_en == name
        client.post("/settings", json={"tts_length_scale": 0.9})
        client.post("/voices/preview", json={"voice_en": name})
        assert rendered[-1][2] == 0.9


@pytest.mark.parametrize("route", ["/voices/preview", "/settings"])
def test_failed_voice_never_overwrites_current_choice(cfg, monkeypatch, route):
    calls = []
    def fail(name, path):
        calls.append(name)
        raise OSError("offline")
    monkeypatch.setattr(voices, "download_voice", fail)
    client, _ = make_client(cfg)
    before = cfg.read_bytes()
    with client:
        for bad in ("../file", "fr_FR-siwis-medium", "en_US-arbitrary-high", 1):
            assert client.post(route, json={"voice_en": bad}).status_code == 400
        assert not calls
        assert client.post(route, json={"voice_en": "en_GB-cori-high"}).status_code == 503
        assert cfg.read_bytes() == before and calls == ["en_GB-cori-high"]


def test_preview_needs_token(cfg):
    client, _ = make_client(cfg, token=False)
    with client:
        assert client.post("/voices/preview", json={"voice_en": "en_GB-alan-medium"}).status_code == 403


@pytest.mark.skipif(not shutil.which("node"), reason="Node unavailable")
def test_voice_buttons_preview_stop_then_save():
    js = (Path(__file__).parents[1] / "jarvis/ui/static/app.js").read_text(encoding="utf-8")
    picker = js[js.index("  let voices ="):js.index("  async function loadSettings()")]
    script = """
const assert = require("node:assert/strict");
const nodes = {}, calls = [], TOKEN = "test";
const settings = {voice_en:"Alan", tts_volume:1};
const el = () => ({children:[], dataset:{}, append(){}, setAttribute(){},
                   replaceChildren(...items){this.children=items}});
const $ = id => nodes[id] ??= el();
const save = async obj => {calls.push(obj); Object.assign(settings,obj)};
let playing = false;
class Audio {constructor(src){this.src=src} play(){playing=true} pause(){playing=false}}
const fetch = async (path, opts) => {
  assert.equal(path,"/voices/preview");
  assert.equal(opts.headers["X-Jarvis-Token"],TOKEN);
  assert.equal(JSON.parse(opts.body).voice_en,"Ryan");
  assert.equal(JSON.parse(opts.body).voice_speaker,1);
  return {ok:true, blob:async()=>new Blob(["wav"])};
};
""" + picker + """
(async()=>{
  loadVoices({Ryan:{name:"Ryan",engine:"Piper",quality:"High",installed:false,speakers:["one","two"]},
    Heart:{name:"Heart",engine:"Kokoro",installed:true}}, "Alan");
  assert.equal($("voice-model").children.length,1);
  $("engine-kokoro").onclick();
  assert.equal($("voice-list").children.length,1);
  assert.equal($("voice-list").children[0].dataset.voice,"Heart");
  assert.ok($("voice-current").textContent.includes("Alan"));
  $("engine-piper").onclick();
  const use = $("voice-apply"), play = $("voice-preview");
  assert.equal($("voice-speaker").children.length,2);
  $("speaker-next").onclick();
  assert.ok(use.disabled);
  await play.onclick();
  assert.ok(playing && !use.disabled);
  assert.equal(calls.length,0);
  await play.onclick();
  assert.ok(!playing);
  await use.onclick();
  assert.deepEqual(calls,[{voice_en:"Ryan",voice_speaker:1}]);
  assert.ok(use.disabled);
  assert.ok($("voice-current").textContent.includes("Ryan"));
  assert.ok($("voice-current").textContent.includes("#1"));
  $("speaker-prev").onclick();
  assert.ok(!use.disabled);
  $("engine-kokoro").onclick();
  assert.ok($("speaker-controls").hidden);
  $("engine-piper").onclick();
  assert.equal($("voice-speaker").value,"1");
})().catch(err=>{console.error(err); process.exitCode=1});
"""
    subprocess.run(["node", "-"], input=script.encode("utf-8"), check=True, timeout=10)
