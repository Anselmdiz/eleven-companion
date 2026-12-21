"""whisper.cpp (Vulkan) for GPUs without CUDA: picked, fetched, started, spoken to."""
import io
import json
import wave
import zipfile

import httpx
import numpy as np
import pytest

from jarvis import stt_cpp


def test_wanted_only_on_windows_without_cuda_with_vulkan():
    assert stt_cpp.wanted("auto", platform="win32", cuda=False, vulkan=True)
    assert not stt_cpp.wanted("auto", platform="win32", cuda=True, vulkan=True)
    assert not stt_cpp.wanted("auto", platform="win32", cuda=False, vulkan=False)
    assert not stt_cpp.wanted("auto", platform="darwin", cuda=False, vulkan=True)
    assert not stt_cpp.wanted("cpu", platform="win32", cuda=False, vulkan=True)
    assert stt_cpp.wanted("vulkan", platform="win32", cuda=True, vulkan=True)


def test_model_files_are_the_quantized_ggml_ones():
    assert stt_cpp.ggml_file("large-v3-turbo") == "ggml-large-v3-turbo-q5_0.bin"
    assert stt_cpp.ggml_file("small") == "ggml-small-q5_1.bin"
    assert stt_cpp.ggml_url("small").startswith("https://huggingface.co/ggerganov/whisper.cpp/")


def test_find_server_in_data_dir(tmp_path):
    assert stt_cpp.find_server(tmp_path) is None
    exe = tmp_path / "whisper-vulkan" / "whisper-server.exe"
    exe.parent.mkdir()
    exe.write_bytes(b"x")
    assert stt_cpp.find_server(tmp_path) == exe


def test_fetch_binaries_from_the_git_branch(tmp_path):
    calls = []
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("whisper-vulkan/whisper-server.exe", b"exe")
        z.writestr("whisper-vulkan/ggml-vulkan.dll", b"dll")

    def run(cmd, **kw):
        calls.append(cmd)
        if "archive" in cmd:
            out = cmd[cmd.index("-o") + 1]
            open(out, "wb").write(buf.getvalue())

        class R:
            returncode = 0
            stderr = b""
        return R()
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    exe = stt_cpp.fetch_binaries(repo, tmp_path / "data", run=run)
    assert exe == tmp_path / "data" / "whisper-vulkan" / "whisper-server.exe" and exe.read_bytes() == b"exe"
    assert any("fetch" in c for c in calls)
    assert stt_cpp.fetch_binaries(tmp_path / "no-git", tmp_path / "d2", run=run) is None


def test_wav_is_16k_mono_int16():
    data = stt_cpp.wav_bytes(np.zeros(1600, dtype=np.float32))
    with wave.open(io.BytesIO(data)) as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()) == (16000, 1, 2, 1600)


class FakeProc:
    def __init__(self):
        self.killed = False

    def poll(self):
        return None

    def terminate(self):
        self.killed = True

    def wait(self, timeout=None):
        return 0

    kill = terminate


def _server(responses, seen):
    def handler(req: httpx.Request):
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        body = req.content.decode("latin-1")
        seen.append(body)
        return httpx.Response(200, json=responses.pop(0))
    return httpx.Client(transport=httpx.MockTransport(handler))


def _t(tmp_path, responses, seen, **kw):
    models = tmp_path / "models"
    models.mkdir(exist_ok=True)
    (models / stt_cpp.ggml_file("large-v3-turbo")).write_bytes(b"m")
    procs = []

    def popen(cmd, **k):
        procs.append(cmd)
        return FakeProc()
    t = stt_cpp.WhisperCppTranscriber("auto", tmp_path / "whisper-server.exe", models,
                                      initial_prompt="Moat Carp", popen=popen,
                                      http=_server(responses, seen), port=8199, **kw)
    t.load()
    return t, procs


def test_english_transcription_sends_the_prompt(tmp_path):
    seen = []
    t, procs = _t(tmp_path, [{"text": " ou pecher la Moat Carp ", "language": "french",
                              "language_probabilities": {"fr": 0.8, "en": 0.15}}], seen)
    assert t.device == "vulkan" and t.model_name == "large-v3-turbo"
    assert "--host" in procs[0] and "127.0.0.1" in procs[0]
    tr = t.transcribe(np.zeros(16000, dtype=np.float32))
    assert (tr.text, tr.lang) == ("ou pecher la Moat Carp", "en")
    assert "Moat Carp" in seen[0] and "verbose_json" in seen[0]
    t.close()


def test_language_metadata_does_not_trigger_a_second_pass(tmp_path):
    seen = []
    t, _ = _t(tmp_path, [{"text": "hallo", "language": "german",
                          "language_probabilities": {"de": 0.5, "en": 0.3, "fr": 0.1}},
                         {"text": "hello"}], seen)
    tr = t.transcribe(np.zeros(16000, dtype=np.float32))
    assert (tr.text, tr.lang) == ("hallo", "en") and len(seen) == 1
    assert 'name="language"\r\n\r\nen' in seen[0]


def test_forced_language_and_cancel(tmp_path):
    import threading
    seen = []
    t, _ = _t(tmp_path, [{"text": "salut"}], seen)
    assert t.transcribe(np.zeros(16000, dtype=np.float32), language="fr").text == "salut"
    assert 'name="language"\r\n\r\nen' in seen[0]
    ev = threading.Event()
    ev.set()
    assert t.transcribe(np.zeros(16000, dtype=np.float32), cancel=ev).text == ""
    assert t.transcribe(np.zeros(0, dtype=np.float32)).text == ""


def test_missing_model_is_downloaded_once(tmp_path):
    got = []

    def download(url, dest, progress=None):
        got.append(url)
        dest.write_bytes(b"m")
    t = stt_cpp.WhisperCppTranscriber("small", tmp_path / "s.exe", tmp_path / "models",
                                      popen=lambda cmd, **k: FakeProc(),
                                      http=_server([], []), port=8199, download=download)
    t.load()
    t.load()
    assert got == [stt_cpp.ggml_url("small")]


def test_server_that_dies_fails_the_load(tmp_path):
    class Dead(FakeProc):
        def poll(self):
            return 1
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / stt_cpp.ggml_file("small")).write_bytes(b"m")
    t = stt_cpp.WhisperCppTranscriber("small", tmp_path / "s.exe", tmp_path / "models",
                                      popen=lambda cmd, **k: Dead(),
                                      http=httpx.Client(transport=httpx.MockTransport(
                                          lambda r: httpx.Response(503))), port=8199)
    with pytest.raises(RuntimeError):
        t.load()


# ---- wiring in main --------------------------------------------------------------------
def test_default_transcriber_picks_whisper_cpp_when_wanted(tmp_path, monkeypatch):
    from jarvis import main as jm
    from jarvis.config import Config
    from jarvis.stt import Transcriber
    cfg = Config(data_dir=tmp_path)
    monkeypatch.setattr("jarvis.stt.resolve_device", lambda device: ("cpu", "int8"))
    monkeypatch.setattr(stt_cpp, "wanted", lambda setting: True)
    monkeypatch.setattr(stt_cpp, "ensure_server", lambda d: tmp_path / "w.exe")
    t = jm._default_transcriber(cfg, "auto", "p")
    assert isinstance(t, stt_cpp.WhisperCppTranscriber) and t.device == "vulkan"
    monkeypatch.setattr(stt_cpp, "ensure_server", lambda d: None)  # no binaries: faster-whisper
    t = jm._default_transcriber(cfg, "auto", "p")
    assert type(t) is Transcriber and t.device == "cpu"
    monkeypatch.setattr(stt_cpp, "wanted", lambda setting: False)
    assert type(jm._default_transcriber(cfg, "cpu", "p")) is Transcriber


def test_vulkan_failure_falls_back_to_cpu(tmp_path):
    from test_main import FakeTranscriber, make_deps, start_app
    deps = make_deps(tmp_path)
    made = []

    def mk(cfg, device, prompt):
        t = FakeTranscriber("vulkan" if device == "auto" else device, fail_load=device == "auto")
        made.append(t)
        return t
    deps.transcriber = mk
    app, _ = start_app(tmp_path, deps)
    try:
        assert [t.device for t in made] == ["vulkan", "cpu"]
        assert app.transcriber.device == "cpu"
    finally:
        app.shutdown()


def test_live_transcript_counts_vulkan_as_gpu():
    from jarvis import main as jm

    class T:
        device = "vulkan"
    assert jm.partial_every("auto", T()) == jm.PARTIAL_EVERY_GPU_S


def test_vulkan_is_a_setting_choice():
    from jarvis.settings import SCHEMA
    assert "vulkan" in SCHEMA["whisper_device"].choices
