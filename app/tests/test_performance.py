"""Windows device choices, cold start and low-contention speech."""
from pathlib import Path
import hashlib
import zipfile

import pytest

from jarvis import performance as perf
from jarvis import accelerator
from jarvis.config import load_config
from jarvis.settings import load_settings, save_settings


@pytest.mark.parametrize("ram,threads,gpu,mb,size", [
    (64, 20, "NVIDIA RTX 4070", 12282, 9),
    (32, 12, "AMD Radeon", 16384, 9),
    (16, 12, "Intel Arc", 8192, 4),
    (16, 8, "AMD Radeon", 6144, 4),
    (8, 4, "Intel UHD", 128, 2),
    (16, 8, "", 0, 2),
    (0, 2, "", 0, 2),
])
def test_first_run_and_existing_choices(tmp_path, monkeypatch, ram, threads, gpu, mb, size):
    h = perf.Hardware(ram, threads, gpu, mb)
    monkeypatch.setattr(perf, "hardware", lambda: h)
    p = tmp_path / "config.toml"
    p.write_bytes((Path(__file__).parents[1] / "config.toml").read_bytes())
    cfg = load_config(p)
    assert cfg.llm_model == load_settings(p)["llm_model"] == f"qwen3.5:{size}b"
    assert cfg.embed_model == "nomic-embed-text"
    assert 1 <= h.game_threads <= max(1, threads // 2)
    save_settings(p, {"llm_model": "my-custom:latest", "gaming_mode": True, "whisper_model": "medium"})
    assert load_config(p).llm_model == "my-custom:latest"
    assert load_config(p).whisper_model == "medium"
    assert load_config(p).ollama_keep_alive == "2m"
    assert save_settings(p, {"llm_model": "auto"})["settings"]["llm_model"] == cfg.llm_model


def test_slow_device_skips_partial_decode_only_in_auto():
    from jarvis.main import partial_every
    class Device:
        device = "vulkan"
        sample_ms = 900
    assert partial_every("auto", Device()) is None
    assert partial_every("on", Device()) is not None
    Device.sample_ms = 120
    assert partial_every("auto", Device()) is not None


def test_gaming_mode_limits_threads_and_preserves_chat_context():
    from jarvis.main import _default_llm
    from jarvis.config import Config
    normal = _default_llm(Config())._payload([])["options"]
    game = _default_llm(Config(gaming_mode=True))._payload([])["options"]
    assert game["num_thread"] >= 1 and "num_thread" not in normal
    assert game["num_ctx"] == normal["num_ctx"]


def test_cuda_cache_rejects_bad_files_and_recovers_without_second_download(tmp_path):
    src = tmp_path / "package.whl"
    with zipfile.ZipFile(src, "w") as z:
        z.writestr("nvidia/test/bin/demo.dll", b"fixture")
        z.writestr("other/unsafe.exe", b"never")
    data = src.read_bytes()
    target = tmp_path / "cache"
    calls = []

    def fetch(url, dest, progress):
        calls.append(url)
        dest.write_bytes(data)

    with pytest.raises(ValueError):
        accelerator.install(target, "example", "0" * 64, ("demo.dll",), fetch, None)
    assert not list(target.rglob("*.dll"))
    digest = hashlib.sha256(data).hexdigest()
    for _ in range(2):
        folder = accelerator.install(target, "example", digest, ("demo.dll",), fetch, None)
        assert (folder / "demo.dll").read_bytes() == b"fixture"
    assert not list(target.rglob("*.exe"))
    assert len(calls) == 2


def test_calibration_once_per_engine_and_no_recording(tmp_path):
    class Transcriber:
        device = "cpu"
        model_name = "small"
        calls = 0

        def transcribe(self, audio):
            assert len(audio) > 16000
            self.calls += 1

    t = Transcriber()
    first = perf.calibrate(t, tmp_path)
    assert first >= 0 and t.calls > 0
    before = t.calls
    assert perf.calibrate(t, tmp_path) == first and t.calls == before
    t.device = "cuda"
    perf.calibrate(t, tmp_path)
    assert t.calls > before


def test_speech_memory_budget_and_game_threads(monkeypatch, tmp_path):
    from jarvis import main, stt_cpp
    from jarvis.config import Config
    h = perf.Hardware(32, 16, "AMD Radeon", 12288)
    monkeypatch.setattr(perf, "hardware", lambda: h)
    monkeypatch.setattr(stt_cpp, "wanted", lambda _: True)
    monkeypatch.setattr(stt_cpp, "ensure_server", lambda _: tmp_path / "server.exe")
    normal = main._default_transcriber(Config(), "auto", "")
    gaming = main._default_transcriber(Config(gaming_mode=True), "auto", "")
    assert normal.model_name == "large-v3-turbo" and gaming.model_name == "small"
    assert gaming._threads < normal._threads
    monkeypatch.setattr(stt_cpp, "wanted", lambda _: False)
    cpu = main._default_transcriber(Config(gaming_mode=True), "cpu", "")
    assert cpu.model_name == "base" and 1 <= cpu.cpu_threads < 4


def test_recommended_model_used_by_cold_start_and_preferences(tmp_path, monkeypatch):
    from jarvis.main import JarvisApp, Deps
    from jarvis.ui.server import create_app, UiHooks, PublishBus
    from fastapi.testclient import TestClient
    from tests.test_ui import TEST_HOSTS
    monkeypatch.setattr(perf, "hardware", lambda: perf.Hardware(32, 12, "Intel Arc", 8192))
    cfg = tmp_path / "config.toml"
    cfg.write_text('llm_model="auto"')
    app = JarvisApp(cfg, Deps(ollama_tags=lambda _: []))
    assert app._missing_models(load_config(cfg)) == ["qwen3.5:4b", "nomic-embed-text"]
    client = TestClient(create_app(UiHooks(), PublishBus(), config_path=cfg, allowed_hosts=TEST_HOSTS))
    data = client.get("/settings").json()
    assert data["settings"]["llm_model"] == data["hardware"]["recommended"] == "qwen3.5:4b"
    assert data["model_shortcuts"]["quality"] == "qwen3.5:9b"


def test_previous_installer_libraries_avoid_new_download(tmp_path, monkeypatch):
    from jarvis import bootstrap
    monkeypatch.setattr(bootstrap, "bundle_dir", lambda: tmp_path)
    for _, _, names in accelerator.PACKAGES:
        for name in names:
            (tmp_path / name).write_bytes(b"already installed")
    monkeypatch.setattr(accelerator, "download", lambda *args: pytest.fail("unexpected download"))
    accelerator.prepare_cuda(tmp_path / "data")
