"""Regression tests for the lightweight public build."""
import hashlib
from pathlib import Path

import pytest

from jarvis import accelerator, bootstrap, main, performance
from jarvis.config import Config, load_config


@pytest.mark.parametrize("ram,mb,size,idle", [
    (8, 128, 2, "2m"), (8, 8192, 2, "2m"), (16, 6144, 4, "5m"),
    (32, 8192, 4, "5m"), (64, 12288, 9, -1), (0, 0, 2, "2m"),
])
def test_clean_install_selects_one_chat_model_and_limits_idle_ram(monkeypatch, tmp_path, ram, mb, size, idle):
    hw = performance.Hardware(ram, 8, "Test GPU", mb)
    monkeypatch.setattr(performance, "hardware", lambda: hw)
    p = tmp_path / "config.toml"
    p.write_bytes((Path(__file__).parents[1] / "config.toml").read_bytes())
    cfg = load_config(p)
    app = main.JarvisApp(p, main.Deps(ollama_tags=lambda _: []))
    assert app._missing_models(cfg) == [f"qwen3.5:{size}b", "nomic-embed-text"]
    assert cfg.ollama_keep_alive == idle
    if ram < 12:
        assert hw.speech_model(True, False) == "base"
    p.write_text('llm_model="custom:tag"\nollama_keep_alive=-1\n')
    assert load_config(p).ollama_keep_alive == -1
    assert load_config(p).llm_model == "custom:tag"


def test_reuse_only_verified_pair_in_order(tmp_path, monkeypatch):
    folder = tmp_path / "Programs/Ollama/lib/ollama/cuda_v12"
    folder.mkdir(parents=True)
    names = ["cublasLt64_12.dll", "cublas64_12.dll"]
    hashes = {name: hashlib.sha256(name.encode()).hexdigest() for name in names}
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.delenv("ProgramFiles", raising=False)
    monkeypatch.setattr(accelerator, "OLLAMA_BLAS", hashes)
    loaded = []
    monkeypatch.setattr(accelerator, "_load_library", lambda p: loaded.append(p))
    monkeypatch.setattr(accelerator, "_handles", [])
    monkeypatch.setattr(bootstrap, "bundle_dir", lambda: None)
    for name in names:
        (folder / name).write_bytes(name.encode())
    (folder / names[1]).write_bytes(b"corrupt")
    assert not accelerator.reuse_ollama()
    assert not loaded
    (folder / names[1]).write_bytes(names[1].encode())
    monkeypatch.setattr(accelerator, "download", lambda *a: pytest.fail("unexpected download"))
    accelerator.prepare_cuda(tmp_path)
    assert loaded == [folder / name for name in names]


def test_cuda_fallback_downloads_only_required_package(tmp_path, monkeypatch):
    monkeypatch.setattr(bootstrap, "bundle_dir", lambda: None)
    monkeypatch.setattr(accelerator, "reuse_ollama", lambda: False)
    calls = []

    def install(root, url, *args):
        calls.append(url)
        return tmp_path

    monkeypatch.setattr(accelerator, "install", install)
    monkeypatch.setattr(accelerator, "_register", lambda folder: None)
    accelerator.prepare_cuda(tmp_path)
    assert calls == [accelerator.PACKAGES[0][0]]
    accelerator.prepare_cuda(tmp_path, compatibility=True)
    assert calls == [p[0] for p in accelerator.PACKAGES]


@pytest.mark.parametrize("failure,expected", [("missing cudnn64_9.dll", "cuda"), ("out of memory", "cpu")])
def test_retry_only_for_missing_cudnn(tmp_path, monkeypatch, failure, expected):
    calls = []
    monkeypatch.setattr(bootstrap, "is_frozen", lambda: True)
    monkeypatch.setattr(accelerator, "prepare_cuda", lambda *a, **k: calls.append(k["compatibility"]))

    class Engine:
        model_name = "small"

        def __init__(self, cfg, device, prompt):
            self.device = device

        def load(self):
            if self.device == "cuda" and not calls:
                raise RuntimeError(failure)

    monkeypatch.setattr(main, "_default_transcriber", Engine)
    monkeypatch.setattr(performance, "calibrate", lambda *a: 110)
    app = main.JarvisApp(tmp_path / "test.toml", main.Deps(transcriber=Engine, cuda_check=lambda t: None))
    result = app._load_transcriber(Config(whisper_device="cuda", data_dir=tmp_path), "")
    assert result.device == expected
    assert calls == ([True] if expected == "cuda" else [])


def test_packaged_workers_yield_without_overriding_user_preferences(monkeypatch):
    import os
    import runpy
    hook = Path(__file__).parents[2] / "packaging" / "worker_defaults.py"
    monkeypatch.delenv("OMP_WAIT_POLICY", raising=False)
    runpy.run_path(str(hook))
    assert os.environ["OMP_WAIT_POLICY"] == "PASSIVE"
    monkeypatch.setenv("OMP_WAIT_POLICY", "ACTIVE")
    runpy.run_path(str(hook))
    assert os.environ["OMP_WAIT_POLICY"] == "ACTIVE"
