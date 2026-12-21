import pytest

from jarvis.config import load_config
from jarvis.settings import (SettingsError, load_settings, read_psxi_token, save_settings)

CONFIG = """# Jarvis settings
hotkey = "scroll_lock"
# the model comment must survive
llm_model = "qwen3:8b"
whisper_device = "auto"
ui_port = 8765
"""


@pytest.fixture
def cfg(tmp_path):
    p = tmp_path / "config.toml"
    p.write_text(CONFIG, encoding="utf-8")
    return p


def test_settings_roundtrip(cfg):
    s = load_settings(cfg)
    assert s["hotkey"] == "scroll_lock" and s["llm_model"] == "qwen3:8b"
    assert s["language"] == "en"  # default for a key absent from the file
    res = save_settings(cfg, {"hotkey": "f9", "tts_volume": 0.8, "always_on_top": True,
                              "language": "en", "answer_length": "short"})
    assert res["restart_required"] is False
    s2 = load_settings(cfg)
    assert s2["hotkey"] == "f9" and s2["tts_volume"] == 0.8 and s2["always_on_top"] is True
    assert s2["language"] == "en" and s2["answer_length"] == "short"
    text = cfg.read_text(encoding="utf-8")
    assert "# the model comment must survive" in text  # comments preserved
    assert load_config(cfg).hotkey == "f9"  # still readable by the app's loader
    assert not list(cfg.parent.glob("*.tmp"))  # atomic write leaves no temp file


def test_settings_rejects_unknown_key(cfg):
    before = cfg.read_text(encoding="utf-8")
    with pytest.raises(SettingsError):
        save_settings(cfg, {"hotkey": "f9", "rm_rf": True})
    assert cfg.read_text(encoding="utf-8") == before  # nothing half-written


@pytest.mark.parametrize("changes", [
    {"tts_volume": "loud"}, {"language": "de"}, {"always_on_top": "yes"},
    {"whisper_device": "tpu"}, {"hotkey": ""}, {"map_grid_cols": 0},
])
def test_settings_rejects_bad_values(cfg, changes):
    with pytest.raises(SettingsError):
        save_settings(cfg, changes)


def test_whisper_device_requires_restart(cfg):
    assert save_settings(cfg, {"whisper_device": "cpu"})["restart_required"] is True


def test_psxi_token_stored_apart(cfg):
    save_settings(cfg, {"psxi_token": "s3cret-token"})
    assert "s3cret-token" not in cfg.read_text(encoding="utf-8")
    assert read_psxi_token(cfg) == "s3cret-token"
    s = load_settings(cfg)
    assert "psxi_token" not in s and s["psxi_token_set"] is True
    save_settings(cfg, {"psxi_token": ""})  # empty = prices off
    assert read_psxi_token(cfg) == "" and load_settings(cfg)["psxi_token_set"] is False


@pytest.mark.parametrize("value", ["a\nb", "a\x00b", "tab\there", "del\x7f"])
def test_control_chars_rejected(cfg, value):
    with pytest.raises(SettingsError):
        save_settings(cfg, {"psxi_token": value})
    with pytest.raises(SettingsError):
        save_settings(cfg, {"character_name": value})
    assert load_settings(cfg)["psxi_token_set"] is False


def test_strings_roundtrip_quotes_backslashes(cfg):
    tricky = 'a"b\\c\'d é ü 😀 [x] = #y'
    save_settings(cfg, {"psxi_token": tricky, "character_name": tricky})
    assert read_psxi_token(cfg) == tricky
    assert load_settings(cfg)["character_name"] == tricky


def test_corrupt_secrets_file_does_not_break_settings(cfg):
    (cfg.parent / "secrets.toml").write_text('psxi_token = "a\nb"\n', encoding="utf-8")
    assert load_settings(cfg)["psxi_token_set"] is False


def test_concurrent_saves_of_different_keys_both_persist(cfg):
    import threading
    keys = [("hotkey", "f9"), ("character_name", "Juvi"), ("language", "en"),
            ("answer_length", "short"), ("tts_volume", 0.5), ("always_on_top", True)]
    barrier = threading.Barrier(len(keys))

    def work(k, v):
        barrier.wait()
        for _ in range(5):
            save_settings(cfg, {k: v})

    ts = [threading.Thread(target=work, args=kv) for kv in keys]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    s = load_settings(cfg)
    assert all(s[k] == v for k, v in keys)


def test_replace_retried_when_file_is_locked(cfg, monkeypatch):
    import os

    import jarvis.settings as st
    real, fails = os.replace, {"n": 0}

    def flaky(src, dst):
        if fails["n"] < 2:
            fails["n"] += 1
            raise PermissionError("locked by antivirus")
        return real(src, dst)

    monkeypatch.setattr(st.os, "replace", flaky)
    monkeypatch.setattr(st, "REPLACE_WAIT_S", 0.001)
    save_settings(cfg, {"hotkey": "f7"})
    assert fails["n"] == 2 and load_settings(cfg)["hotkey"] == "f7"


def test_replace_gives_up_and_leaves_file_intact(cfg, monkeypatch):
    import jarvis.settings as st

    def locked(src, dst):
        raise PermissionError("locked")

    before = cfg.read_text(encoding="utf-8")
    monkeypatch.setattr(st.os, "replace", locked)
    monkeypatch.setattr(st, "REPLACE_WAIT_S", 0.001)
    with pytest.raises(PermissionError):
        save_settings(cfg, {"hotkey": "f7"})
    assert cfg.read_text(encoding="utf-8") == before
    assert not list(cfg.parent.glob("*.tmp"))
