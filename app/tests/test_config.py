from jarvis.config import load_config
from jarvis.texts import say


def test_load_defaults(tmp_path):
    p = tmp_path / "config.toml"
    p.write_text('[general]\n')
    c = load_config(p)
    assert c.hotkey == "scroll_lock"
    assert c.hard_cap_s == 15
    assert c.data_dir == tmp_path / "data"


def test_load_overrides_and_relative_paths(tmp_path):
    p = tmp_path / "config.toml"
    p.write_text('hotkey = "f9"\ndata_dir = "d"\nlog_dir = "l"\nui_port = 9000\n')
    c = load_config(p)
    assert c.hotkey == "f9" and c.ui_port == 9000
    assert c.data_dir == tmp_path / "d" and c.log_dir == tmp_path / "l"


def test_legacy_language_uses_english():
    assert say("map_ready", "fr") == "Map is ready."


def test_say_unknown_lang_falls_back_en():
    assert say("too_slow", "de") == "I couldn't find that quickly."


def test_ollama_keep_alive_default_and_override(tmp_path):
    from jarvis.config import load_config
    p = tmp_path / "c.toml"
    p.write_text("", encoding="utf-8")
    assert load_config(p).ollama_keep_alive == -1
    p.write_text('ollama_keep_alive = "30m"\n', encoding="utf-8")
    assert load_config(p).ollama_keep_alive == "30m"


def test_ollama_localhost_becomes_ipv4(tmp_path):
    # Windows tries ::1 first and waits ~2 s on every new connection when Ollama listens on IPv4 only
    from jarvis.config import Config, load_config
    assert Config().ollama_url == "http://127.0.0.1:11434"
    p = tmp_path / "config.toml"
    p.write_text('ollama_url = "http://localhost:11434/"\n', encoding="utf-8")
    assert load_config(p).ollama_url == "http://127.0.0.1:11434/"
    p.write_text('ollama_url = "http://192.168.1.5:11434"\n', encoding="utf-8")
    assert load_config(p).ollama_url == "http://192.168.1.5:11434"
