import subprocess

from diag import diagnose as d


def test_english_audio_samples_are_bundled():
    expected = {stem for stem, lang, _ in d.BENCH_QUESTIONS if lang == "en"}
    assert len(expected) == len(d.BENCH_QUESTIONS)
    assert {p.stem for p in d.SAMPLES_DIR.glob("*.wav")} == expected


def test_report_redacts_username():
    text = r"C:\Users\Juvig\AppData\x /Users/juvig/app /home/juvig/x mail bob@ex.com"
    out = d.redact(text, username="juvig", home="/Users/juvig")
    assert "juvig" not in out.lower()
    assert "<user>" in out and "bob@ex.com" not in out


def test_run_report_is_redacted_and_ends_in_english(monkeypatch):
    user = d.current_username()
    monkeypatch.setattr(d, "CHECKS_QUICK", [lambda ctx: d.CheckResult("OK", "x", f"/Users/{user}/foo")])
    lines = []
    rep = d.run(quick=True, out=lines.append)
    assert "Audio checklist" in rep
    assert f"/Users/{user}/" not in rep or user == ""
    assert lines  # live output


def test_missing_nvidia_smi_is_warn_not_crash():
    def runner(*a, **k):
        raise FileNotFoundError("nvidia-smi")
    r = d.check_gpu(platform="win32", runner=runner)
    assert r.status == "WARN"


def test_gpu_na_off_windows():
    assert d.check_gpu(platform="darwin").status == "OK"


def test_bench_compares_targets():
    r = d.compare_target("wiki", 2.5)
    assert r.status == "WARN"
    assert "wiki first-audio 2.5s > 2.0s" in f"{r.title} {r.details}"
    assert d.compare_target("wiki", 1.2).status == "OK"


def test_crashing_check_becomes_fail(monkeypatch):
    def boom(ctx):
        raise RuntimeError("kaboom")
    monkeypatch.setattr(d, "CHECKS_QUICK", [boom])
    rep = d.run(quick=True, out=lambda s: None)
    assert "FAIL" in rep and "kaboom" in rep


def test_hotkey_missing_on_this_os_is_warn():
    r = d.check_hotkey_available("definitely_not_a_key")
    assert r.status == "WARN" and "f13" in r.details


def test_ducking_na_off_windows():
    assert d.check_ducking(platform="darwin").status == "OK"
    assert d.check_ducking(platform="win32", reader=lambda: 1).status == "WARN"
    assert d.check_ducking(platform="win32", reader=lambda: 3).status == "OK"


def test_bt_narrowband_warn():
    assert d.check_mic_samplerate(8000, bluetooth=True).status == "WARN"
    assert d.check_mic_samplerate(16000, bluetooth=True).status == "OK"


def test_redacts_windows_style_home():
    out = d.redact(r"C:\Users\Bob\AppData\Local\x and c:/users/bob/y", username="Bob", home=r"C:\Users\Bob")
    assert "bob" not in out.lower() and "<user>" in out


def test_gap_includes_trailing_silence():
    stamps = [10.0 + i * 0.01 for i in range(10)]  # stream stops delivering at 10.09
    gap, problem = d.switch_gap_ms(stamps, 10.0, 14.5, stream_active=True)
    assert gap > 4000


def test_stream_died_is_warn():
    gap, problem = d.switch_gap_ms([10.0, 10.01], 10.0, 14.5, stream_active=False)
    assert problem and "died" in problem


def test_bluetooth_marking():
    devs = d.mark_bluetooth([{"name": "Headset Earphone (Realtek Audio)"},
                             {"name": "Headphones (WH-1000XM4 Stereo)"},
                             {"name": "Headset (WH-1000XM4 Hands-Free AG Audio)"}])
    assert [x["bluetooth"] for x in devs] == [False, True, True]


def _graph_ctx(tmp_path, report=None):
    data = tmp_path / "data"
    (data / "wiki").mkdir(parents=True)
    (data / "wiki" / "A_1.json").write_text("{}", encoding="utf-8")
    if report is not None:
        import json
        base = {"pages": 10, "failed": [], "cargo_pages": [], "empty_typed_pages": [],
                "unknown_templates": [], "entities": {"item": 5, "zone": 2},
                "edges": {"exit_to": 3}, "unmatched_maps": [], "seconds": 1.5, "error": None}
        (data / "graph_report.json").write_text(json.dumps({**base, **report}), encoding="utf-8")
    return d.Ctx(app_dir=tmp_path)


def test_check_graph_ok_with_cargo_as_information(tmp_path):
    r = d.check_graph(_graph_ctx(tmp_path, {"cargo_pages": ["X"]}))
    assert r.status == "OK" and "7 entities" in r.details and "3 links" in r.details
    assert "1 Cargo" in r.details


def test_check_graph_warns_on_failed_pages_and_missing_report(tmp_path):
    r = d.check_graph(_graph_ctx(tmp_path, {"failed": ["Bad Page"]}))
    assert r.status == "WARN" and "Bad Page" in r.details
    r2 = d.check_graph(_graph_ctx(tmp_path / "other"))
    assert r2.status == "WARN"


def test_check_graph_fails_on_build_error(tmp_path):
    ctx = _graph_ctx(tmp_path, {"error": "RuntimeError: disk full",
                                "failed_at": "2026-12-21T10:00:00+00:00"})
    (tmp_path / "data" / "graph.db").write_bytes(b"x")
    r = d.check_graph(ctx)
    assert r.status == "FAIL" and "disk full" in r.details and "previous graph" in r.details


def test_check_graph_is_in_both_check_lists():
    assert d.check_graph in d.CHECKS_QUICK and d.check_graph in d.CHECKS_FULL


def test_check_graph_counts_pages_without_links_as_information(tmp_path):
    r = d.check_graph(_graph_ctx(tmp_path, {"empty_typed_pages": ["Fire Crystal", "Ageist"]}))
    assert r.status == "OK" and "2 pages without links" in r.details


def test_check_graph_error_without_any_graph_says_so(tmp_path):
    ctx = _graph_ctx(tmp_path, {"error": "RuntimeError: x", "failed_at": "t"})
    r = d.check_graph(ctx)
    assert r.status == "FAIL" and "no graph yet" in r.details


def test_run_uses_the_running_config_folder(tmp_path, monkeypatch):
    seen = {}

    def probe(ctx):
        seen["dir"] = ctx.app_dir
        return d.CheckResult("OK", "probe")
    monkeypatch.setattr(d, "CHECKS_QUICK", [probe])
    d.run(quick=True, out=lambda s: None, app_dir=tmp_path)
    assert seen["dir"] == tmp_path
