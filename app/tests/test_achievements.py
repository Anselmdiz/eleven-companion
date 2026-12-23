import json
from types import SimpleNamespace

import pytest

from tests.test_ui import make_client
from tests.test_answer import FakeLLM, mk, run, says


def game(gid, earned=False):
    return {"ID": gid, "NumAchievements": 2, "Achievements": {
        "71": {"Title": "A new road", "Description": "Reach level 18 as any job.",
               "Points": 5, "DateEarnedHardcore": "2026-01-01" if earned else None},
        "72": {"Title": "A new home", "Description": "Achieve Rank 5 in any nation.",
               "Points": 10, "DateEarned": "2025-11-02"}}}


@pytest.fixture
def client(tmp_path, monkeypatch):
    cfg = tmp_path / "config.toml"
    cfg.write_text('hotkey="f9"\n')
    c, _ = make_client(cfg)
    from jarvis import achievements as ra
    monkeypatch.setattr(ra, "fetch_game", lambda user, key, gid: game(gid))
    return c


def connect(c, user="Testaroo"):
    r = c.post("/achievements/connect", json={"user": user, "key": "SampleSecret123"})
    assert r.status_code == 200
    return r.json()


def test_secure_opt_in_and_clear(client, tmp_path):
    c = client
    assert not c.get("/achievements").json()["user"]
    assert c.post("/achievements/sync", headers={"X-Jarvis-Token": ""}).status_code == 403
    assert c.post("/achievements/connect", json={"user": "bad&name", "key": "bad"}).status_code == 400
    (tmp_path / "secrets.toml").write_text('psxi_token="kept"\n')
    data = connect(c)
    assert data["user"] == "Testaroo" and not data["new"]
    assert "SampleSecret123" not in json.dumps(data) + c.get("/settings").text
    assert all("SampleSecret123" not in p.read_text() for p in tmp_path.rglob("*")
               if p.is_file() and p.suffix in (".json", ".toml") and p.name != "secrets.toml")
    assert "SampleSecret123" in (tmp_path / "secrets.toml").read_text()
    assert not c.post("/achievements/disconnect").json()["sets"]
    assert "SampleSecret123" not in (tmp_path / "secrets.toml").read_text()
    assert "kept" in (tmp_path / "secrets.toml").read_text()


def test_first_sync_deltas_cache_and_account_switch(client, monkeypatch, tmp_path):
    from jarvis import achievements as ra
    now = [1000]
    monkeypatch.setattr(ra, "now", lambda: now[0])
    data = connect(client)
    assert len(data["sets"]) == 4
    assert data["sets"][0]["points"] == 10
    assert data["sets"][0]["earned"] == 1
    monkeypatch.setattr(ra, "fetch_game", lambda u, k, g: game(g, g == 28275))
    assert not client.post("/achievements/sync").json()["new"]
    now[0] += 300
    data = client.post("/achievements/sync").json()
    assert [a["title"] for a in data["new"]] == ["A new road"]
    assert data["sets"][0]["points"] == 15
    now[0] += 300
    c, _ = make_client(tmp_path / "config.toml")
    assert c.get("/achievements").json()["sets"][0]["earned"] == 2
    assert not c.post("/achievements/sync").json()["new"]
    assert not connect(c, "SampleShell")["new"]


def test_partial_outage_preserves_cache_and_never_echoes_errors(client, monkeypatch):
    from jarvis import achievements as ra
    connect(client)
    def outage(u, k, g):
        if g == 28275:
            raise OSError("sensitive " + k)
        return game(g, True)
    monkeypatch.setattr(ra, "fetch_game", outage)
    monkeypatch.setattr(ra, "now", lambda: 3000000000)
    data = client.post("/achievements/sync").json()
    assert data["error"] and "SampleSecret123" not in json.dumps(data)
    assert data["sets"][0]["earned"] == 1
    assert len(data["new"]) == 3


def test_voice_answers_are_local_and_profile_aware(client):
    connect(client)
    a = mk(FakeLLM(["model fallback"]))
    a.achievements = client.app.state.achievements
    a.achievements.character = lambda: SimpleNamespace(main_level=16, rank="Rank 1")
    reply = " ".join(says(run(a, "What achievements can I unlock at my current level?")))
    assert "A new road" in reply and "16" in reply and "18" in reply
    assert "40" in " ".join(says(run(a, "How many achievement points do I have?")))
    assert "Rank 5" in " ".join(says(run(a, "How do I unlock the achievement A new home?")))


def test_guides_require_an_exact_wiki_match():
    from jarvis.achievements import guide
    snap = SimpleNamespace(quests={"In Defiant Challenge": "", "Other": "A Short Walk"},
                           zones=["West Ronfaure", "Bastok Mines"])
    assert guide("Complete 'In Defiant Challenge' in West Ronfaure.", snap) == {
        "quests": ["In Defiant Challenge"], "zones": ["West Ronfaure"]}
    assert guide("Complete A Short Walk.", snap)["quests"] == ["Other"]
    assert not guide("Travel to West Ronfaures.", snap)["zones"]


def test_preview_is_separate_and_voice_only_accepts_known_ids(client, monkeypatch):
    from jarvis import voices
    data = client.get("/achievements").json()
    assert len(data["previews"]) >= 2 and not data["sets"]
    monkeypatch.setattr(voices, "achievement_wav", lambda text, *args: text.encode())
    r = client.post("/achievements/voice", json={"id": data["previews"][0]["id"]})
    assert r.status_code == 200 and data["previews"][0]["title"] in r.text
    assert client.post("/achievements/voice", json={"id": 71}).status_code == 404
    connect(client)
    assert client.post("/achievements/voice", json={"id": 72}).status_code == 200
    assert client.post("/achievements/guide", json={"id": 71}).json()["quests"] == []


def test_failed_account_change_does_not_replace_working_account(client, monkeypatch):
    from jarvis import achievements as ra
    connect(client)
    monkeypatch.setattr(ra, "fetch_game", lambda *args: {"Error": "expired"})
    assert client.post("/achievements/connect", json={"user": "SampleShell", "key": "NewSecret123"}).status_code == 400
    assert client.get("/achievements").json()["user"] == "Testaroo"


def test_notification_settings_survive_a_window_restart(client, tmp_path):
    assert client.post("/settings", json={"achievement_voice": False, "achievement_banner": True}).is_success
    c, _ = make_client(tmp_path / "config.toml")
    assert not c.get("/achievements").json()["voice"]
    assert c.get("/achievements").json()["banner"]


def test_missing_count_and_no_misleading_filtered_answer(client):
    from jarvis.achievements import answer
    connect(client)
    tracker = client.app.state.achievements
    assert "4 remaining" in answer("How many achievements do I have left?", tracker)
    assert "1 remaining" in answer("How many achievements are left in Zilart?", tracker)
    assert "0 remaining" not in answer("Which achievements am I missing?", tracker)
    assert "A new road" in answer("Which achievements am I missing?", tracker)


def test_rate_limit_stops_followup_calls_and_keeps_secret_private(client, monkeypatch):
    from jarvis import achievements as ra
    calls = []
    def limit(user, key, gid):
        calls.append(gid)
        raise PermissionError(key)
    monkeypatch.setattr(ra, "fetch_game", limit)
    r = client.post("/achievements/connect", json={"user": "Testaroo", "key": "SampleSecret123"})
    assert r.status_code == 400 and "SampleSecret123" not in r.text and calls == [28275]


def test_invalid_snapshot_cannot_erase_progress(client, monkeypatch):
    from jarvis import achievements as ra
    connect(client)
    monkeypatch.setattr(ra, "now", lambda: 3000000000)
    monkeypatch.setattr(ra, "fetch_game", lambda *args: dict(game(args[-1]), NumAchievements=3))
    data = client.post("/achievements/sync").json()
    assert data["error"] and data["sets"][0]["points"] == 10
