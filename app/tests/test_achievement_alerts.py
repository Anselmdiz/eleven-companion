from types import SimpleNamespace

import numpy as np
import pytest

from jarvis import achievements as ra
from tests.test_achievements import client, connect, game


def test_pending_uses_all_jobs_without_granting_missing_credit(client, monkeypatch):
    def fetch(u, k, gid):
        data = game(gid, gid != 28275)
        row = data["Achievements"].pop("71")
        data["Achievements"][str(390771 + gid - 28275)] = dict(
            row, Title="It's Party Time", Description="Reach level 10 as any job. Try a party.")
        return data
    monkeypatch.setattr(ra, "fetch_game", fetch)
    tracker = client.app.state.achievements
    tracker.character = lambda: SimpleNamespace(name="Testaroo", main_level=4, jobs={"WAR": 11, "WHM": 4})
    data = connect(client)
    assert [a["id"] for a in data["pending"]] == [390771]
    assert data["pending"][0]["current"] == 11
    assert data["sets"][0]["earned"] == 1 and not data["new"]
    assert not data["suggestions"]
    assert "Lower Jeuno" in ra.answer("Why is my achievement It's Party Time missing?", tracker)
    tracker.character = lambda: None
    assert not tracker.snapshot()["pending"]


def test_rank_and_ambiguous_requirements():
    items = [dict(id=i, date="", description=s) for i, s in enumerate([
        "Achieve Rank 5 in any nation and obtain the Airship pass.",
        "Reach level 10 as any job and defeat a dragon.",
        "Reach level 10 as any job in hardcore mode.", "Achieve Rank 5 in Bastok."])]
    info = SimpleNamespace(main_level=14, rank="Rank 5")
    assert [a["id"] for a in ra.milestones(items, info)[1]] == [0]


def test_rarity_uses_player_counts_instead_of_points():
    for count, expected in [(40, "common"), (10, "rare"), (3, "legendary")]:
        data = game(28275)
        data["NumDistinctPlayers"] = 100
        data["Achievements"]["71"]["NumAwarded"] = count
        item = ra.parse_game(28275, data)["items"][0]
        assert item["tier"] == expected
        assert item["percent"] == count
    assert ra.parse_game(28275, game(28275))["items"][0]["percent"] is None


def test_recent_uses_known_pairs_only_and_does_not_duplicate_full_sync(client, monkeypatch):
    connect(client)
    tracker = client.app.state.achievements
    rows = [dict(GameID=g, AchievementID=71, Date="2026-01-01 10:11:12")
            for g in [1, 28275, 28275]]
    monkeypatch.setattr(ra, "fetch_recent", lambda u, k: rows)
    first = tracker.recent()
    assert [a["title"] for a in first["new"]] == ["A new road"]
    assert first["sets"][0]["points"] == 15
    assert first["sets"][1]["points"] == 10
    assert not tracker.recent()["new"]
    tracker.last = 0
    monkeypatch.setattr(ra, "fetch_game", lambda u, k, g: game(g, g == 28275))
    assert not tracker.sync()["new"]
    client.post("/achievements/disconnect")
    assert not tracker.recent()["new"]


def test_native_preview_is_token_protected_and_restricted_to_examples(client):
    alerts = []
    client.app.state.alerts = lambda items, preview=False: alerts.append((items, preview))
    prefs = {"achievement_corner": "top-left", "achievement_overlay": True, "achievement_chime": False}
    assert client.post("/settings", json=prefs).is_success
    assert client.post("/settings", json={"achievement_corner": "center"}).status_code == 400
    assert client.get("/achievements").json()["corner"] == "top-left"
    post = "/achievements/preview"
    assert client.post(post, json={"id": -1}, headers={"X-Jarvis-Token": ""}).status_code == 403
    assert client.post(post, json={"id": 12}).status_code == 404
    assert client.post(post, json={"id": -3, "title": "fake"}).is_success
    assert alerts == [([ra.PREVIEWS[2]], True)]


def test_chimes_and_motion():
    from jarvis.achievement_alerts import chime
    from jarvis.ui.unlock_overlay import origin, motion
    assert origin("top-left", (20, 50, 1020, 850), 460, 110) == (40, 70)
    assert origin("bottom-right", (20, 50, 1020, 850), 460, 110) == (540, 720)
    assert motion(0)[0] == motion(5.6)[0] == 0
    assert motion(2)[0] == 1
    clips = [chime(tier) for tier in ("common", "rare", "legendary")]
    assert len({len(clip) for clip in clips}) == 3
    for clip in clips:
        assert clip.dtype == np.float32
        assert 0.05 < abs(clip).max() < 0.85
        assert abs(clip[0]) < 0.001 and abs(clip[-1]) < 0.001


def test_monitor_without_browser_obeys_stop_and_rate_limits(client, monkeypatch):
    from jarvis.achievement_alerts import monitor
    connect(client)
    tracker = client.app.state.achievements
    monkeypatch.setattr(ra, "fetch_recent", lambda *_: (_ for _ in ()).throw(PermissionError()))
    waits = []
    def wait(delay):
        waits.append(delay)
        return len(waits) == 2
    monitor(tracker, wait, lambda data: None)
    assert waits == [30, 300]


def test_audio_finishes_before_next_alert(monkeypatch):
    import threading
    import time
    from jarvis import achievement_alerts as alerts
    from jarvis.ui import unlock_overlay
    done = threading.Event()
    def fake_audio(*args):
        time.sleep(0.06)
        done.set()
    monkeypatch.setattr(alerts, "play", fake_audio)
    monkeypatch.setattr(unlock_overlay, "show", lambda *args: None)
    monkeypatch.setattr(alerts.sys, "platform", "win32")
    prefs = dict(achievement_overlay=True, achievement_corner="bottom-right")
    worker = alerts.Alerts(None, lambda: prefs, None, None, lambda: False, threading.Event())
    worker._show(0, ra.PREVIEWS[0], True)
    assert done.is_set()


def test_monitor_full_check_and_recent_delivery_without_a_page(client, monkeypatch):
    from jarvis.achievement_alerts import monitor
    connect(client)
    tracker = client.app.state.achievements
    tracker.last = 0
    monkeypatch.setattr(ra, "fetch_recent", lambda *_: [dict(
        GameID=28275, AchievementID=71, Date="2026-01-02 00:00:00")])
    results = []
    monitor(tracker, lambda delay: len(results) >= 2, lambda data: results.append(data["new"]))
    assert results[0] == [] and [a["id"] for a in results[1]] == [71]


def test_stale_full_report_does_not_repeat_recent_notification(client, monkeypatch):
    connect(client)
    tracker = client.app.state.achievements
    monkeypatch.setattr(ra, "fetch_recent", lambda *_: [dict(
        GameID=28275, AchievementID=71, Date="2026-01-02 00:00:00")])
    assert tracker.recent()["new"]
    tracker.last = 0
    tracker.sync()
    assert not tracker.recent()["new"]
