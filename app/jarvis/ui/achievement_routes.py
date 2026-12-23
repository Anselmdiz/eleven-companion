"""Local, token-protected writes and read-only views of achievement progress."""
import re

from fastapi import Body, HTTPException
from fastapi.responses import Response

from jarvis import achievements as ra, voices
from jarvis.texts import say


def register_achievements(app, path, character, cards, settings, root, refresh_secrets):
    tracker = ra.Tracker(path, character)
    app.state.achievements = tracker
    app.state.alerts = None

    def deliver(data):
        alerts = app.state.alerts
        if alerts:
            alerts(data["new"])
        return dict(data, desktop=bool(alerts))

    @app.get("/achievements")
    def progress():
        prefs = settings()
        return dict(tracker.snapshot(), desktop=bool(app.state.alerts),
                    voice=prefs["achievement_voice"], banner=prefs["achievement_banner"],
                    overlay=prefs["achievement_overlay"], corner=prefs["achievement_corner"],
                    chime=prefs["achievement_chime"])

    @app.post("/achievements/preview")
    def preview(body: dict = Body(...)):
        item = next((p for p in ra.PREVIEWS if p["id"] == body.get("id")), None)
        if item is None:
            raise HTTPException(404, "Unknown preview.")
        if app.state.alerts:
            app.state.alerts([item], preview=True)
        return {"desktop": bool(app.state.alerts)}

    @app.post("/achievements/connect")
    def connect(body: dict = Body(...)):
        user, key = body.get("user"), body.get("key")
        if not (isinstance(user, str) and re.fullmatch(r"[a-zA-Z0-9_.-]{1,64}", user)
                and isinstance(key, str) and re.fullmatch(r"[!-~]{8,256}", key)):
            raise HTTPException(400, "Enter a RetroAchievements username and Web API key.")
        try:
            previous = tracker.state["user"]
            result = tracker.sync((user, key))
        except ValueError:
            raise HTTPException(400, ra.ERROR) from None
        refresh_secrets()
        if app.state.alerts and previous != user:
            app.state.alerts.cancel()
        return deliver(result)

    @app.post("/achievements/disconnect")
    def disconnect():
        result = tracker.disconnect()
        if app.state.alerts:
            app.state.alerts.cancel()
        refresh_secrets()
        return result

    @app.post("/achievements/sync")
    def sync():
        return deliver(tracker.sync())

    def lookup(body):
        items = ra.flatten(tracker.state["sets"]) + ra.PREVIEWS
        for item in items:
            if item["id"] == body.get("id"):
                return item
        raise HTTPException(404, "Achievement unavailable.")

    @app.post("/achievements/guide")
    def guide(body: dict = Body(...)):
        item = lookup(body)
        if not cards or "description" not in item:
            return dict(quests=[], zones=[])
        return ra.guide(item["description"], cards.snap())

    @app.post("/achievements/voice")
    def voice(body: dict = Body(...)):
        item = lookup(body)
        text = say("ra_unlocked").format(**item)
        try:
            audio = voices.achievement_wav(text, root / "voices", settings())
        except Exception:
            raise HTTPException(503, "Voice unavailable. Check your voice in Settings.") from None
        return Response(audio, media_type="audio/wav", headers={"Cache-Control": "no-store"})
