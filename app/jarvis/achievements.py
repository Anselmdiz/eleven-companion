"""Read-only RetroAchievements snapshots. No game client or Horizon credentials."""
from __future__ import annotations

import json
import re
import threading
from http.client import HTTPSConnection
from time import time as now
from urllib.parse import urlencode

from jarvis.settings import _atomic_write, achievement_account, save_secrets
from jarvis.texts import say

SETS = {28275: "Final Fantasy XI", 28317: "Rise of the Zilart",
        28359: "Chains of Promathia", 41186: "Treasures of Aht Urhgan"}
PREVIEWS = [
    dict(id=-1, title="First Light", points=5, description="Reach level 10 as any job."),
    dict(id=-2, title="Beyond the Pass", points=25, description="Explore West Ronfaure."),
]
ERROR = "Could not sync. Check your RetroAchievements username, Web API key and connection."


def fetch_game(user, key, gid):
    # The API requires a query-string secret. Avoid request loggers, redirects and proxies.
    conn = HTTPSConnection("retroachievements.org", timeout=5)
    try:
        query = urlencode({"u": user, "y": key, "g": gid})
        conn.request("GET", "/API/API_GetGameInfoAndUserProgress.php?" + query,
                     headers={"User-Agent": "JarvisHorizonLocal/0.1", "Accept": "application/json"})
        response = conn.getresponse()
        if response.status in (401, 403, 429):
            raise PermissionError
        if response.status != 200:
            raise OSError
        raw = response.read(2_000_000)
        if key.encode() in raw:
            raise ValueError
        return json.loads(raw)
    finally:
        conn.close()


def parse_game(gid, data):
    raw = data["Achievements"]
    if (int(data["ID"]) != gid or not isinstance(raw, dict) or not raw
            or int(data["NumAchievements"]) != len(raw)):
        raise ValueError
    items = []
    for aid, entry in raw.items():
        earned = entry.get("DateEarnedHardcore") or entry.get("DateEarned") or ""
        if not all(isinstance(s, str) for s in (entry["Title"], entry["Description"], earned)):
            raise ValueError
        items.append(dict(id=int(aid), title=entry["Title"], description=entry["Description"],
                          points=int(entry["Points"]), date=earned))
    done = [a for a in items if a["date"]]
    return dict(id=gid, name=SETS[gid], items=items, earned=len(done),
                points=sum(a["points"] for a in done), updated=int(now()))


def guide(text, snap):
    def matches(name):
        return len(name) >= 4 and re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", text, re.I)
    return dict(quests=[q for q, alias in snap.quests.items() if matches(q) or matches(alias)],
                zones=[z for z in snap.zones if matches(z)])


def suggest(items, info):
    """Only explicit any-job and any-nation milestones, never infer an unlock."""
    rank = re.search(r"\d+", str(getattr(info, "rank", "")))
    goals = []
    for item in items:
        if item["date"]:
            continue
        for kind, pattern, value in (
            ("level", r"Reach level (\d+) as any job\b", getattr(info, "main_level", 0)),
            ("rank", r"Achieve Rank (\d+) in any nation\b", int(rank[0]) if rank else 0),
        ):
            match = re.match(pattern, item["description"], re.I)
            if match and value and value < int(match[1]):
                goals.append(dict(**item, kind=kind, current=value, target=int(match[1])))
    return sorted(goals, key=lambda a: (a["kind"], a["target"]))[:4]


class Tracker:
    def __init__(self, path, character):
        self.path = path
        self.character = character
        self.cache = path.parent / "data" / "achievements.json"
        self.lock = threading.Lock()
        user, key = achievement_account(path)
        self.last = 0
        self.state = dict(user=user if key else "", sets=[], error="", new=[])
        if user and key:
            try:
                saved = json.loads(self.cache.read_text(encoding="utf-8"))
                if saved["user"] == user and saved["version"] == 1:
                    self.state.update(sets=saved["sets"], error=saved["error"])
            except (OSError, ValueError, KeyError, TypeError):
                pass

    def snapshot(self):
        # Published snapshots are replaced atomically. Never wait for HTTP on a voice turn.
        state = self.state
        info = self.character() if state["sets"] else None
        return dict(state, previews=PREVIEWS, character=getattr(info, "name", ""),
                    suggestions=suggest(flatten(state["sets"]), info))

    def disconnect(self):
        with self.lock:
            save_secrets(self.path, {"ra_user": "", "ra_key": ""})
            self.state = dict(user="", sets=[], error="", new=[])
            self.cache.unlink(missing_ok=True)
            return self.snapshot()

    def sync(self, account=None):
        with self.lock:
            user, key = account or achievement_account(self.path)
            if not user or not key or (not account and now() - self.last < 60):
                return self.snapshot()
            self.last = now()
            previous = {s["id"]: s for s in self.state["sets"]} if self.state["user"] == user else {}
            results, new, failed = [], [], []
            blocked = False
            for gid, name in SETS.items():
                old = previous.get(gid)
                try:
                    if blocked:
                        raise PermissionError
                    result = parse_game(gid, fetch_game(user, key, gid))
                except Exception as exc:
                    # No upstream error, response body or request URL goes to the UI or logs.
                    blocked = isinstance(exc, PermissionError)
                    failed.append(name)
                    if old:
                        results.append(old)
                    continue
                if old:
                    known = {a["id"] for a in old["items"] if a["date"]}
                    new.extend(a for a in result["items"] if a["date"] and a["id"] not in known)
                results.append(result)
            if len(failed) == len(SETS) and account:
                raise ValueError(ERROR)
            if account:
                save_secrets(self.path, {"ra_user": user, "ra_key": key})
            error = ERROR + " Unavailable: " + ", ".join(failed) if failed else ""
            state = dict(user=user, sets=results, error=error)
            self.cache.parent.mkdir(parents=True, exist_ok=True)
            _atomic_write(self.cache, json.dumps(dict(state, version=1)), private=True)
            self.state = dict(state, new=[])
            return dict(self.snapshot(), new=new)


def flatten(sets):
    return [item for group in sets for item in group["items"]]


def is_question(q):
    return bool(re.search(r"\b(?:retro\s*)?achievements?\b", q, re.I))


def answer(q, tracker):
    data = tracker.snapshot() if tracker else {}
    if not data.get("sets"):
        return say("ra_missing")
    query = q.casefold()
    groups = data["sets"]
    for gid, term in zip(SETS, ("base game", "zilart", "promathia", "aht urhgan")):
        if term in query:
            groups = [s for s in groups if s["id"] == gid]
            break
    if not groups:
        return say("ra_missing_set")
    items = flatten(groups)
    named = [a for a in items if re.search(r"(?<!\w)" + re.escape(a["title"].casefold()) + r"(?!\w)", query)]
    prefix = say("ra_stale") + " " if data["error"] else ""
    if named:
        return prefix + say("ra_goal").format(**max(named, key=lambda a: len(a["title"])))
    if re.search(r"\b(next|recommend\w*|can i|current level|should i|my level)\b", query):
        targets = [a for a in data["suggestions"] if any(item["id"] == a["id"] for item in items)
                   and ("level" not in query or a["kind"] == "level")
                   and ("rank" not in query or a["kind"] == "rank")]
        if not targets:
            return prefix + say("ra_no_target")
        goal = targets[0]
        return prefix + say("ra_" + goal["kind"]).format(level=goal["current"]) + " " + say("ra_next").format(**goal)
    if "how do" in query or "how to" in query:
        return prefix + say("ra_unknown")
    if "how many" in query and re.search(r"\b(locked|missing|left|remaining)\b", query):
        return prefix + say("ra_remaining").format(count=sum(not a["date"] for a in items))
    if not re.search(r"how many|points|progress|total", query) and re.search(
            r"\b(locked|missing|left|remaining|unlocked|earned|recent|latest)\b", query):
        done = not re.search(r"\b(locked|missing|left|remaining)\b", query)
        rows = sorted((a for a in items if bool(a["date"]) == done), key=lambda a: a["date"], reverse=True)
        if not rows:
            return prefix + say("ra_unknown")
        return prefix + say("ra_earned" if done else "ra_locked").format(
            titles=", ".join(a["title"] for a in rows[:3]))
    return prefix + say("ra_progress").format(earned=sum(s["earned"] for s in groups),
                                              points=sum(s["points"] for s in groups), total=len(items))
