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
    dict(id=-1, title="First Light", points=5, tier="common", percent=68.2),
    dict(id=-2, title="Beyond the Pass", points=25, tier="rare", percent=12.4),
    dict(id=-3, title="Crown of the Dawn", points=50, tier="legendary", percent=2.1),
]
ERROR = "Could not sync. Check your RetroAchievements username, Web API key and connection."


def fetch_game(user, key, gid):
    return _request("GetGameInfoAndUserProgress", user, key, g=gid)


def fetch_recent(user, key):
    return _request("GetUserRecentAchievements", user, key, m=10)


def _request(endpoint, user, key, **params):
    # The API requires a query-string secret. Avoid request loggers, redirects and proxies.
    conn = HTTPSConnection("retroachievements.org", timeout=5)
    try:
        query = urlencode({"u": user, "y": key, **params})
        conn.request("GET", f"/API/API_{endpoint}.php?" + query,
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
        players, count = data.get("NumDistinctPlayers"), entry.get("NumAwarded")
        pct = None
        if isinstance(players, int) and isinstance(count, int) and players > 0 and 0 <= count <= players:
            pct = 100 * count / players
        tier = "common" if pct is None or pct >= 20 else "rare" if pct >= 5 else "legendary"
        items.append(dict(id=int(aid), title=entry["Title"], description=entry["Description"],
                          tier=tier, percent=round(pct, 1) if pct is not None else None,
                          points=int(entry["Points"]), date=earned))
    done = [a for a in items if a["date"]]
    return dict(id=gid, name=SETS[gid], items=items, earned=len(done),
                points=sum(a["points"] for a in done), updated=int(now()))


def guide(text, snap):
    def matches(name):
        return len(name) >= 4 and re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", text, re.I)
    return dict(quests=[q for q, alias in snap.quests.items() if matches(q) or matches(alias)],
                zones=[z for z in snap.zones if matches(z)])


def milestones(items, info):
    """Only explicit any-job and any-nation milestones, never infer an unlock."""
    rank = re.search(r"\d+", str(getattr(info, "rank", "")))
    levels = [getattr(info, "main_level", 0), *getattr(info, "jobs", {}).values()]
    highest = max((n for n in levels if isinstance(n, int) and 1 <= n <= 75), default=0)
    goals, pending = [], []
    for item in items:
        if item["date"]:
            continue
        for kind, pattern, value in (
            ("level", r"Reach level (\d+) as any job(?:\.|$)", highest),
            ("rank", r"Achieve Rank (\d+) in any nation(?: and (?:obtain the Airship pass|increase the capacity of your Mog Wardrobe))?(?:\.|$)", int(rank[0]) if rank else 0),
        ):
            match = re.match(pattern, item["description"], re.I)
            if match and value:
                target = int(match[1])
                group = goals if value < target else pending
                group.append(dict(**item, kind=kind, current=value, target=target))
    return sorted(goals, key=lambda a: (a["kind"], a["target"]))[:4], pending


class Tracker:
    def __init__(self, path, character):
        self.path = path
        self.character = character
        self.cache = path.parent / "data" / "achievements.json"
        self.lock = threading.Lock()
        user, key = achievement_account(path)
        self.last = 0
        self.blocked_until = 0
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
        goals, pending = milestones(flatten(state["sets"]), info)
        return dict(state, previews=PREVIEWS, character=getattr(info, "name", ""),
                    suggestions=goals, pending=pending if not state["error"] else [])

    def _save(self, user, sets, error):
        state = dict(user=user, sets=sets, error=error)
        self.cache.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write(self.cache, json.dumps(dict(state, version=1)), private=True)
        self.state = dict(state, new=[])

    def recent(self):
        """One short read per tick. Apply only known FFXI IDs to an established baseline."""
        with self.lock:
            user, key = achievement_account(self.path)
            if not key or user != self.state["user"] or not self.state["sets"] or now() < self.blocked_until:
                return self.snapshot()
            try:
                rows = fetch_recent(user, key)
            except PermissionError:
                self.blocked_until = now() + 300
                raise
            if not isinstance(rows, list):
                raise ValueError
            dates = {(int(r["GameID"]), int(r["AchievementID"])): r["Date"] for r in rows
                     if isinstance(r.get("Date"), str) and r["Date"]}
            results, new = [], []
            for group in self.state["sets"]:
                items = []
                for item in group["items"]:
                    date = dates.get((group["id"], item["id"]))
                    if date and not item["date"]:
                        item = dict(item, date=date, observed_at=now())
                        new.append(item)
                    items.append(item)
                done = [a for a in items if a["date"]]
                results.append(dict(group, items=items, points=sum(a["points"] for a in done),
                                    earned=len(done)))
            if new:
                self._save(user, results, self.state["error"])
            return dict(self.snapshot(), new=new)

    def disconnect(self):
        with self.lock:
            save_secrets(self.path, {"ra_user": "", "ra_key": ""})
            self.state = dict(user="", sets=[], error="", new=[])
            self.cache.unlink(missing_ok=True)
            return self.snapshot()

    def sync(self, account=None):
        with self.lock:
            user, key = account or achievement_account(self.path)
            if not user or not key or (not account and (now() - self.last < 60 or now() < self.blocked_until)):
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
                    if blocked:
                        self.blocked_until = now() + 300
                    failed.append(name)
                    if old:
                        results.append(old)
                    continue
                if old:
                    known = {a["id"]: a for a in old["items"] if a["date"]}
                    # The full-game endpoint may lag behind the recent-unlocks endpoint.
                    # Allow the latter to stand for its ten-minute lookback, then reconcile.
                    for item in result["items"]:
                        prior = known.get(item["id"])
                        if (not item["date"] and prior and "observed_at" in prior
                                and now() - prior["observed_at"] < 600):
                            item.update(date=prior["date"], observed_at=prior["observed_at"])
                            result["earned"] += 1
                            result["points"] += item["points"]
                    new.extend(a for a in result["items"] if a["date"] and a["id"] not in known)
                results.append(result)
            if len(failed) == len(SETS) and account:
                raise ValueError(ERROR)
            if account:
                save_secrets(self.path, {"ra_user": user, "ra_key": key})
                if not blocked:
                    self.blocked_until = 0
            error = ERROR + " Unavailable: " + ", ".join(failed) if failed else ""
            self._save(user, results, error)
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
    pending = [a for a in data["pending"] if any(i["id"] == a["id"] for i in (named or items))]
    if pending and (named or "pending" in query or "missing" in query and "how many" not in query):
        return say("ra_pending").format(**pending[0])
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
