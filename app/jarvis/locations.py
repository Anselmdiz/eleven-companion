"""Local, bidirectional Horizon fish and monster lookup. Names and map data share one result."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from jarvis.conversation import fold
from jarvis.knowledge.index import Passage
from jarvis.knowledge.refclean import _POST75
from jarvis.texts import say


_WHERE = re.compile(r"\b(?:where|locations?|zones?|spots?|spawns?|places|find|ou|trouver|localiser|farmer|farm|"
                    r"endroits?|lieux|emplacements?|pecher|catch|fishing spots?)\b")
_FOLLOW = re.compile(r"^(?:(?:and|et|what about|how about|near|pres de|in|a|dans|vers) |"
                     r"(?:all locations|toutes les zones|les autres zones|where else|ou ailleurs)$)")
_GRID = re.compile(r"\b[A-O]-(?:1[0-5]|[1-9])\b")
_FISH_TABLE = re.compile(r"Fish\s*\|\s*Cap\s*\|\s*Body of Water", re.I)
_MOB_TABLE = re.compile(r"^Zone\s*\|\s*Level\s*\|", re.I | re.M)
_DROP_TABLE = re.compile(r"^Name\s*\|\s*Level\s*\|\s*Zone", re.I | re.M)
_MOB_LINE = re.compile(r"^Name:\s*(.+?);\s*Level:\s*([^;\n]+)", re.M)
_LEVEL = re.compile(r"^\d+(?:\s*[-–]\s*\d+)?$")
_WEST = "West Ronfaure"
_NORTH = "Northern San d'Oria"


def _key(s):
    return re.sub(r"[^a-z0-9]+", " ", fold(s).replace("'", "")).strip()


def _spoken_key(text):
    q = _key(text)
    q = re.sub(r"\b(?:moat|mote|mot|mots|mode)(?: de)? carpes?\b|\b(?:mode|mot|mote|mots) carps?\b", "moat carp", q)
    q = re.sub(r"\b(?:san doria|sant doria|sandorian?|northern sardinia)\b",
               lambda m: "northern san doria" if m[0] == "northern sardinia" else "san doria", q)
    return re.sub(r"\b(?:westromford|west ronford|west ronfor)\b", "west ronfaure", q)


@dataclass
class Spot:
    zone: str
    labels: list[str] = field(default_factory=list)
    cells: list[str] = field(default_factory=list)
    sources: list = field(default_factory=list)

    def add(self, chunk, label="", cells=()):
        if label and label not in self.labels:
            self.labels.append(label)
        if chunk not in self.sources:
            self.sources.append(chunk)
        for cell in cells:
            if cell not in self.cells:
                self.cells.append(cell)


def _water_rows(chunks):
    """Track a merged body-of-water column across adjacent chunks of the same table."""
    water, remaining, active = "", None, False
    for c in chunks:
        for line in c.text.splitlines():
            if _FISH_TABLE.search(line):
                active, water, remaining = True, "", None
                continue
            if not active or "|" not in line:
                continue
            fields = [v.strip(" ;") for v in line.split("|")]
            if not fields[0] or not fields[1].isdigit():
                continue
            if len(fields) > 2:
                span = re.search(r'rowspan\s*=\s*"?(\d+)', fields[2], re.I)
                remaining = int(span[1]) if span else None
                water = fields[-1] if not span or len(fields) > 3 else ""
            if remaining == 0:
                water = ""
            if remaining:
                remaining -= 1
            yield fields[0], water, c


def _allowed(zone):
    return bool(zone and not _POST75.search(zone) and "(S)" not in zone
                and not re.search(r"Reisenjima|Rala Waterways|Escha -|Walk of Echoes", zone, re.I))


def _level(value):
    return "–".join(str(int(v)) for v in re.split("[-–]", value))


def _zone(raw, zones):
    if not _allowed(raw):
        return None
    title = _GRID.sub("", raw.split(";")[0].split("(")[0]).strip(" ,-")
    key = _key(title)
    return zones.get(key) or zones.get("the " + key)


def _drops(chunks, zones):
    spots = {}
    mob, remaining, active = "", 0, False
    for c in chunks:
        for line in c.text.splitlines():
            if _DROP_TABLE.match(line):
                active = True
                continue
            if not active or "|" not in line:
                continue
            fields = [v.strip(" ;") for v in line.split("|")]
            if len(fields) >= 3 and _LEVEL.fullmatch(fields[-2]):
                span = re.search(r'rowspan\s*=\s*"?(\d+)', fields[0], re.I)
                mob, remaining = fields[-3], int(span[1]) if span else 1
            if not remaining or not _LEVEL.fullmatch(fields[-2]):
                continue
            remaining -= 1
            zone = _zone(fields[-1], zones)
            if zone and mob:
                spots.setdefault(zone, Spot(zone)).add(c, mob, _GRID.findall(fields[-1]))
    return spots


class Finder:
    def __init__(self):
        self.version = None

    def _build(self, index):
        headers = index.location_headers()
        zones, fish, mobs, pages = {}, {}, {}, {}
        for c in headers:
            title = c.page_title
            if not _allowed(title):
                continue
            if re.search(r"^(?:Monster levels|Connections|Map Acquisition):", c.text, re.M):
                zones[_key(title)] = title
            if _MOB_TABLE.search(c.text) or _DROP_TABLE.search(c.text):
                pages[_key(title)] = title
            if re.search(r"^(?:skill cap|guild NPC|bait):", c.text, re.M | re.I):
                pages[_key(title)] = title
            if _FISH_TABLE.search(c.text) and title.endswith("/Fishing"):
                zones[_key(title[:-8])] = title[:-8]
        # Read all parts of long tables, even if a chunk doesn't repeat its header.
        titles = [t for t in index.titles() if t.endswith("/Fishing") and _key(t[:-8]) in zones]
        for title, passages in index.chunks_for_titles(titles).items():
            for name, water, c in _water_rows(p.chunk for p in passages if p.chunk.rank == 1):
                zone = title[:-8]
                pages.setdefault(_key(name), name)
                fish.setdefault(_key(name), {}).setdefault(zone, Spot(zone)).add(c, water, _GRID.findall(water))
        for c in headers:
            if _key(c.page_title) not in zones:
                continue
            for name, level in _MOB_LINE.findall(c.text):
                if not _LEVEL.fullmatch(level):
                    continue
                pages.setdefault(_key(name), name)
                mobs.setdefault(_key(name), {}).setdefault(c.page_title, Spot(c.page_title)).add(c, _level(level))
        self.zones, self.fish, self.mobs, self.pages = zones, fish, mobs, pages
        self.version = (index, getattr(index, "content_revision", None))

    def _collect(self, index, key):
        name = self.pages[key]
        chunks = [p.chunk for p in index.chunks_for_titles([name])[name] if p.chunk.rank == 1]
        monster = key in self.mobs or any(_MOB_TABLE.search(c.text) for c in chunks)
        reverse = (self.mobs if monster else self.fish).get(key, {})
        spots = {z: Spot(z, list(s.labels), list(s.cells), list(s.sources)) for z, s in reverse.items()}
        table = False
        for c in chunks:
            for line in c.text.splitlines():
                if monster:
                    if _MOB_TABLE.match(line):
                        table = True
                    if not table or "|" not in line:
                        continue
                    row = [v.strip(" ;") for v in line.split("|")]
                    zone = _zone(row[0], self.zones)
                    if zone:
                        level = _level(row[1]) if _LEVEL.fullmatch(row[1]) else ""
                        spots.setdefault(zone, Spot(zone)).add(c, level, _GRID.findall(row[0]))
                elif line.lower().startswith("location:"):
                    for part in line.split(":", 1)[1].split(";"):
                        part = part.strip()
                        # The cleaner sometimes joins a zone and its Shadowreign variant.
                        part = re.sub(r"^(.+?)\1 \(S\).*", r"\1", part)
                        zone = _zone(part, self.zones)
                        if not zone:
                            continue
                        note = re.search(r"\(([^)]+)\)", part)
                        spots.setdefault(zone, Spot(zone)).add(c, note[1] if note else "", _GRID.findall(part))
        if monster and len(spots) == 1:
            spot = next(iter(spots.values()))
            for c in chunks:
                for line in c.text.splitlines():
                    if re.match(r"^(?:(?:Lottery|Timed|Force[ds]?) )?Spawns?\b", line.strip(), re.I):
                        if cells := _GRID.findall(line):
                            spot.add(c, cells=cells)
        west = spots.get(_WEST)
        if west and "Knightwell" in west.labels:
            # The fishing table names the pond. A separate local page identifies its grid.
            for p in index.chunks_for_titles(["Lufet Salt"])["Lufet Salt"]:
                match = re.search(r"West Ronfaure\s*-\s*Knightwell\s*\(([^)]+)\)", p.chunk.text)
                if p.chunk.rank == 1 and match and _GRID.search(match[1]):
                    west.add(p.chunk, cells=_GRID.findall(match[1]))
                    break
        if not spots and not monster:
            return name, "drop", _drops(chunks, self.zones)
        return name, "mob" if monster else "fish", spots

    def find(self, index, question, previous):
        q = _spoken_key(question)
        follow = previous and previous.route == "locations" and _FOLLOW.search(q)
        if (not hasattr(index, "location_headers") or not (_WHERE.search(q) or follow)
                or re.search(r"\b(?:price|prix|acheter|buy|sell|vendre|bait|appat|skill up|recette|recipe)\b", q)):
            return None
        if self.version != (index, getattr(index, "content_revision", None)):
            self._build(index)
        words = q.split()
        keys = (" ".join(words[i:i+n]) for n in range(min(10, len(words)), 0, -1)
                for i in range(len(words)-n+1))
        key = next((k if k in self.pages else k[:-1] for k in keys if k in self.pages or (
            k.endswith("s") and k[:-1] in self.pages)), None)
        if not key and follow:
            key = _key(previous.entity)
        if not key or key not in self.pages:
            return None
        name, kind, spots = self._collect(index, key)
        if not spots:
            return None
        candidates = set(spots).union(self.zones.values())
        requested = next((z for z in sorted(candidates, key=len, reverse=True)
                          if " " + _key(z) + " " in " " + q + " "), None)
        if follow and not requested and not _WHERE.search(q) and "ailleurs" not in q:
            return None
        lake = _WEST in spots and "Knightwell" in spots[_WEST].labels
        nearby = lake and (requested == _WEST or "knightwell" in q or (
            "san doria" in q and requested in (None, _NORTH) and not re.search(r"\b(only|uniquement|seulement)\b", q)))
        focus = _WEST if nearby else requested
        order = sorted(spots, key=lambda z: (z != focus, z != requested, z.casefold()))
        return Result(name, kind, [spots[z] for z in order], requested, nearby)


@dataclass
class Result:
    name: str
    kind: str
    spots: list[Spot]
    requested: str | None
    nearby: bool

    def render(self, lang, unconfirmed=frozenset()):
        lines, places, passages = [], [], []
        spots = self.spots
        if not self.nearby and not self.requested:
            spots = sorted(spots, key=lambda spot: spot.zone in unconfirmed)
        for s in spots:
            labels = list(s.labels)
            if self.kind == "mob" and labels:
                labels = [say("locations_level", lang) + " " + ", ".join(labels)]
            labels.extend(s.cells)
            if s.zone in unconfirmed:
                labels.append(say("locations_unconfirmed", lang))
            lines.append("- " + " · ".join([f"**{s.zone}**", *labels]))
            targets = [self.name] if self.kind == "mob" else list(s.labels)
            places.append({"zone": s.zone, "cells": s.cells, "targets": targets})
            passages.extend(Passage(c, 1.0, 1.0) for c in s.sources)
        first = spots[0]
        if self.requested and first.zone != self.requested and not self.nearby:
            spoken = [say("locations_unknown", lang).format(name=self.name, zone=self.requested)]
        elif self.nearby:
            spoken = [say("locations_lake", lang).format(name=self.name)]
            if self.requested == _NORTH and any(s.zone == _NORTH and "Sluice" in s.labels for s in self.spots):
                spoken.append(say("locations_sluice", lang).format(name=self.name))
        else:
            short = spots[:1 if self.requested or self.kind == "drop" else 3]
            if first.zone not in unconfirmed:
                short = [s for s in short if s.zone not in unconfirmed]
            else:
                short = [first]
            where = ", ".join(s.zone for s in short)
            if self.kind == "fish" and len(short) == 1 and first.labels:
                where += " (" + ", ".join(first.labels) + ")"
            spoken = [say("locations_" + self.kind, lang).format(
                name=self.name, where=where, mobs=", ".join(first.labels[:3]))]
            if first.zone in unconfirmed:
                spoken.insert(0, say("g_warn_horizon", lang).format(zone=first.zone))
            if len(self.spots) > len(short):
                spoken.append(say("locations_count", lang).format(count=len(self.spots)))
        header = say("locations_title" if len(places) > 1 else "locations_one", lang).format(
            name=self.name, count=len(places))
        return spoken, "\n".join([header, *lines]), places, passages
