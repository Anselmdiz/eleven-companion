"""Walking directions from the local Horizon zone infoboxes, never inferred reverse exits."""
from __future__ import annotations

import json
import re
from collections import deque
from dataclasses import dataclass

from jarvis.knowledge.index import Passage
from jarvis.knowledge.wiki_fetch import slug
from jarvis.locations import _allowed, _spoken_key
from jarvis.texts import say

_TRAVEL = re.compile(
    r"\b(?:comment (?:je |on |est ce que je )?(?:fais pour |peux |peux tu |peut )?"
    r"(?:aller|vais|va|me rendre|se rendre|rejoindre|y aller|j?y vais|acceder|arriver)"
    r"|(?:je veux|je voudrais|pour) (?:aller|me rendre|rejoindre)|itineraire|chemin pour"
    r"|how (?:do i|can i|to|do we) (?:get|go|reach|travel|walk)|directions to|way to|route to)\b")
_SPECIAL = re.compile(r"\b(?:teleport\w*|warp|airship|bateau|ship|ferry|chocobo|unlock|debloquer|"
                      r"quest|mission|quete|fastest|rapide|prix|cost)\b")
_CITIES = {"san doria": "San d'Oria", "jeuno": "Jeuno", "windurst": "Windurst", "bastok": "Bastok"}
_FIELD = re.compile(r"^\s*\|\s*Connections\s*=\s*(.*?)(?=^\s*\|\s*[\w ]+=|^\}\}|\Z)", re.I | re.S | re.M)
_LINK = re.compile(r"^\s*[*:]*\s*\[\[([^]|]+)(?:\|[^]]*)?\]\][ :]*(?:at )?\(?\s*(.*?)\)?\s*[.,]?\s*$")
_CELL = r"([A-O](?:/[A-O])?-(?:1[0-5]|[1-9]))"


def _read(root, title):
    try:
        page = json.loads((root / (slug(title) + ".json")).read_text(encoding="utf-8"))
        if page["rank"] == 1 and page["title"] == title:
            return re.sub(r"<!--.*?-->", "", page["text_wiki"], flags=re.S)
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return ""


def _exits(zone, text):
    """Only plain links with a source-zone grid. Reject qualified or restricted entries."""
    for row in re.split(r"<br\s*/?>|\n", text.replace("{{spc}}", ""), flags=re.I):
        match = _LINK.fullmatch(row)
        if not match:
            continue
        dest, template = match.groups()
        ref = (re.fullmatch(_CELL, template) or
               re.fullmatch(r"\[\[:File:" + re.escape(zone) + r"\.png\|" + _CELL + r"\]\]", template))
        if re.fullmatch(r"\{\{[^{}]+}}", template):
            token = re.sub(r"\s*([|=])\s*", r"\1", template[2:-2].strip())
            ref = re.fullmatch(r"(?:Position\|" + re.escape(zone) + r"\||Location Tooltip\|area=" +
                               re.escape(zone) + r"\|pos=)" + _CELL, token)
            if token.startswith("Tooltip-Connection-Map|") and "|blip=GreenBlip|" in token:
                ref = re.search(r"\|text=" + _CELL + r"(?:\||$)", token)
        if ref:
            yield dest, ref[1]


@dataclass(frozen=True)
class Step:
    start: str
    end: str
    ref: str
    source: Passage

    def place(self):
        letters, number = self.ref.split("-")
        return {"zone": self.start, "cells": [f"{c}-{number}" for c in letters.split("/")],
                "targets": []}


@dataclass
class Trip:
    start: str | None
    end: str
    steps: list[Step]
    reply_language: str = ""

    def speech(self, lang):
        if not self.steps:
            key = "travel_from" if not self.start else (
                "travel_here" if self.start == self.end else "travel_unknown")
            return [say(key, lang).format(start=self.start, end=self.end)]
        lines = []
        for i, step in enumerate(self.steps[:5]):
            key = ("travel_first" if not i else "travel_last" if i == len(self.steps)-1
                   else "travel_next" if i % 2 else "travel_cross")
            lines.append(say(key, lang).format(start=step.start, end=step.end, ref=step.ref))
        if len(self.steps) > 5:
            lines.append(say("travel_more", lang).format(end=self.end))
        return lines


class Planner:
    def __init__(self):
        self.revision = None

    def _build(self, index, root):
        self.graph, self.through = {}, set()
        for chunk in index.travel_headers():
            zone = chunk.page_title.removesuffix("/Connections")
            if not _allowed(zone) or zone in self.graph:
                continue
            raw = _read(root, zone)
            field = _FIELD.search(raw)
            if not field or re.search(r"(?im)^\|\s*Requirements\s*=\s*(?!None\b)\S", raw):
                continue
            block = field[1]
            if "/Connections" in block:
                block = _read(root, zone + "/Connections")
            self.graph[zone] = [Step(zone, dest, ref, Passage(chunk, 1.0))
                                for dest, ref in _exits(zone, block)]
            if re.search(r"(?im)^\|\s*Type\s*=\s*(?:Outdoor|City)\s*$", raw):
                self.through.add(zone)
        self.names = {_spoken_key(z): z for z in self.graph}
        self.groups = {title: [z for z in self.graph if title in z and z in self.through]
                       for title in _CITIES.values()}
        self.names.update({k: v for k, v in _CITIES.items() if self.groups[v]})
        self.pattern = re.compile(r"\b(?:" + "|".join(map(re.escape, sorted(self.names, key=len, reverse=True))) + r")\b")

    def _path(self, start, end):
        starts = self.groups.get(start, [start])
        goals = set(self.groups.get(end, [end]))
        queue = deque((z, []) for z in starts)
        seen = set(starts)
        while queue:
            zone, steps = queue.popleft()
            if zone in goals:
                return Trip(zone, zone, []) if not steps else Trip(start, end, steps)
            for step in self.graph.get(zone, []):
                if step.end not in seen and (step.end in goals or step.end in self.through):
                    seen.add(step.end)
                    queue.append((step.end, steps + [step]))
        return Trip(start, end, [])

    def find(self, index, root, question, previous, location):
        q = _spoken_key(question)
        follow = previous and previous.route in ("directions", "travel_from")
        if not hasattr(index, "travel_headers") or _SPECIAL.search(q) or not (_TRAVEL.search(q) or follow):
            return None
        revision = (id(index), index.content_revision, root)
        if self.revision != revision:
            self._build(index, root)
            self.revision = revision
        if not self.names:
            return None
        hits = list(self.pattern.finditer(q))
        names = [self.names[m[0]] for m in hits]
        start = self.names.get(_spoken_key(location or ""))
        language = ""
        if follow and len(hits) == 1 and not _TRAVEL.search(q):
            prefix = q[:hits[0].start()].strip()
            if hits[0].end() != len(q) or not re.fullmatch(
                    r"(?:(?:et |and )?(?:depuis|de|from|je suis a|je suis dans|im in|i am in|i'm in))?", prefix):
                return None
            start, end = names[0], previous.entity
            if not prefix:
                language = previous.lang
        elif not _TRAVEL.search(q):
            return None
        elif len(hits) == 2:
            start, end = names
            if re.search(r"\b(?:from|depuis|en partant de) $", q[:hits[1].start()]):
                start, end = end, start
        elif len(hits) <= 1 and re.search(r"\b(?:y aller|j?y vais|get there|go there)\b", q):
            end = previous.entity if follow else getattr(previous, "zone", None)
            if names:
                start = names[0]
        elif len(hits) == 1 and _TRAVEL.search(q):
            end = names[0]
            if not re.search(r"\b(?:to|a|vers|jusqua|rejoindre|reach|pour|dans) $", q[:hits[0].start()]):
                return None
            if re.search(r"\b(?:from|depuis|en partant de) ", q) or re.search(r"\b(?:via|vers|to|a) ", q[hits[0].end():]):
                return None
        else:
            return None
        if end not in self.names.values():
            return None
        trip = self._path(start, end) if start else Trip(None, end, [])
        trip.reply_language = language
        return trip
