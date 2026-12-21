"""Helpers for the graph tests: fixture pages and lookups in parser output."""
import json
from pathlib import Path

from jarvis.knowledge.clean import Page

FIX = Path(__file__).parent / "fixtures" / "graph"


def page(title: str) -> Page:
    for f in FIX.glob("*.json"):
        d = json.loads(f.read_text(encoding="utf-8"))
        if d["title"] == title:
            return Page(**d)
    raise KeyError(title)


def page_text(title: str, text: str) -> Page:
    return Page(title=title, url="https://horizonffxi.wiki/" + title.replace(" ", "_"),
                text_wiki=text, source="wiki", rank=1, updated="2026-12-21")


def ent(ents, eid):
    found = [e for e in ents if e.id == eid]
    assert found, f"no entity {eid}: {sorted(e.id for e in ents)[:40]}"
    return found[0]


def edge(edges, src, rel, dst):
    found = [e for e in edges if (e.src, e.rel, e.dst) == (src, rel, dst)]
    assert found, f"no edge {src} -{rel}-> {dst}"
    return found[0]


def triples(edges):
    return {(e.src, e.rel, e.dst) for e in edges}
