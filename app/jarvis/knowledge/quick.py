"""Short source-backed answers that need neither embeddings nor a network request."""
from __future__ import annotations

import re
from dataclasses import dataclass

from jarvis import gear
from jarvis.knowledge.index import Passage
from jarvis.knowledge.refclean import _POST75
from jarvis.router import lore_subject
from jarvis.texts import say


@dataclass
class QuickAnswer:
    title: str
    mode: str
    spoken: str
    passages: list[Passage]
    detail: str


def _key(title):
    return re.sub("[^a-z0-9+]", "", title.casefold())


def _story(index, title, previous):
    from jarvis.card import lore_excerpt
    pages = [p for p in index.page_chunks(title) if p.chunk.rank == 1]
    if not pages:
        return None
    sections = {"", title.lower(), "overview", "description", "history", "culture", "background",
                "geography", "government", "military", "ducal guard"}
    excerpts = []
    for p in pages:
        if p.chunk.section.lower() not in sections:
            continue
        text = lore_excerpt(p.chunk.text, max_sentences=2).removeprefix("Description: ")
        if p.chunk.section.lower() in {"overview", "description"} and not re.search(
                r"\b(?:history|kingdom|war|founded|empire|ruled|once|ancient|years|centuries|past)\b", text, re.I):
            continue
        if (not text or "|" in text or _POST75.search(text) or len(text) > 550
                or not text.endswith((".", "!", "?")) or re.search(r"^(?:Type|Level|Location):", text, re.I)):
            continue
        excerpts.append((text, p))
    if not excerpts:
        return None
    follow = previous and previous.entity == title and previous.mode == "lore"
    previous_text = previous.spoken if follow else ""
    chosen = next((text for text, _ in excerpts if not previous_text or not text.startswith(previous_text[:100])), None)
    return QuickAnswer(title, "lore", chosen or say("lore_repeat").format(subject=title), [p for _, p in excerpts[:3]],
                       "\n\n".join(text for text, _ in excerpts[:3]))


def lookup(index, question, previous):
    if not hasattr(index, "chunks_for_titles") or not hasattr(index, "match_title"):
        return None
    q = question.strip(" ?!.").replace("’", "'")
    subject = lore_subject(q)
    if subject:
        title = index.match_title(subject, cutoff=85)
        if title and _key(subject) == _key(title) and not _POST75.search(title):
            return _story(index, title, previous)
        return None
    if (previous and previous.mode == "lore" and previous.entity and
            re.search(r"\b(?:search for (?:the )?lore|more (?:lore|history)|keep going|tell me more|what else)$", q, re.I)):
        return _story(index, previous.entity, previous)
    request = re.fullmatch(r"(?:(?:can you |could you )?tell me (?:more )?about|what is|what's|describe) "
                           r"(?:the |a |an )?(.+)", q, re.I)
    if not request:
        return None
    ring = gear.exp_ring(index, [request[1]])
    if ring:
        item_name, source = ring
        text = say("exp_summary").format(item=item_name)
        return QuickAnswer(item_name, "item", text, [source], text)
    title = index.match_title(request[1], cutoff=95)
    if not title or _key(title) != _key(request[1]) or _POST75.search(title):
        return None
    pages = [p for p in index.page_chunks(title) if p.chunk.rank == 1]
    for p in pages:
        item = gear._item(p.chunk)
        if not item or not item.description or not item.stats:
            continue
        stats = ", ".join(f"{key} {value:+d}" if key not in ("DMG", "Delay") else f"{key} {value}"
                          for key, value in list(item.stats.items())[:3])
        spoken = say("item_summary").format(item=title, level=item.level, stats=stats)
        hint = gear.acquisition(index, [title], "en").get(title)
        body = f"**{title} · Level {item.level}**\n\n{item.description}"
        if hint:
            body += "\n\n" + hint
        return QuickAnswer(title, "item", spoken, [p], body)
    return None
