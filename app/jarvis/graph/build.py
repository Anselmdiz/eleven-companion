"""Build graph.db from the page files and the Atlas catalog, with a gap report."""
from __future__ import annotations

import collections
import json
import logging
import time
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path

import mwparserfromhell as mwp

from jarvis.graph import atlas_link, fishing, items, mobs, quests, store, wikitext as wt, zones
from jarvis.graph.store import Edge, Entity
from jarvis.knowledge import dbswap
from jarvis.knowledge.index import load_pages

log = logging.getLogger(__name__)

PARSERS = (items, zones, fishing, mobs, quests)
# Expansions known to be open on Horizon. Anything else stays "inconnu" until the full
# wiki shows it (never "non" without evidence: see .sdd/progress.md).
OPEN_EXPANSIONS = {"final fantasy xi", "rise of the zilart", "chains of promathia"}
HANDLED = {"item statistics", "synthesis recipe", "synthesis recipes", "rl", "used in", "ah",
           "crafted only", "merchant", "location", "zone infobox", "position",
           "location tooltip", "fishing", "stat", "rare", "ex", "exclusive", "price",
           "infobox monster", "hxi drop rate", "monster notes", "hpmp", "element",
           "quest header", "infobox key item", "keyitem", "horizonchangesbox", "changes",
           "resale price", "guild resale price", "guild points value", "fishing/recommended",
           "fishing/may break", "fishing/may snap"}
_TYPED = ("{{item statistics", "{{zone infobox", "{{infobox monster")


@dataclass
class BuildReport:
    pages: int = 0
    failed: list = field(default_factory=list)
    cargo_pages: list = field(default_factory=list)
    empty_typed_pages: list = field(default_factory=list)
    unknown_templates: list = field(default_factory=list)
    entities: dict = field(default_factory=dict)
    edges: dict = field(default_factory=dict)
    unmatched_maps: list = field(default_factory=list)
    seconds: float = 0.0

    def to_json(self, **extra) -> str:
        return json.dumps({**asdict(self), **extra}, ensure_ascii=False, indent=1)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _report_path(db_path: Path) -> Path:
    return Path(db_path).with_name("graph_report.json")


def _horizon(ents: list[Entity], edges: list[Edge]) -> list[Entity]:
    """Zones from their expansion; NPCs and mobs are open when every zone they are in is."""
    zone_h: dict[str, str] = {}
    for e in ents:
        if e.kind == "zone" and e.attr("expansion"):
            zone_h[e.id] = "oui" if e.attr("expansion").lower() in OPEN_EXPANSIONS else "inconnu"
    homes: dict[str, set] = collections.defaultdict(set)
    names: dict[str, str] = {}
    for d in edges:
        if d.rel == "located_in":
            homes[d.src].add(d.dst)
            names.setdefault(d.src, d.src_name)
    out = [replace(e, horizon=zone_h[e.id]) if e.id in zone_h else e for e in ents]
    for i, zs in homes.items():
        if zs and all(zone_h.get(z) == "oui" for z in zs):
            kind = i.split(":", 1)[0]
            out.append(Entity(i, kind, names.get(i) or i.split(":", 1)[1], horizon="oui"))
    return out


def _changes(code) -> str:
    """Plain text of the page's {{HorizonChangesBox|...}} notes (<= 400 chars)."""
    parts = [wt.plain(str(t.params[0].value)) for t in code.filter_templates(recursive=True)
             if wt.tname(t) == "horizonchangesbox" and t.params]
    return " ".join(p for p in parts if p)[:400]


def _with_changes(e: Entity, changes: str) -> Entity:
    h = "oui" if "custom horizonxi" in changes.lower() else e.horizon
    return replace(e, horizon=h, attrs=store.freeze_attrs({**e.attrs_dict(), "horizon_changes": changes}))


def _known_rewards(edges: list[Edge], ents: list[Entity]) -> list[Edge]:
    """Quest rewards link only to items that have their own page ("Support Job" is not one)."""
    items = {e.id for e in ents if e.kind == "item" and e.page_title}
    return [d for d in edges if d.rel != "reward_of" or d.src in items]


def _own_exits_win(edges: list[Edge]) -> list[Edge]:
    """A zone whose own page lists its connections keeps only those (plus extracted
    exit-only arrivals written on other pages): derived reverse edges and Atlas exits only
    fill in for zones without a page, so they can never reopen a one-way exit."""
    own = {store.eid("zone", d.page_title) for d in edges
           if d.rel == "exit_to" and d.confidence == "extracted" and d.attr("source") != "atlas"}
    return [d for d in edges
            if not (d.rel == "exit_to" and d.src in own
                    and (d.confidence == "derived" or d.attr("source") == "atlas"))]


def build_graph(pages_dir: Path, db_path: Path, atlas_catalog: Path | None = None) -> BuildReport:
    db_path = Path(db_path)
    t0 = time.perf_counter()
    rep = BuildReport()
    try:
        ents: list[Entity] = []
        edges: list[Edge] = []
        unknown = collections.Counter()
        for page in load_pages(pages_dir):
            if page.tag in ("mechanics", "lore"):
                continue
            rep.pages += 1
            try:
                text = page.text_wiki
                low = text.lower()
                if "#cargo_query" in low and not page.title.startswith("Category:"):
                    rep.cargo_pages.append(page.title)
                code = mwp.parse(text)  # parsed once, shared by every parser
                n_edges = 0
                changes = _changes(code)
                for parser in PARSERS:
                    e, d = parser.parse(page, code)
                    if changes:
                        e = [_with_changes(x, changes) if x.name == page.title else x for x in e]
                    ents += e
                    edges += d
                    n_edges += len(d)
                if n_edges == 0 and any(t in low for t in _TYPED):
                    rep.empty_typed_pages.append(page.title)
                for tpl in code.filter_templates(recursive=True):
                    n = wt.tname(tpl)
                    if n and n not in HANDLED and not n.startswith(("table", "#", "item ")):
                        unknown[n] += 1
            except Exception as ex:  # noqa: BLE001 - one bad page must not stop the build
                log.debug("graph: skipping page %r: %s", page.title, ex)
                rep.failed.append(page.title)
        if atlas_catalog is not None and Path(atlas_catalog).exists():
            known = {e.id for e in ents} | {d.src for d in edges} | {d.dst for d in edges}
            catalog = json.loads(Path(atlas_catalog).read_text(encoding="utf-8"))
            e, d, rep.unmatched_maps = atlas_link.link(catalog, known.__contains__)
            ents += e
            edges += d
        edges = _known_rewards(_own_exits_win(edges), ents)
        ents = _horizon(ents, edges)
        tmp = db_path.with_name(db_path.name + ".tmp")
        w = store.GraphWriter(tmp)
        w.add(ents, edges)
        rep.unknown_templates = unknown.most_common(50)
        w.finish({"pages": rep.pages, "built_at": _now()})
        rep.entities, rep.edges = _counts(tmp)
        rep.seconds = round(time.perf_counter() - t0, 2)
        dbswap.swap_in(tmp, db_path)
    except Exception as ex:
        _write_failure(db_path, ex)
        raise
    _report_path(db_path).write_text(rep.to_json(error=None, built_at=_now()), encoding="utf-8")
    log.info("graph built: %d pages, %s entities, %s edges in %.1f s", rep.pages,
             sum(rep.entities.values()), sum(rep.edges.values()), rep.seconds)
    return rep


def _counts(db: Path) -> tuple[dict, dict]:
    import sqlite3
    con = sqlite3.connect(db)
    try:
        ents = dict(con.execute("SELECT kind, COUNT(*) FROM entity GROUP BY kind").fetchall())
        edges = dict(con.execute("SELECT rel, COUNT(*) FROM edge GROUP BY rel").fetchall())
    finally:
        con.close()
    return ents, edges


def _write_failure(db_path: Path, ex: Exception) -> None:
    path = _report_path(db_path)
    try:
        old = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        old = asdict(BuildReport())
    old.update(error=f"{type(ex).__name__}: {ex}", failed_at=_now())
    try:
        path.write_text(json.dumps(old, ensure_ascii=False, indent=1), encoding="utf-8")
    except OSError:
        log.warning("graph report not written", exc_info=True)
    db_path.with_name(db_path.name + ".tmp").unlink(missing_ok=True)
