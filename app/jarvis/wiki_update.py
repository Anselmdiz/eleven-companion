"""Wiki jobs used by main.py: the first full build and the 24 h / button refresh.

First build (fresh data_dir, or an interrupted one):
  Horizon wiki: fetch_all (or, when page files exist without _state.json, a resume that only
  downloads the missing pages); falls back to an XML dump in <data_dir>/dump/*.xml when the
  wiki fails -> horizonxi.com pages (fetch_site) -> reference corpora (BG-Wiki mechanics,
  FF Wiki lore; network errors keep the cached pages) -> ONE index build over every page
  file (rank 1 + tagged rank 2) -> facts DB -> _state.json.
Refresh: fetch_changed -> re-index the changed pages -> _state.json (only now: a failed
  re-index keeps the old last_update, so the next run retries) -> facts DB -> reference
  corpora (incremental, at their own polite pace).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

from jarvis.logs import get_logger

log = get_logger(__name__)

SITE_URL = "https://horizonxi.com/"
_REF_PREFIXES = ("bgwiki_", "lore_")
Progress = Callable[[str, str], None]  # (stage, text)


# ---- state ------------------------------------------------------------------------------
def last_update(pages_dir: Path) -> str | None:
    """ISO time of the last complete Horizon wiki fetch, or None (never / interrupted)."""
    try:
        return json.loads((Path(pages_dir) / "_state.json").read_text(encoding="utf-8")
                          ).get("last_update") or None
    except (OSError, ValueError, AttributeError):
        return None


def horizon_pages(pages_dir: Path) -> list[Path]:
    """Rank-1 page files (Horizon wiki, dump, horizonxi.com), not the rank-2 corpora."""
    return [f for f in Path(pages_dir).glob("*.json")
            if not f.name.startswith("_") and not f.name.startswith(_REF_PREFIXES)]


def wiki_state(pages_dir: Path) -> str:
    """'fresh' (no Horizon page), 'incomplete' (pages but no _state.json: an interrupted
    first fetch), or 'complete'."""
    if last_update(pages_dir):
        return "complete"
    return "incomplete" if horizon_pages(pages_dir) else "fresh"


def _parse(iso: str) -> datetime | None:
    try:
        dt = datetime.fromisoformat(iso.replace("Z", "+00:00"))
    except (ValueError, AttributeError):
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def is_stale(last: str | None, hours: float, now: datetime | None = None) -> bool:
    """True when `last` is older than `hours` (an unreadable date counts as stale).
    None (never fetched) is NOT stale: that is the first build's job."""
    if last is None:
        return False
    dt = _parse(last)
    if dt is None:
        return True
    now = now or datetime.now(timezone.utc)
    return now - dt > timedelta(hours=hours)


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---- injectable network parts -------------------------------------------------------------
def _resume_fetch(api_url: str, out_dir: Path, delay: float = 1.0, sleep=None,
                  client=None) -> int:
    """Interrupted first fetch: list every title (cheap), download only the missing pages.
    Same request path as fetch_all: an API error raises FetchError (never "complete")."""
    import contextlib
    import time

    import httpx
    from jarvis.knowledge.wiki_fetch import BATCH, USER_AGENT, _get_retry, save_page, slug
    sleep = sleep or time.sleep
    out_dir = Path(out_dir)
    ctx = contextlib.nullcontext(client) if client is not None else httpx.Client(
        headers={"User-Agent": USER_AGENT}, timeout=30, follow_redirects=True)
    with ctx as c:
        def get(params: dict) -> dict:
            return _get_retry(c, api_url, params, delay, sleep)

        titles, cont = [], {}
        while True:
            data = get({"action": "query", "list": "allpages", "apnamespace": 0,
                        "apfilterredir": "nonredirects", "aplimit": 500, **cont})
            titles += [p["title"] for p in data.get("query", {}).get("allpages", [])]
            cont = data.get("continue")
            if not cont:
                break
        missing = [t for t in titles if not (out_dir / f"{slug(t)}.json").exists()]
        log.info("wiki resume: %d titles, %d missing", len(titles), len(missing))
        n = 0
        for i in range(0, len(missing), BATCH):
            data = get({"action": "query", "prop": "revisions", "rvprop": "content|timestamp",
                        "rvslots": "main", "titles": "|".join(missing[i:i + BATCH])})
            for p in data.get("query", {}).get("pages", []):
                revs = p.get("revisions")
                if revs:
                    save_page(out_dir, p["title"], revs[0]["slots"]["main"]["content"], "wiki",
                              revs[0].get("timestamp", ""))
                    n += 1
    return n


def _import_dump_dir(data_dir: Path, pages_dir: Path) -> int:
    from jarvis.knowledge.dump_import import import_dump
    dumps = sorted((Path(data_dir) / "dump").glob("*.xml"))
    if not dumps:
        raise FileNotFoundError(f"no XML dump in {Path(data_dir) / 'dump'}")
    return sum(import_dump(d, pages_dir) for d in dumps)


def _fetch_site(pages_dir: Path) -> int:
    from jarvis.knowledge.site_fetch import fetch_site
    return fetch_site(SITE_URL, pages_dir)


def _fetch_reference(pages_dir: Path) -> int:
    """Incremental (mw_pages skips within 24 h); network errors leave the cache as is.
    Returns the number of pages fetched (0: nothing to re-import)."""
    from jarvis.knowledge import bgwiki_mechanics, ffwiki_lore
    n = 0
    for name, fn in (("mechanics", bgwiki_mechanics.fetch_mechanics),
                     ("lore", ffwiki_lore.fetch_lore)):
        try:
            n += len(fn(None, pages_dir).fetched)
        except Exception as e:  # noqa: BLE001
            log.warning("%s fetch failed (%s): cached pages kept", name, e)
    return n


def _import_reference(index, pages_dir: Path) -> int:
    from jarvis.knowledge import bgwiki_mechanics, ffwiki_lore
    return bgwiki_mechanics.import_into_index(index, pages_dir) + \
        ffwiki_lore.import_into_index(index, pages_dir)


@dataclass
class Net:
    """Everything that touches the network or the slow builders (fakes in tests)."""
    fetch_all: Callable | None = None       # (api_url, out_dir, save_state=False) -> int
    resume: Callable = _resume_fetch        # (api_url, out_dir) -> int
    fetch_changed: Callable | None = None   # (api_url, out_dir, since, save_state=False) -> list
    import_dump: Callable = _import_dump_dir  # (data_dir, pages_dir) -> int
    fetch_site: Callable = _fetch_site      # (pages_dir) -> int
    fetch_reference: Callable = _fetch_reference  # (pages_dir) -> pages fetched
    import_reference: Callable = _import_reference  # (index, pages_dir) -> int
    build_facts: Callable | None = None     # (pages_dir, facts_db) -> int
    build_graph: Callable | None = None     # (pages_dir, graph_db, atlas_catalog) -> report
    api_url: str = ""
    extra: dict = field(default_factory=dict)

    def resolved(self) -> "Net":
        from jarvis.graph import build
        from jarvis.knowledge import extract, wiki_fetch
        return Net(fetch_all=self.fetch_all or wiki_fetch.fetch_all, resume=self.resume,
                   fetch_changed=self.fetch_changed or wiki_fetch.fetch_changed,
                   import_dump=self.import_dump, fetch_site=self.fetch_site,
                   fetch_reference=self.fetch_reference, import_reference=self.import_reference,
                   build_facts=self.build_facts or extract.build_facts,
                   build_graph=self.build_graph or build.build_graph,
                   api_url=self.api_url or wiki_fetch.WIKI_API)


# ---- index helpers ----------------------------------------------------------------------
def build_index(index, pages_dir: Path) -> None:
    """Full rebuild from the page files; FTS only if the embedder fails (needs_rebuild kept)."""
    from jarvis.knowledge.index import chunks_from_dir
    chunks = chunks_from_dir(pages_dir)
    try:
        index.build(chunks)
    except Exception as e:  # noqa: BLE001  Ollama down / embed model missing
        log.error("embedding failed (%s): wiki index built without vectors", e)
        index.build(chunks, vectors=False)


def reindex_titles(index, pages_dir: Path, titles: list[str]) -> int:
    """Upsert the saved pages of `titles` into the open index; returns chunks indexed.
    Raises when the embedder fails (the caller then keeps the old last_update)."""
    from jarvis.knowledge.clean import Page, to_chunks
    from jarvis.knowledge.wiki_fetch import slug
    by_title: dict[str, list] = {}
    for t in titles:
        f = Path(pages_dir) / f"{slug(t)}.json"
        try:
            page = Page(**json.loads(f.read_text(encoding="utf-8")))
        except FileNotFoundError:
            continue
        except Exception as e:  # noqa: BLE001
            log.warning("re-index of %r skipped: %s", t, e)
            continue
        by_title[page.title] = to_chunks(page)
    if by_title:
        index.upsert_pages(by_title)
    return sum(len(v) for v in by_title.values())


# ---- graph ------------------------------------------------------------------------------
def graph_paths(data_dir: Path, facts_db: Path) -> tuple[Path, Path]:
    """(graph.db next to the facts DB, the Atlas catalog cached by ui.atlas.Atlas)."""
    return Path(facts_db).with_name("graph.db"), Path(data_dir) / "atlas" / "catalog-v1.json"


def graph_stale(data_dir: Path, facts_db: Path) -> bool:
    graph_db, catalog = graph_paths(data_dir, facts_db)
    if not graph_db.exists():
        return True
    return catalog.exists() and catalog.stat().st_mtime > graph_db.stat().st_mtime


def _build_graph(net: "Net", pages: Path, data_dir: Path, facts_db: Path,
                 progress: Progress) -> None:
    """Never fails the wiki job: the old graph stays and the report carries the error."""
    graph_db, catalog = graph_paths(data_dir, facts_db)
    progress("graph", "Building the knowledge graph")
    try:
        net.build_graph(pages, graph_db, catalog)
    except Exception as e:  # noqa: BLE001
        log.error("graph build failed (the previous graph is kept): %s", e)


# ---- jobs ---------------------------------------------------------------------------------
def first_build(index, data_dir: Path, facts_db: Path, net: Net | None = None,
                progress: Progress | None = None) -> dict:
    """Blocking. Builds the complete local wiki (see module doc). Raises only when neither
    the wiki nor a dump gave any Horizon page."""
    net = (net or Net()).resolved()
    progress = progress or (lambda stage, text: None)
    data_dir = Path(data_dir)
    pages = data_dir / "wiki"
    pages.mkdir(parents=True, exist_ok=True)
    started = _now()
    state = wiki_state(pages)
    try:
        if state == "incomplete":
            progress("wiki", "Resuming wiki download")
            n = net.resume(net.api_url, pages)
        else:
            progress("wiki", "Downloading Horizon wiki")
            n = net.fetch_all(net.api_url, pages, save_state=False)
        source = "wiki"
    except Exception as e:  # noqa: BLE001
        log.warning("wiki fetch failed (%s): trying a local dump", e)
        progress("wiki", "Wiki unavailable, importing a saved archive")
        try:
            n = net.import_dump(data_dir, pages)
            source = "dump"
        except Exception as e2:  # noqa: BLE001
            if not horizon_pages(pages):
                raise RuntimeError(f"wiki unreachable and no dump: {e}; {e2}") from e
            n, source = 0, "partial"
    progress("site", "HorizonXI website pages")
    try:
        net.fetch_site(pages)
    except Exception as e:  # noqa: BLE001
        log.warning("site fetch failed: %s", e)
    # rank-2 corpora before the build: chunks_from_dir indexes their cached pages too
    progress("reference", "Mechanics and lore (BG-Wiki, FF Wiki)")
    net.fetch_reference(pages)
    progress("index", "Indexing wiki pages")
    if index is not None:
        build_index(index, pages)
    progress("facts", "Maps and facts")
    net.build_facts(pages, facts_db)
    _build_graph(net, pages, data_dir, facts_db, progress)
    if source == "wiki":  # dump / partial: next launch resumes against the live wiki
        from jarvis.knowledge.wiki_fetch import write_state
        write_state(pages, started)
    ref = 0
    return {"mode": "full" if state == "fresh" else "resume", "pages": n, "source": source,
            "reference_chunks": ref}


def refresh(index, data_dir: Path, facts_db: Path, net: Net | None = None,
            progress: Progress | None = None) -> dict:
    """Blocking incremental update. Needs a complete first build (else -> first_build)."""
    net = (net or Net()).resolved()
    progress = progress or (lambda stage, text: None)
    pages = Path(data_dir) / "wiki"
    since = last_update(pages)
    if since is None:
        return first_build(index, data_dir, facts_db, net, progress)
    started = _now()
    progress("wiki", "Updated pages")
    titles = net.fetch_changed(net.api_url, pages, since, save_state=False)
    log.info("wiki update: %d changed pages since %s", len(titles), since)
    if index is not None and titles:
        reindex_titles(index, pages, titles)  # raises: last_update kept, retried next run
    if titles:
        net.build_facts(pages, facts_db)
    if titles or graph_stale(data_dir, facts_db):
        _build_graph(net, pages, data_dir, facts_db, progress)
    from jarvis.knowledge.wiki_fetch import write_state
    write_state(pages, started)  # only once pages, index and facts are all up to date
    progress("reference", "Mechanics and lore")
    ref = 0
    if net.fetch_reference(pages) and index is not None:  # re-embed only what changed
        ref = net.import_reference(index, pages)
    return {"mode": "changed", "pages": len(titles), "reference_chunks": ref}


def update(index, pages_dir: Path, facts_db: Path, net: Net | None = None,
           progress: Progress | None = None) -> dict:
    """The update button / 24 h job: refresh, or the first build when never completed."""
    return refresh(index, Path(pages_dir).parent, facts_db, net, progress)
