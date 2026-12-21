"""Structured facts (fishing, drops, NPCs, zone maps) from wiki pages + map lookup.

Real wiki findings (verified 2026-12-20):
- Zone maps live on subpages ``<Zone>/Maps``: ``<section begin="Map 1"/>West Ronfaure.png
  <section end="Map 1"/>`` (some zones: ``North``/``South``). Image URL resolves through
  https://horizonffxi.wiki/Special:FilePath/<File_Name> (302 -> /w/images/..); API equivalent:
  action=query&titles=File:<name>&prop=imageinfo&iiprop=url (West Ronfaure: 512x512 PNG).
- The in-game grid on those maps is A-O x 1-15 (15 x 15), NOT 16 x 16; ``find_grid_refs`` still
  accepts A-P / 1-16 (superset), and the size is overridable per zone in data/maps/calibration.json.
- Fishing spots usually have a zone but no cell; only some ``{{Location|Zone|map=..|Cell}}`` do.
"""
from __future__ import annotations

import json
import logging
import re
import sqlite3
import threading
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import mwparserfromhell as mwp
from rapidfuzz import fuzz, process

from jarvis.answer import MapMarks
from jarvis.knowledge import dbswap
from jarvis.knowledge.clean import Page
from jarvis.knowledge.index import load_pages

log = logging.getLogger(__name__)

CALIBRATION = Path(__file__).resolve().parents[2] / "data" / "maps" / "calibration.json"
FILE_URL = "https://horizonffxi.wiki/Special:FilePath/"

_GRID = re.compile(r"(?<![\w-])([A-P])-(1[0-6]|[1-9])(?![\w-])")
_LINK = re.compile(r"\[\[([^\]|#]+)(?:#[^\]|]*)?(?:\|[^\]]*)?\]\]")
_SECTION = re.compile(r'<section begin="([^"]+)"\s*/>\s*(.*?)\s*<section end=', re.S)


def find_grid_refs(text: str) -> list[str]:
    out: list[str] = []
    for m in _GRID.finditer(text or ""):
        ref = f"{m.group(1)}-{m.group(2)}"
        if ref not in out:
            out.append(ref)
    return out


# ---------------------------------------------------------------- parsing

def _links(text: str) -> list[str]:
    return [m.strip() for m in _LINK.findall(text) if not m.lower().startswith(("file:", "category:"))]


def _loc(tpl) -> tuple[str, str]:
    """{{Location|Zone|map=..|C-8}} -> (zone, cell)."""
    pos = [str(p.value).strip() for p in tpl.params if not p.showkey]
    zone = pos[0] if pos else ""
    cell = next((c for c in pos[1:] if _GRID.fullmatch(c)), "")
    return zone, cell


def _templates(code, *prefixes):
    for t in code.filter_templates(recursive=True):
        n = str(t.name).strip().lower()
        if any(n.startswith(p) for p in prefixes):
            yield t


def _param(tpl, key: str) -> str:
    for p in tpl.params:
        if str(p.name).strip().lower() == key:
            return str(p.value).strip()
    return ""


def _fishing(page: Page) -> list[tuple[str, str, str]]:
    rows: list[tuple[str, str, str]] = []
    code = mwp.parse(page.text_wiki)
    for tpl in _templates(code, "fishing"):
        if str(tpl.name).strip().lower() != "fishing":
            continue
        for li in re.findall(r"<li[^>]*>(.*?)</li>", _param(tpl, "location"), re.S):
            sub = mwp.parse(li)
            locs = list(_templates(sub, "location"))
            if locs:
                zone, cell = _loc(locs[0])
            else:
                ls = _links(li)
                zone, cell = (ls[0] if ls else ""), ""
            if zone:
                rows.append((page.title, zone, cell))
    return rows


def _drops(page: Page) -> list[tuple[str, str, str, str]]:
    rows: list[tuple[str, str, str, str]] = []
    text = page.text_wiki
    # monster page: table with Zone / Level / Drops / Steal / Spawns / Notes
    m = re.search(r'\{\|\s*class="mobs[^"]*"(.*?)\n\|\}', text, re.S)
    if m:
        for block in re.split(r"\n\|-+[^\n]*", m.group(1)):
            cells: list[str] = []
            for line in block.split("\n"):
                if line.startswith("!") or line.startswith("|}"):
                    continue
                if line.startswith("|"):
                    cells.append(line[1:])
                elif cells:
                    cells[-1] += "\n" + line
            if len(cells) < 3:
                continue
            zl = _links(cells[0])
            if not zl:
                continue
            for item in re.findall(r"^\*\s*\[\[([^\]|#]+)", cells[2], re.M):
                rows.append((item.strip(), page.title, zl[0], ""))
    # zone page: {{TableMobLine-*| Name= .. | Drop= [[A]]<br>[[B]] }}
    for tpl in _templates(mwp.parse(text), "tablemobline"):
        mob = re.sub(r"\[\[|\]\]", "", _param(tpl, "name")).strip()
        for item in _links(_param(tpl, "drop")):
            if mob:
                rows.append((item, mob, page.title, ""))
    return rows


def _npcs(page: Page) -> list[tuple[str, str, str]]:
    rows: list[tuple[str, str, str]] = []
    code = mwp.parse(page.text_wiki)
    for tpl in _templates(code, "npc"):
        if str(tpl.name).strip().lower().split("|")[0] not in ("npc", "npc|nd"):
            continue
        locs = list(_templates(mwp.parse(_param(tpl, "location")), "location"))
        name = _param(tpl, "name") or page.title
        if locs:
            zone, cell = _loc(locs[0])
            rows.append((name, zone, cell))
    for tpl in _templates(code, "tablenpcline"):  # zone page lists NPCs of that zone
        ls = _links(_param(tpl, "name"))
        name = ls[0] if ls else re.sub(r"\[\[|\]\]", "", _param(tpl, "name")).strip()
        cell = next(iter(find_grid_refs(_param(tpl, "coordinates"))), "")
        if name:
            rows.append((name, page.title, cell))
    # merchant tables: | [[Name]] || {{Location|Zone|C-8}} |
    for block in re.findall(r'\{\|\s*class="npc-table.*?\n\|\}', page.text_wiki, re.S):
        for row in re.split(r"\n\|-+[^\n]*", block):
            locs = list(_templates(mwp.parse(row), "location"))
            names = _links(row.split("{{Location")[0])
            if locs and names:
                zone, cell = _loc(locs[0])
                rows += [(n, zone, cell) for n in names]
    return rows


def _maps(page: Page) -> list[tuple[str, str, str]]:
    if not page.title.endswith("/Maps"):
        return []
    zone = page.title[: -len("/Maps")]
    out = []
    for idx, fname in _SECTION.findall(page.text_wiki):
        fname = fname.strip()
        if fname:
            out.append((zone, idx.strip(), FILE_URL + fname.replace(" ", "_")))
    return out


# ---------------------------------------------------------------- build

_SCHEMA = """
DROP TABLE IF EXISTS fishing; DROP TABLE IF EXISTS drops;
DROP TABLE IF EXISTS npc; DROP TABLE IF EXISTS zone_maps;
CREATE TABLE fishing(fish TEXT, zone TEXT, cells TEXT);
CREATE TABLE drops(item TEXT, mob TEXT, zone TEXT, cells TEXT);
CREATE TABLE npc(name TEXT, zone TEXT, cells TEXT);
CREATE TABLE zone_maps(zone TEXT, map_index TEXT, image_url TEXT);
CREATE INDEX i_fish ON fishing(fish); CREATE INDEX i_drop ON drops(item);
CREATE INDEX i_npc ON npc(name);
"""


def build_facts(pages_dir: Path, db_path: Path) -> int:
    """Rebuild the facts tables from the page JSON files; returns the total row count.

    Built into a temp DB, then swapped in whole, so a lookup reading the live DB never sees
    empty tables. os.replace is atomic; where it is refused (Windows, while a lookup holds
    the file open) the temp DB is copied over the live one with SQLite's backup API, in one
    step. The caller reopens its lookup afterwards (main._swap_map_lookup)."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = db_path.with_name(db_path.name + ".tmp")
    tmp.unlink(missing_ok=True)
    con = sqlite3.connect(tmp)
    try:
        n = _fill(con, pages_dir)
    finally:
        con.close()
    dbswap.swap_in(tmp, db_path)
    return n


def _fill(con: sqlite3.Connection, pages_dir: Path) -> int:
    con.executescript(_SCHEMA)
    seen: dict[str, set] = {"fishing": set(), "drops": set(), "npc": set(), "zone_maps": set()}

    def add(table: str, row: tuple) -> None:
        if row not in seen[table]:
            seen[table].add(row)
            con.execute(f"INSERT INTO {table} VALUES ({','.join('?' * len(row))})", row)

    for page in load_pages(pages_dir):
        try:
            for r in _fishing(page):
                add("fishing", r)
            for r in _drops(page):
                add("drops", r)
            for r in _npcs(page):
                add("npc", r)
            for r in _maps(page):
                add("zone_maps", r)
        except Exception as e:  # noqa: BLE001 - one bad page must not stop the build
            log.debug("skipping page %r: %s", page.title, e)
    con.commit()
    return sum(len(v) for v in seen.values())


# ---------------------------------------------------------------- lookup

_STOP = set("""where do does did how can could should would i we you me my the a an to of in on at for
find finds fish fishing fished catch buy sell get got drop drops is are was what which who
there here some any about tell show map location locate place near from with and or please jarvis
ou où comment peut peux puis je tu on le la les un une des du de dans sur pour trouver trouve
pêcher pecher pêche peche acheter achète achete obtenir avoir est sont quel quelle quoi qui montre
carte endroit lieu vendeur marchand monstre monstres npc pnj""".split())


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s.lower())
    return "".join(c for c in s if not unicodedata.combining(c))


_STOP_N = {_norm(w) for w in _STOP}


def _candidates(question: str) -> list[str]:
    """Contiguous runs of non-question words, with all their sub-spans (longest first)."""
    words = re.findall(r"[\w']+", _norm(question).replace("\u2019", "'"))
    out: list[str] = []
    run: list[str] = []
    for w in words + [None]:
        if w is not None and w not in _STOP_N:
            run.append(w)
            continue
        for n in range(len(run), 0, -1):
            for i in range(len(run) - n + 1):
                out.append(" ".join(run[i:i + n]))
        run = []
    return [c for c in dict.fromkeys(out) if len(c) >= 4]


AMBIGUITY_MARGIN = 5


def _score(cand: str, name: str, known_words: frozenset[str] = frozenset()) -> float:
    """Similarity of a question n-gram to an entity name, 0 when not a match.
    Exact normalised match = 100. Otherwise whole-string ratio >= 80, or (multi-word, same word
    count) whole >= 70 and every word >= 50 ("mode carp" vs "moat carp" is 77.8 as a whole).
    A non-exact match is refused when a differing word of the question is itself a known
    name word ("moat crab" must not become "Moat Carp" when Crab is a real name word)."""
    if cand == name:
        return 100
    whole = fuzz.ratio(cand, name)
    cw, nw = cand.split(), name.split()
    ok = whole >= 80
    if not ok:
        ok = whole >= 70 and len(cw) == len(nw) >= 2 and all(
            fuzz.ratio(a, b) >= 50 for a, b in zip(cw, nw))
    if not ok:
        return 0
    if len(cw) == len(nw) >= 2 and any(a != b and a in known_words for a, b in zip(cw, nw)):
        return 0
    return whole


@dataclass(frozen=True)
class PinnedMarks(MapMarks):
    """MapMarks whose cells come from the player's pins (priority); the wiki cells of the same
    zone follow as secondary marks. `wiki` keeps the wiki result when it is in another zone.
    These marks are displayed silently in the Atlas."""
    pins: tuple = ()
    wiki: MapMarks | None = None


class _Facts:
    def __init__(self, db_path: Path, pins=None) -> None:
        self.pins = pins  # a jarvis.pins.PinStore (duck-typed: only .search is used)
        # read-only + shareable: the Answerer calls map_lookup from a worker thread
        self.con = sqlite3.connect(f"file:{Path(db_path).resolve()}?mode=ro", uri=True,
                                   check_same_thread=False)
        self._lock = threading.Lock()
        self.names: dict[str, list[tuple[str, str]]] = {}  # norm name -> [(kind, name)]
        for kind, sql in (("fishing", "SELECT DISTINCT fish FROM fishing"),
                          ("npc", "SELECT DISTINCT name FROM npc"),
                          ("drops", "SELECT DISTINCT item FROM drops UNION SELECT DISTINCT mob FROM drops")):
            for (n,) in self.con.execute(sql):
                if n and len(n) >= 4:
                    self.names.setdefault(_norm(n), []).append((kind, n))
        self._keys = list(self.names)
        self.known_words = frozenset(w for k in self._keys for w in k.split())
        self.zones = sorted((row[0] for row in self.con.execute(
            "SELECT zone FROM fishing UNION SELECT zone FROM npc UNION SELECT zone FROM drops "
            "UNION SELECT zone FROM zone_maps") if row[0]), key=len, reverse=True)

    def _zone_in(self, text):
        words = " " + re.sub(r"\W+", " ", _norm(text).replace("’", "").replace("'", "")) + " "
        return next((z for z in self.zones if " " + re.sub(
            r"\W+", " ", _norm(z).replace("'", "")).strip() + " " in words), None)

    def _pick(self, rows: list[tuple[str, str, str]]) -> MapMarks | None:
        """Prefer a zone with grid cells. Only send names from that zone to the atlas."""
        if not rows:
            return None
        with_cells = [r for r in rows if r[1]]
        zone = (with_cells or rows)[0][0]
        cells = [c for z, cs, _ in rows if z == zone for c in cs.split(",") if c]
        targets = tuple(dict.fromkeys(name for z, _, name in rows if z == zone and name))
        return MapMarks(zone, list(dict.fromkeys(cells)), targets=targets)

    def marks(self, kind: str, name: str, zone=None, spoken=None) -> MapMarks | None:
        q = {"fishing": "SELECT zone, cells, '' FROM fishing WHERE fish=?",
             "npc": "SELECT zone, cells, name FROM npc WHERE name=?",
             "drops": "SELECT zone, cells, mob FROM drops WHERE item=? OR mob=?"}[kind]
        args = (name, name) if kind == "drops" else (name,)
        with self._lock:
            rows = self.con.execute(q, args).fetchall()
        if zone:
            rows = [r for r in rows if r[0].casefold() == zone.casefold()]
        if spoken is not None:
            if kind == "drops":
                rows = [r for r in rows if r[2] and r[2].casefold() in spoken.casefold()]
            if not zone and len({r[0] for r in rows}) > 1:
                return None
        return self._pick(rows)

    def lookup(self, question: str, *, zone=None, spoken=None) -> MapMarks | None:
        requested = zone or self._zone_in(question)
        announced = self._zone_in(spoken) if spoken else None
        if requested and announced and requested.casefold() != announced.casefold():
            return None
        zone = requested or announced
        wiki, wiki_words = self._wiki_match(question, zone, spoken)
        found, pin_words = self.pins.search_span(question) if self.pins is not None else ([], 0)
        if zone:
            found = [p for p in found if p.zone.casefold() == zone.casefold()]
        if not found:
            return wiki
        zone = found[0].zone
        same = [p for p in found if p.zone.lower() == zone.lower()]
        pin_cells = [c for c in (p.cell for p in same) if c]
        if wiki is not None and pin_words < wiki_words:
            # the wiki entity is more specific than the pin label ("Carp" vs "Moat Carp"):
            # wiki first, pins of the wiki's own zone only as secondary marks
            sec = [p for p in found if p.zone.lower() == wiki.zone.lower()]
            if not sec:
                return wiki
            cells = list(wiki.cells) + [c for c in (p.cell for p in sec) if c]
            return PinnedMarks(wiki.zone, list(dict.fromkeys(cells)), tuple(sec), None, targets=wiki.targets)
        cells = pin_cells
        if wiki is not None and wiki.zone.lower() == zone.lower():
            cells += wiki.cells
        return PinnedMarks(zone, list(dict.fromkeys(cells)), tuple(same),
                           wiki if wiki is not None and wiki.zone.lower() != zone.lower() else None)

    def _wiki_lookup(self, question: str) -> MapMarks | None:
        return self._wiki_match(question)[0]

    def _wiki_match(self, question: str, zone=None, spoken=None) -> tuple[MapMarks | None, int]:
        """(marks, number of words of the question span that matched the entity)."""
        order = {"fishing": 0, "npc": 1, "drops": 2}
        scores: dict[str, float] = {}  # normalised name -> best score over all candidates
        spans: dict[str, tuple[float, int]] = {}  # name -> (best score, words of that span)
        for cand in _candidates(question):
            nwords = len(cand.split())
            if cand in self.names:
                scores[cand] = 100
                spans[cand] = max(spans.get(cand, (0, 0)), (100, nwords))
                continue
            for nname, _s, _i in process.extract(cand, self._keys, scorer=fuzz.ratio,
                                                 score_cutoff=70, limit=None):
                sc = _score(cand, nname, self.known_words)
                if sc:
                    scores[nname] = max(scores.get(nname, 0), sc)
                    spans[nname] = max(spans.get(nname, (0, 0)), (sc, nwords))
        if not scores:
            return None, 0
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], -len(kv[0])))
        best_name, best_score = ranked[0]
        if best_score < 100:
            if any(sc >= best_score - AMBIGUITY_MARGIN for _n, sc in ranked[1:]):
                return None, 0  # two plausible entities: no map beats a wrong map
        kind, real = min(self.names[best_name], key=lambda e: order[e[0]])
        return self.marks(kind, real, zone, spoken), spans[best_name][1]


def lookup(question: str, db_path: Path, pins=None) -> MapMarks | None:
    return make_map_lookup(db_path, pins)(question)


def make_map_lookup(db_path: Path, pins=None) -> Callable[[str], MapMarks | None]:
    """pins: optional PinStore; a pin whose label matches the question wins over the wiki."""
    facts = _Facts(Path(db_path), pins)
    return facts.lookup


# ---------------------------------------------------------------- grid geometry

def _calibration(path: Path | None = None) -> dict:
    try:
        return json.loads(Path(path or CALIBRATION).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def grid_config(zone: str, calibration: Path | None = None) -> dict:
    """cols, rows, x0, y0, x1, y1 (fractions of the image) of a zone's grid."""
    cal = _calibration(calibration)
    cfg = {"cols": 15, "rows": 15, "x0": 0.0, "y0": 0.0, "x1": 1.0, "y1": 1.0}
    cfg.update(cal.get("default", {}))
    cfg.update(cal.get(zone, {}))
    return cfg


def cell_rect(zone: str, ref: str, calibration: Path | None = None
              ) -> tuple[float, float, float, float] | None:
    """Grid ref ('F-8') -> (x0, y0, x1, y1) as fractions of the map image; None if off-grid."""
    m = _GRID.fullmatch(ref.strip())
    if not m:
        return None
    cfg = grid_config(zone, calibration)
    col, row = ord(m.group(1)) - ord("A"), int(m.group(2)) - 1
    if col >= cfg["cols"] or row >= cfg["rows"]:
        return None
    w = (cfg["x1"] - cfg["x0"]) / cfg["cols"]
    h = (cfg["y1"] - cfg["y0"]) / cfg["rows"]
    return (cfg["x0"] + col * w, cfg["y0"] + row * h, cfg["x0"] + (col + 1) * w, cfg["y0"] + (row + 1) * h)
