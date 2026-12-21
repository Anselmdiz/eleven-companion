"""Fetch the rank-2 reference corpora (BG-Wiki mechanics, FF Wiki lore) and import them
into the local index: `python -m jarvis.knowledge.reference_import [--force]`.
Pages go to <data_dir>/wiki/ (same folder as the Horizon pages), the index is
<data_dir>/wiki.db. Both fetches are incremental (nothing within 24 h unless --force)."""
from __future__ import annotations

import sys
from pathlib import Path

from jarvis.config import load_config
from jarvis.knowledge import bgwiki_mechanics, ffwiki_lore
from jarvis.knowledge.index import WikiIndex, ensure_index, ollama_embedder
from jarvis.logs import get_logger

log = get_logger(__name__)


def reclean_cached(pages_dir: Path) -> dict:
    """Offline: rename the saved rank-2 pages to their "(BG-Wiki)" / "(FF Wiki)" titles and
    re-apply the section filters to the cached text (no network)."""
    import json
    from jarvis.knowledge.mw_pages import migrate_titles
    n = {"renamed": migrate_titles(pages_dir, "bgwiki", bgwiki_mechanics.TITLE_SUFFIX)
         + migrate_titles(pages_dir, "lore", ffwiki_lore.TITLE_SUFFIX)}
    for f in Path(pages_dir).glob("bgwiki_*.json"):
        d = json.loads(f.read_text(encoding="utf-8"))
        d["text_wiki"] = bgwiki_mechanics.filter_post75(
            bgwiki_mechanics.flatten_tables(d["text_wiki"]), d["title"])[0]
        f.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    for f in Path(pages_dir).glob("lore_*.json"):
        d = json.loads(f.read_text(encoding="utf-8"))
        d["text_wiki"] = ffwiki_lore.keep_lore_sections(d["text_wiki"])
        f.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    return n


def run(data_dir: Path, embed, force: bool = False) -> dict:
    pages_dir = Path(data_dir) / "wiki"
    mech = bgwiki_mechanics.fetch_mechanics(None, pages_dir, force=force)
    lore = ffwiki_lore.fetch_lore(None, pages_dir, force=force)
    ix = ensure_index(pages_dir, Path(data_dir) / "wiki.db", embed)
    n_m = bgwiki_mechanics.import_into_index(ix, pages_dir)
    n_l = ffwiki_lore.import_into_index(ix, pages_dir)
    return {"mechanics_pages": len(mech.fetched) + len(mech.unchanged), "mechanics_missing": mech.missing,
            "lore_pages": len(lore.fetched) + len(lore.unchanged), "lore_missing": lore.missing,
            "mechanics_chunks": n_m, "lore_chunks": n_l}


def main(argv: list[str]) -> int:
    cfg = load_config(Path(__file__).resolve().parents[2] / "config.toml")
    embed = ollama_embedder(cfg.ollama_url, cfg.embed_model)
    print(run(cfg.data_dir, embed, force="--force" in argv))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
