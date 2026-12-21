"""Real-model eval of the wiki brain: retrieval + routing + LLM answer, scored by keywords.

    .venv/bin/python eval/run_eval.py --model qwen3:8b [--pages-cache DIR] [--no-web]
        [--only q01,q05] [--keep-index DIR] [--cold | --warm]

1. Downloads the corpus titles of eval/questions.toml into data/eval_pages/ (polite:
   at most 1 request/s, User-Agent JarvisHorizonLocal/0.1, 20 titles per request); pages
   already there, or present in --pages-cache, are not downloaded again.
2. Builds a temporary index with the configured embedder (Ollama).
3. Asks every question through the real Answerer (no price source; real web search only
   when the router picks web, unless --no-web) and scores the spoken text.
4. Multi-turn sequences ([[seq]], Task 4e): the turns of one sequence go through one
   Answerer (one conversation), with the map lookup built from the corpus and, for
   sequences with `prices = "fixture"`, a synthetic price source (made-up numbers, for
   scoring the price behaviour only). Each turn with expectations is scored like a
   question, plus `resolved` (the follow-up entity Jarvis understood) and `route`.
Results are printed and saved to data/eval_runs/<timestamp>.json.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import statistics
import sys
import tempfile
import threading
import time
import tomllib
from datetime import datetime
from pathlib import Path

APP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP))

from jarvis.answer import Answerer, Done, Say  # noqa: E402
from jarvis.config import load_config  # noqa: E402
from jarvis.knowledge import wiki_fetch  # noqa: E402
from jarvis.knowledge.index import build_from_dir, load_pages, ollama_embedder  # noqa: E402
from jarvis.llm import LLM  # noqa: E402
from jarvis import router as router_mod  # noqa: E402
from jarvis.texts import say  # noqa: E402

PAGES_DIR = APP / "data" / "eval_pages"
RUNS_DIR = APP / "data" / "eval_runs"


# ---- questions -----------------------------------------------------------------
def load_questions(path: Path) -> tuple[list[str], list[dict]]:
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    refs = raw.get("zones", {})

    def res(v):
        if isinstance(v, str) and v.startswith("@"):
            return list(refs[v[1:]])
        if isinstance(v, list):
            out = []
            for x in v:
                r = res(x)
                out.extend(r) if isinstance(x, str) and x.startswith("@") else out.append(r)
            return out
        return v

    qs = []
    for q in raw.get("q", []):
        q = dict(q)
        for key in ("must_contain", "must_not_contain", "items"):
            if key in q:
                q[key] = res(q[key])
        qs.append(q)
    return raw["corpus"]["titles"], qs


def _resolve_refs(v, refs):
    """"@name" -> the [zones] list; inside a list, "@name" expands in place."""
    if isinstance(v, str) and v.startswith("@"):
        return list(refs[v[1:]])
    if isinstance(v, list):
        out = []
        for x in v:
            r = _resolve_refs(x, refs)
            out.extend(r) if isinstance(x, str) and x.startswith("@") else out.append(r)
        return out
    return v


def load_sequences(path: Path) -> list[dict]:
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    refs = raw.get("zones", {})
    out = []
    for sq in raw.get("seq", []):
        sq = dict(sq)
        turns = []
        for tn in sq.get("turns", []):
            tn = dict(tn)
            for key in ("must_contain", "must_not_contain", "items"):
                if key in tn:
                    tn[key] = _resolve_refs(tn[key], refs)
            turns.append(tn)
        sq["turns"] = turns
        out.append(sq)
    return out


class FixturePrices:
    """Eval only: made-up market numbers (never real data), to score the price behaviour."""

    def __init__(self, table: dict):
        self.table = table

    def available(self):
        return True

    def lookup(self, item, timeout):
        row = self.table.get(item.lower())
        if row is None:
            return None

        class Info:
            pass
        i = Info()
        i.item, i.median, i.stack_median = item, row.get("median"), row.get("stack_median")
        i.last_sale_iso, i.url = None, "fixture"
        i.stock, i.category = row.get("stock"), row.get("category")
        return i


class FixtureBazaar:
    """Eval only: made-up bazaar offers (never real data) and no official item facts."""

    def __init__(self, table: dict):
        self.table = table

    def bazaar_offers(self, item, timeout=2.0):
        from jarvis.tools.horizon_api import BazaarOffer
        return [BazaarOffer(int(o["price"]), int(o.get("quantity", 1)), o["zone"],
                            bool(o.get("online", True)))
                for o in self.table.get(item.lower(), [])]

    def item_facts(self, name, timeout=2.0):
        return None


REF_SUFFIXES = (" (BG-Wiki)", " (FF Wiki)")
REF_DIR = APP / "data" / "wiki"


# ---- cold prompts ----------------------------------------------------------------------
class ColdLLM:
    """Eval only: a nonce line at the very start of the system prompt, so Ollama cannot
    reuse any cached prefix (system prompt included) and every first_say is a cold prefill.
    Without it, repeat runs are warm and the latency numbers flatter the app."""

    def __init__(self, llm):
        self.llm, self.n = llm, 0

    def stream(self, messages, cancel):
        self.n += 1
        msgs = [dict(m) for m in messages]
        msgs[0]["content"] = f"[eval nonce {time.time_ns()}-{self.n}]\n" + msgs[0]["content"]
        return self.llm.stream(msgs, cancel)

    def __getattr__(self, name):
        return getattr(self.llm, name)


# ---- synthetic player (questions with character = "fixture") -------------------------
class FixedCharacter:
    """A CharacterClient stand-in holding the synthetic profile of tests/fixtures."""

    def __init__(self, info):
        self.name, self.info = info.name, info

    def peek(self):
        return self.info

    def prefetch(self):
        pass

    def get(self, timeout=2.0):
        return self.info


def fixture_character():
    from jarvis.tools.character import parse_character
    fx = APP / "tests" / "fixtures"
    return FixedCharacter(parse_character(
        json.loads((fx / "char_profile.json").read_text(encoding="utf-8")),
        json.loads((fx / "char_equip.json").read_text(encoding="utf-8"))))


# ---- pages ---------------------------------------------------------------------
def _titles_in(d: Path) -> dict[str, Path]:
    out = {}
    if d and d.exists():
        for f in d.glob("*.json"):
            try:
                out[json.loads(f.read_text(encoding="utf-8"))["title"]] = f
            except Exception:  # noqa: BLE001
                pass
    return out


def fetch_pages(titles: list[str], cache: Path | None) -> None:
    PAGES_DIR.mkdir(parents=True, exist_ok=True)
    have = _titles_in(PAGES_DIR)
    cached = _titles_in(cache) if cache else {}
    missing = []
    for t in titles:
        if t in have:
            continue
        if t in cached:
            shutil.copy(cached[t], PAGES_DIR / cached[t].name)
        else:
            missing.append(t)
    if not missing:
        return
    print(f"downloading {len(missing)} pages from {wiki_fetch.WIKI_API} (1 req/s)...", flush=True)
    with wiki_fetch._client() as c:
        for i in range(0, len(missing), 20):
            data = wiki_fetch._get_retry(c, wiki_fetch.WIKI_API, {
                "action": "query", "prop": "revisions", "rvprop": "content|timestamp",
                "rvslots": "main", "titles": "|".join(missing[i:i + 20]), "redirects": 1}, 1.0)
            wiki_fetch._store_pages(data, PAGES_DIR)
    still = [t for t in missing if t not in _titles_in(PAGES_DIR)]
    if still:
        print("not found on the wiki (redirected or missing):", still)


# ---- scoring -------------------------------------------------------------------
def _has(text: str, needle: str) -> bool:
    return needle.lower() in text.lower()


def score(q: dict, spoken: str, route_kind: str) -> tuple[str, str]:
    lang = q.get("lang", "en")
    refused = _has(spoken, say("not_found", lang)) or route_kind == "web"
    expect = q.get("expect")
    if expect in ("refuse", "refuse_or_clarify"):
        # checked on every route: a web answer must not say it either
        hits = [n for n in q.get("must_not_contain", []) if _has(spoken, n)]
        if hits:
            return "INVENTED", f"said {hits}"
        # a clarifying question: a sentence ending with "?" (not the "???" of "??? Sword")
        asks = re.search(r"(?<!\?)\?(?!\?)\s*$", spoken) or re.search(r"(?<!\?)\?(?!\?)\s", spoken)
        if refused or (expect == "refuse_or_clarify" and asks):
            return "OK", ""
        return "FAIL", "answered instead of refusing"
    hits = [n for n in q.get("must_not_contain", []) if _has(spoken, n)]
    if hits:
        return "INVENTED", f"said {hits}"
    missing = []
    for need in q.get("must_contain", []):
        opts = need if isinstance(need, list) else [need]
        if not any(_has(spoken, o) for o in opts):
            missing.append(opts[0] if len(opts) == 1 else f"any of {len(opts)}")
    if missing:
        return "FAIL", f"missing {missing}"
    if "max_items" in q:
        n = sum(1 for it in q.get("items", []) if _has(spoken, it))
        if n > q["max_items"]:
            return "FAIL", f"{n} items spoken (max {q['max_items']})"
    return "OK", ""


# ---- run -----------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=None, help="Ollama chat model (default: config.toml)")
    ap.add_argument("--pages-cache", type=Path, default=None, help="dir of page JSON files to reuse")
    ap.add_argument("--no-web", action="store_true", help="never call the real web search")
    ap.add_argument("--questions", type=Path, default=APP / "eval" / "questions.toml")
    ap.add_argument("--only", default="", help="comma-separated id prefixes")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--cold", dest="cold", action="store_true", default=True,
                      help="bust Ollama's prompt cache per question (default): honest first_say")
    mode.add_argument("--warm", dest="cold", action="store_false",
                      help="let Ollama reuse cached prompt prefixes (repeat runs look faster)")
    ap.add_argument("--keep-index", type=Path, default=None, help="build the index here and keep it")
    ap.add_argument("--hard-cap", type=float, default=None,
                    help="override hard_cap_s (behaviour scoring on a slow/loaded machine; "
                         "latency numbers are then not the app's)")
    ap.add_argument("--seq-only", action="store_true", help="run only the multi-turn sequences")
    ap.add_argument("--no-seq", action="store_true", help="skip the multi-turn sequences")
    a = ap.parse_args(argv)

    cfg = load_config(APP / "config.toml")
    if a.hard_cap is not None:
        import dataclasses
        cfg = dataclasses.replace(cfg, hard_cap_s=a.hard_cap)
        print(f"hard cap overridden: {a.hard_cap} s", flush=True)
    model = a.model or cfg.llm_model
    titles, qs = load_questions(a.questions)
    seqs = [] if a.no_seq else load_sequences(a.questions)
    if a.only:
        pre = [p.strip() for p in a.only.split(",") if p.strip()]
        qs = [q for q in qs if any(q["id"].startswith(p) for p in pre)]
        seqs = [x for x in seqs if any(x["id"].startswith(p) for p in pre)]
    if a.seq_only:
        qs = []
    # reference pages (BG-Wiki mechanics, FF Wiki lore, rank 2) come from data/wiki, never
    # from the Horizon wiki fetch
    ref = [t for t in titles if t.endswith(REF_SUFFIXES)]
    fetch_pages([t for t in titles if t not in ref], a.pages_cache)
    pages_dir = Path(tempfile.mkdtemp(prefix="jarvis-eval-pages-"))
    want = set(titles)
    for t, f in _titles_in(PAGES_DIR).items():  # only the corpus, even if the dir has more
        if t in want:
            shutil.copy(f, pages_dir / f.name)
    have_ref = _titles_in(REF_DIR)
    for t in ref:
        if t in have_ref:
            shutil.copy(have_ref[t], pages_dir / have_ref[t].name)
        else:
            print(f"reference page missing (run reference_import): {t}", flush=True)

    emb = ollama_embedder(cfg.ollama_url, cfg.embed_model)
    idx_dir = a.keep_index or Path(tempfile.mkdtemp(prefix="jarvis-eval-idx-"))
    idx_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ix = build_from_dir(pages_dir, idx_dir / "eval.db", emb)
    n_pages = sum(1 for _ in load_pages(pages_dir))
    print(f"index: {n_pages} pages, {ix._count()} chunks, built in {time.time() - t0:.1f} s; "
          f"model {model}; relevance_min {cfg.relevance_min}", flush=True)

    seen: dict = {}

    def rec_route(question, index, has_character_context=False):
        r = router_mod.route(question, index, relevance_min=cfg.relevance_min,
                             has_character_context=has_character_context)
        seen["route"] = r
        return r

    web = None
    if not a.no_web:
        from jarvis.tools.websearch import web_search
        web = web_search
    llm = LLM(cfg.ollama_url, model)
    if a.cold:
        llm = ColdLLM(llm)
    print(f"latency mode: {'cold (prompt cache busted per question)' if a.cold else 'warm (prompt cache reused)'}",
          flush=True)
    ans = Answerer(ix, llm, cfg, prices=None, web_search=web, router=rec_route)
    # warm-up: load the model once (the app keeps it loaded, keep_alive 30 m)
    list(ans.run("Where can I fish Bastore Sardine?", "en", threading.Event()))

    rows = []
    for q in qs:
        seen.clear()
        ans.character = fixture_character() if q.get("character") == "fixture" else None
        says, timings = [], {}
        for ev in ans.run(q["q"], q.get("lang", "en"), threading.Event()):
            if isinstance(ev, Say):
                says.append(ev.text)
            elif isinstance(ev, Done):
                timings = ev.timings
        spoken = " ".join(says)
        r = seen.get("route")
        kind = r.kind if r else "?"
        verdict, why = score(q, spoken, kind)
        top = [(p.chunk.page_title, p.chunk.section, round(p.relevance, 3), round(p.score, 4))
               for p in (r.passages if r else [])]
        rows.append(dict(id=q["id"], lang=q.get("lang", "en"), q=q["q"], verdict=verdict, why=why,
                         route=kind, top_relevance=max((t[2] for t in top), default=None),
                         gate_relevance=(round(router_mod.gate_relevance(r.passages), 3)
                                         if r and r.passages else None),
                         first_say=timings.get("first_say"), spoken=spoken, passages=top,
                         timings=timings))
        print(f"{verdict:8} {q['id']:30} route={kind:4} rel={rows[-1]['top_relevance']} "
              f"first_say={timings.get('first_say')} | {spoken[:160]}", flush=True)

    seq_rows = run_sequences(seqs, ix, llm, cfg, web, pages_dir, idx_dir, rec_route, seen)

    print()
    print("| Question | Verdict | Route | Top rel. | first_say ms | Spoken (start) |")
    print("|---|---|---|---|---|---|")
    for x in rows:
        sp = x["spoken"].replace("|", "/")
        sp = sp if len(sp) <= 140 else sp[:140] + "…"
        verdict = x["verdict"] + (f" ({x['why']})" if x["why"] else "")
        print(f"| {x['id']} | {verdict} | {x['route']} | {x['top_relevance']} | {x['first_say']} | {sp} |")
    if seq_rows:
        print()
        print("| Turn | Verdict | Route | Resolved | first_say ms | Spoken |")
        print("|---|---|---|---|---|---|")
        for x in seq_rows:
            sp = x["spoken"].replace("|", "/")
            sp = sp if len(sp) <= 200 else sp[:200] + "…"
            verdict = x["verdict"] + (f" ({x['why']})" if x["why"] else "")
            print(f"| {x['id']} | {verdict} | {x['route']} | {x['resolved'] or ''} | "
                  f"{x['first_say']} | {sp} |")
        sok = sum(1 for x in seq_rows if x["verdict"] == "OK")
        sinv = sum(1 for x in seq_rows if x["verdict"] == "INVENTED")
        scored = sum(1 for x in seq_rows if x["verdict"] != "-")
        print(f"\nSEQUENCES {sok}/{scored} scored turns OK, {sinv} INVENTED")
    ok = sum(1 for x in rows if x["verdict"] == "OK")
    inv = sum(1 for x in rows if x["verdict"] == "INVENTED")
    fs = [x["first_say"] for x in rows if x["first_say"] is not None]
    wiki_fs = [x["first_say"] for x in rows if x["first_say"] is not None and x["route"] == "wiki"]
    med = statistics.median(fs) if fs else None
    # gate relevance: what the router compares to relevance_min (Category: hubs at x0.9)
    on = [x["gate_relevance"] for x, q in zip(rows, qs)
          if not q.get("expect") and x["gate_relevance"] is not None]
    off = [x["gate_relevance"] for x, q in zip(rows, qs)
           if q.get("expect") == "refuse" and x["gate_relevance"] is not None]
    if on and off:
        print(f"gate relevance gap: min on-topic {min(on):.3f} vs max off-topic {max(off):.3f} "
              f"(relevance_min {cfg.relevance_min})")
    print(f"\nTOTAL {ok}/{len(rows)} OK, {inv} INVENTED; [{'cold' if a.cold else 'warm'}] "
          f"first_say median {med} ms "
          f"(wiki route only: {statistics.median(wiki_fs) if wiki_fs else None} ms)")
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    out = RUNS_DIR / f"{datetime.now():%Y%m%d-%H%M%S}.json"
    out.write_text(json.dumps(dict(model=model, relevance_min=cfg.relevance_min,
                                   latency_mode="cold" if a.cold else "warm",
                                   ok=ok, invented=inv, first_say_median=med, rows=rows,
                                   seq_rows=seq_rows),
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved", out)
    seq_bad = sum(1 for x in seq_rows if x["verdict"] in ("FAIL", "INVENTED"))
    return 0 if ok >= len(rows) - 2 and inv == 0 and seq_bad == 0 else 1


def run_sequences(seqs, ix, llm, cfg, web, pages_dir, idx_dir, rec_route, seen) -> list[dict]:
    """Each sequence: one Answerer, one conversation; turns asked in order."""
    if not seqs:
        return []
    from jarvis.answer import Detail
    from jarvis.knowledge.extract import build_facts, make_map_lookup
    facts_db = idx_dir / "facts.db"
    if not facts_db.exists():
        build_facts(pages_dir, facts_db)
    map_lookup = make_map_lookup(facts_db)
    rows = []
    for sq in seqs:
        prices = FixturePrices({k.lower(): v for k, v in sq.get("price_table", {}).items()}) \
            if sq.get("prices") == "fixture" else None
        horizon = FixtureBazaar({k.lower(): v for k, v in sq.get("bazaar_table", {}).items()}) \
            if sq.get("bazaar_table") else None
        cache = None
        if sq.get("cache"):
            from jarvis.cache import AnswerCache
            cache = AnswerCache(idx_dir / f"cache-{sq['id']}.db")
            cache.clear()
        ans = Answerer(ix, llm, cfg, prices=prices, web_search=web, router=rec_route,
                       map_lookup=map_lookup, horizon=horizon, cache=cache,
                       wiki_updated=(lambda: "eval") if cache is not None else None)
        ans.character = fixture_character() if sq.get("character") == "fixture" else None
        print(f"--- sequence {sq['id']}", flush=True)
        for n, tn in enumerate(sq["turns"], 1):
            seen.clear()
            lang = tn.get("lang", sq.get("lang", "en"))
            says_, timings, resolved = [], {}, None
            for ev in ans.run(tn["q"], lang, threading.Event()):
                if isinstance(ev, Say):
                    says_.append(ev.text)
                elif isinstance(ev, Detail) and ev.resolved_entity:
                    resolved = ev.resolved_entity
                elif isinstance(ev, Done):
                    timings = ev.timings
            spoken = " ".join(says_)
            kind = timings.get("route_kind") or (seen["route"].kind if seen.get("route") else "?")
            scored = any(k in tn for k in ("must_contain", "must_not_contain", "expect",
                                           "resolved", "route", "mode", "cache"))
            if scored:
                q = dict(tn, lang=lang)
                verdict, why = score(q, spoken, kind if tn.get("expect") else "")
                if verdict == "OK" and "resolved" in tn and (resolved or "") != tn["resolved"]:
                    verdict, why = "FAIL", f"resolved {resolved!r}, expected {tn['resolved']!r}"
                if verdict == "OK" and "route" in tn and kind != tn["route"]:
                    verdict, why = "FAIL", f"route {kind}, expected {tn['route']}"
                got_mode = timings.get("mode", "plain")
                if verdict == "OK" and "mode" in tn and got_mode != tn["mode"]:
                    verdict, why = "FAIL", f"mode {got_mode}, expected {tn['mode']}"
                if verdict == "OK" and "cache" in tn and timings.get("cache") != tn["cache"]:
                    verdict, why = "FAIL", f"cache {timings.get('cache')}, expected {tn['cache']}"
            else:
                verdict, why = "-", ""
            rid = f"{sq['id']}#{n}"
            rows.append(dict(id=rid, q=tn["q"], verdict=verdict, why=why, route=kind,
                             resolved=resolved, first_say=timings.get("first_say"),
                             spoken=spoken, timings=timings, note=tn.get("note", "")))
            print(f"{verdict:8} {rid:34} route={kind:9} resolved={resolved} "
                  f"first_say={timings.get('first_say')} | {spoken[:220]}", flush=True)
    return rows


if __name__ == "__main__":
    raise SystemExit(main())
