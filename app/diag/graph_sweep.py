"""Graph sweep: asks the typical questions for every entity of the real graph.db and reports
what Eleven Companion would do (understood? right entity? an answer? suspicious ranking? time).

    python -m diag.graph_sweep                        (graph of the installed Eleven Companion)
    python -m diag.graph_sweep --graph path/graph.db --out report.txt --sample 2000

    python -m diag.graph_sweep --llm [--model qwen3:8b]   (also: how well the AI sorts questions)

Reads graph.db only (and, with --llm, asks the local Ollama): nothing written except the report."""
from __future__ import annotations

import argparse
import os
import random
import re
import sys
import time
from pathlib import Path

from jarvis import graph_answers as ga
from jarvis.graph import facts

PLAYER = ga.Player(30, "WHM", {"WHM": 30}, {}, None)  # fishing unknown on purpose
EXAMPLES = 12
QUESTIONS = {
    "fish_where": ("Où est-ce que je peux pêcher {n} ?", "Where can I fish {n}?"),
    "obtain": ("Où est-ce que je peux trouver {n} ?", "Where can I get {n}?"),
    "about": ("Parle-moi de {n}", "Tell me about {n}"),
    "danger": ("Est-ce que {n} est dangereux ?", "Is {n} dangerous?"),
}


def misheard(name: str) -> str:
    """What speech-to-text often gives: lower case, no apostrophes or hyphens (the sign of
    +1 / -1 is kept: Whisper writes it)."""
    return re.sub(r"\s+", " ", re.sub(r"['’]|-(?!\d)", "", name.lower())).strip()


def _pool(g, sample: int, rnd: random.Random) -> dict[str, list[tuple[str, str]]]:
    rows = g._q("SELECT id, kind, name FROM entity WHERE page_title != ''")
    fished = {r[0] for r in g._q("SELECT DISTINCT src FROM edge WHERE rel='fished_in'")}
    by = {"fish_where": [(i, n) for i, k, n in rows if i in fished],
          "obtain": [(i, n) for i, k, n in rows if k == "item" and i not in fished],
          "about": [(i, n) for i, k, n in rows if k in ("item", "mob", "npc", "quest", "zone")],
          "danger": [(i, n) for i, k, n in rows if k == "zone"]}
    return {k: rnd.sample(v, min(sample, len(v))) for k, v in by.items()}


def _new_check() -> dict:
    return {"asked": 0, "understood": 0, "right_entity": 0, "answered": 0, "errors": 0,
            "misheard_ok": 0, "misheard_asked": 0, "suspicious": 0, "ms_max": 0.0, "ms_total": 0.0,
            "examples": {"not_understood": [], "wrong_entity": [], "no_answer": [], "error": [],
                         "misheard_missed": [], "suspicious": []}}


def _note(c: dict, key: str, text: str) -> None:
    if len(c["examples"][key]) < EXAMPLES:
        c["examples"][key].append(text)


def _suspicious(g, intent: str, r) -> str:
    if intent not in ("fish_where", "obtain") or not r.map_zone:
        return ""
    if ga.danger_tier(g, r.map_zone, PLAYER.level) == 2:
        return f"dangerous first: {r.map_zone}"
    return ""


def sweep(g, sample: int = 1000, seed: int = 7) -> dict:
    rnd = random.Random(seed)
    checks = {k: _new_check() for k in QUESTIONS}
    for intent, ents in _pool(g, sample, rnd).items():
        c = checks[intent]
        for n, (eid_, name) in enumerate(ents):
            lang = "fr" if n % 2 == 0 else "en"
            q = QUESTIONS[intent][0 if lang == "fr" else 1].format(n=name)
            c["asked"] += 1
            t0 = time.perf_counter()
            try:
                asked = ga.understand(q, lang, g, [name], None)
                r = ga.reply(g, asked, PLAYER, lang) if asked else None
            except Exception as e:  # noqa: BLE001
                c["errors"] += 1
                _note(c, "error", f"{q} -> {type(e).__name__}: {e}")
                continue
            ms = (time.perf_counter() - t0) * 1000
            c["ms_total"] += ms
            c["ms_max"] = max(c["ms_max"], ms)
            if asked is None or asked.intent != intent:
                _note(c, "not_understood", f"{q} -> {asked.intent if asked else None}")
                continue
            c["understood"] += 1
            if asked.entity_id != eid_:
                _note(c, "wrong_entity", f"{q} -> {asked.entity_name}")
                continue
            c["right_entity"] += 1
            if r is None or not r.say:
                _note(c, "no_answer", q)
                continue
            c["answered"] += 1
            why = _suspicious(g, intent, r)
            if why:
                c["suspicious"] += 1
                _note(c, "suspicious", f"{q} -> {why} | {r.say[0]}")
            if n % 5 == 0:  # misheard: no index title, the name matcher alone
                c["misheard_asked"] += 1
                spoken = QUESTIONS[intent][0 if lang == "fr" else 1].format(n=misheard(name))
                try:
                    a2 = ga.understand(spoken, lang, g, [], None)
                except Exception as e:  # noqa: BLE001
                    a2 = None
                    _note(c, "error", f"{spoken} -> {type(e).__name__}: {e}")
                if a2 is not None and a2.entity_id == eid_:
                    c["misheard_ok"] += 1
                else:
                    _note(c, "misheard_missed", f"{spoken} -> {a2.entity_name if a2 else None}")
    return {"checks": checks, "sample": sample}


def render(rep: dict) -> str:
    out = ["Graph sweep (Eleven Companion)", f"sample per question type: {rep['sample']}", ""]
    for intent, c in rep["checks"].items():
        n = c["asked"] or 1
        out.append(f"== {intent}: {c['asked']} asked | understood {c['understood']} | right entity "
                   f"{c['right_entity']} | answered {c['answered']} ({100 * c['answered'] // n} %) | "
                   f"errors {c['errors']} | suspicious {c['suspicious']} | misheard "
                   f"{c['misheard_ok']}/{c['misheard_asked']} | avg {c['ms_total'] / n:.1f} ms, "
                   f"max {c['ms_max']:.0f} ms")
        for k, ex in c["examples"].items():
            if ex:
                out.append(f"  {k}:")
                out += [f"    - {e}" for e in ex]
        out.append("")
    return "\n".join(out)


# step 3: questions the AI must sort (question, accepted intents, expected entity or "")
REFERENCE: list[tuple[str, frozenset, str]] = [
    ("Où est-ce que je peux pêcher la Moat Carp ?", frozenset({"fish_where"}), "Moat Carp"),
    ("Ou est-ce que je peux pécher la mouhatt-carpe ?", frozenset({"fish_where"}), "Moat Carp"),
    ("Je peux me lister tous les endroits où on peut trouver des Moat Carp",
     frozenset({"list_places", "fish_where"}), "Moat Carp"),
    ("où se trouvent les Moat Carp", frozenset({"fish_where", "obtain", "about", "list_places"}), "Moat Carp"),
    ("Moat Carp", frozenset({"fish_where", "obtain", "about"}), "Moat Carp"),
    ("c'est où qu'on choppe la moat carp", frozenset({"fish_where", "obtain"}), "Moat Carp"),
    ("quel est mon job principale", frozenset({"self"}), ""),
    ("et quel est mon job principal uniquement", frozenset({"self"}), ""),
    ("Combien j'ai de Gils enregistré ?", frozenset({"self"}), ""),
    ("c'est quoi un skillchain", frozenset({"explain"}), ""),
    ("Comment je fabrique une Bronze Sword ?", frozenset({"craft", "obtain"}), "Bronze Sword"),
    ("quelle est la meilleure arme pour moi et où je la trouve", frozenset({"multi"}), ""),
    ("est-ce que West Ronfaure est dangereux pour moi", frozenset({"danger"}), "West Ronfaure"),
    ("merci Eleven Companion", frozenset({"chat"}), ""),
]
_WHERE_OK = {"fish_where", "obtain", "about", "list_places"}
FREE = {  # free wordings per entity kind, with the intents that answer them
    # any "where" intent is answered the same way: graph_asked lets the entity decide
    "fish": (("c'est où que je trouve {n}", _WHERE_OK), ("{n} ?", _WHERE_OK), ("je cherche des {n}", _WHERE_OK)),
    "item": (("c'est où que je trouve {n}", _WHERE_OK), ("{n} ?", _WHERE_OK), ("je cherche un {n}", _WHERE_OK)),
    "mob": (("c'est quoi {n}", _WHERE_OK), ("il est où le {n}", _WHERE_OK)),
}


def _free_cases(g, sample: int, rnd: random.Random) -> list[tuple[str, frozenset, str]]:
    pools = {
        "fish": [r[0] for r in g._q("SELECT DISTINCT e.name FROM entity e JOIN edge d ON d.src=e.id "
                                    "WHERE d.rel='fished_in'")],
        "item": [r[0] for r in g._q("SELECT name FROM entity WHERE kind='item'")],
        "mob": [r[0] for r in g._q("SELECT name FROM entity WHERE kind='mob'")],
    }
    out = []
    for kind, names_ in pools.items():
        for n in rnd.sample(names_, min(sample, len(names_))):
            tpl, intents = rnd.choice(FREE[kind])
            out.append((tpl.format(n=n), frozenset(intents), n))
    return out


def llm_sweep(translator, g, cases=None, sample: int = 20, seed: int = 7) -> dict:
    """How the AI sorts questions: right intent, right entity (after verification), time."""
    from jarvis.understand import verified_ids
    from jarvis.graph.store import eid
    if cases is None:
        cases = REFERENCE + _free_cases(g, sample, random.Random(seed))
    rep = {"asked": 0, "intent_ok": 0, "entity_asked": 0, "entity_ok": 0, "failed": 0,
           "ms": [], "misses": []}
    for q, intents, ent in cases:
        rep["asked"] += 1
        u = translator.translate(q, "fr", "Player: WHM 30", None)
        if u is None:
            rep["failed"] += 1
            rep["misses"].append(f"{q} -> no answer")
            continue
        rep["ms"].append(u.ms)
        ok_i = u.intent in intents
        rep["intent_ok"] += ok_i
        ok_e = True
        if ent:
            rep["entity_asked"] += 1
            ids = verified_ids(g, u.names)
            want = {eid(k, ent) for k in ("item", "mob", "npc", "zone", "key_item")}
            ok_e = bool(ids) and ids[0] in want
            rep["entity_ok"] += ok_e
        if not (ok_i and ok_e):
            rep["misses"].append(f"{q} -> {u.intent} {list(u.names)}")
    ms = rep.pop("ms")
    rep["avg_ms"] = round(sum(ms) / len(ms)) if ms else None
    rep["max_ms"] = round(max(ms)) if ms else None
    return rep


def render_llm(rep: dict) -> str:
    n = rep["asked"] or 1
    out = [f"== AI sorting: {rep['asked']} asked | intent {rep['intent_ok']}/{rep['asked']} "
           f"({100 * rep['intent_ok'] // n} %) | entity {rep['entity_ok']}/{rep['entity_asked']} | "
           f"no answer {rep['failed']} | avg {rep['avg_ms']} ms, max {rep['max_ms']} ms"]
    if rep["misses"]:
        out.append("  misses:")
        out += [f"    - {m}" for m in rep["misses"][:40]]
    return "\n".join(out) + "\n"


def _default_graph() -> Path:
    local = os.environ.get("LOCALAPPDATA")
    cands = ([Path(local) / "Eleven Companion" / "data" / "graph.db"] if local else []) + \
        [Path(__file__).resolve().parents[1] / "data" / "graph.db"]
    return next((p for p in cands if p.exists()), cands[0])


def main(argv=None) -> int:
    from jarvis.graph.query import Graph
    ap = argparse.ArgumentParser(description="Eleven Companion graph sweep")
    ap.add_argument("--graph", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--sample", type=int, default=1000)
    ap.add_argument("--llm", action="store_true", help="also measure how the AI sorts questions (Ollama)")
    ap.add_argument("--model", default="qwen3:8b")
    ap.add_argument("--ollama", default="http://127.0.0.1:11434")
    a = ap.parse_args(argv)
    path = a.graph or _default_graph()
    if not path.exists():
        print(f"graph.db introuvable : {path}")
        return 1
    g = Graph(path)
    try:
        t0 = time.perf_counter()
        text = render(sweep(g, a.sample)) + f"\ntotal {time.perf_counter() - t0:.0f} s\n"
        if a.llm:
            from jarvis.llm import LLM
            from jarvis.understand import Translator
            print("Questions posées à l'IA… (environ 1 minute)")
            text += "\n" + render_llm(llm_sweep(Translator(LLM(a.ollama, a.model)), g))
    finally:
        g.close()
    out = a.out or Path.home() / "Desktop" / "jarvis-graph-sweep.txt"
    out.write_text(text, encoding="utf-8")
    print(text)
    print(f"Rapport écrit dans {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
