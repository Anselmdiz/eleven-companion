from test_graph_facts import g  # noqa: F401

from diag import graph_sweep


def test_sweep_asks_every_kind_and_reports(g, tmp_path):
    rep = graph_sweep.sweep(g, sample=50, seed=1)
    assert rep["checks"]["fish_where"]["asked"] >= 1
    assert rep["checks"]["obtain"]["asked"] >= 3
    assert rep["checks"]["about"]["asked"] >= 3 and rep["checks"]["danger"]["asked"] >= 1
    fish = rep["checks"]["fish_where"]
    assert fish["answered"] == fish["asked"] and fish["errors"] == 0
    text = graph_sweep.render(rep)
    assert "fish_where" in text and "ms" in text
    out = tmp_path / "sweep.txt"
    graph_sweep.main(["--graph", str(g.path), "--out", str(out), "--sample", "20"])
    assert "Graph sweep" in out.read_text(encoding="utf-8")


def test_misheard_variant():
    assert graph_sweep.misheard("Ru'Aun Gardens") == "ruaun gardens"
    assert graph_sweep.misheard("Koga Chainmail +1") == "koga chainmail +1"  # Whisper keeps the sign
    assert graph_sweep.misheard("Koga Chainmail -1") == "koga chainmail -1"
    assert graph_sweep.misheard("Choco-delight") == "chocodelight"


def test_llm_sweep_scores_with_fake_translator(g):
    from diag import graph_sweep as gs
    from jarvis.understand import Understood

    class FakeTr:
        n = 0

        def translate(self, q, lang, player, prev):
            self.n += 1
            if self.n % 4 == 0:  # one in four: a wrong name
                return Understood("obtain", None, ("Saber",), None, None, "", False, 500.0)
            want = next((c for c in gs.REFERENCE if c[0] == q), None)
            intent = sorted(want[1])[0] if want else "obtain"
            names = (want[2],) if want and want[2] else ()
            return Understood(intent, None, names, None, None, "", False, 300.0)

    cases = [c for c in gs.REFERENCE if c[2]][:4]
    rep = gs.llm_sweep(FakeTr(), g, cases=cases)
    assert rep["asked"] == 4 and rep["entity_ok"] == 3 and rep["avg_ms"] == 350
    text = gs.render_llm(rep)
    assert "entity 3/4" in text and "Saber" in text


def test_reference_holds_the_owner_questions():
    from diag import graph_sweep as gs
    qs = {c[0] for c in gs.REFERENCE}
    assert {"quel est mon job principale", "Moat Carp", "où se trouvent les Moat Carp"} <= qs
