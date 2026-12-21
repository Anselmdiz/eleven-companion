"""4c handover: the unlock verdict against the right job (unlock_verdict), "not yet" text,
and "do I have Ninja?" answered as a job question."""
import threading

from jarvis.answer import Answerer, Say, unlock_sentence
from jarvis.config import Config
from jarvis.router import Route
from jarvis.tools.character import CharacterInfo, JobUnlock

NIN = JobUnlock(job="Ninja", abbr="NIN", job_url="https://x/Ninja", rank=1, quest="Ayame and Kaede",
                quest_url="https://x/AK", requirements="Level 30, Access to Norg",
                need=None, level_needed=30, raw_requirements="Level 30, Access to Norg")


def P(main="WHM", lv=20, jobs=None):
    return CharacterInfo("Testaroo", main, lv, None, None, jobs or {main: lv})


def test_unlock_verdict_uses_highest_job_en():
    s = unlock_sentence(NIN, P("WHM", 20, {"WHM": 20, "BLM": 40}), "en")
    assert "Your BLM is 40" in s and "met" in s


def test_unlock_verdict_short_fr():
    s = unlock_sentence(NIN, P("WHM", 20, {"WHM": 20}), "fr")
    assert "Your WHM is 20" in s and "10 levels short" in s


def test_unlock_verdict_met_fr_says_le_niveau_est_bon():
    s = unlock_sentence(NIN, P("WHM", 39, {"WHM": 39, "BLM": 19}), "fr")
    assert "the level part is met" in s


def test_unlock_no_verdict_when_none():
    u = JobUnlock(job="Ninja", abbr="NIN", job_url="u", rank=1, quest="Q", quest_url="q",
                  requirements="Access to Norg", level_needed=None, raw_requirements="Access to Norg")
    s = unlock_sentence(u, P(), "en")
    assert s == "To unlock Ninja: Q, which requires Access to Norg."


def test_unlock_named_job_at_zero_says_not_yet():
    u = JobUnlock(job="Ninja", abbr="NIN", job_url="u", rank=1, quest="Q", quest_url="q",
                  requirements="Level 30 Ninja", level_needed=30, raw_requirements="Level 30 Ninja")
    s = unlock_sentence(u, P("WHM", 50, {"WHM": 50}), "en")
    assert "0" not in s.replace("30", "")
    assert "don't have NIN yet" in s or "don't have Ninja yet" in s
    assert "Ninja" in unlock_sentence(u, P("WHM", 50, {"WHM": 50}), "fr")


def test_do_i_have_ninja_goes_to_job_answer(monkeypatch):
    import jarvis.answer as A
    monkeypatch.setattr(A, "job_unlock", lambda ix, job: NIN if job == "Ninja" else None)

    class C:
        name, status = "Testaroo", "ok"
        def peek(self): return P("WHM", 39, {"WHM": 39, "NIN": 12})
        def prefetch(self): pass
        def get(self, timeout=2.0): return self.peek()

    a = Answerer(index=object(), llm=None, config=Config(), character=C(),
                 router=lambda q, ix, **k: Route("self", "own", []))
    out = [e.text for e in a.run("Do I have Ninja?", "en", threading.Event()) if isinstance(e, Say)]
    assert out and "Ninja" in out[0] and "12" in out[0]
