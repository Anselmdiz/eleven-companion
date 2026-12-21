"""What Whisper heard -> the game's own spelling, by sound (Rondfort -> Ronfaure) and by the
player's own list ("rondfort = Ronfaure")."""
import pytest

from jarvis.respell import Respeller, parse_user, phonetic

NAMES = [("Ronfaure", "region"), ("West Ronfaure", "zone"), ("East Ronfaure", "zone"), ("Bastok Markets", "zone"),
         ("Bastok", "zone"), ("Windurst Woods", "zone"), ("San d'Oria", "zone"),
         ("Gustaberg", "zone"), ("Moat Carp", "item"), ("Crayfish", "item"), ("Poison", "spell"),
         ("Valkurm Dunes", "zone"), ("South Gustaberg", "zone"), ("The Rescue Drill", "quest"),
         ("Black Mage", "job"), ("Qufim Island", "zone"), ("Ru'Aun Gardens", "zone")]


@pytest.fixture
def r():
    return Respeller(lambda: NAMES)


def test_sound_keys_meet():
    assert phonetic("Rondfort") == phonetic("Ronfaure")
    assert phonetic("Bastoque") == phonetic("Bastok")
    assert phonetic("Sandoria") == phonetic("San d'Oria")


@pytest.mark.parametrize("heard,fixed", [
    ("Où pêcher à West RondFort ?", "Où pêcher à West Ronfaure ?"),
    ("Je suis à Rondfort", "Je suis à Ronfaure"),  # a lone zone word
    ("comment aller à Bastoque", "comment aller à Bastok"),
    ("je suis à Vindurst Woods", "je suis à Windurst Woods"),
    ("je vais à Sandoria", "je vais à San d'Oria"),
    ("où pêcher la mote carpe", "où pêcher la Moat Carp"),
    ("les dunes de Valkurm Dune", "les dunes de Valkurm Dunes"),
    ("c'est où Goustaberg", "c'est où Gustaberg"),
    ("je cherche des Crayfiche", "je cherche des Crayfish"),
])
def test_misheard_names_are_respelled(r, heard, fixed):
    assert r.fix(heard) == fixed


@pytest.mark.parametrize("q", [
    "Quel est mon niveau de pêche ?", "où pêcher du poisson", "Comment je fais pour augmenter mon niveau",
    "What is my level?", "Je veux la porte de West Ronfaure", "Bonjour Jarvis", "c'est bon merci",
    "Poisson", "le bas", "mon arme", "Quelle arme pour mon blanc mage",
    "la quête The Rescue Drill"])
def test_ordinary_words_are_left_alone(r, q):
    assert r.fix(q) == q


def test_user_list_wins_and_is_exact_words(r):
    r.user = parse_user("rondfort = Ronfaure ; la mouette = Moat Carp ; bad line ; = x")
    assert r.fix("je suis à rondfort") == "je suis à Ronfaure"
    assert r.fix("où pêcher la mouette") == "où pêcher Moat Carp"
    assert r.fix("les mouettes volent") == "les mouettes volent"


def test_no_names_no_change():
    assert Respeller(lambda: []).fix("West RondFort") == "West RondFort"


def test_broken_source_never_breaks_a_turn():
    def boom():
        raise RuntimeError("graph closed")
    assert Respeller(boom).fix("West RondFort") == "West RondFort"


# ---- wiring ---------------------------------------------------------------------------------
def test_session_respells_the_question_and_the_live_text():
    from test_live_partial import GrowingRecorder, WordsTranscriber, _partials
    from test_session import FakeAnswerer, make_session, says
    from test_tts_queue import wait_for
    ans = FakeAnswerer(says("ok"))
    s, _sp, _sy, _sk, pub = make_session(recorder=GrowingRecorder(), transcriber=WordsTranscriber(),
                                         answerer=ans, partial_every_s=0.02,
                                         respell=lambda t: t.replace("mot", "Moat"))
    s.on_press()
    assert wait_for(lambda: len(_partials(pub)) >= 1)
    s.on_release()
    s.join(2)
    assert _partials(pub)[0].startswith("Moat")
    q = next(m for m in pub if m.get("type") == "question")
    assert q["text"].startswith("Moat") and ans.calls[0][0].startswith("Moat")
    s.close()


def test_vocabulary_setting():
    from jarvis.settings import SCHEMA
    assert SCHEMA["vocabulary"].default == ""
