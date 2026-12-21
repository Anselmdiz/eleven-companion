import numpy as np

from jarvis.stt import Transcriber, resolve_model


class _Seg:
    def __init__(self, text):
        self.text = text


class FakeModel:
    def __init__(self):
        self.detect_calls = 0
        self.calls = []

    def detect_language(self, audio, vad_filter=True):
        self.detect_calls += 1
        return "en", 0.9, [("en", 0.9), ("fr", 0.1)]

    def transcribe(self, audio, **kw):
        self.calls.append(kw)
        return iter([_Seg("hello")]), None


def _tr(**kw):
    m = FakeModel()
    t = Transcriber(model_factory=lambda *a: m, device="cpu", **kw)
    return t, m


def test_auto_model_is_turbo_on_gpu_and_small_on_cpu():
    assert resolve_model("auto", "cuda") == "large-v3-turbo"
    assert resolve_model("auto", "cpu") == "small"
    assert resolve_model("medium", "cuda") == "medium"
    assert Transcriber(model="auto", device="cpu").model_name == "small"


def test_legacy_language_still_decodes_in_english_without_detection():
    t, m = _tr()
    tr = t.transcribe(np.ones(16000, dtype=np.float32), language="fr")
    assert m.detect_calls == 0 and m.calls[0]["language"] == "en" and tr.lang == "en"


def test_context_words_lead_the_prompt():
    t, m = _tr(initial_prompt="Ronfaure, Jeuno", context=lambda: "Moat Carp, Testaroo")
    t.transcribe(np.ones(16000, dtype=np.float32))
    assert m.calls[0]["initial_prompt"].startswith("Moat Carp, Testaroo, ")
    assert "Jeuno" in m.calls[0]["initial_prompt"]


def test_a_failing_context_never_breaks_the_transcript():
    def boom():
        raise RuntimeError("x")
    t, m = _tr(initial_prompt="Jeuno", context=boom)
    assert t.transcribe(np.ones(16000, dtype=np.float32)).text == "hello"
    assert m.calls[0]["initial_prompt"] == "Jeuno"
