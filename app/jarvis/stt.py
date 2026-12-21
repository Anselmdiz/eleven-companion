"""Speech-to-text with faster-whisper, English only."""
from __future__ import annotations

import threading
from functools import partial
from dataclasses import dataclass
from typing import Callable

import numpy as np

from jarvis.logs import get_logger

log = get_logger(__name__)


@dataclass(frozen=True)
class Transcript:
    text: str
    lang: str  # English


def resolve_device(device: str) -> tuple[str, str]:
    """'auto' -> cuda if CTranslate2 sees a CUDA device, else cpu. Returns (device, compute_type)."""
    if device == "auto":
        try:
            import ctranslate2
            device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
        except Exception:  # noqa: BLE001
            device = "cpu"
    return device, ("float16" if device == "cuda" else "int8")


def resolve_model(model: str, device: str) -> str:
    """'auto' -> large-v3-turbo on a GPU (far better on game names, still fast), small on CPU."""
    if model == "auto":
        return "large-v3-turbo" if device == "cuda" else "small"
    return model


def _default_factory(model: str, device: str, compute_type: str, download_root: str | None, cpu_threads: int = 0):
    from faster_whisper import WhisperModel
    return WhisperModel(model, device=device, compute_type=compute_type, download_root=download_root,
                        cpu_threads=cpu_threads)


MAX_PROMPT_TOKENS = 200
# Words of the game Whisper gets wrong without a hint (they lead the prompt, before the most
# frequent wiki title words).
GAME_TERMS = ("HorizonXI, Vana'diel, San d'Oria, Bastok, Windurst, Jeuno, Ronfaure, Gustaberg, "
              "Sarutabaruta, Valkurm Dunes, Qufim, Kuftal, Selbina, Mhaura, Norg, Rabao, Kazham, "
              "WAR, MNK, WHM, BLM, RDM, THF, PLD, DRK, BST, BRD, RNG, SAM, NIN, DRG, SMN, "
              "subjob, skillchain, Magic Burst, NM, Auction House, Moghouse, Conquest, Mog Garden, "
              "Moat Carp, Crayfish, crafting, synthesis, gil, Ahtapot, Ru'Aun")


def cap_prompt(prompt: str, count_tokens: Callable[[str], int],
               max_tokens: int = MAX_PROMPT_TOKENS) -> str:
    """Keep the leading comma-separated terms (most frequent first) within max_tokens."""
    if not prompt or count_tokens(prompt) <= max_tokens:
        return prompt
    terms = [t.strip() for t in prompt.split(",") if t.strip()]
    lo, hi = 0, len(terms)  # largest prefix that fits
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if count_tokens(", ".join(terms[:mid])) <= max_tokens:
            lo = mid
        else:
            hi = mid - 1
    return ", ".join(terms[:lo])


def _approx_tokens(text: str) -> int:
    return len(text) // 3 + 1


class Transcriber:
    def __init__(self, model: str = "small", device: str = "auto", initial_prompt: str = "",
                 download_root: str | None = None, model_factory: Callable | None = None,
                 context: Callable[[], str] | None = None, cpu_threads: int = 0):
        self._raw_prompt = initial_prompt or ""
        self.initial_prompt: str | None = None
        self.device, self.compute_type = resolve_device(device)
        self.model_name = resolve_model(model, self.device)
        self.context = context  # words of the moment (character, last thing named), put first
        self._count: Callable[[str], int] = _approx_tokens
        self.download_root = download_root
        self.cpu_threads = cpu_threads
        self._factory = model_factory or partial(_default_factory, cpu_threads=cpu_threads)
        self._model = None
        self._lock = threading.Lock()

    def load(self):
        """Load the model now (startup), instead of on the first question."""
        with self._lock:
            if self._model is None:
                log.info("loading whisper %s on %s (%s)", self.model_name, self.device,
                         self.compute_type)
                self._model = self._factory(self.model_name, self.device, self.compute_type,
                                            self.download_root)
                self._apply_prompt()
            return self._model

    def _apply_prompt(self) -> None:
        tok = getattr(self._model, "hf_tokenizer", None)
        count = (lambda t: len(tok.encode(t).ids)) if tok is not None else _approx_tokens
        self._count = count
        self.initial_prompt = cap_prompt(self._raw_prompt, count) or None

    def _prompt(self) -> str | None:
        if self.context is None:
            return self.initial_prompt
        try:
            ctx = (self.context() or "").strip(", ")
        except Exception:  # noqa: BLE001 - the prompt is a hint, never a reason to fail
            log.debug("whisper context unavailable", exc_info=True)
            ctx = ""
        if not ctx:
            return self.initial_prompt
        return cap_prompt(ctx + ", " + self._raw_prompt if self._raw_prompt else ctx,
                          self._count) or None

    def set_initial_prompt(self, prompt: str) -> None:
        """New vocabulary (the index grew after a wiki build): used from the next question."""
        with self._lock:
            self._raw_prompt = prompt or ""
            if self._model is not None:
                self._apply_prompt()

    def transcribe(self, audio: np.ndarray, cancel: threading.Event | None = None,
                   language: str | None = None) -> Transcript:
        """Decode directly in English even if a legacy caller requests another language.
        A set `cancel` stops between segments (the partial text is returned)."""
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        if audio.size == 0:
            return Transcript("", "en")
        m = self.load()
        lang = "en"
        if cancel is not None and cancel.is_set():
            return Transcript("", lang)
        segments, _info = m.transcribe(audio, language=lang, initial_prompt=self._prompt(),
                                       vad_filter=True, beam_size=1)
        parts = []
        for seg in segments:  # each next() decodes one segment
            if cancel is not None and cancel.is_set():
                break  # cancelled while decoding it: drop it, decode nothing more
            parts.append(seg.text.strip())
        return Transcript(" ".join(parts).strip(), lang)
