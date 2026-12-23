"""English voice catalog, local model downloads and offline sample rendering."""
from __future__ import annotations

import io
import json
import threading
import wave
from functools import lru_cache
from pathlib import Path

import httpx

from jarvis.logs import get_logger

log = get_logger(__name__)

BASE = "https://huggingface.co/rhasspy/piper-voices/resolve/main"


KOKORO_BASE = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"
KOKORO_FILES = {"kokoro-v1.0.onnx": 325532387, "voices-v1.0.bin": 28214398}
KOKORO = {
    "en_US-kokoro-heart": "af_heart",
    "en_US-kokoro-michael": "am_michael",
    "en_GB-kokoro-george": "bm_george",
    "en_GB-kokoro-emma": "bf_emma",
    "en_US-kokoro-fenrir": "am_fenrir",
    "en_US-kokoro-bella": "af_bella"
}
# Offline snapshot of the en_US entries in rhasspy/piper-voices/voices.json.
# Speaker labels are indexed by the numeric ID passed to Piper.
PIPER_US = json.loads(Path(__file__).with_name("piper_us.json").read_text(encoding="utf-8"))
ENGLISH = {
    **{key: info["name"] for key, info in PIPER_US.items()},
    **{key: style.split("_")[1].title() for key, style in KOKORO.items()},
    "en_GB-alan-medium": "Alan",
    "en_GB-cori-high": "Cori",
    "en_GB-alba-medium": "Alba",
}
_download_lock = threading.Lock()
_preview_lock = threading.Lock()


def valid_speaker(name: str, speaker_id: int) -> bool:
    speakers = PIPER_US.get(name, {}).get("speakers")
    return type(speaker_id) is int and 0 <= speaker_id < (len(speakers) if speakers else 1)


def catalog(root: Path) -> dict:
    entries = {}
    for key, name in ENGLISH.items():
        if not key.startswith("en_US-"):
            continue  # preserve existing UK settings without offering them as new choices
        info = PIPER_US.get(key)
        entries[key] = {"name": name, "installed": installed(key, root),
                        "engine": "Piper" if info else "Kokoro",
                        "quality": key.rsplit("-", 1)[1].title() if info else "",
                        "speakers": info["speakers"] if info else [],
                        "mb": round(sum(info["sizes"]) / 1e6) if info else 354}
    return entries


def installed(name: str, root: Path) -> bool:
    if name in KOKORO:
        return all(_complete(root / "kokoro" / f, size) for f, size in KOKORO_FILES.items())
    sizes = PIPER_US[name]["sizes"] if name in PIPER_US else (None, None)
    return all(_complete(root / (name + suffix), size)
               for suffix, size in zip((".onnx", ".onnx.json"), sizes))


def _complete(path: Path, size: int | None) -> bool:
    return path.is_file() and (path.stat().st_size == size if size else path.stat().st_size > 0)


def preview_wav(name: str, root: Path, length_scale: float, volume: float, speaker_id: int = 0) -> bytes:
    """Preview a fixed sample without touching the live speaker or the conversation."""
    if name not in ENGLISH or not valid_speaker(name, speaker_id):
        raise ValueError("Unknown voice")
    with _preview_lock:
        return _render(name, root, length_scale, volume, speaker_id)


@lru_cache(maxsize=1)
def _multi_preview(root: Path, name: str):
    # The preview lock serializes changes. Never share this engine with live speech.
    from jarvis.tts import EnglishSynth
    return EnglishSynth(root, {"en": name})


def achievement_wav(text: str, root: Path, settings: dict) -> bytes:
    name = settings["voice_en"]
    if not installed(name, root):
        raise ValueError("Voice is not installed")
    with _preview_lock:
        return _render(name, root, settings["tts_length_scale"], settings["tts_volume"],
                       settings["voice_speaker"], text)


@lru_cache(maxsize=8)
def _render(name: str, root: Path, length_scale: float, volume: float, speaker_id: int = 0,
            text: str = "") -> bytes:
    # Cache the small WAV samples. All Kokoro voices share one inference session.
    import numpy as np
    from jarvis.texts import say
    from jarvis.tts import EnglishSynth
    download_voice(name, root)
    if PIPER_US.get(name, {}).get("speakers"):
        synth = _multi_preview(root, name)
        synth.piper.speaker_id = speaker_id
    else:
        synth = EnglishSynth(root, {"en": name})
    samples, sr = synth(text or say("voice_sample", "en"), "en", length_scale)
    if not samples.size or not np.isfinite(samples).all() or not samples.any():
        raise ValueError("No audio from the selected voice")
    pcm = (np.clip(samples * volume, -1, 1) * 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setparams((1, 2, sr, 0, "NONE", "not compressed"))
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


def voice_urls(name: str) -> list[str]:
    """'en_GB-alan-medium' -> URLs of the model and its config."""
    try:
        lang_code, voice, quality = name.split("-", 2)
    except ValueError:
        raise ValueError(f"bad voice name {name!r} (expected lang_REGION-voice-quality)")
    family = lang_code.split("_")[0]
    stem = f"{BASE}/{family}/{lang_code}/{voice}/{quality}/{name}"
    return [f"{stem}.onnx?download=true", f"{stem}.onnx.json?download=true"]


def download_voice(name: str, dest_dir: Path, timeout: float = 120) -> Path:
    """Download only missing assets and return the model file."""
    with _download_lock:
        return _download(name, Path(dest_dir), timeout)


def _download(name: str, dest_dir: Path, timeout: float) -> Path:
    if name in KOKORO:
        dest_dir = dest_dir / "kokoro"
        files = [(f"{KOKORO_BASE}/{f}", dest_dir / f, size) for f, size in KOKORO_FILES.items()]
    else:
        sizes = PIPER_US[name]["sizes"] if name in PIPER_US else (None, None)
        files = [(url, dest_dir / (name + suffix), size)
                 for url, suffix, size in zip(voice_urls(name), (".onnx", ".onnx.json"), sizes)]
    dest_dir.mkdir(parents=True, exist_ok=True)
    for url, path, size in files:
        if _complete(path, size):
            continue
        tmp = path.with_suffix(path.suffix + ".part")
        log.info("downloading %s", url)
        with httpx.stream("GET", url, headers={"User-Agent": "JarvisHorizonLocal/0.1"},
                          follow_redirects=True, timeout=timeout) as r:
            r.raise_for_status()
            with open(tmp, "wb") as f:
                for chunk in r.iter_bytes(1 << 16):
                    f.write(chunk)
        if not _complete(tmp, size):
            raise OSError(f"Incomplete voice download for {path.name}")
        tmp.replace(path)
    return files[0][1]
