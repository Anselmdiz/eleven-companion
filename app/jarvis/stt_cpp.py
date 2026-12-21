"""Speech recognition with whisper.cpp on Vulkan: the GPU path for cards without CUDA (AMD,
Intel). faster-whisper only runs on NVIDIA GPUs, so without one it falls back to the CPU.

whisper.cpp publishes no Vulkan build for Windows: the repo's CI builds whisper-server.exe and
publishes it to the git branch `whisper-vulkan-bin` (.github/workflows/whisper-vulkan.yml).
Eleven Companion copies it into data/whisper-vulkan/ with git (dev.bat runs from a git checkout), starts
it on 127.0.0.1 with a quantized ggml model and sends each recording as a WAV file."""
from __future__ import annotations

import atexit
import ctypes.util
import io
import socket
import subprocess
import sys
import tempfile
import threading
import time
import wave
import zipfile
from pathlib import Path
from typing import Callable

import numpy as np

from jarvis.logs import get_logger
from jarvis.stt import Transcriber, Transcript, resolve_model

log = get_logger(__name__)

BRANCH = "whisper-vulkan-bin"
BIN_DIR = "whisper-vulkan"
EXE = "whisper-server.exe"
MODELS_URL = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/"
# quantized: same words, a third of the size and of the VRAM (the LLM needs the rest)
GGML = {"large-v3-turbo": "ggml-large-v3-turbo-q5_0.bin", "medium": "ggml-medium-q5_0.bin",
        "small": "ggml-small-q5_1.bin", "base": "ggml-base-q5_1.bin"}
USER_AGENT = "JarvisHorizonLocal/0.1"
START_TIMEOUT_S = 120.0  # loading the model on the GPU (first launch compiles shaders)
REQUEST_TIMEOUT_S = 60.0


def has_vulkan() -> bool:
    """The Vulkan loader ships with every recent AMD / Intel / NVIDIA driver."""
    try:
        return bool(ctypes.util.find_library("vulkan-1") or ctypes.util.find_library("vulkan"))
    except Exception:  # noqa: BLE001
        return False


def has_cuda() -> bool:
    try:
        import ctranslate2  # noqa: PLC0415
        return ctranslate2.get_cuda_device_count() > 0
    except Exception:  # noqa: BLE001
        return False


def wanted(setting: str, platform: str | None = None, cuda: bool | None = None,
           vulkan: bool | None = None) -> bool:
    """'vulkan': always tried. 'auto': on Windows without a CUDA GPU but with Vulkan."""
    if setting == "vulkan":
        return True
    if setting != "auto" or (platform or sys.platform) != "win32":
        return False
    if cuda if cuda is not None else has_cuda():
        return False
    return vulkan if vulkan is not None else has_vulkan()


def ggml_file(model: str) -> str:
    return GGML.get(model, GGML["large-v3-turbo"])


def ggml_url(model: str) -> str:
    return MODELS_URL + ggml_file(model)


def find_server(data_dir: Path) -> Path | None:
    for base in (Path(data_dir), Path(getattr(sys, "_MEIPASS", "") or "."),
                 Path(sys.executable).parent):
        exe = base / BIN_DIR / EXE
        if exe.is_file():
            return exe
    return None


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def fetch_binaries(repo: Path, data_dir: Path, run: Callable = subprocess.run) -> Path | None:
    """Copy whisper-vulkan/ from the git branch into data_dir. None without a git checkout or
    when git fails (the CPU path is then used)."""
    if not (Path(repo) / ".git").exists():
        return None
    flags = {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)}
    try:
        r = run(["git", "-C", str(repo), "fetch", "--depth", "1", "origin",
                 f"+{BRANCH}:refs/remotes/origin/{BRANCH}"], capture_output=True, timeout=300, **flags)
        if r.returncode != 0:
            log.warning("whisper-vulkan fetch failed: %s", (r.stderr or b"")[-300:])
            return None
        with tempfile.TemporaryDirectory() as tmp:
            z = Path(tmp) / "w.zip"
            r = run(["git", "-C", str(repo), "archive", "--format=zip", "-o", str(z),
                     f"origin/{BRANCH}", BIN_DIR], capture_output=True, timeout=120, **flags)
            if r.returncode != 0 or not z.exists():
                log.warning("whisper-vulkan archive failed: %s", (r.stderr or b"")[-300:])
                return None
            with zipfile.ZipFile(z) as zf:
                for name in zf.namelist():
                    if not name.startswith(BIN_DIR + "/") or ".." in name:
                        continue
                    zf.extract(name, data_dir)
    except Exception as e:  # noqa: BLE001
        log.warning("whisper-vulkan fetch failed: %s", e)
        return None
    exe = Path(data_dir) / BIN_DIR / EXE
    return exe if exe.is_file() else None


def ensure_server(data_dir: Path) -> Path | None:
    return find_server(data_dir) or fetch_binaries(repo_root(), Path(data_dir))


def download(url: str, dest: Path, progress: Callable[[str], None] | None = None) -> None:
    import httpx  # noqa: PLC0415
    part = dest.with_suffix(dest.suffix + ".part")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with httpx.stream("GET", url, follow_redirects=True, timeout=60,
                      headers={"User-Agent": USER_AGENT}) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length") or 0)
        done, shown = 0, -1
        with open(part, "wb") as f:
            for chunk in r.iter_bytes(1 << 20):
                f.write(chunk)
                done += len(chunk)
                pct = done * 100 // total if total else -1
                if progress and pct != shown and pct % 5 == 0:
                    shown = pct
                    progress(f"Downloading speech model {pct}%")
    part.replace(dest)


def wav_bytes(audio: np.ndarray, rate: int = 16000) -> bytes:
    pcm = (np.clip(np.asarray(audio, dtype=np.float32).reshape(-1), -1.0, 1.0) * 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class WhisperCppTranscriber(Transcriber):
    """Same interface as stt.Transcriber (load / transcribe / prompt), device "vulkan"."""

    def __init__(self, model: str, server: Path, models_dir: Path, initial_prompt: str = "",
                 context: Callable[[], str] | None = None, popen: Callable = subprocess.Popen,
                 http=None, port: int | None = None, download: Callable = download,
                 progress: Callable[[str], None] | None = None, threads: int = 4):
        super().__init__("small", "cpu", initial_prompt=initial_prompt, context=context,
                         model_factory=lambda *a: None)
        self.device, self.compute_type = "vulkan", "ggml"
        self.model_name = resolve_model(model, "cuda")
        self.server, self.models_dir = Path(server), Path(models_dir)
        self._popen, self._download, self.progress = popen, download, progress
        self._port, self._threads = port, threads
        self._http = http
        self._proc = None
        self._base = ""

    def load(self):
        with self._lock:
            if self._proc is not None:
                return self
            model = self.models_dir / ggml_file(self.model_name)
            if not model.is_file():
                log.info("downloading %s", ggml_url(self.model_name))
                self.models_dir.mkdir(parents=True, exist_ok=True)
                self._download(ggml_url(self.model_name), model, self.progress)
            port = self._port or _free_port()
            self._base = f"http://127.0.0.1:{port}"
            cmd = [str(self.server), "-m", str(model), "--host", "127.0.0.1", "--port", str(port),
                   "-t", str(self._threads)]
            log.info("starting whisper.cpp (Vulkan): %s", " ".join(cmd))
            self._proc = self._popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                     creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            atexit.register(self.close)
            if self._http is None:
                import httpx  # noqa: PLC0415
                self._http = httpx.Client(timeout=REQUEST_TIMEOUT_S)
            end = time.monotonic() + START_TIMEOUT_S
            while True:
                if self._proc.poll() is not None:
                    self._proc = None
                    raise RuntimeError("whisper.cpp stopped during startup. Check your Vulkan driver.")
                try:
                    if self._http.get(self._base + "/health", timeout=2).status_code == 200:
                        break
                except Exception:  # noqa: BLE001 - not listening yet
                    pass
                if time.monotonic() > end:
                    self.close()
                    raise RuntimeError("whisper.cpp is not responding")
                time.sleep(0.25)
            self._model = self  # Transcriber's "loaded" marker
            self._apply_prompt()
            return self

    def _post(self, audio: np.ndarray, language: str) -> dict:
        data = {"response_format": "verbose_json", "temperature": "0", "language": language}
        if language != "auto":
            data["no_language_probabilities"] = "true"
        prompt = self._prompt()
        if prompt:
            data["prompt"] = prompt
        r = self._http.post(self._base + "/inference", data=data,
                            files={"file": ("a.wav", wav_bytes(audio), "audio/wav")},
                            timeout=REQUEST_TIMEOUT_S)
        r.raise_for_status()
        return r.json()

    def transcribe(self, audio: np.ndarray, cancel: threading.Event | None = None,
                   language: str | None = None) -> Transcript:
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        if audio.size == 0 or (cancel is not None and cancel.is_set()):
            return Transcript("", "en")
        self.load()
        return Transcript(str(self._post(audio, "en").get("text", "")).strip(), "en")

    def close(self) -> None:
        proc, self._proc = self._proc, None
        if proc is not None:
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except Exception:  # noqa: BLE001
                try:
                    proc.kill()
                except Exception:  # noqa: BLE001
                    pass
