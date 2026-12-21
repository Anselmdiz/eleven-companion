"""Local Windows hardware selection. No telemetry or vendor tools required."""
from __future__ import annotations

import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache
import json
import os
from pathlib import Path
import sys
import time
import uuid


@dataclass(frozen=True)
class Hardware:
    ram_gb: int
    threads: int
    gpu: str
    vram_mb: int

    @property
    def recommended(self) -> str:
        # Keep room for the game, Whisper, the embedder and Ollama's working memory.
        if self.ram_gb >= 16 and self.vram_mb >= 11520:
            return "qwen3.5:9b"
        if self.ram_gb >= 16 and self.vram_mb >= 5888:
            return "qwen3.5:4b"
        return "qwen3.5:2b"

    @property
    def idle_timeout(self) -> str | int:
        # Keep the large profile warm. Give memory back to the game on smaller PCs.
        return {"qwen3.5:2b": "2m", "qwen3.5:4b": "5m"}.get(self.recommended, -1)

    @property
    def game_threads(self) -> int:
        return max(1, min(6, self.threads // 2))

    def speech_model(self, gpu: bool, gaming: bool) -> str:
        if gpu and not gaming and self.vram_mb >= 11520 and self.ram_gb >= 16:
            return "large-v3-turbo"
        if self.ram_gb < 12 or (not gpu and (self.threads <= 6 or gaming)):
            return "base"
        return "small"


def _adapters():
    """DXGI 1.1 reports dedicated memory as SIZE_T, unlike WMI's 32-bit AdapterRAM."""
    class Desc(ct.Structure):
        _fields_ = [("name", ct.c_wchar * 128), ("ids", ct.c_uint32 * 4),
                    ("video", ct.c_size_t), ("system", ct.c_size_t), ("shared", ct.c_size_t),
                    ("luid", ct.c_uint32 * 2), ("flags", ct.c_uint32)]

    def call(obj, slot, *args):
        table = ct.cast(obj, ct.POINTER(ct.POINTER(ct.c_void_p))).contents
        method = ct.WINFUNCTYPE(ct.c_long, ct.c_void_p, *([ct.c_void_p] * len(args)))(table[slot])
        return method(obj, *args)

    factory = ct.c_void_p()
    iid = uuid.UUID("770aae78-f26f-4dba-a829-253c83d1b387").bytes_le  # IDXGIFactory1
    dxgi = ct.WinDLL("dxgi", winmode=0x800)  # system32
    if dxgi.CreateDXGIFactory1(ct.c_char_p(iid), ct.byref(factory)) != 0:
        return
    try:
        for index in range(32):
            adapter = ct.c_void_p()
            if call(factory, 12, index, ct.byref(adapter)) != 0:  # EnumAdapters1
                break
            try:
                desc = Desc()
                if call(adapter, 10, ct.byref(desc)) == 0 and not desc.flags & 2:
                    yield desc.video // (1024 * 1024), desc.name
            finally:
                call(adapter, 2)  # IUnknown::Release
    finally:
        call(factory, 2)


@lru_cache(maxsize=1)
def hardware() -> Hardware:
    ram = vram = 0
    gpu = ""
    if sys.platform == "win32":
        try:
            # MEMORYSTATUSEX starts with two DWORDs followed by seven DWORDLONGs.
            memory = (ct.c_uint64 * 8)()
            memory[0] = ct.sizeof(memory)
            if ct.windll.kernel32.GlobalMemoryStatusEx(ct.byref(memory)):
                ram = round(memory[1] / (1024 ** 3))
            vram, gpu = max(_adapters(), default=(0, ""))
        except (OSError, AttributeError, ValueError):
            pass
    return Hardware(ram, os.cpu_count() or 1, gpu, vram)


def calibrate(engine, data_dir: Path) -> int | None:
    """Time one bundled utterance after warm-up, once per engine and hardware profile."""
    from diag.diagnose import _read_wav
    h = hardware()
    key = [engine.device, engine.model_name, h.gpu, h.threads, h.ram_gb,
           getattr(engine, "cpu_threads", 0)]
    target = data_dir / "speech-benchmark.json"
    try:
        saved = json.loads(target.read_text(encoding="utf-8"))
        if saved["key"] == key and isinstance(saved["ms"], int):
            return saved["ms"]
    except (OSError, ValueError, KeyError, TypeError):
        pass
    folder = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))
    try:
        sample = _read_wav(folder / "diag/samples/en3.wav")
    except OSError:
        return None
    engine.transcribe(sample)
    start = time.perf_counter()
    engine.transcribe(sample)
    ms = round(1000 * (time.perf_counter() - start))
    try:
        target.write_text(json.dumps({"key": key, "ms": ms}), encoding="utf-8")
    except OSError:
        pass  # A read-only cache must not disable voice input.
    return ms
