"""Eleven Companion diagnostic + latency bench.

Run:  python -m diag.diagnose [--quick] [--out PATH]      (Windows: diag.bat)
From code: run(quick=False, out=print) -> full report text (lines are also sent live to `out`).

Every check is an isolated function ctx -> CheckResult; one that crashes becomes a FAIL with
the exception text and never aborts the run. Windows-only checks answer "N/A on this OS"
(status OK) elsewhere. The report is redacted (OS user name, home directory, e-mails).
"""
from __future__ import annotations

import argparse
import getpass
import os
import platform as _platform
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
import traceback
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

APP_DIR = (Path(sys.executable).parent if getattr(sys, "frozen", False)
           else Path(__file__).resolve().parent.parent)
SAMPLES_DIR = Path(__file__).resolve().parent / "samples"

TARGETS_S = {"wiki": 2.0, "prices": 3.0, "web": 10.0}
BT_SWITCH_GAP_MS = 300

# (file stem, language, question): 7 English, spoken by Piper (no human voice).
BENCH_QUESTIONS = [
    ("en1", "en", "Where can I find Moat Carp in West Ronfaure?"),
    ("en2", "en", "What level can I join a party in Horizon?"),
    ("en3", "en", "How do I unlock the Thief job?"),
    ("en4", "en", "Which monsters drop Rabbit Hide?"),
    ("en5", "en", "Where is the Mog House in Southern San d'Oria?"),
    ("en6", "en", "What is my Black Mage level?"),
    ("en7", "en", "Which ring should I change?"),
]

FOOTER = [
    "",
    "Audio checklist",
    "- In Discord, set attenuation to 0% to keep Eleven Companion audible during calls.",
    "- Use the same key for Discord Push to Mute and Eleven Companion.",
    "- Set Windows Sound > Communications to Do nothing.",
]


@dataclass
class CheckResult:
    status: str  # OK | WARN | FAIL
    title: str
    details: str = ""


@dataclass
class Ctx:
    app_dir: Path = APP_DIR
    quick: bool = False
    out: Callable[[str], None] = print
    cfg: object = None
    shared: dict = field(default_factory=dict)


# ---- redaction ---------------------------------------------------------------------------
def current_username() -> str:
    try:
        return getpass.getuser()
    except Exception:  # noqa: BLE001
        return ""


def redact(text: str, username: str | None = None, home: str | None = None) -> str:
    username = current_username() if username is None else username
    home = str(Path.home()) if home is None else home
    for h in {home, home.replace("\\", "/"), home.replace("/", "\\")}:
        if h and len(h) > 3:
            text = re.sub(re.escape(h), "<user>", text, flags=re.I)
    if username and len(username) >= 2:
        text = re.sub(rf"\b{re.escape(username)}\b", "<user>", text, flags=re.I)
    return re.sub(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+", "<email>", text)


# ---- helpers -------------------------------------------------------------------------------
def na() -> str:
    return "N/A on this OS"


def _nvidia(runner, args: list[str]) -> str:
    r = runner(["nvidia-smi", *args], capture_output=True, text=True, timeout=10)
    if getattr(r, "returncode", 0) != 0:
        raise RuntimeError((r.stderr or r.stdout or "nvidia-smi failed").strip())
    return r.stdout.strip()


def compare_target(category: str, first_audio_s: float) -> CheckResult:
    limit = TARGETS_S[category]
    if first_audio_s > limit:
        msg = f"{category} first-audio {first_audio_s:.1f}s > {limit:.1f}s"
        return CheckResult("WARN", msg, msg)
    return CheckResult("OK", f"{category} first-audio {first_audio_s:.1f}s <= {limit:.1f}s")


def _config(ctx: Ctx):
    if ctx.cfg is None:
        from jarvis.config import Config, load_config
        p = ctx.app_dir / "config.toml"
        ctx.cfg = load_config(p) if p.exists() else Config()
    return ctx.cfg


def _sd():
    import sounddevice as sd
    return sd


# ---- checks ----------------------------------------------------------------------------------
def is_admin(platform: str | None = None) -> bool | None:
    platform = platform or sys.platform
    if platform != "win32":
        return None
    import ctypes
    return bool(ctypes.windll.shell32.IsUserAnAdmin())


def check_system(ctx: Ctx) -> CheckResult:
    admin = is_admin()
    adm = na() if admin is None else ("yes" if admin else "no (use the 'Eleven Companion (admin)' shortcut if the game runs as admin)")
    return CheckResult("OK", "System", f"{_platform.platform()} | Python {sys.version.split()[0]} | admin: {adm}")


def check_gpu(platform: str | None = None, runner=subprocess.run) -> CheckResult:
    platform = platform or sys.platform
    if platform != "win32" and not shutil.which("nvidia-smi"):
        return CheckResult("OK", "GPU", na())
    try:
        o = _nvidia(runner, ["--query-gpu=name,memory.total,memory.used", "--format=csv,noheader,nounits"])
        name, total, used = [x.strip() for x in o.splitlines()[0].split(",")]
        return CheckResult("OK", "GPU", f"{name} | VRAM {used}/{total} MiB used")
    except Exception as e:  # noqa: BLE001
        return CheckResult("WARN", "GPU", f"nvidia-smi unavailable ({e}); CPU fallback will be used")


def _vram_used_mib(runner=subprocess.run) -> int | None:
    try:
        return int(_nvidia(runner, ["--query-gpu=memory.used", "--format=csv,noheader,nounits"]).splitlines()[0])
    except Exception:  # noqa: BLE001
        return None


def check_ollama(ctx: Ctx) -> CheckResult:
    import httpx
    cfg = _config(ctx)
    from jarvis.llm import LLM
    llm = LLM(cfg.ollama_url, cfg.llm_model)
    try:
        with httpx.Client(timeout=3) as c:
            names = [m.get("name", "") for m in c.get(cfg.ollama_url.rstrip("/") + "/api/tags").json().get("models", [])]
    except Exception as e:  # noqa: BLE001
        return CheckResult("FAIL", "Ollama", f"not reachable at {cfg.ollama_url}: {e}")
    if not llm.ping():
        return CheckResult("FAIL", "Ollama", f"model {cfg.llm_model} missing. Installed: {', '.join(names) or 'none'}. "
                                            f"Fix: ollama pull {cfg.llm_model}")
    extra = ""
    if not ctx.quick:
        before = _vram_used_mib()
        try:
            with httpx.Client(timeout=120) as c:
                c.post(cfg.ollama_url.rstrip("/") + "/api/generate",
                       json={"model": cfg.llm_model, "prompt": "hi", "stream": False, "keep_alive": "30m",
                             "options": {"num_predict": 1}})
        except Exception as e:  # noqa: BLE001
            return CheckResult("WARN", "Ollama", f"reachable but the model did not load: {e}")
        after = _vram_used_mib()
        if before is not None and after is not None:
            extra = f" | VRAM with LLM loaded: {after} MiB (+{after - before})"
    return CheckResult("OK", "Ollama", f"model {cfg.llm_model} present; installed: {', '.join(names)}{extra}")



def check_cuda(ctx: Ctx) -> CheckResult:
    """Really loads a tiny model on CUDA: a visible GPU is not enough (cublas/cudnn DLLs)."""
    t = "CUDA for faster-whisper"
    try:
        import ctranslate2
        n = ctranslate2.get_cuda_device_count()
    except Exception as e:  # noqa: BLE001
        return CheckResult("WARN", t, f"cannot query CTranslate2 ({e}); CPU fallback")
    if n <= 0:
        return CheckResult("OK" if sys.platform != "win32" else "WARN", t,
                           na() if sys.platform != "win32" else "no CUDA device seen: Whisper will run on CPU (slower)")
    try:
        import numpy as np
        from faster_whisper import WhisperModel
        m = WhisperModel("tiny", device="cuda", compute_type="float16",
                         download_root=str(ctx.app_dir / "data" / "whisper"))
        segs, _ = m.transcribe(np.zeros(16000, dtype=np.float32), beam_size=1)
        list(segs)
    except Exception as e:  # noqa: BLE001
        return CheckResult("FAIL", t, f"{n} CUDA device(s) but loading failed ({type(e).__name__}: {e}). "
                           "Whisper will fall back to the CPU. Check the cuBLAS and cuDNN DLLs for CUDA 12.")
    return CheckResult("OK", t, f"{n} CUDA device(s); tiny model loaded and ran on cuda (float16)")


def _dv():
    """The app's own device helpers (jarvis.ui.devices), or None if unavailable."""
    try:
        from jarvis.ui import devices
        return devices
    except Exception:  # noqa: BLE001
        return None


def _is_hf(name: str) -> bool:
    return "hands-free" in name.lower()


def _bt_base(name: str) -> str:
    m = re.search(r"\((.*)\)", name)
    inner = (m.group(1) if m else name).lower()
    return re.sub(r"\s+", " ", re.sub(r"\b(hands-free( ag audio)?|stereo|bluetooth)\b", "", inner)).strip()


def mark_bluetooth(devs: list[dict]) -> list[dict]:
    """Adds d['bluetooth']. "headset" / "buds" alone do NOT count (USB and Realtek headsets);
    only "bluetooth", "hands-free", or the same base name as a Hands-Free endpoint."""
    hf = {_bt_base(d["name"]) for d in devs if _is_hf(d["name"])}
    for d in devs:
        low = d["name"].lower()
        d["bluetooth"] = "bluetooth" in low or _is_hf(d["name"]) or _bt_base(d["name"]) in hf
    return devs


def list_devices(kind: str, sd=None) -> list[dict]:
    """[{index, name, api, bluetooth}] on the WASAPI host API when it exists (Windows)."""
    sd = sd or _sd()
    dv = _dv()
    if dv is not None:
        try:
            devs = dv.list_input_devices(sd) if kind == "input" else dv.list_output_devices(sd)
        except Exception:  # noqa: BLE001
            devs = None
    else:
        devs = None
    if devs is None:
        key = "max_input_channels" if kind == "input" else "max_output_channels"
        apis = sd.query_hostapis()
        wasapi = next((i for i, h in enumerate(apis) if "wasapi" in str(h["name"]).lower()), None)
        devs = [{"index": i, "name": d["name"]} for i, d in enumerate(sd.query_devices())
                if d[key] > 0 and (wasapi is None or d["hostapi"] == wasapi)]
    apis = sd.query_hostapis()
    for d in devs:
        d["api"] = apis[sd.query_devices(d["index"])["hostapi"]]["name"]
    return mark_bluetooth(devs)


def _default_name(kind: str, sd=None) -> str | None:
    sd = sd or _sd()
    dv = _dv()
    try:
        idx = dv._default_index(kind, sd, sys.platform) if dv else sd.default.device[0 if kind == "input" else 1]
        return sd.query_devices(idx)["name"] if idx is not None and idx >= 0 else None
    except Exception:  # noqa: BLE001
        return None


def _device_choice(ctx: Ctx, attr: str):
    return getattr(_config(ctx), attr, None)



def check_microphones(ctx: Ctx) -> CheckResult:
    sd = _sd()
    devs = list_devices("input", sd)
    if not devs:
        return CheckResult("FAIL", "Microphones", "no input device found")
    default = _default_name("input", sd)
    chosen = _device_choice(ctx, "input_device")
    lines = []
    for d in devs:
        info = sd.query_devices(d["index"])
        mark = "*" if d["name"] == default else " "
        lines.append(f"{mark} [{d['index']}] {d['name']} ({int(info['default_samplerate'])} Hz, {d['api']})"
                     f"{' [Bluetooth]' if d['bluetooth'] else ''}")
    lines.append(f"configured input_device: {chosen or 'default'}")
    status = "OK"
    dflt = next((d for d in devs if d["name"] == default), None)
    if dflt is not None and dflt["bluetooth"]:
        r = check_mic_samplerate(sd.query_devices(dflt["index"])["default_samplerate"], True)
        lines.append(f"default Bluetooth mic: {r.details}")
        status = r.status
    return CheckResult(status, f"Microphones ({len(devs)})", "\n".join(lines))


def check_mic_samplerate(rate: float, bluetooth: bool) -> CheckResult:
    if bluetooth and rate <= 8000:
        return CheckResult("WARN", "Bluetooth mic sample rate",
                           f"{int(rate)} Hz: old narrowband Bluetooth mic, recognition will be worse")
    return CheckResult("OK", "Mic sample rate", f"{int(rate)} Hz")



def check_mic_record(ctx: Ctx) -> CheckResult:
    sd = _sd()
    import numpy as np
    dv = _dv()
    choice = _device_choice(ctx, "input_device")
    ctx.out(">> Speak now: recording 3 s...")
    kw = dict(channels=1, samplerate=16000, dtype="float32")
    other = None
    try:
        if dv is not None:
            other = dv.open_input_stream(choice, sd, **kw)
        else:
            other = sd.InputStream(**kw)
        other.start()
        second = ("Two simultaneous microphone streams OK (does not rule out exclusive mode "
                  "in another application)")
    except Exception as e:  # noqa: BLE001
        second = f"Second microphone stream failed ({e}) : another application may be using the microphone"
    chunks: list = []
    try:
        if dv is not None:
            st = dv.open_input_stream(choice, sd, callback=lambda i, f, t, s_: chunks.append(i.copy()), **kw)
        else:
            st = sd.InputStream(callback=lambda i, f, t, s_: chunks.append(i.copy()), **kw)
        with st:
            time.sleep(3)
    except Exception as e:  # noqa: BLE001
        return CheckResult("FAIL", "Mic recording", f"{e}\n{second}")
    finally:
        if other is not None:
            other.stop()
            other.close()
    audio = np.concatenate(chunks) if chunks else np.zeros(1, dtype="float32")
    peak = float(np.abs(audio).max())
    st_ = "OK" if peak >= 0.02 else "WARN"
    msg = f"peak level {peak:.3f}" + ("" if st_ == "OK" else " (very low or silent: wrong mic or muted?)")
    if "FAILED" in second:
        st_ = "WARN"
    return CheckResult(st_, "Mic recording (3 s)", f"{msg}\n{second}")


def check_hotkey_available(key: str) -> CheckResult:
    try:
        from jarvis.hotkey import parse_key
        parse_key(key)
    except ValueError:
        return CheckResult("WARN", f"Hotkey '{key}'", "key not available on this OS; try f13 (or pause / f9)")
    except Exception as e:  # noqa: BLE001
        return CheckResult("WARN", f"Hotkey '{key}'", f"pynput unavailable ({e}); try f13")
    return CheckResult("OK", f"Hotkey '{key}'", "key exists on this OS")


def check_hotkey(ctx: Ctx) -> CheckResult:
    cfg = _config(ctx)
    avail = check_hotkey_available(cfg.hotkey)
    if avail.status != "OK":
        return avail
    from pynput import keyboard
    from jarvis.hotkey import parse_key
    target, seen, hit = parse_key(cfg.hotkey), [], threading.Event()
    ctx.out(f">> Press the Eleven Companion key ({cfg.hotkey}) within 10 s (other keys are listed too)...")

    def on_press(k):
        if getattr(k, "char", None) is None:  # letters/digits are never recorded (passwords)
            seen.append(str(k))
        if k == target:
            hit.set()
    try:
        lst = keyboard.Listener(on_press=on_press)
        lst.start()
        hit.wait(10)
        lst.stop()
    except Exception as e:  # noqa: BLE001
        return CheckResult("WARN", f"Hotkey '{cfg.hotkey}'", f"pynput could not listen ({e}); on macOS grant Input Monitoring")
    keys = ", ".join(dict.fromkeys(seen)) or "none"
    if hit.is_set():
        return CheckResult("OK", f"Hotkey '{cfg.hotkey}'", f"seen by pynput. Keys seen: {keys}")
    return CheckResult("WARN", f"Hotkey '{cfg.hotkey}'", f"not pressed / not seen in 10 s. Keys seen: {keys}")



def check_tts(ctx: Ctx) -> CheckResult:
    cfg = _config(ctx)
    from jarvis.tts import EnglishSynth
    synth = EnglishSynth(ctx.app_dir / "data" / "voices", {"en": cfg.voice_en}, cfg.voice_speaker)
    lines = []
    for lang, text in (("en", "Eleven Companion is ready."), ):
        t0 = time.perf_counter()
        audio, sr = synth(text, lang, 1.0)
        ms = (time.perf_counter() - t0) * 1000
        if not ctx.quick:
            sd, dv = _sd(), _dv()
            choice = _device_choice(ctx, "output_device")
            if dv is not None:
                st = dv.open_output_stream(choice, sd, samplerate=sr, channels=1, dtype="float32")
            else:
                st = sd.OutputStream(samplerate=sr, channels=1, dtype="float32")
            with st:
                st.write(audio.astype("float32").reshape(-1, 1))
        lines.append(f"{lang}: synthesized in {ms:.0f} ms ({len(audio) / sr:.1f} s of audio)"
                     + (" (not played in --quick)" if ctx.quick else " and played on the configured output"))
    return CheckResult("OK", "English speech synthesis", "\n".join(lines))


def _data_dirs(ctx: Ctx) -> list[Path]:
    """Candidate data dirs: configured, dev (app/data), installed (%LOCALAPPDATA%\\Eleven Companion\\data)."""
    out: list[Path] = []
    if ctx.cfg is not None and getattr(ctx.cfg, "data_dir", None):
        out.append(Path(ctx.cfg.data_dir))
    out.append(ctx.app_dir / "data")
    if getattr(sys, "frozen", False):
        out.append(Path(sys.executable).parent / "data")
    local = os.environ.get("LOCALAPPDATA")
    if local:
        out.append(Path(local) / "Eleven Companion" / "data")
    return out


def _wiki_paths(ctx: Ctx):
    dirs = _data_dirs(ctx)
    base = next((b for b in dirs if (b / "wiki").is_dir() and any((b / "wiki").glob("*.json"))), dirs[0])
    pages = base / "wiki"
    db = next((p for p in (base / "wiki.db", base / "index" / "wiki.db", pages / "index.db",
                           base / "index.db") if p.exists()), base / "wiki.db")
    return pages, db


def check_wiki(ctx: Ctx) -> CheckResult:
    pages, db = _wiki_paths(ctx)
    files = [f for f in pages.glob("*.json") if not f.name.startswith("_")] if pages.exists() else []
    if not files:
        ctx.shared["no_wiki"] = True
        return CheckResult("WARN", "Wiki", "no pages in data/wiki: skipped (run the app once to download it)")
    last = "unknown"
    st = pages / "_state.json"
    if st.exists():
        import json
        last = json.loads(st.read_text(encoding="utf-8")).get("last_update", "unknown")
    chunks = "index not built yet"
    if db.exists():
        import sqlite3
        c = sqlite3.connect(str(db))
        try:
            chunks = f"{c.execute('SELECT COUNT(*) FROM chunks').fetchone()[0]} chunks"
        finally:
            c.close()
    return CheckResult("OK", "Wiki", f"{len(files)} pages | {chunks} | last update {last}")


def check_graph(ctx: Ctx) -> CheckResult:
    """The last graph build, from graph_report.json next to the wiki DB."""
    import json
    pages, _db = _wiki_paths(ctx)
    path = pages.parent / "graph_report.json"
    try:
        rep = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return CheckResult("WARN", "Graph", "no graph report yet (built after the wiki)")
    if rep.get("error"):
        kept = ("the previous graph is still used" if (pages.parent / "graph.db").exists()
                else "no graph yet: answers use the wiki text only")
        return CheckResult("FAIL", "Graph", f"last build failed at {rep.get('failed_at', '?')}: "
                           f"{rep['error']}; {kept}")
    ents, edges = sum((rep.get("entities") or {}).values()), sum((rep.get("edges") or {}).values())
    head = f"{ents} entities | {edges} links | built in {rep.get('seconds', '?')} s"
    if rep.get("cargo_pages"):
        head += f" | {len(rep['cargo_pages'])} Cargo pages (data not in the wikitext)"
    if rep.get("empty_typed_pages"):
        head += f" | {len(rep['empty_typed_pages'])} pages without links (see graph_report.json)"
    failed = rep.get("failed") or []
    if failed:
        return CheckResult("WARN", "Graph", head + f"\n{len(failed)} unreadable pages: " +
                           ", ".join(failed[:10]) + (" …" if len(failed) > 10 else ""))
    return CheckResult("OK", "Graph", head)


LLM_BUDGET_WARN = 3600  # num_ctx 4096 minus the reply room


def check_llm_budget(ctx: Ctx) -> CheckResult:
    """Largest prompt Ollama reported (llm_stats.json): close to num_ctx means cut sources."""
    import json
    for data in _data_dirs(ctx):
        path = data / "llm_stats.json"
        if path.exists():
            try:
                n = int(json.loads(path.read_text(encoding="utf-8")).get("max_prompt_tokens") or 0)
            except (OSError, ValueError):
                continue
            text = f"largest prompt seen: {n} tokens (limit 4096)"
            return CheckResult("WARN" if n > LLM_BUDGET_WARN else "OK", "LLM budget", text)
    return CheckResult("OK", "LLM budget", "no answer measured yet")


def check_ai_understanding(ctx: Ctx) -> CheckResult:
    """Step 3: can the model translate questions (JSON) and call tools, and how fast."""
    import json
    for data in _data_dirs(ctx):
        path = data / "ai_stats.json"
        if not path.exists():
            continue
        try:
            st = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        model = st.get("model") or "?"
        if not st.get("on", True):
            return CheckResult("OK", "AI understanding", "off in Settings")
        if not st.get("json_ok"):
            return CheckResult("WARN", "AI understanding",
                               f"inactive: {model} gave no usable answer to the question sorting "
                               f"({st.get('count', 0)} tries); qwen3:8b is advised")
        tools = {True: "tools: yes", False: f"tools: no ({model} cannot call tools; qwen3:8b can)",
                 None: "tools: not tried yet"}[st.get("tools_ok")]
        avg = st.get("avg_ms")
        return CheckResult("OK", "AI understanding",
                           f"active ({model}, {avg if avg is not None else '?'} ms on average over "
                           f"{st.get('count', 0)} questions), {tools}")
    return CheckResult("OK", "AI understanding", "no question sorted by the AI yet")


def check_network(ctx: Ctx) -> CheckResult:
    import httpx
    from jarvis.tools.prices import PriceClient
    rows, bad = [], 0
    for name, url in (("horizonffxi.wiki", "https://horizonffxi.wiki/"), ("PSXI", "https://www.psxi.gg/"),
                      ("DuckDuckGo", "https://duckduckgo.com/")):
        t0 = time.perf_counter()
        try:
            r = httpx.get(url, timeout=6, follow_redirects=True, headers={"User-Agent": "jarvis-diag"})
            rows.append(f"{name}: HTTP {r.status_code} in {(time.perf_counter() - t0) * 1000:.0f} ms")
            bad += r.status_code >= 500
        except Exception as e:  # noqa: BLE001
            rows.append(f"{name}: unreachable ({type(e).__name__})")
            bad += 1
    pc = PriceClient()
    rows.append("PSXI token: " + ("configured" if pc.available() else "not configured (prices use the honest fallback)"))
    if not ctx.quick:
        from jarvis.tools.websearch import web_search
        t0 = time.perf_counter()
        try:
            n = len(web_search("Moat Carp HorizonXI", 8))
            rows.append(f"web_search: {n} result(s) in {time.perf_counter() - t0:.1f} s")
        except Exception as e:  # noqa: BLE001
            rows.append(f"web_search failed: {e}")
            bad += 1
    return CheckResult("OK" if not bad else "WARN", "Network", "\n".join(rows))


def check_ducking(platform: str | None = None, reader: Callable[[], int | None] | None = None) -> CheckResult:
    platform = platform or sys.platform
    t = "Windows Communications setting"
    if platform != "win32":
        return CheckResult("OK", t, na())

    def read():
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Multimedia\Audio") as k:
            return winreg.QueryValueEx(k, "UserDuckingPreference")[0]
    try:
        v = (reader or read)()
    except OSError:
        v = None
    if v == 3:
        return CheckResult("OK", t, "UserDuckingPreference = 3 (Do nothing)")
    shown = "unset (Windows reduces volume by 80% by default)" if v is None else str(v)
    return CheckResult("WARN", t, f"UserDuckingPreference : {shown}. Windows lowers Eleven Companion' volume during Discord calls. "
                                  "Sound > Communications > Do nothing.")



def check_audio_endpoints(ctx: Ctx) -> CheckResult:
    sd = _sd()
    outs = list_devices("output", sd)
    apis = ", ".join(h["name"] for h in sd.query_hostapis())
    details = [f"host APIs: {apis}", f"{len(outs)} output endpoint(s):"]
    details += [f"  [{d['index']}] {d['name']} ({d['api']}){' [Bluetooth]' if d['bluetooth'] else ''}" for d in outs]
    details.append(f"configured output_device: {_device_choice(ctx, 'output_device') or 'default'}")
    if sys.platform != "win32":
        details.append("Bluetooth profile detection: " + na())
        return CheckResult("OK", "Audio endpoints", "\n".join(details))
    dev_out, dev_in = _default_name("output", sd), _default_name("input", sd)
    dv = _dv()
    comm = dv.default_communications_name() if dv else None
    details.append(f"default output: {dev_out} | default communications output: {comm or 'unknown'} | default mic: {dev_in}")
    try:
        info = sd.query_devices(kind="output")
        details.append(f"reported output latency {info['default_low_output_latency'] * 1000:.0f} ms "
                       "(loopback impossible: Bluetooth delay is estimated from this)")
    except Exception as e:  # noqa: BLE001
        details.append(f"output latency unknown: {e}")
    if any(d["bluetooth"] for d in outs):
        hf_now = any(_is_hf(n or "") for n in (comm, dev_in))
        details.append("active Bluetooth profile: " + (
            "Hands-Free (HFP): the default communications device / default mic is the Hands-Free endpoint"
            if hf_now else "undetermined (both Stereo and Hands-Free endpoints always exist; it is HFP only "
                           "when the default communications device or mic is the Hands-Free endpoint)"))
    else:
        details.append("no Bluetooth endpoint detected")
    return CheckResult("OK", "Audio endpoints", "\n".join(details))



WINDOW_S = 4.5


def switch_gap_ms(stamps: list[float], t_open: float, t_end: float, stream_active: bool,
                  flagged: int = 0) -> tuple[float, str | None]:
    """Largest output silence after the mic opened, trailing silence included.
    Returns (gap_ms, problem) where problem is set if the stream died or reported errors."""
    after = [t for t in stamps if t >= t_open]
    pts = [t_open] + after + [t_end]  # t_end - last stamp = trailing silence
    gap = max(b - a for a, b in zip(pts, pts[1:])) * 1000
    problem = None
    if not stream_active:
        problem = "the output stream died when the mic opened"
    elif flagged:
        problem = f"{flagged} callback(s) reported underflow/errors"
    return gap, problem


def check_bt_switch(ctx: Ctx) -> CheckResult:
    t = "Bluetooth A2DP->HFP switch gap"
    if sys.platform != "win32":
        return CheckResult("OK", t, na())
    sd = _sd()
    outs = list_devices("output", sd)
    if not any(d["bluetooth"] for d in outs):
        return CheckResult("OK", t, "no Bluetooth endpoint: not applicable")
    import numpy as np
    dv = _dv()
    choice = _device_choice(ctx, "output_device")
    stamps: list[float] = []
    flagged = [0]
    sr = 22050

    def cb(outdata, frames, ti, status):
        stamps.append(time.perf_counter())
        if status:
            flagged[0] += 1
        outdata[:] = 0.02 * np.sin(2 * np.pi * 440 * (np.arange(frames) / sr))[:, None]
    try:
        kw = dict(samplerate=sr, channels=1, callback=cb)
        out_st = dv.open_output_stream(choice, sd, **kw) if dv else sd.OutputStream(**kw)
        with out_st:
            time.sleep(0.5)
            t_open = time.perf_counter()
            in_st = dv.open_input_stream(_device_choice(ctx, "input_device"), sd, samplerate=16000, channels=1) \
                if dv else sd.InputStream(samplerate=16000, channels=1)
            with in_st:
                time.sleep(WINDOW_S)
            t_end = time.perf_counter()
            active = out_st.active
    except Exception as e:  # noqa: BLE001
        return CheckResult("WARN", t, f"test could not run: {e}")
    gap, problem = switch_gap_ms(stamps, t_open, t_end, active, flagged[0])
    advice = ("Stay in a Discord call to keep your headset in HFP mode, use a wired microphone or a "
              "2.4 GHz USB headset, or enable mic pre-roll (keeps the microphone open).")
    if problem:
        return CheckResult("WARN", t, f"{problem}; output gap {gap:.0f} ms. {advice}")
    if gap > BT_SWITCH_GAP_MS:
        return CheckResult("WARN", t, f"output gap {gap:.0f} ms > {BT_SWITCH_GAP_MS} ms when the mic opens. {advice}")
    return CheckResult("OK", t, f"output gap {gap:.0f} ms")


def check_log_tail(ctx: Ctx) -> CheckResult:
    cfg = _config(ctx)
    p = Path(cfg.log_dir) / "jarvis.log"
    if not p.exists():
        return CheckResult("OK", "Last 200 log lines", "no log yet")
    return CheckResult("OK", "Last 200 log lines",
                       "\n".join(p.read_text(encoding="utf-8", errors="replace").splitlines()[-200:]))


# ---- bench -----------------------------------------------------------------------------------
def _resample(a, sr_from: int, sr_to: int = 16000):
    import numpy as np
    if sr_from == sr_to:
        return a
    n = int(len(a) * sr_to / sr_from)
    return np.interp(np.linspace(0, len(a) - 1, n), np.arange(len(a)), a).astype("float32")


def ensure_samples(ctx: Ctx) -> list[tuple[str, str, str, Path]]:
    """The 7 WAVs (16 kHz mono), generated with Piper on first run if missing."""
    import numpy as np
    cfg = _config(ctx)
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    synth = None
    out = []
    for stem, lang, text in BENCH_QUESTIONS:
        p = SAMPLES_DIR / f"{stem}.wav"
        if not p.exists():
            if synth is None:
                from jarvis.tts import EnglishSynth
                synth = EnglishSynth(ctx.app_dir / "data" / "voices", {"en": cfg.voice_en}, cfg.voice_speaker)
            audio, sr = synth(text, lang, 1.0)
            pcm = (np.clip(_resample(audio, sr), -1, 1) * 32767).astype("<i2")
            with wave.open(str(p), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(16000)
                w.writeframes(pcm.tobytes())
        out.append((stem, lang, text, p))
    return out


def _read_wav(p: Path):
    import numpy as np
    with wave.open(str(p), "rb") as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype("float32") / 32768.0


def check_bench(ctx: Ctx) -> CheckResult:
    if ctx.shared.get("no_wiki"):
        return CheckResult("WARN", "Bench", "skipped: the wiki is empty (not downloaded in diag)")
    cfg = _config(ctx)
    pages, db = _wiki_paths(ctx)
    if not db.exists():
        return CheckResult("WARN", "Bench", "skipped: wiki index not built yet (start the app once)")
    from jarvis.answer import Answerer, Say
    from jarvis.knowledge.index import WikiIndex, ollama_embedder
    from jarvis.llm import LLM
    from jarvis.router import route
    from jarvis.stt import Transcriber
    from jarvis.tts import EnglishSynth
    samples = ensure_samples(ctx)
    index = WikiIndex(db, ollama_embedder(cfg.ollama_url, cfg.embed_model))
    llm = LLM(cfg.ollama_url, cfg.llm_model)
    if not llm.ping():
        return CheckResult("FAIL", "Bench", "Ollama/model not available")
    from jarvis import stt_cpp
    data = ctx.app_dir / "data"
    server = stt_cpp.ensure_server(data) if stt_cpp.wanted(cfg.whisper_device) else None
    if server is not None:  # the same engine the app picks: whisper.cpp on an AMD / Intel GPU
        stt = stt_cpp.WhisperCppTranscriber(cfg.whisper_model, server, data / "whisper-models")
    else:
        stt = Transcriber(cfg.whisper_model, "cpu" if cfg.whisper_device == "vulkan" else cfg.whisper_device,
                          download_root=str(data / "whisper"))
    ctx.out(f">> Bench: Whisper {stt.model_name} on {stt.device}")
    synth = EnglishSynth(ctx.app_dir / "data" / "voices", {"en": cfg.voice_en}, cfg.voice_speaker)
    ctx.out(">> Bench: warming up models...")
    stt.load()
    synth("Ready.", "en", 1.0)
    peak = [_vram_used_mib() or 0]
    stop = threading.Event()

    def sampler():
        while not stop.wait(2):
            peak[0] = max(peak[0], _vram_used_mib() or 0)
    threading.Thread(target=sampler, daemon=True).start()
    rows, firsts = [], []
    try:
        for stem, lang, text, wav in samples:
            audio = _read_wav(wav)
            t0 = time.perf_counter()
            tr = stt.transcribe(audio)
            t_stt = time.perf_counter() - t0
            q = tr.text or text
            t0 = time.perf_counter()
            route(q, index)
            t_route = time.perf_counter() - t0
            t0 = time.perf_counter()
            first, ltok, t_llm = None, None, 0.0
            for ev in Answerer(index, llm, cfg).run(q, tr.lang, threading.Event()):
                if isinstance(ev, Say) and first is None:
                    first, t_llm = ev, time.perf_counter() - t0
                if type(ev).__name__ == "Done":
                    ltok = ev.timings.get("llm_first_token")
            if first is None:
                rows.append(f"{stem} [{lang}] no sentence produced (STT heard: {tr.text!r})")
                continue
            t0 = time.perf_counter()
            synth(first.text, first.lang, 1.0)
            t_tts = time.perf_counter() - t0
            total = t_stt + t_llm + t_tts
            firsts.append(total)
            tok = f" (1st token {ltok:.0f}ms)" if ltok else ""
            rows.append(f"{stem} [{lang}] stt {t_stt:.2f}s | route {t_route * 1000:.0f}ms | "
                        f"llm->1st sentence {t_llm:.2f}s{tok} | tts {t_tts:.2f}s | first audio {total:.2f}s"
                        f" | heard {tr.text!r}")
    finally:
        stop.set()
        getattr(stt, "close", lambda: None)()
    if not firsts:
        return CheckResult("FAIL", "Bench", "\n".join(rows) or "no result")
    med = statistics.median(firsts)
    cmp = compare_target("wiki", med)
    rows.append(f"median first audio {med:.2f}s (stt + LLM to 1st sentence incl. routing + TTS; the route column is informational, not added) vs target {TARGETS_S['wiki']}s")
    rows.append(f"VRAM peak during bench: {peak[0]} MiB" if peak[0] else "VRAM peak: " + na())
    return CheckResult(cmp.status, f"Bench: {cmp.title}", "\n".join(rows))


# ---- runner ----------------------------------------------------------------------------------
def _gpu(ctx: Ctx) -> CheckResult:
    return check_gpu()


def _hotkey_exists(ctx: Ctx) -> CheckResult:
    return check_hotkey_available(_config(ctx).hotkey)


def _ducking(ctx: Ctx) -> CheckResult:
    return check_ducking()


CHECKS_QUICK = [check_system, _gpu, check_ollama, check_cuda, check_microphones, _hotkey_exists,
                _ducking, check_audio_endpoints, check_tts, check_wiki, check_graph, check_llm_budget,
                check_ai_understanding, check_network, check_log_tail]
CHECKS_FULL = [check_system, _gpu, check_ollama, check_cuda, check_microphones, check_mic_record,
               _ducking, check_audio_endpoints, check_bt_switch, check_hotkey, check_tts, check_wiki,
               check_graph, check_llm_budget, check_ai_understanding, check_network, check_bench,
               check_log_tail]


def _call(fn, ctx: Ctx) -> CheckResult:
    try:
        return fn(ctx)
    except Exception as e:  # noqa: BLE001
        tb = traceback.format_exc(limit=3)
        name = getattr(fn, "__name__", "check").replace("check_", "").strip("_")
        return CheckResult("FAIL", name, f"{type(e).__name__}: {e}\n{tb}")


def run(quick: bool = False, out: Callable[[str], None] = print, app_dir: Path | None = None) -> str:
    """Run every check; each line goes to `out` as soon as it is known. Returns the full report."""
    lines: list[str] = []

    def safe(s: str) -> None:
        try:
            out(s)
        except UnicodeEncodeError:
            out(s.encode("ascii", "replace").decode("ascii"))

    def emit(s: str) -> None:
        s = redact(s)
        lines.append(s)
        safe(s)
    # app_dir: folder of the config.toml in use (DEV runs the code folder with the installed config)
    ctx = Ctx(app_dir=app_dir or APP_DIR, quick=quick, out=lambda s: safe(redact(s)))
    emit(f"Eleven Companion diagnostic {time.strftime('%Y-%m-%d %H:%M:%S')} {'(quick)' if quick else '(full)'}")
    emit("")
    for fn in (CHECKS_QUICK if quick else CHECKS_FULL):
        r = _call(fn, ctx)
        emit(f"{r.status:4} {r.title}")
        for ln in r.details.splitlines():
            emit(f"       {ln}")
    for ln in FOOTER:
        emit(ln)
    return "\n".join(lines) + "\n"


def default_out_path() -> Path:
    base = Path(sys.executable).parent if getattr(sys, "frozen", False) else APP_DIR
    return base / "diag-report.txt"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Eleven Companion diagnostic")
    ap.add_argument("--quick", action="store_true", help="skip mic, hotkey and bench")
    ap.add_argument("--out", type=Path, default=None, help="report path (default diag-report.txt)")
    a = ap.parse_args(argv)
    os.chdir(APP_DIR)
    rep = run(quick=a.quick, out=print)  # run() survives unencodable consoles
    path = a.out or default_out_path()
    path.write_text(rep, encoding="utf-8")
    print(f"\nReport written: {redact(str(path))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
