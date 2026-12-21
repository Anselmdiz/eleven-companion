"""Audio devices that coexist with the game and Discord.

- Streams are always opened in WASAPI *shared* mode on Windows (never exclusive), so the
  game, Discord and Eleven Companion mix normally and Discord keeps the mic while Eleven Companion reads it.
- Bluetooth headsets: once any app opens the headset mic, Windows switches it to the
  Hands-Free (HFP) profile and mutes the "Headphones (stereo)" endpoint. Eleven Companion then plays
  on the Hands-Free endpoint, the default *communications* device, like Discord does.
- Optional game ducking (pycaw): only pol.exe / ashita-cli.exe are lowered, never Discord.

`sd` (sounddevice), `platform` and the pycaw lookups are injectable so this runs in tests.
"""
from __future__ import annotations

import re
import sys
import threading
from typing import Callable

from jarvis.logs import get_logger

log = get_logger(__name__)

COMMUNICATIONS = "communications"  # output setting: follow the default communications device
BT_MARKERS = ("hands-free", "headset", "bluetooth")
GAME_PROCESSES = ("pol.exe", "ashita-cli.exe")
DUCK_FACTOR = 0.4


def _sd(sd):
    if sd is None:
        import sounddevice as sd  # noqa: PLC0415
    return sd


def _platform(platform: str | None) -> str:
    return platform or sys.platform


def _wasapi_index(sd) -> int | None:
    for i, h in enumerate(sd.query_hostapis()):
        if "wasapi" in str(h.get("name", "")).lower():
            return i
    return None


def _bt_base(name: str) -> str:
    """'Headset (WH-1000XM4 Hands-Free AG Audio)' -> 'wh-1000xm4'."""
    m = re.search(r"\((.*)\)", name)
    inner = (m.group(1) if m else name).lower()
    inner = re.sub(r"\b(hands-free( ag audio)?|stereo|bluetooth)\b", "", inner)
    return re.sub(r"\s+", " ", inner).strip()


def _is_hands_free(name: str) -> bool:
    return "hands-free" in name.lower()


def _devices(kind: str, sd, platform: str) -> list[dict]:
    sd = _sd(sd)
    key = "max_input_channels" if kind == "input" else "max_output_channels"
    api = _wasapi_index(sd) if _platform(platform) == "win32" else None
    out = []
    for i, d in enumerate(sd.query_devices()):
        if d.get(key, 0) <= 0 or (api is not None and d.get("hostapi") != api):
            continue
        out.append({"index": i, "name": d["name"]})
    hf = {_bt_base(d["name"]) for d in out if _is_hands_free(d["name"])}
    for d in out:
        low = d["name"].lower()
        d["bluetooth"] = any(m in low for m in BT_MARKERS) or _bt_base(d["name"]) in hf
    return out


def list_input_devices(sd=None, platform: str | None = None) -> list[dict]:
    return _devices("input", sd, _platform(platform))


def list_output_devices(sd=None, platform: str | None = None) -> list[dict]:
    return _devices("output", sd, _platform(platform))


def _default_index(kind: str, sd, platform: str) -> int | None:
    sd = _sd(sd)
    if _platform(platform) == "win32":
        api = _wasapi_index(sd)
        if api is not None:
            h = sd.query_hostapis()[api]
            idx = h.get("default_input_device" if kind == "input" else "default_output_device", -1)
            if idx is not None and idx >= 0:
                return idx
    dflt = sd.default.device
    idx = dflt[0 if kind == "input" else 1] if isinstance(dflt, (list, tuple)) else dflt
    return idx if isinstance(idx, int) and idx >= 0 else None


def resolve_device(name: str | None, kind: str, sd=None, platform: str | None = None) -> int | None:
    """Device name (as listed) -> index; '' / None / unknown -> the default device."""
    devs = _devices(kind, sd, _platform(platform))
    if name:
        for d in devs:
            if d["name"] == name:
                return d["index"]
        for d in devs:  # PortAudio may shorten names
            if d["name"].startswith(name) or name.startswith(d["name"]):
                return d["index"]
        log.warning("%s device %r not found, using the default", kind, name)
    return _default_index(kind, sd, platform)


def _communications_endpoint(flow: int, platform: str | None = None, comtypes_mod=None,
                             utilities=None) -> str | None:
    """Friendly name of Windows' default *communications* endpoint (IMMDeviceEnumerator
    through pycaw); flow 0 = eRender (output), 1 = eCapture (mic). None elsewhere.

    Called from recorder / TTS / uvicorn worker threads, where COM is not initialised:
    CoInitialize here, CoUninitialize in finally (only if our init succeeded; an
    RPC_E_CHANGED_MODE error means the thread already has COM, which is usable)."""
    if _platform(platform) != "win32":
        return None
    inited = False
    try:
        if comtypes_mod is None:
            import comtypes as comtypes_mod  # noqa: PLC0415
        try:
            comtypes_mod.CoInitialize()
            inited = True
        except OSError as e:
            log.info("COM already initialised on this thread (%s)", type(e).__name__)
        if utilities is None:
            from pycaw.pycaw import AudioUtilities as utilities  # noqa: PLC0415
        enum = utilities.GetDeviceEnumerator()
        dev = enum.GetDefaultAudioEndpoint(flow, 2)  # role 2 = eCommunications
        return utilities.CreateDevice(dev).FriendlyName
    except Exception as e:  # noqa: BLE001
        log.warning("default communications %s unknown, using the console default: %s: %s",
                    "mic" if flow == 1 else "output", type(e).__name__, e)
        return None
    finally:
        if inited:
            try:
                comtypes_mod.CoUninitialize()
            except Exception:  # noqa: BLE001
                pass


def default_communications_name() -> str | None:
    return _communications_endpoint(0)


def default_communications_capture_name() -> str | None:
    return _communications_endpoint(1)


def resolve_input(name: str | None, sd=None, platform: str | None = None,
                  communications_name: Callable[[], str | None] = default_communications_capture_name
                  ) -> int | None:
    """'' = the default communications mic (the one Discord uses), else the console default."""
    if not name:
        comm = communications_name()
        if comm:
            return resolve_device(comm, "input", sd, platform)
    return resolve_device(name, "input", sd, platform)


def resolve_output(choice: str | None, sd=None, platform: str | None = None,
                   communications_name: Callable[[], str | None] = default_communications_name
                   ) -> int | None:
    """Output setting -> device index, sending Bluetooth audio to the Hands-Free endpoint."""
    platform = _platform(platform)
    outs = _devices("output", sd, platform)
    if not choice and any(d["bluetooth"] for d in outs):
        choice = COMMUNICATIONS  # same rule as default_output_choice()
    if choice == COMMUNICATIONS:
        name = communications_name()
        if name:
            return resolve_device(name, "output", sd, platform)
        hf = [d for d in outs if _is_hands_free(d["name"])]
        return hf[0]["index"] if hf else _default_index("output", sd, platform)
    idx = resolve_device(choice, "output", sd, platform)
    chosen = next((d for d in outs if d["index"] == idx), None)
    if chosen and chosen["bluetooth"] and not _is_hands_free(chosen["name"]):
        base = _bt_base(chosen["name"])
        for d in outs:
            if _is_hands_free(d["name"]) and _bt_base(d["name"]) == base:
                return d["index"]
    return idx


def mark_bluetooth(devs: list[dict]) -> list[dict]:
    """Adds 'bluetooth' to each {name, ...} (markers in the name, or a Hands-Free twin)."""
    hf = {_bt_base(d["name"]) for d in devs if _is_hands_free(d["name"])}
    out = []
    for d in devs:
        low = d["name"].lower()
        out.append({**d, "bluetooth": any(m in low for m in BT_MARKERS) or _bt_base(d["name"]) in hf})
    return out


def default_output_from_list(outs: list[dict]) -> str:
    """'communications' as soon as a Bluetooth endpoint is listed, else '' (system default)."""
    return COMMUNICATIONS if any(d["bluetooth"] for d in mark_bluetooth(outs)) else ""


def default_output_choice(sd=None, platform: str | None = None) -> str:
    return default_output_from_list(_devices("output", sd, _platform(platform)))


def _shared_settings(sd, platform: str) -> dict:
    if platform != "win32" or not hasattr(sd, "WasapiSettings"):
        return {}
    try:  # auto_convert lets shared mode accept 16 kHz / 22 kHz streams
        return {"extra_settings": sd.WasapiSettings(exclusive=False, auto_convert=True)}
    except TypeError:
        return {"extra_settings": sd.WasapiSettings(exclusive=False)}


def open_input_stream(device_name: str | None, sd=None, platform: str | None = None,
                      communications_name: Callable[[], str | None] = default_communications_capture_name,
                      **kw):
    sd, platform = _sd(sd), _platform(platform)
    dev = resolve_input(device_name, sd, platform, communications_name)
    return sd.InputStream(device=dev, **_shared_settings(sd, platform), **kw)


def open_output_stream(choice: str | None, sd=None, platform: str | None = None,
                       communications_name: Callable[[], str | None] = default_communications_name,
                       **kw):
    sd, platform = _sd(sd), _platform(platform)
    dev = resolve_output(choice, sd, platform, communications_name)
    return open_output_device(dev, sd, platform, **kw)


def open_output_device(device: int | None, sd=None, platform: str | None = None, **kw):
    """Output stream on an already resolved device, in WASAPI shared mode with auto_convert
    on Windows. The one place output streams are opened (TTS and diagnostic alike)."""
    sd, platform = _sd(sd), _platform(platform)
    return sd.OutputStream(device=device, **_shared_settings(sd, platform), **kw)


def _pycaw_sessions() -> list:
    from pycaw.pycaw import AudioUtilities  # noqa: PLC0415
    return AudioUtilities.GetAllSessions()


class GameDucker:
    """Lowers the game's own volume while Eleven Companion speaks; never touches other apps."""

    def __init__(self, get_sessions: Callable[[], list] = _pycaw_sessions,
                 processes: tuple[str, ...] = GAME_PROCESSES, factor: float = DUCK_FACTOR):
        self._get, self._procs, self._factor = get_sessions, processes, factor
        self._saved: list[tuple[object, float]] = []
        self._lock = threading.Lock()

    def duck(self) -> None:
        with self._lock:
            if self._saved:
                return
            try:
                for s in self._get():
                    proc = getattr(s, "Process", None)
                    if proc is None or proc.name().lower() not in self._procs:
                        continue
                    vol = s.SimpleAudioVolume
                    level = vol.GetMasterVolume()
                    self._saved.append((vol, level))
                    vol.SetMasterVolume(level * self._factor, None)
            except Exception as e:  # noqa: BLE001
                log.warning("game ducking failed: %s", e)

    def restore(self) -> None:
        with self._lock:
            for vol, level in self._saved:
                try:
                    vol.SetMasterVolume(level, None)
                except Exception as e:  # noqa: BLE001
                    log.warning("game volume restore failed: %s", e)
            self._saved = []
