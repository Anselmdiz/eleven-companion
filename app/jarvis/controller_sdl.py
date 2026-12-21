"""Windows SDL2 input backend. No video subsystem, input injection or device grabs."""
from __future__ import annotations

import ctypes as ct
from importlib.metadata import distribution
from pathlib import Path
import sys

from jarvis.controllers import BUTTONS, TRIGGERS

_GAMECONTROLLER = 0x2000
_INT, _PTR = ct.c_int, ct.c_void_p


def _load():
    if getattr(sys, "frozen", False):
        path = Path(sys._MEIPASS) / "controller" / "SDL2.dll"
    else:
        path = distribution("pysdl2-dll").locate_file("sdl2dll/dll/SDL2.dll")
    lib = ct.CDLL(str(path), winmode=0x900)

    def bind(name, result, *args):
        fn = getattr(lib, "SDL_" + name)
        fn.argtypes, fn.restype = args, result
        setattr(lib, name, fn)

    bind("SetMainReady", None)
    bind("SetHint", _INT, ct.c_char_p, ct.c_char_p)
    bind("InitSubSystem", _INT, ct.c_uint32)
    bind("QuitSubSystem", None, ct.c_uint32)
    bind("GetError", ct.c_char_p)
    bind("PumpEvents", None)
    bind("FlushEvents", None, ct.c_uint32, ct.c_uint32)
    bind("NumJoysticks", _INT)
    bind("JoystickGetDeviceInstanceID", ct.c_int32, _INT)
    bind("IsGameController", _INT, _INT)
    bind("GameControllerOpen", _PTR, _INT)
    bind("GameControllerClose", None, _PTR)
    bind("GameControllerGetJoystick", _PTR, _PTR)
    bind("GameControllerGetButton", ct.c_uint8, _PTR, _INT)
    bind("GameControllerGetAxis", ct.c_int16, _PTR, _INT)
    bind("JoystickOpen", _PTR, _INT)
    bind("JoystickClose", None, _PTR)
    bind("JoystickGetAttached", _INT, _PTR)
    bind("JoystickNumButtons", _INT, _PTR)
    bind("JoystickGetButton", ct.c_uint8, _PTR, _INT)
    bind("JoystickNumHats", _INT, _PTR)
    bind("JoystickGetHat", ct.c_uint8, _PTR, _INT)
    return lib


class _Device:
    def __init__(self, sdl, index):
        self.sdl = sdl
        self.pad = sdl.GameControllerOpen(index) if sdl.IsGameController(index) else None
        self.stick = sdl.GameControllerGetJoystick(self.pad) if self.pad else sdl.JoystickOpen(index)
        self.triggers = set()

    def close(self):
        if self.pad:
            self.sdl.GameControllerClose(self.pad)
        elif self.stick:
            self.sdl.JoystickClose(self.stick)

    def buttons(self):
        sdl = self.sdl
        if self.pad:
            held = {key for i, key in enumerate(BUTTONS) if sdl.GameControllerGetButton(self.pad, i)}
            # Analog trigger axes range from 0 to 32767. Hysteresis prevents mic chatter.
            for axis, key in enumerate(TRIGGERS, 4):
                value = sdl.GameControllerGetAxis(self.pad, axis)
                if value >= 18000:
                    self.triggers.add(key)
                elif value <= 11000:
                    self.triggers.discard(key)
            return held | self.triggers

        # A joystick without an SDL mapping still exposes numbered buttons and hats.
        held = {f"B{i+1}" for i in range(sdl.JoystickNumButtons(self.stick))
                if sdl.JoystickGetButton(self.stick, i)}
        for i in range(sdl.JoystickNumHats(self.stick)):
            mask = sdl.JoystickGetHat(self.stick, i)
            for bit, name in enumerate(("Up", "Right", "Down", "Left")):
                if mask & (1 << bit):
                    held.add(f"H{i+1}{name}")
        return held


class Pads:
    def __enter__(self):
        self.devices = {}
        self.sdl = sdl = _load()
        sdl.SetMainReady()
        sdl.SetHint(b"SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS", b"1")
        # Use native XInput for Xbox pads. Its two trigger axes stay independent
        # while both are held, without SDL's Raw Input trigger reconstruction.
        sdl.SetHint(b"SDL_JOYSTICK_RAWINPUT", b"0")
        sdl.SetHint(b"SDL_XINPUT_ENABLED", b"1")
        if sdl.InitSubSystem(_GAMECONTROLLER) < 0:
            raise OSError(sdl.GetError().decode(errors="replace"))
        return self

    def read(self):
        sdl = self.sdl
        sdl.PumpEvents()
        sdl.FlushEvents(0x600, 0x6ff)  # joystick and controller events, polled below
        # Instance IDs survive the device index reshuffle when another pad disconnects.
        for uid, device in list(self.devices.items()):
            if not sdl.JoystickGetAttached(device.stick):
                device.close()
                del self.devices[uid]
        for index in range(sdl.NumJoysticks()):
            uid = sdl.JoystickGetDeviceInstanceID(index)
            if uid >= 0 and uid not in self.devices:
                device = _Device(sdl, index)
                if device.stick:
                    self.devices[uid] = device
                else:
                    device.close()
        return {uid: device.buttons() for uid, device in self.devices.items()}

    def __exit__(self, *exc):
        for device in self.devices.values():
            device.close()
        self.sdl.QuitSubSystem(_GAMECONTROLLER)
