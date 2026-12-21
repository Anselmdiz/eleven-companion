"""Start with Windows: a value under HKCU\\...\\Run (no admin rights needed)."""
from __future__ import annotations

import sys
from pathlib import Path

from jarvis.logs import get_logger

log = get_logger(__name__)

RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"
VALUE_NAME = "Eleven Companion"


def launch_command() -> str:
    """The packaged .exe itself, else pythonw -m jarvis.main from the app folder."""
    if getattr(sys, "frozen", False):
        return f'"{sys.executable}"'
    exe = Path(sys.executable)
    pyw = exe.with_name("pythonw.exe")
    return f'"{pyw if pyw.exists() else exe}" -m jarvis.main'


def set_enabled(enabled: bool, winreg=None, command: str | None = None) -> bool:
    """Returns True when the registry was changed; False off Windows."""
    if winreg is None:
        if sys.platform != "win32":
            log.info("start with Windows ignored on %s", sys.platform)
            return False
        import winreg  # noqa: PLC0415
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY, 0, winreg.KEY_SET_VALUE) as k:
        if enabled:
            winreg.SetValueEx(k, VALUE_NAME, 0, winreg.REG_SZ, command or launch_command())
        else:
            try:
                winreg.DeleteValue(k, VALUE_NAME)
            except FileNotFoundError:
                pass
    return True
