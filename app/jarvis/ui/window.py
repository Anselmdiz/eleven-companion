"""The Eleven Companion window (pywebview: WebView2 on Windows, WebKit on macOS).

webview.start() must run on the main thread and blocks until the window closes; the
server, the session and the tray run in other threads.
"""
from __future__ import annotations

import sys
from pathlib import Path

from jarvis.logs import get_logger

log = get_logger(__name__)

_window = None


def open_window(url: str, title: str = "Eleven Companion", on_top: bool = False, start: bool = True,
                width: int = 1100, height: int = 820, **start_kw):
    import webview  # noqa: PLC0415 (needs a display)
    global _window
    set_app_id()
    _window = webview.create_window(title, url, width=width, height=height, on_top=on_top,
                                    min_size=(640, 480), background_color="#111418")
    try:
        _window.events.shown += lambda: set_window_icon(title)
    except Exception:  # noqa: BLE001 - an older pywebview: the exe icon only
        log.debug("window icon hook unavailable", exc_info=True)
    if start:
        if sys.platform == "win32" and ICO.is_file():
            # WinForms otherwise extracts the Python interpreter's icon in DEV.
            start_kw.setdefault("icon", str(ICO))
        webview.start(**start_kw)
    return _window


APP_ID = "ElevenCompanion.Desktop"
ICO = Path(__file__).resolve().parent / "static" / "brand" / "jarvis.ico"


def set_app_id(platform: str = sys.platform) -> bool:
    """Windows: our own taskbar identity, so the logo shows instead of python's (dev.bat)."""
    if platform != "win32":
        return False
    try:
        import ctypes  # noqa: PLC0415
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_ID)
        return True
    except Exception:  # noqa: BLE001
        log.debug("app id not set", exc_info=True)
        return False


def set_window_icon(title: str, platform: str = sys.platform) -> bool:
    """Windows: the logo on the window and its taskbar button (WM_SETICON, big and small)."""
    if platform != "win32" or not ICO.exists():
        return False
    try:
        import ctypes  # noqa: PLC0415
        from ctypes import wintypes
        u = ctypes.WinDLL("user32", winmode=0x800)
        u.FindWindowW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR]
        u.FindWindowW.restype = wintypes.HWND
        u.LoadImageW.argtypes = [wintypes.HINSTANCE, wintypes.LPCWSTR, wintypes.UINT,
                                 ctypes.c_int, ctypes.c_int, wintypes.UINT]
        u.LoadImageW.restype = wintypes.HANDLE
        u.SendMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
        u.SendMessageW.restype = wintypes.LPARAM
        hwnd = u.FindWindowW(None, title)
        if not hwnd:
            return False
        IMAGE_ICON, LR_LOADFROMFILE, WM_SETICON = 1, 0x10, 0x80
        for which, size in ((1, 32), (0, 16)):  # ICON_BIG, ICON_SMALL
            h = u.LoadImageW(None, str(ICO), IMAGE_ICON, size, size, LR_LOADFROMFILE)
            if h:
                u.SendMessageW(hwnd, WM_SETICON, which, h)
        return True
    except Exception:  # noqa: BLE001
        log.debug("window icon not set", exc_info=True)
        return False


def set_on_top(flag: bool) -> None:
    if _window is not None:
        _window.on_top = bool(flag)


def show() -> None:
    if _window is not None:
        _window.show()
        _window.restore()


def focus() -> None:
    """Brings the window to the front (restore + a brief always-on-top toggle)."""
    show()
    if _window is not None:
        prev = bool(getattr(_window, "on_top", False))
        _window.on_top = True
        _window.on_top = prev


def show_tab(tab: str) -> None:
    """Brings the window up on a tab: 'assistant' | 'settings' | 'diag'."""
    show()
    if _window is not None:
        _window.evaluate_js(f"window.jarvisShowTab && window.jarvisShowTab({tab!r})")


def close() -> None:
    if _window is not None:
        _window.destroy()
