"""Tray icon (pystray): Open, Pause/Resume, Diagnostic, Quit.

pystray is imported only in create_tray(), so tests run without a display. On Windows,
icon.run_detached() lets pywebview keep the main thread.
"""
from __future__ import annotations

from typing import Callable

from jarvis.logs import get_logger

log = get_logger(__name__)


def menu_items(on_open: Callable[[], None], on_toggle_pause: Callable[[], None],
               on_diag: Callable[[], None], on_quit: Callable[[], None],
               is_paused: Callable[[], bool]) -> list[tuple]:
    """(label or label function, callback) in menu order."""
    return [
        ("Open", on_open),
        (lambda: "Resume" if is_paused() else "Pause", on_toggle_pause),
        ("Diagnostics", on_diag),
        ("Quit", on_quit),
    ]


def icon_image(paused: bool = False, size: int = 64):
    """The app logo (jarvis.brand), grey while paused."""
    from jarvis.brand import logo  # noqa: PLC0415
    return logo(size, paused=paused)


def create_tray(on_open, on_toggle_pause, on_diag, on_quit, is_paused, title: str = "Eleven Companion"):
    """Builds the pystray Icon (not started). Call .run_detached() or .run()."""
    import pystray  # noqa: PLC0415 (needs a display / tray)

    def wrap(fn):
        def cb(icon, item):  # pystray passes (icon, item)
            try:
                fn()
            finally:
                icon.icon = icon_image(is_paused())
                icon.update_menu()
        return cb

    items = []
    for label, fn in menu_items(on_open, on_toggle_pause, on_diag, on_quit, is_paused):
        text = (lambda f: (lambda item: f()))(label) if callable(label) else label
        items.append(pystray.MenuItem(text, wrap(fn), default=(label == "Open")))
    icon = pystray.Icon("Eleven Companion", icon_image(is_paused()), title, menu=pystray.Menu(*items))
    return icon
