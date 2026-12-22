"""Windows notification icon using the WinForms runtime already loaded by WebView."""
import threading
from typing import Callable

from jarvis.brand import TRAY_ICONS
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


class WindowsTray:
    """WinForms tray with its own message loop, separate from the WebView window."""

    def __init__(self, items, is_paused, title):
        self.items, self.is_paused, self.title = items, is_paused, title
        self.ready = threading.Event()
        self.closing = threading.Event()
        self.thread = threading.Thread(target=self._run, name="Tray", daemon=True)
        self.error = None

    def _run(self):
        try:
            self._loop()
        except Exception as exc:
            self.error = exc
            log.exception("Windows tray failed")
        finally:
            self.ready.set()

    def _loop(self):
        import clr
        clr.AddReference("System.Drawing")
        clr.AddReference("System.Windows.Forms")
        from System.Drawing import Icon
        from System.Windows.Forms import (Application, ContextMenuStrip, MouseButtons,
                                         NotifyIcon, Timer, ToolStripMenuItem)

        icons = [Icon(str(path), 32, 32) for path in TRAY_ICONS]
        tray, menu, timer = NotifyIcon(), ContextMenuStrip(), Timer()
        last = None

        def update(*_):
            nonlocal last
            if self.closing.is_set():
                Application.ExitThread()
                return
            paused = bool(self.is_paused())
            if last != paused:
                last = paused
                tray.Icon = icons[int(paused)]
                menu.Items[1].Text = self.items[1][0]()

        def run(action):
            def callback(*_):
                try:
                    action()
                except Exception:
                    log.exception("Tray action failed")
                update()
            return callback

        def on_click(sender, event):
            if event.Button == MouseButtons.Left:
                run(self.items[0][1])()

        try:
            for label, fn in self.items:
                item = ToolStripMenuItem(label() if callable(label) else label)
                item.Click += run(fn)
                menu.Items.Add(item)
            tray.ContextMenuStrip = menu
            tray.MouseClick += on_click
            tray.Text = self.title
            update()
            tray.Visible = True
            # Pause can also be toggled by the web UI. Keep Forms calls on this thread.
            timer.Interval = 250
            timer.Tick += update
            timer.Start()
            self.ready.set()
            if not self.closing.is_set():
                Application.Run()
        finally:
            timer.Dispose()
            tray.Visible = False
            tray.Dispose()
            menu.Dispose()
            for icon in icons:
                icon.Dispose()

    def run_detached(self):
        self.thread.start()
        if not self.ready.wait(8):
            self.closing.set()
            raise TimeoutError("Tray initialization timed out")
        if self.error:
            raise self.error

    def stop(self):
        self.closing.set()
        if threading.current_thread() is not self.thread:
            self.thread.join(timeout=3)


def create_tray(on_open, on_toggle_pause, on_diag, on_quit, is_paused, title="Eleven Companion"):
    return WindowsTray(menu_items(on_open, on_toggle_pause, on_diag, on_quit, is_paused),
                       is_paused, title)
