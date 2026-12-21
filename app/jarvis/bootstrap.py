"""Process-level setup for main.py: paths (source run vs frozen .exe), DLL search path,
stdio of a windowed exe, and launch helpers.

Frozen (PyInstaller one-folder, see packaging/jarvis.spec):
- config.toml is the one next to Eleven Companion.exe (installed to %LOCALAPPDATA%\\Eleven Companion), not the
  template copy in _internal; data_dir is relative to it (load_config does that);
- logs go to %LOCALAPPDATA%\\Eleven Companion\\logs;
- the CUDA DLLs (cuBLAS / cuDNN) sit in the bundle root (sys._MEIPASS): added to the DLL
  search path before ctranslate2 is imported.
"""
from __future__ import annotations

import os
import re
import shutil
import sys
from pathlib import Path

SOURCE_APP_DIR = Path(__file__).resolve().parents[1]  # app/


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def bundle_dir() -> Path | None:
    """_internal (sys._MEIPASS) when frozen, else None."""
    p = getattr(sys, "_MEIPASS", None)
    return Path(p) if is_frozen() and p else None


def app_dir() -> Path:
    """Folder of Eleven Companion.exe when frozen, else app/."""
    return Path(sys.executable).resolve().parent if is_frozen() else SOURCE_APP_DIR


def default_config_path() -> Path:
    """config.toml next to the exe (frozen) or in app/. A frozen install that lost it gets the
    bundled template copied back next to the exe (or, if that folder is read-only, the
    template itself is used)."""
    path = app_dir() / "config.toml"
    if is_frozen() and not path.exists():
        b = bundle_dir()
        tpl = b / "config.toml" if b else None
        if tpl is not None and tpl.exists():
            try:
                shutil.copyfile(tpl, path)
            except OSError:
                return tpl
    return path


def log_dir(cfg_log_dir: Path) -> Path:
    """%LOCALAPPDATA%\\Eleven Companion\\logs when frozen (app dir/logs if LOCALAPPDATA is unset),
    else the configured log_dir."""
    if not is_frozen():
        return Path(cfg_log_dir)
    base = os.environ.get("LOCALAPPDATA")
    return Path(base) / "Eleven Companion" / "logs" if base else app_dir() / "logs"


def help_path() -> Path | None:
    """help.md inside the bundle when frozen (None: the server's default, app/docs)."""
    b = bundle_dir()
    return b / "docs" / "help.md" if b else None


def add_dll_dirs(platform: str | None = None) -> list[str]:
    """Frozen on Windows: make the bundled CUDA DLLs findable by ctranslate2. Returns the
    folders added (empty elsewhere)."""
    platform = platform or sys.platform
    b = bundle_dir()
    if platform != "win32" or b is None:
        return []
    added = []
    for d in (b, b / "ctranslate2"):
        if d.is_dir():
            try:
                os.add_dll_directory(str(d))  # type: ignore[attr-defined]  (Windows only)
            except (AttributeError, OSError):
                pass
            os.environ["PATH"] = str(d) + os.pathsep + os.environ.get("PATH", "")
            added.append(str(d))
    return added


def fix_stdio() -> None:
    """A windowed exe has no console: sys.stdout/stderr are None and uvicorn's logging
    (isatty) would crash on them."""
    for name in ("stdout", "stderr"):
        if getattr(sys, name) is None:
            setattr(sys, name, open(os.devnull, "w", encoding="utf-8"))  # noqa: SIM115


class AlreadyRunning(RuntimeError):
    def __init__(self, url: str | None):
        super().__init__(f"Eleven Companion is already running ({url or 'URL unknown'})")
        self.url = url


class InstanceLock:
    """An OS file lock on <data_dir>/jarvis.lock (released by the OS if the process dies).
    The holder writes its UI URL in it so a second launch can point to it."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._f = None

    def acquire(self) -> bool:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        f = open(self.path, "a+", encoding="utf-8")  # noqa: SIM115
        try:
            if sys.platform == "win32":
                import msvcrt
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            f.close()
            return False
        self._f = f
        return True

    @property
    def held(self) -> bool:
        return self._f is not None

    def write_url(self, url: str) -> None:
        if self._f is None:
            return
        # the locked byte 0 stays in place on Windows: rewrite after it
        self._f.seek(0)
        self._f.truncate()
        self._f.write(" " + url)
        self._f.flush()

    def read_url(self) -> str | None:
        try:
            text = self.path.read_text(encoding="utf-8").strip()
        except OSError:  # Windows: the locked byte cannot be read
            try:
                with open(self.path, "rb") as f:
                    f.seek(1)
                    text = f.read().decode("utf-8", "replace").strip()
            except OSError:
                return None
        return text or None

    def release(self) -> None:
        f, self._f = self._f, None
        if f is None:
            return
        try:
            if sys.platform == "win32":
                import msvcrt
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        f.close()


def write_private(path: Path, text: str) -> None:
    """A file only the current user can read (0600 on POSIX; %LOCALAPPDATA% is per user on
    Windows)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text)


def read_private(path: Path) -> str | None:
    try:
        return Path(path).read_text(encoding="utf-8").strip() or None
    except OSError:
        return None


def focus_running(url: str | None, token: str | None, post=None) -> bool:
    """Asks the running instance to bring its window up (POST /focus with its token)."""
    if not url or not token:
        return False
    if post is None:
        import httpx
        post = httpx.post
    try:
        r = post(url.rstrip("/") + "/focus", headers={"X-Jarvis-Token": token}, timeout=2.0)
        return getattr(r, "status_code", 0) == 200
    except Exception:  # noqa: BLE001  never log the token
        return False


def report_already_running(url: str | None, platform: str | None = None,
                           focused: bool = False) -> int:
    """Second launch: the running window was brought up (focused) or we say where it is; exit 1."""
    if focused:
        print("Eleven Companion is already running. Its window is now in front.", flush=True)
        return 1
    msg = "Eleven Companion is already running" + (f" at {url}" if url else ".") + \
        " Use the open window or the system tray icon."
    print(msg, flush=True)
    if (platform or sys.platform) == "win32":
        try:
            import ctypes
            ctypes.windll.user32.MessageBoxW(None, msg, "Eleven Companion", 0x40)  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001
            pass
    return 1
