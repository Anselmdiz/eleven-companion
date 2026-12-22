"""Signed, opt-in Windows installer updates. No release URL comes from the UI or manifest."""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
from dataclasses import dataclass

import httpx
from nacl.exceptions import BadSignatureError
from nacl.signing import VerifyKey

VERSION = "1.4.0"
PUBLIC_KEY = "0825c59e8d7655e933711718d9c40478ebf04cf37841eae68a93ef3530a58f4f"
RELEASES = "https://github.com/Anselmdiz/eleven-companion/releases"
INSTALLER = "ElevenCompanionSetup.exe"
MANIFEST = "ElevenCompanionUpdate.json"
_PART = r"(?:0|[1-9]\d{0,4})"


@dataclass(frozen=True)
class Release:
    version: str
    size: int
    sha256: str


def message(version, size, sha256):
    return f"ElevenCompanion/windows-x64/{version}/{size}/{sha256}".encode("ascii")


def verify(info) -> Release:
    if not isinstance(info, dict) or set(info) != {"version", "size", "sha256", "signature"}:
        raise ValueError("Invalid manifest")
    v, size, digest, sig = (info[k] for k in ("version", "size", "sha256", "signature"))
    if (not all(isinstance(s, str) for s in (v, digest, sig))
            or not re.fullmatch(rf"{_PART}\.{_PART}\.{_PART}", v, re.ASCII)
            or type(size) is not int or not 1 <= size <= 512 * 1024**2
            or not re.fullmatch("[0-9a-f]{64}", digest) or not re.fullmatch("[0-9a-f]{128}", sig)):
        raise ValueError("Invalid release data")
    try:
        VerifyKey(bytes.fromhex(PUBLIC_KEY)).verify(message(v, size, digest), bytes.fromhex(sig))
    except BadSignatureError as exc:
        raise ValueError("Invalid signature") from exc
    return Release(v, size, digest)


def installed_folder(config_path):
    if sys.platform == "win32" and getattr(sys, "frozen", False):
        folder = Path(sys.executable).resolve().parent
        if (folder / "unins000.exe").is_file() and config_path.resolve() == folder / "config.toml":
            return folder
    return None


def launch(path, folder):
    if sys.platform != "win32" or ctypes.windll.shell32.IsUserAnAdmin():
        raise OSError("Use the standard Windows shortcut")
    subprocess.Popen([str(path), "/SILENT", "/NORESTART", "/NOCLOSEAPPLICATIONS",
                      "/NORESTARTAPPLICATIONS", f"/DIR={folder}", f"/ECWAIT={os.getpid()}"],
                     cwd=path.parent, close_fds=True)


class Updater:
    def __init__(self, folder, quit_app, *, transport=None, busy=lambda: False):
        self.folder, self.quit_app, self.transport, self.busy = folder, quit_app, transport, busy
        self.lock = threading.Lock()
        self.state, self.note, self.percent = "idle", "", 0
        self.offer = None

    def status(self):
        with self.lock:
            return dict(version=VERSION, state=self.state, note=self.note, percent=self.percent,
                        installed=self.folder is not None, latest=self.offer.version if self.offer else None)

    def _client(self):
        return httpx.Client(transport=self.transport, timeout=25, follow_redirects=True, max_redirects=5,
                            headers={"User-Agent": "JarvisHorizonLocal/0.1", "Cache-Control": "no-cache"})

    def check(self):
        with self.lock:
            if self.state in ("checking", "downloading", "installing"):
                return
            self.state, self.note = "checking", ""
        try:
            with self._client() as client, client.stream("GET", f"{RELEASES}/latest/download/{MANIFEST}") as res:
                res.raise_for_status()
                raw = bytearray()
                for block in res.iter_bytes():
                    raw.extend(block)
                    if len(raw) > 4096:
                        raise ValueError("Oversized manifest")
            latest = verify(json.loads(raw))
            newer = tuple(map(int, latest.version.split("."))) > tuple(map(int, VERSION.split(".")))
            with self.lock:
                self.offer = latest if newer else None
                self.state = "available" if newer else "current"
        except (httpx.HTTPError, OSError, ValueError, RecursionError):
            with self.lock:
                self.state, self.note = "error", "Could not verify the latest release. Try checking again later."

    def monitor(self, stop):
        # A running Windows installer is locked. Try again on the next launch.
        for old in (self.folder / "updates").glob("stage-*/" + INSTALLER):
            try:
                if old.resolve().is_relative_to(self.folder):
                    old.unlink()
                    old.parent.rmdir()
            except OSError:
                pass
        while not stop.is_set():
            self.check()
            stop.wait(12 * 3600 if self.status()["state"] != "error" else 3600)

    def _download(self, release, path):
        url = f"{RELEASES}/download/v{release.version}/{INSTALLER}"
        digest, size = hashlib.sha256(), 0
        with self._client() as client, client.stream("GET", url) as res, path.open("xb") as target:
            res.raise_for_status()
            for block in res.iter_bytes(256 * 1024):
                size += len(block)
                if size > release.size:
                    raise ValueError("Oversized download")
                digest.update(block)
                target.write(block)
                with self.lock:
                    self.percent = size * 100 // release.size
        if size != release.size or digest.hexdigest() != release.sha256:
            raise ValueError("Installer verification failed")

    def install(self, version):
        with self.lock:
            release = self.offer
            if not self.folder or self.state != "available" or not release or version != release.version:
                raise RuntimeError("Check for updates again before installing.")
            if self.busy():
                raise RuntimeError("Wait for the current task to finish, then try again.")
            self.state, self.percent = "downloading", 0
        path = None
        try:
            staging = self.folder / "updates"
            staging.mkdir(exist_ok=True)
            path = Path(tempfile.mkdtemp(prefix="stage-", dir=staging)) / INSTALLER
            self._download(release, path)
            if self.busy():
                raise RuntimeError("Busy")
            launch(path, self.folder)
        except (OSError, ValueError, httpx.HTTPError, RuntimeError) as exc:
            note = "Update stopped. Check your connection and free space, then check for updates again."
            if isinstance(exc, RuntimeError):
                note = "Finish your current task and check again."
            elif isinstance(exc, ValueError):
                note = "The installer failed verification. Nothing was installed."
            elif isinstance(exc, OSError):
                note = "Use the standard 11 Companion shortcut and check free space, or update manually."
            with self.lock:
                self.state, self.note = "error", note
            if path:
                try:
                    path.unlink(missing_ok=True)
                    path.parent.rmdir()
                except OSError:
                    pass
            return
        with self.lock:
            self.state = "installing"
        self.quit_app()
