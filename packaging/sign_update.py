"""Publisher only. Keep the Ed25519 seed outside the checkout, protected by Windows DPAPI."""
import ctypes
import hashlib
import json
import os
import sys
from pathlib import Path

from nacl.signing import SigningKey

ROOT = Path(__file__).resolve().parents[1]
KEY = Path(os.environ["LOCALAPPDATA"]) / "ElevenCompanionPublisher" / "update.dpapi"


class Blob(ctypes.Structure):
    _fields_ = [("length", ctypes.c_uint32), ("data", ctypes.c_void_p)]


def dpapi(payload, *, protect):
    lib = ctypes.WinDLL("crypt32", use_last_error=True)
    fn = lib.CryptProtectData if protect else lib.CryptUnprotectData
    buf = ctypes.create_string_buffer(payload)
    source, result = Blob(len(payload), ctypes.addressof(buf)), Blob()
    if not fn(ctypes.byref(source), None, None, None, None, 1, ctypes.byref(result)):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        return ctypes.string_at(result.data, result.length)
    finally:
        ctypes.windll.kernel32.LocalFree(ctypes.c_void_p(result.data))


def main(arg):
    if arg == "--init":
        KEY.parent.mkdir(exist_ok=True)
        if not KEY.exists():
            encrypted = dpapi(bytes(SigningKey.generate()), protect=True)
            with KEY.open("xb") as f:
                f.write(encrypted)
    key = SigningKey(dpapi(KEY.read_bytes(), protect=False))
    public = bytes(key.verify_key).hex()
    if arg == "--init":
        print(public)
        return
    sys.path.insert(0, str(ROOT / "app"))
    from jarvis import updates
    if public != updates.PUBLIC_KEY:
        raise SystemExit("Publisher key does not match the app")
    folder = Path(arg)
    exe = folder / updates.INSTALLER
    with exe.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    info = dict(version=updates.VERSION, size=exe.stat().st_size, sha256=digest)
    info["signature"] = key.sign(updates.message(**info)).signature.hex()
    updates.verify(info)
    (folder / updates.MANIFEST).write_text(json.dumps(info, indent=2) + "\n", encoding="ascii")
    exe.with_suffix(".exe.sha256").write_text(f"{digest}  {exe.name}\n", encoding="ascii")
    print(updates.VERSION, digest)


if __name__ == "__main__":
    main(sys.argv[1])
