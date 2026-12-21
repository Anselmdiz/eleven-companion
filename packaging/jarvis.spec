# -*- mode: python ; coding: utf-8 -*-
# PyInstaller spec for Eleven Companion: one folder (dist/Eleven Companion/Eleven Companion.exe + _internal/).
# Build (from the project root, done by packaging/build.bat):
#   app\.venv\Scripts\pyinstaller packaging\jarvis.spec --noconfirm --distpath build\pyi-dist --workpath build\pyi-work
# Only the program is bundled. Nothing personal travels with it: the user's own settings,
# keys and data are created at run time under %LOCALAPPDATA%\Eleven Companion.
import os
import hashlib
from importlib.metadata import distribution
import zipfile
from pathlib import Path

from PyInstaller.utils.hooks import collect_all

HERE = Path(SPECPATH).resolve()          # packaging/
ROOT = HERE.parent                       # project root
APP = ROOT / "app"

datas = [
    (str(APP / "jarvis" / "piper_us.json"), "jarvis"),
    (str(APP / "diag" / "samples" / "en*.wav"), "diag/samples"),  # English voice benchmarks
    (str(APP / "jarvis" / "ui" / "static"), "jarvis/ui/static"),   # UI: html, js, css, leaflet
    (str(APP / "docs" / "help.md"), "docs"),                       # Help tab
    (str(APP / "config.toml"), "."),                               # config template
    (str(APP / "data" / "maps" / "calibration.json"), "data/maps"),  # map grids (extract.CALIBRATION)
    (str(APP / "data" / "mechanics_pages.toml"), "data"),          # BG-Wiki list (bgwiki_mechanics)
    (str(APP / "data" / "whm_guide.json"), "data"),               # Classic White Mage guide
    (str(APP / "data" / "lore_pages.toml"), "data"),               # FF Wiki list (ffwiki_lore)
]
binaries = []
# Ship only the controller runtime from the SDL wheel, plus its redistribution notice.
sdl = distribution("pysdl2-dll")
notice = next(f for f in sdl.files if f.as_posix().endswith("/libs/SDL2/README-SDL.txt"))
datas.append((str(sdl.locate_file(notice)), "controller"))
binaries.append((str(sdl.locate_file("sdl2dll/dll/SDL2.dll")), "controller"))
hiddenimports = [
    "jarvis.main", "diag.diagnose",
    "uvicorn.logging", "uvicorn.loops.auto", "uvicorn.protocols.http.auto",
    "uvicorn.protocols.websockets.auto", "uvicorn.lifespan.on",
    "pystray._win32", "webview.platforms.winforms", "webview.platforms.edgechromium",
    "pycaw.pycaw", "comtypes.client",
]

# ctranslate2 (+ its CUDA DLLs), faster-whisper, piper (+ espeak-ng-data, onnxruntime DLLs).
# tts.py imports `piper_tts` (it holds espeak-ng-data, espeakbridge, the phonemizers).
for pkg in ("ctranslate2", "faster_whisper", "piper_tts", "onnxruntime", "tokenizers", "ddgs", "primp",
            "kokoro_onnx", "espeakng_loader", "phonemizer"):
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hiddenimports += h

# The pinned Windows x64 server includes its license. Keep Vulkan available offline.
archive = HERE / "ElevenWhisperVulkan-1.9.6.zip"
if hashlib.sha256(archive.read_bytes()).hexdigest() != "6467350747d23e83b761f1ced0c71ed57907028ec2fd884dd3014a6f80a8d646":
    raise SystemExit("Unexpected Vulkan runtime archive")
runtime = ROOT / "build" / "vulkan-runtime"
with zipfile.ZipFile(archive) as z:
    if "whisper-vulkan/whisper-server.exe" not in z.namelist():
        raise SystemExit("Missing Vulkan speech server")
    for member in z.namelist():
        if not member.endswith("/"):
            datas.append((z.extract(member, runtime), "whisper-vulkan"))

CONSOLE = os.environ.get("JARVIS_DEBUG") == "1"   # set by `build.bat debug`

a = Analysis(
    [str(APP / "jarvis" / "main.py")],
    pathex=[str(APP)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    runtime_hooks=[str(HERE / "worker_defaults.py")],
    excludes=["tkinter", "pytest", "nvidia"],
    noarchive=False,
)

# PyInstaller can collect private server DLLs a second time at the bundle root.
server_dlls = {Path(e[0]).name for e in a.binaries + a.datas
               if Path(e[0]).parent == Path("whisper-vulkan") and e[0].lower().endswith(".dll")}


def needed(entry):
    path = Path(entry[0])
    if path.name.lower().startswith(("cudnn", "cublas", "nvblas", "nvrtc")):
        return False
    if path.parent == Path(".") and path.name in server_dlls:
        return False
    # English speech uses the eSpeak base files and English dictionaries.
    if "espeak-ng-data" in path.parts and path.name.endswith("_dict"):
        return path.name == "en_dict"
    # ONNX Runtime's Python bindings include the runtime. No C API consumer.
    return path.as_posix() not in {
        "onnxruntime/capi/onnxruntime.dll",
        "piper_tts/hebrew/nakdimon.onnx",
        "piper_tts/lithuanian/lt_kirciai.tsv",
        "piper_tts/tashkeel/model.onnx",
    }


a.binaries = list(filter(needed, a.binaries))
a.datas = list(filter(needed, a.datas))
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="Eleven Companion",
    console=CONSOLE,        # False: windowed; logs go to %LOCALAPPDATA%\Eleven Companion\logs
    upx=False,              # UPX corrupts CUDA DLLs
    icon=str(APP / "jarvis" / "ui" / "static" / "brand" / "jarvis.ico"),  # python -m jarvis.brand
)
coll = COLLECT(exe, a.binaries, a.datas, upx=False, name="Eleven Companion")
