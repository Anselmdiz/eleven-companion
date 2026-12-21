# -*- mode: python ; coding: utf-8 -*-
# PyInstaller spec for Eleven Companion: one folder (dist/Eleven Companion/Eleven Companion.exe + _internal/).
# Build (from the project root, done by packaging/build.bat):
#   app\.venv\Scripts\pyinstaller packaging\jarvis.spec --noconfirm --distpath build\pyi-dist --workpath build\pyi-work
# Only the program is bundled. Nothing personal travels with it: the user's own settings,
# keys and data are created at run time under %LOCALAPPDATA%\Eleven Companion.
import os
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_dynamic_libs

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

# whisper.cpp (Vulkan, AMD / Intel GPUs): fetched into app/data by a dev run; the installed app
# has no git to fetch it, so it ships when present
_wv = APP / "data" / "whisper-vulkan"
if _wv.is_dir():
    datas.append((str(_wv), "whisper-vulkan"))


# cuBLAS / cuDNN wheels (nvidia-*-cu12): ctranslate2 loads them by name, so their DLLs go to
# the bundle root. On Windows a missing wheel must stop the build, not give a CPU-only exe.
if sys.platform == "win32":
    for pkg in ("nvidia.cublas", "nvidia.cudnn"):
        libs = collect_dynamic_libs(pkg)
        if not libs:
            raise SystemExit(f"{pkg}: no DLL found. pip install -r app/requirements.txt first.")
        binaries += [(src, ".") for src, _dest in libs]

CONSOLE = os.environ.get("JARVIS_DEBUG") == "1"   # set by `build.bat debug`

a = Analysis(
    [str(APP / "jarvis" / "main.py")],
    pathex=[str(APP)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=["tkinter", "pytest"],
    noarchive=False,
)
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
