"""Optional Windows CUDA libraries for the packaged app, downloaded only on demand."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import shutil
import tempfile
import zipfile

# Official win_amd64 wheels, pinned to the hashes published by PyPI. Never run pip or wheel code.
BASE = "https://files.pythonhosted.org/packages/"
PACKAGES = (
    (BASE + "20/e2/fc9a0e985249d873150276d5afb02e39a66817fedbf1a385724393e505ed/"
     "nvidia_cublas_cu12-12.9.2.10-py3-none-win_amd64.whl",
     "623f43027d40d44ceadf0043f002bd25cf353e8f13ce90b9a87057019f560661",
     ("cublas64_12.dll", "cublasLt64_12.dll")),
    (BASE + "3e/fe/ed733d2337cdde5af83f6520778c90d5fe6bd5e5cbca16e368e8392ae5f8/"
     "nvidia_cudnn_cu12-9.29.0.40-py3-none-win_amd64.whl",
     "69e3b98a4307d9981cdb9503e252a9c7d1d760ded838b5728db98b714ba97088",
     ("cudnn64_9.dll", "cudnn_adv64_9.dll", "cudnn_cnn64_9.dll",
      "cudnn_engines_precompiled64_9.dll", "cudnn_engines_runtime_compiled64_9.dll",
      "cudnn_engines_tensor_ir64_9.dll", "cudnn_graph64_9.dll", "cudnn_heuristic64_9.dll",
      "cudnn_ops64_9.dll")),
)
_handles = []


def download(url, dest, progress):
    import httpx
    with httpx.stream("GET", url, headers={"User-Agent": "JarvisHorizonLocal/0.1"},
                      timeout=45) as response, dest.open("wb") as stream:
        response.raise_for_status()
        size = int(response.headers.get("content-length", 0))
        previous = -1
        for block in response.iter_bytes(1024 * 1024):
            stream.write(block)
            percent = stream.tell() * 100 // max(1, size)
            if progress and size and percent != previous:
                progress(f"Downloading NVIDIA speech libraries · {url.split('/')[-1].split('-')[0]} {percent}%")
                previous = percent


def install(root, url, digest, names, fetch, progress):
    root.mkdir(exist_ok=True, parents=True)
    folder = root / digest
    if all((folder / f).is_file() for f in names):
        return folder
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        wheel = Path(tmp) / "runtime.whl"
        fetch(url, wheel, progress)
        with wheel.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError("Invalid NVIDIA library checksum")
        folder.mkdir(exist_ok=True)
        with zipfile.ZipFile(wheel) as archive:
            members = {Path(p).name: p for p in archive.namelist()
                       if "/bin/" in p or "/licenses/" in p}
            for name in (*names, "License.txt", "LICENSE"):
                if name not in names and name not in members:
                    continue
                temp = Path(tmp) / name
                with archive.open(members[name]) as src, temp.open("wb") as out:
                    shutil.copyfileobj(src, out, length=1024 * 1024)
                temp.replace(folder / name)
    return folder


# Known Windows x64 pair tested with the packaged CTranslate2. Check both
# files before loading either. Never search PATH or add Ollama to the DLL path.
OLLAMA_BLAS = {
    "cublasLt64_12.dll": "4b693175a00b81ab43def077a2040e8710a928c4d4370f8e7d5f9fea9ab116e6",
    "cublas64_12.dll": "05b127a7bb0afe17b5354ce3fa04380ae4d462e57e06cc9aeb4acf1242d2862d",
}


def _load_library(path: Path):
    import ctypes
    # LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32
    return ctypes.WinDLL(str(path), winmode=0x900)


def reuse_ollama() -> bool:
    for variable, subfolder in (("LOCALAPPDATA", "Programs"), ("ProgramFiles", "")):
        base = os.environ.get(variable)
        if not base or not Path(base).is_absolute():
            continue
        folder = Path(base) / subfolder / "Ollama/lib/ollama/cuda_v12"
        try:
            for name, digest in OLLAMA_BLAS.items():
                with (folder / name).open("rb") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                        break
            else:
                libraries = [_load_library(folder / name) for name in OLLAMA_BLAS]
                _handles.extend(libraries)
                return True
        except OSError:
            continue
    return False


def _register(folder: Path):
    _handles.append(os.add_dll_directory(str(folder)))
    os.environ["PATH"] = str(folder) + os.pathsep + os.environ.get("PATH", "")


def prepare_cuda(data_dir: Path, progress=None, *, compatibility=False):
    """Use existing libraries first. cuDNN is only for engines that request it."""
    from jarvis.bootstrap import bundle_dir
    url, digest, names = PACKAGES[1 if compatibility else 0]
    bundle = bundle_dir()
    if bundle and all((bundle / name).is_file() for name in names):
        return
    root = data_dir.resolve() / "cuda"
    cached = root / digest
    if all((cached / name).is_file() for name in names):
        _register(cached)
        return
    if not compatibility and reuse_ollama():
        return
    _register(install(root, url, digest, names, download, progress))
