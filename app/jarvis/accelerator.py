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


def prepare_cuda(data_dir: Path, progress=None):
    from jarvis.bootstrap import bundle_dir
    bundle = bundle_dir()
    # Version 1.0 already shipped these libraries next to CTranslate2.
    if bundle and all((bundle / name).is_file() for _, _, names in PACKAGES for name in names):
        return
    for url, digest, names in PACKAGES:
        folder = install(data_dir.resolve() / "cuda", url, digest, names, download, progress)
        _handles.append(os.add_dll_directory(str(folder)))
        os.environ["PATH"] = str(folder) + os.pathsep + os.environ.get("PATH", "")
