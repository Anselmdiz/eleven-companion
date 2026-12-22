"""Static checks on the Windows packaging files (nothing is built here)."""
import re
from pathlib import Path

from diag import diagnose as d

APP = Path(__file__).resolve().parent.parent
PKG = APP.parent / "packaging"


def test_spec_compiles_and_bundles_what_it_must():
    src = (PKG / "jarvis.spec").read_text(encoding="utf-8")
    compile(src, "jarvis.spec", "exec")
    for needle in ("jarvis.main", "ctranslate2", "faster_whisper", "ddgs", "primp", "ui/static", "diag/samples", "help.md", "config.toml"):
        assert needle in src, needle
    code = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith("#"))
    assert "secrets" not in code.lower()


def test_spec_collects_the_module_tts_imports():
    tts = (APP / "jarvis" / "tts.py").read_text(encoding="utf-8")
    mods = set(re.findall(r"^\s*(?:from|import)\s+(piper\w*)", tts, re.M))
    assert mods == {"piper_tts"}
    src = (PKG / "jarvis.spec").read_text(encoding="utf-8")
    assert '"piper_tts"' in src and '"piper",' not in src
    assert '"nvidia"' in src and "collect_dynamic_libs" not in src
    assert "whisper-vulkan" in src and "whisper-server.exe" in src
    assert (PKG / "ElevenWhisperVulkan-1.9.6.zip").is_file()
    assert "SystemExit" in src and "JARVIS_DEBUG" in src


def test_setup_iss():
    iss = (PKG / "setup.iss").read_text(encoding="utf-8")
    assert r"{localappdata}\Eleven Companion" in iss
    assert "PrivilegesRequired=lowest" in iss
    for location in ("{autodesktop}", "{autoprograms}"):
        for suffix in ("", " (admin)"):
            shortcut = f"{location}\\11 Companion{suffix}"
            entry = next(line for line in iss.splitlines() if line.startswith(f'Name: "{shortcut}"'))
            assert r'Filename: "{app}\Eleven Companion.exe"' in entry
            assert r'IconFilename: "{app}\Eleven Companion.exe"' in entry
            assert f'{location}\\Eleven Companion{suffix}.lnk' in iss
        assert f"MarkShortcutRunAsAdmin(ExpandConstant('{location}\\11 Companion (admin).lnk'))" in iss
    assert "/VERYSILENT /SUPPRESSMSGBOXES" in iss and "6.3" in iss
    assert "OllamaSetup.exe" in iss and "https://ollama.com/download/OllamaSetup.exe" in iss
    assert "ollama" in iss.lower() and "OllamaInstalled" in iss
    assert not [l for l in iss.splitlines() if l.startswith("Source:") and "secrets" in l.lower()]


def test_dev_launcher_uses_installed_data_and_local_python():
    bat = (PKG / "dev.bat").read_text(encoding="utf-8").lower()
    assert r"%localappdata%\eleven companion\config.toml" in bat
    assert 'if not exist "%config%"' in bat
    assert r'.venv\scripts\python.exe" -m jarvis.main --config "%config%"' in bat
    assert r"cublas\bin" in bat and r"cudnn\bin" in bat
    assert "pyinstaller" not in bat


def test_build_bat():
    bat = (PKG / "build.bat").read_text(encoding="utf-8", errors="replace")
    low = bat.lower()
    assert "pyinstaller" in low and "iscc" in low
    assert "pause" in low and "debug" in low
    assert "winget install" in low and "Python.Python.3.12" in bat
    assert "requirements.txt" in bat and "ElevenCompanionSetup.exe" in bat


def test_requirements_have_runtime_deps():
    req = (APP / "requirements.txt").read_text(encoding="utf-8").lower()
    for dep in ("fastapi", "uvicorn", "pywebview", "av", "pythonnet", "tomlkit", "pycaw", "pyinstaller"):
        assert re.search(rf"^{dep}\b", req, re.M), dep
    assert "nvidia-cudnn-cu12==9.*" in req and "nvidia-cublas-cu12==12.*" in req
    assert re.search(r"^pycaw.*sys_platform\s*==\s*\"win32\"", req, re.M)


def _mk(base, with_wiki=True):
    (base / "wiki").mkdir(parents=True)
    if with_wiki:
        (base / "wiki" / "Moat_Carp.json").write_text("{}")
    (base / "wiki.db").write_text("")


def test_wiki_paths_dev_layout(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "nowhere"))
    _mk(tmp_path / "app" / "data")
    pages, db = d._wiki_paths(d.Ctx(app_dir=tmp_path / "app"))
    assert pages == tmp_path / "app" / "data" / "wiki" and db.name == "wiki.db"


def test_wiki_paths_installed_layout(tmp_path, monkeypatch):
    local = tmp_path / "Local"
    monkeypatch.setenv("LOCALAPPDATA", str(local))
    _mk(local / "Eleven Companion" / "data")
    pages, db = d._wiki_paths(d.Ctx(app_dir=tmp_path / "bundle" / "_internal"))
    assert pages == local / "Eleven Companion" / "data" / "wiki" and db.exists()


def test_spec_bundles_map_calibration_and_diag():
    src = (PKG / "jarvis.spec").read_text(encoding="utf-8")
    assert '"calibration.json"), "data/maps")' in src  # extract.CALIBRATION = _MEIPASS/data/maps/...
    assert (APP / "data" / "maps" / "calibration.json").exists()
    assert '"diag.diagnose"' in src  # main.run_diag imports it lazily


# Read-only files the program opens at run time (path under app/ -> bundle folder).
# Files created at run time (wiki.db, facts.db, pins, history, logs, diag/samples...) are not
# bundled: they are created under %LOCALAPPDATA%\Eleven Companion (or mkdir'd) on first use.
REQUIRED_DATAS = {
    "jarvis/ui/static": "jarvis/ui/static",
    "docs/help.md": "docs",
    "config.toml": ".",
    "data/maps/calibration.json": "data/maps",
    "data/mechanics_pages.toml": "data",
    "data/lore_pages.toml": "data",
    "data/whm_guide.json": "data",
    "jarvis/piper_us.json": "jarvis",
}


def _spec_datas() -> dict[str, str]:
    src = (PKG / "jarvis.spec").read_text(encoding="utf-8")
    block = src[src.index("datas = ["):src.index("]\nbinaries")]
    out = {}
    for parts, dest in re.findall(r'\(str\(APP((?:\s*/\s*"[^"]+")+)\),\s*"([^"]+)"\)', block):
        out["/".join(re.findall(r'"([^"]+)"', parts))] = dest
    return out


def test_spec_bundles_every_runtime_read_only_file():
    datas = _spec_datas()
    for rel, dest in REQUIRED_DATAS.items():
        assert (APP / rel).exists(), rel
        assert datas.get(rel) == dest, (rel, datas.get(rel))


def test_runtime_read_only_paths_match_the_bundle_layout():
    """Every module-relative data path in the code is one of REQUIRED_DATAS."""
    found = set()
    for py in list((APP / "jarvis").rglob("*.py")) + list((APP / "diag").rglob("*.py")):
        text = py.read_text(encoding="utf-8")
        for m in re.finditer(r'parents\[2\] / ((?:"[^"]+"(?: / )?)+)', text):
            found.add("/".join(re.findall(r'"([^"]+)"', m.group(1))))
    found.discard("data/eval_pages")  # dev-only UI preview (server.main), never in the exe
    assert found <= set(REQUIRED_DATAS), found - set(REQUIRED_DATAS)


def test_constraints_pin_cross_platform_deps_and_build_uses_them():
    lines = [l.strip() for l in (APP / "constraints.txt").read_text(encoding="utf-8").splitlines()
             if l.strip() and not l.startswith("#")]
    pins = {}
    for l in lines:
        name, _, ver = l.partition("==")
        assert ver, l
        pins[name.lower().replace("_", "-")] = ver
    req = (APP / "requirements.txt").read_text(encoding="utf-8").splitlines()
    for line in req:
        name = re.split(r"[<>=;\s\[]", line.strip(), maxsplit=1)[0].lower()
        if not name or "sys_platform" in line or name == "pyinstaller":
            continue
        assert name in pins, name
    assert not [n for n in pins if n.startswith("pyobjc") or n in ("pytest", "pycaw", "comtypes")]
    assert not [n for n in pins if n.startswith("nvidia")]
    bat = (PKG / "build.bat").read_text(encoding="utf-8", errors="replace")
    assert re.search(r"-r \"%ROOT%\\app\\requirements.txt\" -c \"%ROOT%\\app\\constraints.txt\"", bat)

def test_public_branding():
    static = APP / "jarvis/ui/static"
    html = (static / "index.html").read_text(encoding="utf-8")
    assert "<title>Eleven Companion</title>" in html
    assert "Jarvis" not in html
    assert "ELEVEN COMPANION" in (static / "app.js").read_text(encoding="utf-8")
    assert 'name="Eleven Companion"' in (PKG / "jarvis.spec").read_text(encoding="utf-8")
    assert "Eleven Companion.exe" in (PKG / "setup.iss").read_text(encoding="utf-8")


def test_no_pillow_or_pystray_in_build_or_dev_dependencies():
    import ast

    for dep in ("requirements.txt", "constraints.txt", "requirements-dev.txt"):
        text = (APP / dep).read_text(encoding="utf-8").lower()
        assert not re.search(r"^(pillow|pystray)\b", text, re.M)
    for folder in ("jarvis", "tests", "diag"):
        for path in (APP / folder).rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8-sig"))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    names = [node.module or ""]
                elif isinstance(node, ast.Import):
                    names = [a.name for a in node.names]
                else:
                    continue
                assert not any(n.split(".")[0] in ("PIL", "pystray") for n in names), path
    spec = (PKG / "jarvis.spec").read_text(encoding="utf-8")
    assert '"PIL"' in spec and '"pystray"' in spec and 'pystray._win32' not in spec


def test_update_removes_only_obsolete_pillow_extensions():
    script = (PKG / "setup.iss").read_text(encoding="utf-8")
    cleanup = [line for line in script.splitlines() if "\\_internal\\PIL\\" in line]
    assert cleanup and all(line.startswith("Type: files;") and line.endswith('.pyd"') for line in cleanup)
    for module in ("_imaging", "_imagingcms", "_imagingft", "_imagingtk", "_avif", "_webp"):
        assert any("\\" + module + "." in line for line in cleanup)
