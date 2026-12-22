import hashlib
from pathlib import Path

import httpx
import pytest
from nacl.signing import SigningKey

from jarvis import updates
from jarvis.ui.server import UiHooks
from tests.test_ui import cfg, make_client  # noqa: F401


def release(key, version="1.5.0", data=b"MZexample"):
    info = {"version": version, "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    info["signature"] = key.sign(updates.message(**info)).signature.hex()
    return info


def test_release_numbers_and_installer():
    script = (Path(__file__).parents[2] / "packaging/setup.iss").read_text(encoding="utf-8")
    assert f'#define AppVersion "{updates.VERSION}"' in script
    assert "WaitForSingleObject" in script and "ECWAIT" in script
    assert "onlyifdoesntexist" in script and "Check: IsCompanionUpdate" in script
    assert len(bytes.fromhex(updates.PUBLIC_KEY)) == 32


def test_manifest_verifies_all_fields(monkeypatch):
    key = SigningKey.generate()
    monkeypatch.setattr(updates, "PUBLIC_KEY", bytes(key.verify_key).hex())
    info = release(key)
    assert updates.verify(info).version == "1.5.0"
    for edit in ({"version": "2.0.0"}, {"size": 1}, {"sha256": "0"*64},
                 {"signature": "ff"*64}, {"url": "https://example.org"}):
        with pytest.raises(ValueError):
            updates.verify({**info, **edit})
    for v in ("1.5.0-beta", "1.5", "../setup"):
        with pytest.raises(ValueError):
            updates.verify(release(key, v))


@pytest.fixture
def rig(tmp_path, monkeypatch):
    key = SigningKey.generate()
    monkeypatch.setattr(updates, "PUBLIC_KEY", bytes(key.verify_key).hex())
    monkeypatch.setattr(updates, "VERSION", "1.4.0")
    calls = []
    data = {"info": release(key, "1.10.0"), "binary": b"MZexample"}
    def handle(req):
        assert req.headers["user-agent"] == "JarvisHorizonLocal/0.1"
        calls.append(str(req.url))
        if req.url.path.endswith(".json"):
            return httpx.Response(200, json=data["info"])
        return httpx.Response(200, content=data["binary"])
    starts = []
    service = updates.Updater(tmp_path, lambda: starts.append("quit"), transport=httpx.MockTransport(handle))
    monkeypatch.setattr(updates, "launch", lambda path, folder: starts.append(path.read_bytes()))
    return key, data, service, calls, starts


def test_check_never_installs_and_click_uses_exact_tag(rig):
    _, _, service, calls, starts = rig
    service.check()
    assert service.status()["state"] == "available"
    assert calls == ["https://github.com/Anselmdiz/eleven-companion/releases/latest/download/ElevenCompanionUpdate.json"]
    assert not starts
    service.install("1.10.0")
    assert calls[-1].endswith("/download/v1.10.0/ElevenCompanionSetup.exe")
    assert starts == [b"MZexample", "quit"]
    assert service.status()["state"] == "installing"


@pytest.mark.parametrize("version", ["1.0.0", "1.4.0"])
def test_no_downgrades_or_repeat_installs(rig, version):
    key, data, service, calls, starts = rig
    data["info"] = release(key, version)
    service.check()
    assert service.status()["state"] == "current"
    with pytest.raises(RuntimeError):
        service.install(version)
    assert len(calls) == 1 and not starts


@pytest.mark.parametrize("bad", [b"MZbroken!", b"MZ", b"MZexampleextra"])
def test_tampering_or_incomplete_download_never_launches(rig, bad):
    _, data, service, _, starts = rig
    data["binary"] = bad
    service.check()
    service.install("1.10.0")
    assert not starts and service.status()["state"] == "error"


def test_no_install_from_dev_or_stale_notification(rig):
    _, _, service, calls, starts = rig
    service.check()
    with pytest.raises(RuntimeError):
        service.install("1.6.0")
    service.folder = None
    with pytest.raises(RuntimeError):
        service.install("1.10.0")
    assert len(calls) == 1 and not starts


def test_background_check_and_retry_without_installing(rig):
    _, data, service, calls, starts = rig
    valid = data["info"]
    data["info"] = {}
    waits = []

    class Stop:
        def is_set(self):
            return len(waits) >= 2

        def wait(self, delay):
            waits.append(delay)
            data["info"] = valid

    service.monitor(Stop())
    assert waits == [3600, 43200] and len(calls) == 2 and not starts
    assert service.status()["state"] == "available"


def test_update_refuses_busy_session_and_can_retry(rig):
    _, _, service, calls, starts = rig
    service.check()
    service.busy = lambda: True
    with pytest.raises(RuntimeError):
        service.install("1.10.0")
    assert len(calls) == 1 and not starts
    service.busy = lambda: False
    service.install("1.10.0")
    assert starts[-1] == "quit"


def test_release_guides_credit_both_contributors_and_wiki():
    root = Path(__file__).parents[2]
    for path in (root / "README.md", root / "app/docs/help.md"):
        text = path.read_text(encoding="utf-8")
        for link in ("https://github.com/Anselmdiz)", "https://github.com/Paygnou)", "https://horizonffxi.wiki/"):
            assert link in text
        assert "Update now" in text and "Check for updates" in text


def test_api_is_local_and_protected(cfg, rig):
    _, _, service, calls, starts = rig
    client, _ = make_client(cfg, hooks=UiHooks(updates=service))
    with client:
        assert client.get("/app-update").json()["version"] == "1.4.0"
        assert client.post("/app-update/check", headers={"X-Jarvis-Token": "bad"}).status_code == 403
        assert not calls
        assert client.post("/app-update/check").json()["state"] == "available"
        assert client.post("/app-update/install?version=1.5.0").status_code == 409
        assert client.post("/app-update/install?version=1.10.0").status_code == 200
        assert starts[-1] == "quit"
