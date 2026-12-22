"""Check the exact multi-resolution crystal files used by Windows."""
from pathlib import Path
import struct

import numpy as np

from jarvis import brand
from jarvis.ui import raster

STATIC = Path(__file__).resolve().parents[1] / "jarvis" / "ui" / "static"


def frames(path):
    data = path.read_bytes()
    reserved, kind, count = struct.unpack_from("<HHH", data)
    assert (reserved, kind) == (0, 1)
    result = {}
    for i in range(count):
        size, length, offset = struct.unpack_from("<B7xII", data, 6 + i * 16)
        size = size or 256
        frame = raster.decode(data[offset:offset + length], size, size)
        assert frame.shape == (size, size, 4)
        result[size] = frame
    return result


def test_paused_is_grey_with_same_silhouette():
    active, paused = map(frames, brand.TRAY_ICONS)
    assert active.keys() == paused.keys() == {16, 24, 32, 48, 64}
    for size, frame in paused.items():
        assert np.ptp(frame[:, :, :3], axis=2).max() <= 2
        np.testing.assert_array_equal(frame[:, :, 3], active[size][:, :, 3])
    assert paused[64][32, 32, 3] == 255 and paused[64][0, 0, 3] == 0


def test_tray_uses_the_logo():
    active = frames(brand.TRAY_ICONS[0])
    original = raster.decode((brand.DIRECTORY / "icon-64.png").read_bytes(), 64, 64)
    np.testing.assert_array_equal(active[64], original)


def test_blue_crystal_has_transparent_silhouette_and_small_windows_sizes():
    from jarvis.ui.window import ICO
    images = frames(ICO)
    assert {16, 20, 24, 32, 40, 48, 64, 96, 128, 256} <= images.keys()
    for size in (16, 32, 256):
        image = images[size]
        assert image[1, 1, 3] < 16
        opaque = image[image[:, :, 3] > 180].astype(int)
        assert len(opaque) > size * size // 5
        assert np.sum(opaque[:, 2] > opaque[:, 0] + 35) > len(opaque) // 2


def test_brand_files_are_shipped_and_linked():
    for name in ("icon-32.png", "icon-180.png", "icon-256.png", "jarvis.ico"):
        assert (STATIC / "brand" / name).exists()
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    assert 'rel="icon"' in html and "/static/brand/icon-32.png" in html
    spec = (Path(__file__).resolve().parents[2] / "packaging" / "jarvis.spec").read_text(encoding="utf-8")
    assert "jarvis.ico" in spec
    iss = (Path(__file__).resolve().parents[2] / "packaging" / "setup.iss").read_text(encoding="utf-8")
    assert "SetupIconFile" in iss


def test_windows_icon_helpers_do_nothing_elsewhere():
    from jarvis.ui import window
    assert window.set_app_id("darwin") is False and window.set_window_icon("Jarvis", "darwin") is False
    assert window.ICO.exists()
