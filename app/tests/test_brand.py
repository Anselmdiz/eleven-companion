"""The app logo: drawn in code, the files the window, tray and installer use exist."""
from pathlib import Path

from jarvis import brand, tray

STATIC = Path(__file__).resolve().parents[1] / "jarvis" / "ui" / "static"


def test_logo_sizes_and_paused_is_grey():
    img = brand.logo(64)
    assert img.size == (64, 64) and img.mode == "RGBA"
    r, g, b, _ = brand.logo(64, paused=True).getpixel((32, 20))
    assert max(r, g, b) - min(r, g, b) <= 2  # grey (resampling may move a channel by 1)


def test_tray_uses_the_logo():
    assert tray.icon_image(False, 64).tobytes() == brand.logo(64).tobytes()


def test_blue_crystal_has_transparent_silhouette_and_small_windows_sizes():
    from PIL import Image
    from jarvis.ui.window import ICO
    with Image.open(ICO) as icon:
        assert {(s, s) for s in brand.SIZES} <= icon.ico.sizes()
        for size in (16, 32, 256):
            image = icon.ico.getimage((size, size)).convert("RGBA")
            assert image.getpixel((1, 1))[3] < 16
            opaque = [(r, g, b) for r, g, b, a in image.get_flattened_data() if a > 180]
            assert len(opaque) > size * size // 5
            assert sum(b > r + 35 for r, g, b in opaque) > len(opaque) // 2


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
