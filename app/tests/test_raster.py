"""Pixel, grid and error handling contracts for local assets."""
from base64 import b64decode

import numpy as np
import pytest

from jarvis.ui import raster


def test_png_crop_with_stride_and_alpha(tmp_path):
    pixels = np.arange(60 * 44 * 4, dtype=np.uint8).reshape((60, 44, 4))
    region = pixels[3:31, 5:26]
    data = raster.png(region)
    np.testing.assert_array_equal(raster.decode(data, 21, 28), region)
    path = tmp_path / "map.png"
    path.write_bytes(data)
    assert raster.map_size(path) == (21, 28)
    for w, h in ((20, 28), (21, 27)):
        with pytest.raises(ValueError):
            raster.decode(data, w, h)


def test_fallback_webp_decoder(monkeypatch):
    def missing():
        raise OSError("no standalone WebP library")

    monkeypatch.setattr(raster, "_webp", missing)
    raw = b64decode("UklGRjAAAABXRUJQVlA4TCMAAAAvMUAMAA8weCMzGfMfeFAagBBkA/vvqoncEyP6PwEQ4XFvCQA=")
    rgba = raster.decode(raw, 50, 50)
    assert tuple(rgba[5, 15]) == (50, 120, 25, 255)


@pytest.mark.parametrize("data", [b"", b"bad", b"RIFF1234WEBP", b"\\x89PNG\\r\\n\\x1a\\n"])
def test_invalid_sheet_never_replaces_cache(tmp_path, data):
    from jarvis.ui.icons import IconStore

    store = IconStore(tmp_path)
    assert store._decode(tmp_path / "bad.png", data) is None
