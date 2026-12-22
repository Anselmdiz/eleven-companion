"""Decode local image assets using the media libraries already shipped for speech."""
from __future__ import annotations

import ctypes as ct
from functools import lru_cache
import io
from pathlib import Path
import struct
import sys
import zlib

import av
import numpy as np


@lru_cache(maxsize=1)
def _webp():
    # Decode directly to RGBA for the same chroma interpolation as the old renderer.
    directory = Path(av.__file__).resolve().parent.parent / "av.libs"
    lib = ct.CDLL(str(next(directory.glob("libwebp-*.dll"))))
    lib.WebPGetInfo.argtypes = [ct.c_char_p, ct.c_size_t, ct.POINTER(ct.c_int), ct.POINTER(ct.c_int)]
    lib.WebPGetInfo.restype = ct.c_int
    lib.WebPDecodeRGBAInto.argtypes = [ct.c_char_p, ct.c_size_t, ct.c_void_p, ct.c_size_t, ct.c_int]
    lib.WebPDecodeRGBAInto.restype = ct.c_void_p
    return lib


def _format(data):
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png_pipe"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp_pipe"
    if data.startswith(b"\xff\xd8"):
        return "jpeg_pipe"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "gif"
    raise ValueError("Unsupported image format")


def map_size(path):
    with path.open("rb") as file:
        fmt = _format(file.read(12))
        file.seek(0)
        with av.open(file, format=fmt, options={"protocol_whitelist": ""}) as source:
            codec = source.streams.video[0].cctx
            if min(codec.width, codec.height) <= 0:
                raise ValueError("Invalid map dimensions")
            return codec.width, codec.height


def decode(data, max_w, max_h):
    fmt = _format(data)
    if fmt not in ("png_pipe", "webp_pipe"):
        raise ValueError("Unsupported sprite sheet")
    if fmt == "webp_pipe" and sys.platform == "win32":
        try:
            lib = _webp()
        except (OSError, StopIteration, AttributeError):
            pass  # Some PyAV wheels link WebP statically. Use the decoder below.
        else:
            width, height = ct.c_int(), ct.c_int()
            if not lib.WebPGetInfo(data, len(data), ct.byref(width), ct.byref(height)):
                raise ValueError("Invalid WebP header")
            w, h = width.value, height.value
            if not (0 < w <= max_w and 0 < h <= max_h):
                raise ValueError("Invalid sheet dimensions")
            rgba = np.empty((h, w, 4), dtype=np.uint8)
            if not lib.WebPDecodeRGBAInto(data, len(data), rgba.ctypes.data, rgba.nbytes, w * 4):
                raise ValueError("Invalid WebP sheet")
            return rgba

    opts = {"protocol_whitelist": "", "max_pixels": str(max_w * max_h)}
    with av.open(io.BytesIO(data), format=fmt, options=opts) as source:
        codec = source.streams.video[0].cctx
        w, h = codec.width, codec.height
        if not (0 < w <= max_w and 0 < h <= max_h):
            raise ValueError("Invalid sheet dimensions")
        frame = next(source.decode(video=0), None)
        if frame is None or frame.is_corrupt or (frame.width, frame.height) != (w, h):
            raise ValueError("Incomplete image")
        return frame.to_ndarray(format="rgba")


def _chunk(tag, data):
    payload = tag + data
    return struct.pack(">I", len(data)) + payload + struct.pack(">I", zlib.crc32(payload))


def png(pixels):
    """Small RGBA thumbnails. Use PNG filter 0 on each scanline."""
    if pixels.dtype != np.uint8 or pixels.ndim != 3 or pixels.shape[2] != 4:
        raise ValueError("Expected RGBA bytes")
    h, w = pixels.shape[:2]
    header = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    rows = np.empty((h, 1 + w * 4), dtype=np.uint8)
    rows[:, 0] = 0
    rows[:, 1:] = pixels.reshape(h, -1)
    return (b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", header)
            + _chunk(b"IDAT", zlib.compress(rows, 3)) + _chunk(b"IEND", b""))
