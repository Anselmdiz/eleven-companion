"""The Eleven Companion logo, drawn in code: a gold crystal crossed by a voice wave, on a dark tile.

`python -m jarvis.brand` writes ui/static/brand/icon-*.png and packaging/jarvis.ico.
The tray uses logo() directly (grey when paused)."""
from __future__ import annotations

from pathlib import Path

BG = (13, 16, 22, 255)
EDGE = (217, 182, 119, 255)      # --accent
LIGHT = (240, 214, 160, 255)
MID = (217, 182, 119, 255)
DARK = (150, 116, 62, 255)
DEEP = (104, 78, 40, 255)
WAVE = (13, 16, 22, 255)
SIZES = (16, 24, 32, 48, 64, 128, 256)


def _grey(c):
    v = int(0.3 * c[0] + 0.59 * c[1] + 0.11 * c[2])
    return (v, v, v, c[3])


def logo(size: int = 256, paused: bool = False, tile: bool = True):
    from PIL import Image, ImageDraw  # noqa: PLC0415
    S = 1024  # drawn large, scaled down smooth
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    col = (lambda c: _grey(c)) if paused else (lambda c: c)
    if tile:
        d.rounded_rectangle([24, 24, S - 24, S - 24], radius=210, fill=BG, outline=col(EDGE),
                            width=22 if size > 32 else 48)
    cx, top, bot, mid_y, half = S // 2, 105, S - 105, 400, 300
    shoulder = (mid_y + 70)
    # crystal: four facets (top-left light, top-right mid, bottom-left dark, bottom-right deep)
    d.polygon([(cx, top), (cx - half, mid_y), (cx, shoulder)], fill=col(LIGHT))
    d.polygon([(cx, top), (cx + half, mid_y), (cx, shoulder)], fill=col(MID))
    d.polygon([(cx - half, mid_y), (cx, shoulder), (cx, bot)], fill=col(DARK))
    d.polygon([(cx + half, mid_y), (cx, shoulder), (cx, bot)], fill=col(DEEP))
    # voice wave: five rounded bars across the crystal's waist
    heights = (90, 190, 280, 190, 90) if size > 32 else (170, 300, 170)
    bw, gap = (46, 34) if size > 32 else (80, 60)
    x0 = cx - (len(heights) * bw + (len(heights) - 1) * gap) // 2
    for i, h in enumerate(heights):
        x = x0 + i * (bw + gap)
        d.rounded_rectangle([x, shoulder - h // 2, x + bw, shoulder + h // 2], radius=bw // 2, fill=WAVE)
    return img.resize((size, size), Image.LANCZOS)


def write_all(root: Path | None = None) -> list[Path]:
    root = root or Path(__file__).resolve().parents[1]
    out_dir = root / "jarvis" / "ui" / "static" / "brand"
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for s in (32, 64, 180, 256, 512):
        p = out_dir / f"icon-{s}.png"
        logo(s).save(p)
        written.append(p)
    ico = out_dir / "jarvis.ico"
    logo(256).save(ico, sizes=[(s, s) for s in SIZES])
    written.append(ico)
    return written


if __name__ == "__main__":
    for p in write_all():
        print(p)
