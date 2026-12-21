"""Generate the faceted blue crystal for Windows, the tray and the web UI.

Run python -m jarvis.brand to rebuild the PNGs and multi-resolution ICO.
"""
from __future__ import annotations

from pathlib import Path

SIZES = (16, 20, 24, 32, 40, 48, 64, 96, 128, 256)


def logo(size: int = 256, paused: bool = False):
    from PIL import Image, ImageDraw, ImageOps

    # Render each size separately so small system icons keep their silhouette.
    image = Image.new("RGBA", (1024, 1024))
    draw = ImageDraw.Draw(image)
    small = size <= 32
    left = 173 if small else 209
    top, bottom = (512, 24), (512, 1000)
    a, b = (left, 347), (left + 42, 678)
    c, d = (1024 - left, 347), (982 - left, 678)
    p, q = (409, 305), (427, 706)
    r, s = (652, 363), (627, 633)
    silhouette = [top, c, d, bottom, b, a, top]

    def facet(color, *points):
        draw.polygon(points, fill=color)

    facet("#1248a5", *silhouette)
    facet("#a9f8ff", top, a, p)
    facet("#4ccfff", top, p, r)
    facet("#2978f9", top, r, c)
    facet("#24bcff", a, p, q, b)
    facet("#1785ff", p, r, s, q)
    facet("#1642ca", r, c, d, s)
    facet("#195fe6", b, q, bottom)
    facet("#173ab5", q, s, bottom)
    facet("#0a257d", s, d, bottom)

    # Reflected light across the cut faces.
    facet("#e2ffff", top, p, (328, 321))
    facet("#7defff", p, r, (421, 577))
    facet("#32ccff", (421, 577), r, q)
    facet("#0c60ef", q, s, r)
    facet("#5bdcff", a, b, (360, 513))
    facet("#66e9ff", b, q, bottom)
    facet("#1f88ff", q, s, bottom)
    facet("#2562ee", s, c, d)
    facet("#44dfff", c, d, (737, 495))
    facet("#75eaff", top, c, (660, 240))
    if not small:
        facet("#c6ffff", a, (302, 328), b)
        facet("#50e2ff", q, (545, 662), bottom)
        facet("#658bff", s, d, (713, 655))
        facet("#c6fbff", top, (465, 319), p)
        draw.line([a, p, r, c], fill="#b9fbff", width=6)
        draw.line([b, q, s, d], fill="#91ebff", width=5)
        draw.line([top, r, s, bottom], fill="#78bcff", width=5)
    draw.line([top, p, q, bottom], fill="#d0ffff", width=22 if small else 9)
    draw.line(silhouette, fill="#82e2ff", width=24 if small else 10, joint="curve")
    draw.line([b, a, top], fill="#edffff", width=26 if small else 13, joint="curve")

    def glint(x, y, radius):
        t = radius // 6
        facet("#f4ffff", (x, y-radius), (x+t, y-t), (x+radius, y), (x+t, y+t),
              (x, y+radius), (x-t, y+t), (x-radius, y), (x-t, y-t))

    if not small:
        glint(287, 343, 105)
        glint(754, 645, 56)
    if paused:
        alpha = image.getchannel("A")
        image = ImageOps.grayscale(image).convert("RGBA")
        image.putalpha(alpha)
    return image.resize((size, size), Image.Resampling.LANCZOS)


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
    logo(256).save(ico, sizes=[(s, s) for s in SIZES], append_images=[logo(s) for s in SIZES[:-1]])
    written.append(ico)
    return written


if __name__ == "__main__":
    for p in write_all():
        print(p)
