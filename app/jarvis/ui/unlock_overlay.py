"""A short-lived, click-through Windows notification. No game window access."""
import ctypes as ct
import math
import time
from contextlib import ExitStack

from jarvis.achievement_alerts import DURATION

WIDTH, HEIGHT = 480, 128
PALETTES = {
    "common": (0x78E5FF, 0x123F57),
    "rare": (0xD4ACFF, 0x422C69),
    "legendary": (0xFFE091, 0x614224),
}


def origin(corner, bounds, width, height):
    left, top, right, bottom = bounds
    return (left + 20 if corner.endswith("left") else right - width - 20,
            top + 20 if corner.startswith("top") else bottom - height - 20)


def motion(t):
    enter = min(1, max(0, t / .40))
    leave = min(1, max(0, (t - DURATION + .40) / .40))
    return max(0, min(1, enter * 2, (DURATION - t) / .35)), 54 * (1 - enter) ** 3 + 22 * leave ** 2


class Artwork:
    """Static type and ornament are rasterized once. Each frame adds light and motion."""
    def __init__(self, item, preview):
        import clr
        clr.AddReference("System.Drawing")
        from System import Array, IntPtr
        from System.Drawing import (Bitmap, Color, Font, FontStyle, Graphics, GraphicsUnit,
                                    Pen, Point, Rectangle, SolidBrush, StringFormat, StringTrimming)
        from System.Drawing.Drawing2D import LinearGradientBrush, SmoothingMode
        from System.Drawing.Imaging import PixelFormat
        from System.Drawing.Text import TextRenderingHint

        self.resources = ExitStack()

        def keep(obj):
            self.resources.callback(obj.Dispose)
            return obj

        self.buffer = ct.create_string_buffer(WIDTH * HEIGHT * 4)
        fmt = PixelFormat.Format32bppPArgb
        self.bitmap = keep(Bitmap(WIDTH, HEIGHT, WIDTH * 4, fmt, IntPtr(ct.addressof(self.buffer))))
        self.base = keep(Bitmap(WIDTH, HEIGHT, fmt))
        self.g = keep(Graphics.FromImage(self.bitmap))
        self.g.SmoothingMode = SmoothingMode.AntiAlias
        g = keep(Graphics.FromImage(self.base))
        g.SmoothingMode = SmoothingMode.AntiAlias
        g.TextRenderingHint = TextRenderingHint.AntiAliasGridFit
        self.tier = item.get("tier", "common")
        accent, tint = PALETTES[self.tier]

        def color(rgb, a=255):
            return Color.FromArgb(a, rgb >> 16, (rgb >> 8) & 255, rgb & 255)

        def path(*coords):
            return Array[Point]([Point(x, y) for x, y in coords])

        def brush(rgb, a=255):
            return keep(SolidBrush(color(rgb, a)))

        def pen(rgb, a=255, width=1.0):
            return keep(Pen(color(rgb, a), float(width)))

        self.clear = Color.Transparent
        self.path = path
        self.light = brush(accent)
        self.faint = brush(accent, 44)
        self.shine = brush(0xFFFFFF, 35)
        self.edge = pen(accent, 180, 1.4)
        self.white = brush(0xFFFFFF)
        card = path((24, 10), (456, 10), (470, 24), (470, 104), (456, 118),
                    (24, 118), (10, 104), (10, 24))
        for width, opacity in [(16, 16), (10, 26), (5, 65)]:
            g.DrawPolygon(pen(0x020712, opacity, width), card)
        gradient = keep(LinearGradientBrush(Rectangle(8, 8, 464, 110), color(tint, 250),
                                            color(0x081321, 249), 8.0))
        g.FillPolygon(gradient, card)
        g.DrawPolygon(self.edge, card)
        g.DrawLine(pen(accent, 64), 100, 86, 444, 86)
        g.FillPolygon(self.faint, path((388, 11), (424, 11), (318, 117), (282, 117)))
        g.DrawLine(pen(accent, 100), 433, 11, 327, 117)
        g.FillEllipse(brush(0x091428, 205), 24, 26, 76, 76)
        g.DrawEllipse(pen(accent, 85), 24, 26, 76, 76)
        g.DrawEllipse(pen(accent, 135), 29, 31, 66, 66)
        # Faceted crystal and four compass points.
        g.FillPolygon(self.light, path((62, 36), (80, 62), (62, 92), (44, 62)))
        g.FillPolygon(self.white, path((62, 36), (62, 60), (44, 62)))
        g.FillPolygon(brush(tint, 165), path((62, 60), (80, 62), (62, 92)))
        g.FillPolygon(brush(0xFFFFFF, 130), path((62, 60), (53, 61), (62, 92)))
        for x, y in ((62, 26), (24, 64), (100, 64), (62, 102)):
            g.FillPolygon(self.light, path((x, y-4), (x+3, y), (x, y+4), (x-3, y)))
        style = keep(StringFormat())
        style.Trimming = StringTrimming.EllipsisCharacter
        from System.Drawing import RectangleF, StringFormatFlags
        style.FormatFlags = StringFormatFlags.NoWrap

        def label(value, size, paint, x, y, width):
            font = keep(Font("Segoe UI", float(size), FontStyle.Bold, GraphicsUnit.Pixel))
            g.DrawString(value, font, paint, RectangleF(x, y, width, size * 1.6), style)

        label(("PREVIEW   /   " if preview else "") + "ACHIEVEMENT UNLOCKED", 12, self.light, 116, 22, 335)
        title = " ".join(item["title"].split())
        label(title, 24 if len(title) < 24 else 18, self.white, 114, 44, 335)
        pct = item.get("percent")
        rarity = "FINAL FANTASY XI" if pct is None else f"{self.tier.upper()}    /    {pct:g}% OF PLAYERS"
        label(rarity, 12, self.light, 116, 90, 240)
        label(f"+{item['points']} PTS", 14, self.white, 377, 89, 84)

    def close(self):
        self.resources.close()

    def frame(self, t):
        g = self.g
        g.Clear(self.clear)
        g.DrawImageUnscaled(self.base, 0, 0)
        g.FillRectangle(self.light, 25, 116, int(430 * max(0, 1-t/DURATION)), 2)
        speed = {"common": 70, "rare": 110, "legendary": 145}[self.tier]
        for offset in range(0, 360, 120):
            g.DrawArc(self.edge, 21, 23, 82, 82, int(t * speed + offset), 42)
        if t < 1.6:
            x = int(560 * t / 1.6) - 48
            if 65 <= x <= 435:
                g.FillPolygon(self.shine, self.path((x, 12), (x+20, 12), (x-30, 115), (x-50, 115)))
        for i in range({"common": 3, "rare": 6, "legendary": 10}[self.tier]):
            phase = (t / 1.65 + i * .381) % 1
            r = round(math.sin(phase * math.pi) * (2 + i % 3))
            if r:
                x = int(62 + (33 + 16 * phase) * math.cos(i * 2.4))
                y = int(64 + (33 + 16 * phase) * math.sin(i * 2.4))
                g.FillPolygon(self.white, self.path((x, y-r*2), (x+1, y-1), (x+r, y), (x+1, y+1),
                                                    (x, y+r*2), (x-1, y+1), (x-r, y), (x-1, y-1)))
        g.Flush()
        return self.buffer


def show(item, corner, preview, cancelled):
    """Update a layered WS_POPUP on our own thread. Never activate or intercept input."""
    from ctypes import wintypes as wt
    user = ct.WinDLL("user32", use_last_error=True)
    gdi = ct.WinDLL("gdi32", use_last_error=True)
    ptr = ct.c_void_p
    user.CreateWindowExW.restype = gdi.CreateCompatibleDC.restype = ptr
    gdi.CreateBitmap.restype = gdi.SelectObject.restype = ptr
    bounds = wt.RECT()
    if not user.SystemParametersInfoW(48, 0, ct.byref(bounds), 0):
        raise ct.WinError(ct.get_last_error())
    x, y = origin(corner, (bounds.left, bounds.top, bounds.right, bounds.bottom), WIDTH, HEIGHT)
    # WS_EX_NOACTIVATE | LAYERED | TOOLWINDOW | TRANSPARENT | TOPMOST
    styles = 0x08000000 | 0x80000 | 0x80 | 0x20 | 0x8
    with ExitStack() as cleanup:
        art = Artwork(item, preview)
        cleanup.callback(art.close)
        hwnd = ptr(user.CreateWindowExW(styles, "STATIC", "", 0x80000000, x, y, WIDTH, HEIGHT,
                                        None, None, None, None))
        if not hwnd:
            raise ct.WinError(ct.get_last_error())
        cleanup.callback(user.DestroyWindow, hwnd)
        dc = ptr(gdi.CreateCompatibleDC(None))
        cleanup.callback(gdi.DeleteDC, dc)
        bmp = ptr(gdi.CreateBitmap(WIDTH, HEIGHT, 1, 32, None))
        cleanup.callback(gdi.DeleteObject, bmp)
        old = ptr(gdi.SelectObject(dc, bmp))
        cleanup.callback(gdi.SelectObject, dc, old)
        src, size = wt.POINT(0, 0), wt.SIZE(WIDTH, HEIGHT)
        msg = wt.MSG()
        start = time.monotonic()
        visible = False
        while not cancelled():
            clock = time.monotonic()
            t = clock - start
            if t >= DURATION:
                break
            alpha, shift = motion(t)
            dest = wt.POINT(x + round(shift) * (1 if corner.endswith("right") else -1), y)
            blend = (ct.c_ubyte * 4)(0, 0, round(255 * alpha), 1)
            buf = art.frame(t)
            if not gdi.SetBitmapBits(bmp, len(buf), buf):
                raise ct.WinError(ct.get_last_error())
            if not user.UpdateLayeredWindow(hwnd, None, ct.byref(dest), ct.byref(size), dc, ct.byref(src),
                                            0, ct.byref(blend), 2):
                raise ct.WinError(ct.get_last_error())
            if not visible:
                user.ShowWindow(hwnd, 4)  # SW_SHOWNOACTIVATE
                visible = True
            while user.PeekMessageW(ct.byref(msg), hwnd, 0, 0, 1):
                user.DispatchMessageW(ct.byref(msg))
            time.sleep(max(0, 1/30 - (time.monotonic() - clock)))
