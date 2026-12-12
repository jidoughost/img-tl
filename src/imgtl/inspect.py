"""Pure-Pillow source-ink inspection and font-fit measurement helpers.

Useful for workbench auto-styling and pre-render sizing loops: sample a source
region's glyph/plate colors and ink height, tighten a plate box around lettering
so ``edge-fill`` does not sample a dark border, and binary-search the largest
``font_px`` whose ink fits a target box against a real TrueType/OpenType file.
"""
from __future__ import annotations

import collections
from pathlib import Path
from PIL import Image, ImageColor, ImageFont


def _luma(rgb: tuple[int, int, int]) -> float:
    return 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]


def measure_source_ink(
    image: Image.Image,
    box: tuple[int, int, int, int],
    *,
    alpha_threshold: int = 200,
    row_alpha_threshold: int = 25,
) -> tuple[str, str | None, int]:
    """Sample ``(ink_hex, plate_hex, ink_height_px)`` from ``box`` in ``image``.

    The dominant opaque color is treated as the plate; the luminance extreme
    farthest from the plate is treated as the glyph ink. Returns
    ``("#FFFFFF", None, h)`` if no pixels exceed ``alpha_threshold``.
    """
    x, y, w, h = box
    crop = image.convert("RGBA").crop((x, y, x + w, y + h))
    opaque = [p[:3] for p in crop.getdata() if p[3] > alpha_threshold]
    if not opaque:
        return "#FFFFFF", None, h
    counts = collections.Counter(opaque)
    ranked = sorted(counts, key=_luma)
    plate = max(counts, key=counts.get)
    glyph = (
        ranked[0]
        if abs(_luma(ranked[0]) - _luma(plate)) > abs(_luma(ranked[-1]) - _luma(plate))
        else ranked[-1]
    )
    alpha = crop.getchannel("A")
    rows = [
        r for r in range(h)
        if any(alpha.getpixel((c, r)) > row_alpha_threshold for c in range(w))
    ]
    ink_h = (max(rows) - min(rows) + 1) if rows else h
    return f"#{glyph[0]:02X}{glyph[1]:02X}{glyph[2]:02X}", f"#{plate[0]:02X}{plate[1]:02X}{plate[2]:02X}", ink_h


def tighten_glyph_box(
    image: Image.Image,
    box: tuple[int, int, int, int],
    ink_hex: str,
    *,
    pad: int = 1,
    threshold: int = 90,
    alpha_threshold: int = 200,
) -> tuple[int, int, int, int]:
    """Shrink ``box`` tightly around pixels matching ``ink_hex`` (with ``pad`` px margin).

    Prevents ``erase_method="edge-fill"`` from sampling a dark button/chip
    border when the authored box includes the surrounding frame.
    """
    x, y, w, h = box
    want = ImageColor.getrgb(ink_hex)[:3]
    crop = image.convert("RGBA").crop((x, y, x + w, y + h))
    px = crop.load()
    cols: list[int] = []
    rows: list[int] = []
    for cx in range(w):
        for cy in range(h):
            r_, g_, b_, a_ = px[cx, cy]
            if a_ > alpha_threshold and (
                abs(r_ - want[0]) + abs(g_ - want[1]) + abs(b_ - want[2])
            ) < threshold:
                cols.append(cx)
                rows.append(cy)
    if not cols:
        return (x, y, w, h)
    x0, x1 = max(0, min(cols) - pad), min(w - 1, max(cols) + pad)
    y0, y1 = max(0, min(rows) - pad), min(h - 1, max(rows) + pad)
    return (x + x0, y + y0, x1 - x0 + 1, y1 - y0 + 1)


def measure_text_ink(
    font_path: str | Path,
    text: str,
    px: int,
    *,
    stroke_width: int = 0,
) -> tuple[int, int]:
    """Return ``(width, height)`` of ``text`` rendered at ``px`` including ``stroke_width``."""
    font = ImageFont.truetype(str(font_path), int(px))
    left, top, right, bottom = font.getbbox(text, stroke_width=stroke_width)
    return (right - left, bottom - top)


def fit_font_px(
    font_path: str | Path,
    text: str,
    max_w: int,
    max_h: int,
    *,
    stroke_width: int = 0,
    pad: int = 1,
    min_px: int = 6,
    max_px: int = 200,
) -> int:
    """Binary-search the largest ``font_px`` in ``[min_px, max_px]`` whose ink
    stays inside ``(max_w - 2*pad, max_h - 2*pad)``. Returns ``0`` if nothing fits."""
    avail_w = max_w - 2 * pad
    avail_h = max_h - 2 * pad
    if avail_w <= 0 or avail_h <= 0:
        return 0
    lo, hi = min_px, max_px
    best = 0
    while lo <= hi:
        mid = (lo + hi) // 2
        iw, ih = measure_text_ink(font_path, text, mid, stroke_width=stroke_width)
        if iw <= avail_w and ih <= avail_h:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return best
