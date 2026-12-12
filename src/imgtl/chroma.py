"""Chroma 'container': carry per-pixel alpha through an image-gen round-trip
that would otherwise flatten transparency."""
from PIL import Image

KEY_COLORS = {"lime": (0, 255, 0), "pink": (255, 0, 255), "blue": (0, 0, 255)}


def _dist2(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b))


def pick_key_color(img: Image.Image):
    """Return (name, rgb) for the key color farthest from the image's colors."""
    px = img.convert("RGB").getdata()
    sample = list(px)[::max(1, len(px) // 4096)]  # cap work on large crops
    best = None
    for name, rgb in KEY_COLORS.items():
        nearest = min(_dist2(rgb, p) for p in sample) if sample else 0
        if best is None or nearest > best[0]:
            best = (nearest, name, rgb)
    return best[1], best[2]


def flatten_onto_plate(img: Image.Image, key_rgb) -> Image.Image:
    """Composite RGBA `img` over a solid `key_rgb` plate; return RGB."""
    plate = Image.new("RGBA", img.size, tuple(key_rgb) + (255,))
    return Image.alpha_composite(plate, img.convert("RGBA")).convert("RGB")


def _despill_edges(out: Image.Image, key_rgb) -> Image.Image:
    """Suppress backdrop-channel spill on opaque pixels adjacent to transparency.

    Only 1px boundary pixels (8-connected to a keyed-out transparent pixel) are
    adjusted, leaving interior art of any color completely untouched.
    """
    hi, lo = max(key_rgb), min(key_rgb)
    if hi - lo < 32:
        return out
    mid = (hi + lo) / 2.0
    high_chs = [i for i, v in enumerate(key_rgb) if v > mid]
    low_chs = [i for i, v in enumerate(key_rgb) if v <= mid]
    if not high_chs or not low_chs:
        return out

    w, h = out.size
    px = out.load()
    # Identify opaque edge pixels before modifying any pixel.
    edges = []
    for y in range(h):
        y0, y1 = max(0, y - 1), min(h - 1, y + 1)
        for x in range(w):
            if px[x, y][3] == 0:
                continue
            x0, x1 = max(0, x - 1), min(w - 1, x + 1)
            is_edge = False
            for ny in range(y0, y1 + 1):
                for nx in range(x0, x1 + 1):
                    if (nx != x or ny != y) and px[nx, ny][3] == 0:
                        is_edge = True
                        break
                if is_edge:
                    break
            if is_edge:
                edges.append((x, y))

    for x, y in edges:
        r, g, b, a = px[x, y]
        ch = [r, g, b]
        if len(high_chs) == 1:
            dom = high_chs[0]
            cap = max(ch[c] for c in low_chs)
            if ch[dom] > cap:
                ch[dom] = cap
        else:
            # Dual-channel backdrop (e.g. magenta/cyan/yellow): remove only
            # the shared component exceeding the non-key channel.
            low = low_chs[0]
            spill = min(ch[c] for c in high_chs) - ch[low]
            if spill > 0:
                for c in high_chs:
                    ch[c] = max(0, ch[c] - spill)
        px[x, y] = (ch[0], ch[1], ch[2], a)
    return out


def key_out(img: Image.Image, key_rgb, tol: int = 40, despill: bool = True) -> Image.Image:
    """Return RGBA where pixels within `tol` of `key_rgb` are transparent (0,0,0,0)
    and remaining pixels are opaque (r,g,b,255).

    When `despill` is True, opaque edge pixels adjacent to keyed-out transparency
    have backdrop-channel dominance suppressed so anti-aliased chroma fringes do
    not leave colored halos.
    """
    rgb = img.convert("RGB")
    out = Image.new("RGBA", rgb.size)
    tol2 = tol * tol
    px_in = rgb.load()
    px_out = out.load()
    for y in range(rgb.height):
        for x in range(rgb.width):
            r, g, b = px_in[x, y]
            if _dist2((r, g, b), key_rgb) <= tol2:
                px_out[x, y] = (0, 0, 0, 0)
            else:
                px_out[x, y] = (r, g, b, 255)
    if despill:
        _despill_edges(out, key_rgb)
    return out
