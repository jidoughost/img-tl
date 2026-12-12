"""Deterministic English text render onto a cleaned plate (the `render`
method). Horizontal fits a single line to the box; vertical (tategaki) stacks
glyphs top-to-bottom in right-to-left columns to match vertical Japanese.
Color/stroke come from the sidecar; point size auto-fits the box."""
from PIL import Image, ImageColor, ImageDraw, ImageFont


def _parse_rgba(color):
    rgb = ImageColor.getrgb(color) if isinstance(color, str) else tuple(color)
    return rgb if len(rgb) == 4 else (rgb[0], rgb[1], rgb[2], 255)


def _draw_text_crisp(out, pos, text, font, fill, stroke_w=0, stroke_fill=None):
    """Draw 1-bit un-antialiased text (and optional stroke) onto RGBA `out`."""
    if stroke_w > 0 and stroke_fill is not None:
        sm = Image.new("1", out.size, 0)
        ds = ImageDraw.Draw(sm)
        ds.fontmode = "1"
        ds.text(pos, text, font=font, fill=1, stroke_width=stroke_w, stroke_fill=1)
        out.paste(_parse_rgba(stroke_fill), (0, 0), sm)
    fm = Image.new("1", out.size, 0)
    df = ImageDraw.Draw(fm)
    df.fontmode = "1"
    df.text(pos, text, font=font, fill=1)
    out.paste(_parse_rgba(fill), (0, 0), fm)


def _fit_font(font_path, text, max_w, max_h, stroke_w, min_size=6):
    size = max(min_size, max_h)
    while size >= min_size:
        font = ImageFont.truetype(str(font_path), size)
        left, top, right, bottom = ImageDraw.Draw(Image.new("RGB", (1, 1))).textbbox(
            (0, 0), text, font=font, stroke_width=stroke_w)
        if (right - left) <= max_w and (bottom - top) <= max_h:
            return font, (right - left), (bottom - top), left, top
        size -= 1
    font = ImageFont.truetype(str(font_path), min_size)
    left, top, right, bottom = ImageDraw.Draw(Image.new("RGB", (1, 1))).textbbox(
        (0, 0), text, font=font, stroke_width=stroke_w)
    return font, (right - left), (bottom - top), left, top


def _horizontal_origin(out_w, out_h, tw, th, off_l, off_t, align, pad):
    if align == "center":
        x = (out_w - tw) // 2 - off_l
    elif align == "right":
        x = out_w - pad - tw - off_l
    else:
        x = pad - off_l
    y = (out_h - th) // 2 - off_t
    return x, y


def _fit_font_shrink(font_path, text, out_w, out_h, pad, align, stroke_w, start_size,
                     min_size=5, crisp=False):
    """Step font size down from `start_size` to `min_size` until the actual
    rasterized glyph bbox fits strictly inside [pad, out_w - pad) x [pad, out_h - pad)."""
    max_w = max(1, out_w - 2 * pad)
    max_h = max(1, out_h - 2 * pad)
    measure = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    margin = 2
    size = max(min_size, int(start_size))
    last = None
    while size >= min_size:
        font = ImageFont.truetype(str(font_path), size)
        off_l, off_t, right, bottom = measure.textbbox(
            (0, 0), text, font=font, stroke_width=stroke_w)
        tw, th = right - off_l, bottom - off_t
        last = (font, tw, th, off_l, off_t)
        if tw <= max_w and th <= max_h:
            x, y = _horizontal_origin(out_w, out_h, tw, th, off_l, off_t, align, pad)
            if crisp:
                probe = Image.new("1", (out_w + 2 * margin, out_h + 2 * margin), 0)
                pd = ImageDraw.Draw(probe)
                pd.fontmode = "1"
                pd.text(
                    (x + margin, y + margin), text, font=font, fill=1,
                    stroke_width=stroke_w, stroke_fill=1)
            else:
                probe = Image.new("L", (out_w + 2 * margin, out_h + 2 * margin), 0)
                ImageDraw.Draw(probe).text(
                    (x + margin, y + margin), text, font=font, fill=255,
                    stroke_width=stroke_w, stroke_fill=255)
            bbox = probe.getbbox()
            if bbox is None:
                return last
            pl, pt, pr, pb = bbox
            if (
                pl >= pad + margin
                and pt >= pad + margin
                and pr <= out_w - pad + margin
                and pb <= out_h - pad + margin
            ):
                return last
        size -= 1
    return last


def _wrap_columns(text, rows):
    """Pack words into columns of at most `rows` characters, breaking at spaces
    (hard-splitting words longer than a column). Returns a list of column
    strings, first = rightmost column (reading order)."""
    rows = max(1, rows)
    cols, cur = [], ""
    for word in text.split():
        while len(word) > rows:            # word longer than a whole column
            if cur:
                cols.append(cur)
                cur = ""
            cols.append(word[:rows])
            word = word[rows:]
        need = len(word) + (1 if cur else 0)
        if cur and len(cur) + need > rows:
            cols.append(cur)
            cur = word
        else:
            cur = (cur + " " + word) if cur else word
    if cur:
        cols.append(cur)
    return cols or [""]


def _measure_glyphs(font, stroke_w):
    """Per-glyph cell size for monospaced stacking: widest advance, tallest cell."""
    draw = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    cell_w = cell_h = 1
    for code in range(0x20, 0x7f):
        left, top, right, bottom = draw.textbbox(
            (0, 0), chr(code), font=font, stroke_width=stroke_w)
        cell_w = max(cell_w, right - left)
        cell_h = max(cell_h, bottom - top)
    return cell_w, cell_h


def _fit_vertical(font_path, text, max_w, max_h, stroke_w, start_size=None, min_size=5):
    """Largest point size whose right-to-left column layout fits the box.
    Returns (font, columns, cell_w, cell_h)."""
    size = max(min_size, int(start_size) if start_size is not None else max_h)
    while size >= min_size:
        font = ImageFont.truetype(str(font_path), size)
        cell_w, cell_h = _measure_glyphs(font, stroke_w)
        rows = max(1, max_h // cell_h)
        cols = _wrap_columns(text, rows)
        if (
            len(cols) * cell_w <= max_w
            and cell_h <= max_h
            and max(len(c) for c in cols) * cell_h <= max_h
        ):
            return font, cols, cell_w, cell_h
        size -= 1
    font = ImageFont.truetype(str(font_path), min_size)
    cell_w, cell_h = _measure_glyphs(font, stroke_w)
    cols = _wrap_columns(text, max(1, max_h // cell_h))
    return font, cols, cell_w, cell_h


def fitted_vertical_px(font_path, text, w, h, stroke=None, pad=2):
    """Largest point size at which `text` lays out within a w×h box vertically.
    Used to pick ONE uniform size shared across a block's columns."""
    stroke_w = int(stroke["width"]) if stroke else 0
    font, _c, _cw, _ch = _fit_vertical(
        font_path, text, max(1, w - 2 * pad), max(1, h - 2 * pad), stroke_w)
    return font.size


def _render_vertical(out, text, font_path, fill, stroke_w, stroke_fill, pad, font_px,
                     fit="clip", crisp=False):
    draw = ImageDraw.Draw(out)
    max_w = max(1, out.width - 2 * pad)
    max_h = max(1, out.height - 2 * pad)
    if fit == "shrink":
        font, cols, cell_w, cell_h = _fit_vertical(
            font_path, text, max_w, max_h, stroke_w, start_size=font_px, min_size=5)
    elif font_px:
        font = ImageFont.truetype(str(font_path), int(font_px))
        cell_w, cell_h = _measure_glyphs(font, stroke_w)
        cols = _wrap_columns(text, max(1, max_h // cell_h))
    else:
        font, cols, cell_w, cell_h = _fit_vertical(font_path, text, max_w, max_h, stroke_w)
    block_w = len(cols) * cell_w
    x_right = pad + (max_w - block_w) // 2 + block_w      # right edge of column block
    for ci, col in enumerate(cols):                       # col 0 = rightmost
        cx = x_right - (ci + 1) * cell_w + cell_w // 2     # cell center x
        col_h = len(col) * cell_h
        y0 = pad + (max_h - col_h) // 2
        for ri, ch in enumerate(col):
            if ch == " ":
                continue
            left, top, right, bottom = draw.textbbox(
                (0, 0), ch, font=font, stroke_width=stroke_w)
            gx = cx - (left + right) // 2
            gy = y0 + ri * cell_h - top + (cell_h - (bottom - top)) // 2
            if crisp:
                _draw_text_crisp(out, (gx, gy), ch, font, fill, stroke_w, stroke_fill)
            else:
                draw.text((gx, gy), ch, font=font, fill=fill,
                          stroke_width=stroke_w, stroke_fill=stroke_fill)
    return out


def _apply_glow(out, mask, glow):
    """Bloom the drawn glyphs outward, the way emissive sprite text is lit.

    A stroke is a hard ring at a fixed distance; the sprite art this imitates
    fades outward over several pixels, so a blurred copy of the glyph mask is
    composited underneath the text rather than around it.
    """
    from PIL import ImageFilter

    radius = float(glow.get("radius", 3))
    if radius <= 0:
        return out
    strength = max(0.0, min(1.0, float(glow.get("strength", 0.85))))
    colour = glow.get("color") or "#FFFFFF"
    spread = mask.filter(ImageFilter.GaussianBlur(radius))
    if strength != 1.0:
        spread = spread.point(lambda v: int(v * strength))
    halo = Image.new("RGBA", out.size, 0)
    halo.paste(Image.new("RGBA", out.size, colour), (0, 0), spread)
    return Image.alpha_composite(halo, out)


def render_text(plate, text, font_path, fill="#FFFFFF", stroke=None,
                align="left", orientation="horizontal", pad=2, font_px=None,
                glow=None, fit="clip", crisp=False):
    stroke_w = int(stroke["width"]) if stroke else 0
    stroke_fill = stroke["color"] if stroke else None
    out = plate.convert("RGBA").copy()
    if orientation == "vertical":
        return _render_vertical(
            out, text, font_path, fill, stroke_w, stroke_fill, pad, font_px,
            fit=fit, crisp=crisp)
    draw = ImageDraw.Draw(out)
    max_w = max(1, out.width - 2 * pad)
    max_h = max(1, out.height - 2 * pad)
    if fit == "shrink":
        start_size = int(font_px) if font_px else max(5, max_h)
        font, tw, th, off_l, off_t = _fit_font_shrink(
            font_path, text, out.width, out.height, pad, align, stroke_w, start_size,
            min_size=5, crisp=crisp)
    elif font_px:
        font = ImageFont.truetype(str(font_path), int(font_px))
        off_l, off_t, right, bottom = draw.textbbox(
            (0, 0), text, font=font, stroke_width=stroke_w)
        tw, th = right - off_l, bottom - off_t
    else:
        font, tw, th, off_l, off_t = _fit_font(font_path, text, max_w, max_h, stroke_w)
    x, y = _horizontal_origin(out.width, out.height, tw, th, off_l, off_t, align, pad)
    if crisp:
        _draw_text_crisp(out, (x, y), text, font, fill, stroke_w, stroke_fill)
    else:
        draw.text((x, y), text, font=font, fill=fill, stroke_width=stroke_w, stroke_fill=stroke_fill)
    if glow:
        # The glyphs the caller just drew, isolated, so the bloom follows the
        # letterforms rather than anything already on the plate.
        if crisp:
            m1 = Image.new("1", out.size, 0)
            dm = ImageDraw.Draw(m1)
            dm.fontmode = "1"
            dm.text((x, y), text, font=font, fill=1,
                    stroke_width=stroke_w, stroke_fill=1)
            drawn = m1.convert("L")
        else:
            drawn = Image.new("L", out.size, 0)
            ImageDraw.Draw(drawn).text((x, y), text, font=font, fill=255,
                                       stroke_width=stroke_w, stroke_fill=255)
        out = _apply_glow(out, drawn, glow)
    return out
