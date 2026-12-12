"""Per-region orchestration: crop -> chroma -> clean plate -> draw EN -> paste.

The default ``alpha_policy=preserve`` restores the source crop's exact alpha
mask after RGB processing. ``alpha_policy=replace`` is the explicit sprite-text
path: it reconstructs clean-plate alpha and rasterizes fresh English alpha so
the replacement is not clipped to source glyph silhouettes. The whole-image
function only changes declared source/target rectangles on an untouched copy
of the original.
"""
from __future__ import annotations

import io
import statistics
from dataclasses import dataclass, replace
from PIL import Image, ImageChops, ImageColor, ImageDraw

from . import chroma as _chroma
from . import render as _render
from .fonts import resolve_font


def _unify_vertical_sizes(regions, registry):
    """Give every vertical `render` region (without an explicit font_px) the SAME
    glyph size — the largest that still fits every one of them — so adjacent
    columns don't render at different sizes. Returns a possibly-new region list."""
    targets = [
        r
        for r in regions
        if r.orientation == "vertical"
        and r.font_px is None
        and (r.method == "render" or r.target is not None)
    ]
    if len(targets) < 2:
        return regions
    sizes = []
    for r in targets:
        _x, _y, w, h = r.target or r.box
        font_path = resolve_font(r.font, registry)
        sizes.append(
            _render.fitted_vertical_px(font_path, r.en, w, h, r.stroke, pad=r.pad_px)
        )
    uniform = min(sizes)
    ids = {id(r) for r in targets}
    return [replace(r, font_px=uniform) if id(r) in ids else r for r in regions]


@dataclass
class RegionResult:
    region_id: str
    method: str
    crop: Image.Image  # RGBA, exact size of paste_box
    clean_plate: Image.Image | None
    original_crop: Image.Image
    paste_box: tuple | None = None  # where `crop` is composited (target); None => region.box
    wipe: Image.Image | None = None  # RGBA clean-plate to composite at wipe_box (decoupled only)
    wipe_box: tuple | None = None  # source box the wipe covers


def _to_png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def _from_png(data: bytes) -> Image.Image:
    return Image.open(io.BytesIO(data)).convert("RGB")


def _erase_plate(chroma_png, region, provider):
    """Generative erase -> RGB clean plate (text removed, key-colored border intact).
    Alpha is NOT recoverable from this plate; the caller re-attaches the
    original crop's alpha mask instead."""
    hint = region.erase_notes or region.jp
    return _from_png(provider.erase(chroma_png, hint))


def _edge_fill_plate(crop):
    """Reconstruct a smooth plate from a clean rectangular perimeter (Coons patch)."""
    source = crop.convert("RGB")
    w, h = source.size
    if w < 2 or h < 2:
        return source.copy()
    src = source.load()
    out = Image.new("RGB", (w, h))
    dst = out.load()
    tl, tr = src[0, 0], src[w - 1, 0]
    bl, br = src[0, h - 1], src[w - 1, h - 1]
    for y in range(h):
        v = y / (h - 1)
        left, right = src[0, y], src[w - 1, y]
        for x in range(w):
            u = x / (w - 1)
            top, bottom = src[x, 0], src[x, h - 1]
            channels = []
            for c in range(3):
                horizontal = (1.0 - u) * left[c] + u * right[c]
                vertical = (1.0 - v) * top[c] + v * bottom[c]
                corners = (
                    (1.0 - u) * (1.0 - v) * tl[c]
                    + u * (1.0 - v) * tr[c]
                    + (1.0 - u) * v * bl[c]
                    + u * v * br[c]
                )
                value = round(horizontal + vertical - corners)
                channels.append(max(0, min(255, value)))
            dst[x, y] = tuple(channels)
    return out


def _edge_fill_alpha(crop):
    """Reconstruct a clean alpha plate from a region's perimeter."""
    source = crop.convert("RGBA").getchannel("A")
    w, h = source.size
    if w < 2 or h < 2:
        return source.copy()
    src = source.load()
    out = Image.new("L", (w, h))
    dst = out.load()
    tl, tr = src[0, 0], src[w - 1, 0]
    bl, br = src[0, h - 1], src[w - 1, h - 1]
    for y in range(h):
        v = y / (h - 1)
        left, right = src[0, y], src[w - 1, y]
        for x in range(w):
            u = x / (w - 1)
            top, bottom = src[x, 0], src[x, h - 1]
            horizontal = (1.0 - u) * left + u * right
            vertical = (1.0 - v) * top + v * bottom
            corners = (
                (1.0 - u) * (1.0 - v) * tl
                + u * (1.0 - v) * tr
                + (1.0 - u) * v * bl
                + u * v * br
            )
            dst[x, y] = max(0, min(255, round(horizontal + vertical - corners)))
    return out


def _perimeter_values(img):
    """Return pixel values along the 1px perimeter border without duplicating corners."""
    w, h = img.size
    px = img.load()
    vals = [px[x, 0] for x in range(w)]
    if h > 1:
        vals.extend(px[x, h - 1] for x in range(w))
    for y in range(1, h - 1):
        vals.append(px[0, y])
        if w > 1:
            vals.append(px[w - 1, y])
    return vals


def _solid_fill_plate(crop, color=None):
    """Fill the clean plate with an explicit `color` or the per-channel median
    RGB of the 1px perimeter."""
    source = crop.convert("RGB")
    if color is not None:
        return Image.new("RGB", source.size, ImageColor.getrgb(color)[:3])
    vals = _perimeter_values(source)
    med = tuple(int(round(statistics.median(v[c] for v in vals))) for c in range(3))
    return Image.new("RGB", source.size, med)


def _solid_fill_alpha(crop):
    """Median alpha of the 1px perimeter border for `erase_method=solid`."""
    source = crop.convert("RGBA").getchannel("A")
    vals = _perimeter_values(source)
    med = int(round(statistics.median(vals)))
    return Image.new("L", source.size, med)


def _clean_plate_alpha(original_crop, region):
    """Alpha underneath fresh replacement text for `alpha_policy=replace`."""
    if region.erase_method == "clear":
        return Image.new("L", original_crop.size, 0)
    if region.erase_method == "edge-fill":
        return _edge_fill_alpha(original_crop)
    if region.erase_method == "solid":
        return _solid_fill_alpha(original_crop)
    return Image.new("L", original_crop.size, 0)


def _clean_plate(original_crop, chroma_png, region, provider):
    if region.erase_method == "clear":
        return Image.new("RGBA", original_crop.size, (0, 0, 0, 0))
    if region.erase_method == "edge-fill":
        return _edge_fill_plate(original_crop)
    if region.erase_method == "solid":
        return _solid_fill_plate(original_crop, color=region.erase_color)
    return _erase_plate(chroma_png, region, provider)


def _upscale_for_nano(img: Image.Image, upscale: int) -> Image.Image:
    if upscale > 1:
        return img.resize((img.width * upscale, img.height * upscale), Image.Resampling.NEAREST)
    return img


def _downsample_from_nano(img: Image.Image, size: tuple[int, int], region) -> Image.Image:
    if region.crisp:
        return img.resize(size, Image.Resampling.NEAREST)
    if region.upscale > 1:
        return img.resize(size, Image.Resampling.BOX)
    return img.resize(size)


def _plate_resample_filter(region):
    if region.crisp:
        return Image.Resampling.NEAREST
    if region.upscale > 1:
        return Image.Resampling.BOX
    return Image.Resampling.LANCZOS


def _prepare_erase_chroma(orig_crop: Image.Image, region) -> tuple[bytes, tuple[int, int, int] | None]:
    """Flatten ``orig_crop`` onto its backdrop (or auto-picked chroma key) and
    apply ``region.upscale``. Shared by ``translate_region``,
    ``_translate_region_decoupled``, and ``preview.clean_plate`` so erase cache
    keys always match."""
    backdrop_rgb = ImageColor.getrgb(region.backdrop)[:3] if region.backdrop else None
    if backdrop_rgb is not None:
        chroma_rgb = _chroma.flatten_onto_plate(orig_crop, backdrop_rgb)
    else:
        _key_name, key_rgb = _chroma.pick_key_color(orig_crop)
        chroma_rgb = _chroma.flatten_onto_plate(orig_crop, key_rgb)
    return _to_png(_upscale_for_nano(chroma_rgb, region.upscale)), backdrop_rgb


def _render_insert(region, base, registry):
    """Render EN onto `base` (RGBA, target-size) using the region's insert style."""
    try:
        font_path = resolve_font(region.font, registry)
    except ValueError as exc:
        raise ValueError(f"region {region.id!r}: {exc}") from exc
    return _render.render_text(
        base,
        region.en,
        font_path,
        fill=region.fill or "#FFFFFF",
        stroke=region.stroke,
        glow=region.glow,
        align=region.align,
        orientation=region.orientation,
        pad=region.pad_px,
        font_px=region.font_px,
        fit=region.fit,
        crisp=region.crisp,
    ).convert("RGBA")


def _rotate_exact(img: Image.Image, angle: int) -> Image.Image:
    """Lossless right-angle rotation (0/90/180/270 or -90/-180/-270)."""
    norm = angle % 360
    if norm == 0:
        return img
    return img.rotate(norm, expand=True)


def _translate_region_decoupled(original, region, provider, registry):
    """Erase the SOURCE box and render the replacement text at a DIFFERENT
    TARGET box — its own location/size/orientation. The erase is keyed by the
    source box, so moving the target re-renders for free."""
    sx, sy, sw, sh = region.box
    tx, ty, tw, th = region.target
    rot = region.rotate
    src_crop_raw = original.crop((sx, sy, sx + sw, sy + sh)).convert("RGBA")
    src_crop = _rotate_exact(src_crop_raw, rot)
    rsw, rsh = src_crop.size
    src_alpha = src_crop.getchannel("A")
    src_chroma_png, _backdrop_rgb = _prepare_erase_chroma(src_crop, region)
    plate = _clean_plate(src_crop, src_chroma_png, region, provider).resize(
        (rsw, rsh), _plate_resample_filter(region)
    )
    wipe = plate.convert("RGBA")
    if region.alpha_policy == "replace":
        wipe.putalpha(_clean_plate_alpha(src_crop, region))
    else:
        wipe.putalpha(src_alpha)
    wipe = _rotate_exact(wipe, -rot)
    plate_out = _rotate_exact(plate, -rot)

    rtw, rth = (th, tw) if rot in (90, 270) else (tw, th)
    layer = Image.new("RGBA", (rtw, rth), (0, 0, 0, 0))
    insert = _render_insert(region, layer, registry).resize((rtw, rth))
    insert = _rotate_exact(insert, -rot)
    return [
        RegionResult(
            region.id,
            "render",
            insert,
            plate_out,
            src_crop_raw,
            paste_box=region.target,
            wipe=wipe,
            wipe_box=region.box,
        )
    ]


def _variation_prompt(base_prompt: str, variation: int) -> str:
    """Keep variation 1 byte-identical to existing prompts/cache keys; tag takes >= 2."""
    if variation <= 1:
        return base_prompt
    return f"{base_prompt} [variation {variation}]"


def _expanded_crop_box(image: Image.Image, box: tuple[int, int, int, int], context_pad: int):
    """Return ``(expanded_box, inner_offset_in_expanded)`` clamped to ``image.size``."""
    x, y, w, h = box
    if context_pad <= 0:
        return (x, y, x + w, y + h), (0, 0)
    ex0 = max(0, x - context_pad)
    ey0 = max(0, y - context_pad)
    ex1 = min(image.width, x + w + context_pad)
    ey1 = min(image.height, y + h + context_pad)
    return (ex0, ey0, ex1, ey1), (x - ex0, y - ey0)


def translate_region(original, region, provider, registry, methods, *, variations: int = 1):
    if region.target is not None and tuple(region.target) != tuple(region.box):
        return _translate_region_decoupled(original, region, provider, registry)

    x, y, w, h = region.box
    rot = region.rotate
    orig_crop_raw = original.crop((x, y, x + w, y + h)).convert("RGBA")
    orig_crop = _rotate_exact(orig_crop_raw, rot)
    rw, rh = orig_crop.size
    orig_alpha = orig_crop.getchannel("A")
    chroma_png, backdrop_rgb = _prepare_erase_chroma(orig_crop, region)

    # Optional surrounding visual context for stylized nano-* logos (trimmed back to exact box)
    exp_box, (inner_dx, inner_dy) = _expanded_crop_box(original, region.box, region.context_pad)
    exp_w, exp_h = exp_box[2] - exp_box[0], exp_box[3] - exp_box[1]
    if region.context_pad > 0 and (exp_w != w or exp_h != h):
        exp_crop_raw = original.crop(exp_box).convert("RGBA")
        exp_crop = _rotate_exact(exp_crop_raw, rot)
        exp_chroma_png, _ = _prepare_erase_chroma(exp_crop, region)
    else:
        exp_crop = orig_crop
        exp_chroma_png = chroma_png
    rexp_w, rexp_h = exp_crop.size

    def _trim_expanded(img_rot: Image.Image) -> Image.Image:
        if exp_w == w and exp_h == h:
            return img_rot
        unrot = _rotate_exact(img_rot, -rot)
        trimmed = unrot.crop((inner_dx, inner_dy, inner_dx + w, inner_dy + h))
        return _rotate_exact(trimmed, rot)

    vhint = (
        " The original Japanese is written vertically (top-to-bottom, "
        "right-to-left columns); lay the English out vertically the same way, "
        "stacking letters top-to-bottom in right-to-left columns."
        if region.orientation == "vertical"
        else ""
    )

    total_takes = max(1, int(variations))
    plate_cache = None
    results = []
    for method in methods:
        if region.alpha_policy == "replace" and method != "render" and not region.backdrop:
            raise ValueError(
                f"region {region.id!r}: alpha_policy 'replace' requires render "
                "or backdrop; image-model output cannot prove replacement alpha"
            )
        if method in ("nano-oneshot", "nano-twostep"):
            if total_takes > 1:
                take_indices = list(range(1, total_takes + 1))
                if region.variation not in take_indices:
                    take_indices.append(region.variation)
            else:
                take_indices = [region.variation]
        else:
            take_indices = [1]

        for take_idx in take_indices:
            label = f"{method}#{take_idx}" if len(take_indices) > 1 else method
            if method == "nano-oneshot":
                base_prompt = (
                    f"Replace the Japanese text in this image with the English "
                    f'text "{region.en}". Keep everything else pixel-identical.{vhint} '
                    f"{region.notes}"
                )
                prompt = _variation_prompt(base_prompt, take_idx)
                result_rgb = _from_png(provider.edit(exp_chroma_png, prompt)).convert("RGB")
                result_rgb = _downsample_from_nano(result_rgb, (rexp_w, rexp_h), region)
                result_rgb = _trim_expanded(result_rgb)
                plate = None
                crop = (
                    _chroma.key_out(
                        result_rgb,
                        backdrop_rgb,
                        tol=region.backdrop_tol,
                        despill=region.backdrop_despill,
                    )
                    if backdrop_rgb is not None
                    else result_rgb.convert("RGBA")
                )
            else:
                if plate_cache is None:
                    raw_plate = _clean_plate(orig_crop, chroma_png, region, provider)
                    plate_cache = raw_plate.resize(orig_crop.size, _plate_resample_filter(region))
                plate = plate_cache
                if method == "nano-twostep":
                    base_prompt = (
                        f'Add the English text "{region.en}" onto this image '
                        f"where text was removed.{vhint} {region.notes}"
                    )
                    prompt = _variation_prompt(base_prompt, take_idx)
                    if exp_w != w or exp_h != h:
                        twostep_raw = original.crop(exp_box).convert("RGBA")
                        twostep_raw.paste(_rotate_exact(plate.convert("RGBA"), -rot), (inner_dx, inner_dy))
                        twostep_base = _rotate_exact(twostep_raw, rot)
                    else:
                        twostep_base = plate
                    plate_for_edit = (
                        _chroma.flatten_onto_plate(twostep_base, backdrop_rgb)
                        if backdrop_rgb is not None
                        else twostep_base.convert("RGB")
                    )
                    edit_png = _to_png(_upscale_for_nano(plate_for_edit, region.upscale))
                    result_rgb = _from_png(provider.edit(edit_png, prompt)).convert("RGB")
                    result_rgb = _downsample_from_nano(result_rgb, (rexp_w, rexp_h), region)
                    result_rgb = _trim_expanded(result_rgb)
                    crop = (
                        _chroma.key_out(
                            result_rgb,
                            backdrop_rgb,
                            tol=region.backdrop_tol,
                            despill=region.backdrop_despill,
                        )
                        if backdrop_rgb is not None
                        else result_rgb.convert("RGBA")
                    )
                elif method == "render":
                    try:
                        font_path = resolve_font(region.font, registry)
                    except ValueError as exc:
                        raise ValueError(f"region {region.id!r}: {exc}") from exc
                    render_base = plate.convert("RGBA")
                    if region.alpha_policy == "replace":
                        render_base.putalpha(_clean_plate_alpha(orig_crop, region))
                    drawn = _render.render_text(
                        render_base,
                        region.en,
                        font_path,
                        fill=region.fill or "#FFFFFF",
                        stroke=region.stroke,
                        glow=region.glow,
                        align=region.align,
                        orientation=region.orientation,
                        pad=region.pad_px,
                        font_px=region.font_px,
                        fit=region.fit,
                        crisp=region.crisp,
                    )
                    result_img = (
                        drawn if region.alpha_policy == "replace" else drawn.convert("RGB")
                    )
                    crop = result_img.resize((rw, rh)).convert("RGBA")
                else:
                    raise ValueError(f"unknown method {method!r}")

            if region.alpha_policy == "preserve":
                crop.putalpha(orig_alpha)
            crop_out = _rotate_exact(crop, -rot)
            plate_out = None if plate is None else _rotate_exact(plate.copy(), -rot)
            results.append(
                RegionResult(
                    region.id,
                    label,
                    crop_out,
                    plate_out,
                    orig_crop_raw,
                )
            )
    return results


def translate_image(
    original,
    sc,
    provider,
    registry,
    collect_candidates=False,
    *,
    skip_empty: bool = False,
    variations: int = 1,
):
    original = original.convert("RGBA")
    out = original.copy()
    all_results = []
    regions = _unify_vertical_sizes(sc.regions, registry)
    for region in regions:
        if skip_empty and not region.en.strip():
            continue
        methods = [region.method]
        if collect_candidates and region.candidates:
            methods = list(dict.fromkeys(region.candidates + [region.method]))
        results = translate_region(
            original, region, provider, registry, methods, variations=variations
        )
        all_results.extend(results)
        want_label = (
            f"{region.method}#{region.variation}"
            if (region.method in ("nano-oneshot", "nano-twostep") and variations > 1)
            else region.method
        )
        winner = next((r for r in results if r.method == want_label), results[0])
        if winner.wipe is not None:
            wx, wy, _ww, _wh = winner.wipe_box
            if region.alpha_policy == "replace":
                out.paste(winner.wipe, (wx, wy))
            else:
                out.paste(winner.wipe, (wx, wy), winner.wipe)
        px, py = (winner.paste_box or region.box)[:2]
        decoupled = region.target is not None and tuple(region.target) != tuple(
            region.box
        )
        if region.alpha_policy == "replace" and not decoupled:
            out.paste(winner.crop, (px, py))
        else:
            out.paste(winner.crop, (px, py), winner.crop)
    return out, all_results


def verify_region_bounds(
    original: Image.Image,
    output: Image.Image,
    sidecar,
) -> tuple[int, int]:
    """Count RGBA pixels that changed inside vs. outside ``sidecar``'s declared
    ``box`` / ``target`` rectangles.

    Returns ``(changed_inside, changed_outside)``. Raises ``ValueError`` if
    ``output.size != original.size``.
    """
    orig = original.convert("RGBA")
    out = output.convert("RGBA")
    if orig.size != out.size:
        raise ValueError(f"size mismatch: original {orig.size} != output {out.size}")

    delta = ImageChops.difference(orig, out)
    r, g, b, a = delta.split()
    changed_mask = ImageChops.lighter(ImageChops.lighter(r, g), ImageChops.lighter(b, a)).point(
        lambda v: 255 if v else 0
    )
    if changed_mask.getbbox() is None:
        return (0, 0)

    allowed = Image.new("L", orig.size, 0)
    draw = ImageDraw.Draw(allowed)
    for region in sidecar.regions:
        for rect in (region.box, region.target):
            if rect is None:
                continue
            rx, ry, rw, rh = rect
            draw.rectangle([rx, ry, rx + rw - 1, ry + rh - 1], fill=255)

    inside_mask = ImageChops.multiply(changed_mask, allowed)
    outside_mask = ImageChops.subtract(changed_mask, allowed)
    changed_inside = inside_mask.histogram()[255]
    changed_outside = outside_mask.histogram()[255]
    return (changed_inside, changed_outside)
