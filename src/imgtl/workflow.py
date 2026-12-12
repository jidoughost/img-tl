"""End-to-end localization workflow helpers: string table export/import (CSV & JSON),
automatic region styling (Macross30 recipe), folder status census, and full-screen
before/after HTML visual QA sheets."""
from __future__ import annotations

import base64
import csv
import html as _html
import io
import json
from dataclasses import replace
from pathlib import Path
from PIL import Image

from . import chroma as _chroma
from .fonts import FontRegistry, resolve_font
from .inspect import fit_font_px, measure_source_ink, tighten_glyph_box
from .sidecar import Region, Sidecar, load_sidecar, save_sidecar

STRINGS_SCHEMA = "img-tl.strings/1"
CSV_COLUMNS = ("sidecar", "image", "region_id", "jp", "en", "method", "notes")


def _luma_hex(hex_color: str) -> float:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return 0.299 * r + 0.587 * g + 0.114 * b


def _box_opacity(image: Image.Image, box: tuple[int, int, int, int], threshold: int = 200) -> float:
    x, y, w, h = box
    alpha = image.convert("RGBA").getchannel("A").crop((x, y, x + w, y + h))
    data = list(alpha.getdata())
    return sum(1 for v in data if v > threshold) / max(1, len(data))


def iter_sidecars(root: Path, *, recursive: bool = False) -> list[Path]:
    root = Path(root)
    if root.is_file():
        return [root]
    pattern = "**/*.tl.json" if recursive else "*.tl.json"
    return sorted(p for p in root.glob(pattern) if p.is_file())


def export_strings(root: Path, out_path: Path, *, recursive: bool = False) -> int:
    """Export all ``(sidecar, image, region_id, jp, en, method, notes)`` rows under
    ``root`` into a single CSV or JSON translation table. Returns row count."""
    root = Path(root)
    out_path = Path(out_path)
    base = root.parent if root.is_file() else root
    rows: list[dict[str, str]] = []
    for sc_path in iter_sidecars(root, recursive=recursive):
        sc = load_sidecar(sc_path)
        rel = sc_path.relative_to(base).as_posix()
        for r in sc.regions:
            rows.append(
                {
                    "sidecar": rel,
                    "image": sc.image,
                    "region_id": r.id,
                    "jp": r.jp,
                    "en": r.en,
                    "method": r.method,
                    "notes": r.notes,
                }
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.suffix.lower() == ".json":
        payload = {"schema": STRINGS_SCHEMA, "entries": rows}
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    else:
        with out_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(CSV_COLUMNS))
            writer.writeheader()
            writer.writerows(rows)
    return len(rows)


def import_strings(
    root: Path,
    in_path: Path,
    *,
    overwrite_empty: bool = False,
) -> tuple[int, int]:
    """Merge translated ``en`` (and optional ``notes``) values from a CSV or JSON
    table back into their ``.tl.json`` sidecars under ``root``.

    Returns ``(updated_files, updated_regions)``. Empty ``en`` cells are skipped
    unless ``overwrite_empty=True``.
    """
    root = Path(root)
    in_path = Path(in_path)
    base = root.parent if root.is_file() else root

    if in_path.suffix.lower() == ".json":
        raw = json.loads(in_path.read_text(encoding="utf-8"))
        rows = raw.get("entries", raw) if isinstance(raw, dict) else raw
    else:
        with in_path.open("r", encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))

    by_sidecar: dict[str, dict[str, dict[str, str]]] = {}
    for row in rows:
        rel = (row.get("sidecar") or "").strip()
        rid = (row.get("region_id") or "").strip()
        if not rel or not rid:
            continue
        by_sidecar.setdefault(rel, {})[rid] = row

    updated_files = 0
    updated_regions = 0
    for rel, region_updates in sorted(by_sidecar.items()):
        sc_path = (base / rel).resolve()
        try:
            sc_path.relative_to(base.resolve())
        except ValueError as exc:
            raise ValueError(f"sidecar path escapes root: {rel!r}") from exc
        if not sc_path.is_file():
            raise FileNotFoundError(f"sidecar listed in {in_path.name} not found: {sc_path}")
        sc = load_sidecar(sc_path)
        changed = False
        new_regions: list[Region] = []
        for r in sc.regions:
            upd = region_updates.get(r.id)
            if upd is None:
                new_regions.append(r)
                continue
            new_en = upd.get("en", "")
            new_notes = upd.get("notes")
            patch_kw: dict = {}
            if (new_en != "" or overwrite_empty) and new_en != r.en:
                patch_kw["en"] = new_en
            if new_notes is not None and new_notes != r.notes:
                patch_kw["notes"] = new_notes
            if patch_kw:
                new_regions.append(replace(r, **patch_kw))
                changed = True
                updated_regions += 1
            else:
                new_regions.append(r)
        if changed:
            save_sidecar(Sidecar(image=sc.image, regions=new_regions), sc_path)
            updated_files += 1
    return updated_files, updated_regions


def auto_style_sidecar(
    image: Image.Image,
    sidecar: Sidecar,
    *,
    registry: FontRegistry | None = None,
    font: str | None = None,
    plate_erase: str = "solid",
    tighten_box: bool = True,
    force: bool = False,
) -> Sidecar:
    """Auto-style regions using source-ink sampling, plate detection, box
    tightening, and real-font sizing (pure Pillow, offline).

    By default styles ``render`` regions (pass ``force=True`` to also convert
    ``nano-*`` regions onto the deterministic ``render`` + ``replace`` path).
    """
    if plate_erase not in ("solid", "edge-fill"):
        raise ValueError(f"plate_erase must be 'solid' or 'edge-fill', got {plate_erase!r}")
    src = image.convert("RGBA")
    out_regions: list[Region] = []
    for r in sidecar.regions:
        if r.method != "render" and not force:
            # Smart logo prep for stylized nano-* regions:
            # auto-pick a safe chroma backdrop + alpha_policy="replace" if transparent,
            # and suggest upscale on low-resolution retro/pixel logos.
            x, y, w, h = r.box
            patch_kw: dict = {}
            if r.backdrop is None and _box_opacity(src, r.box) < 0.98:
                crop_rgba = src.crop((x, y, x + w, y + h))
                _kname, key_rgb = _chroma.pick_key_color(crop_rgba)
                patch_kw["backdrop"] = f"#{key_rgb[0]:02X}{key_rgb[1]:02X}{key_rgb[2]:02X}"
                patch_kw["alpha_policy"] = "replace"
            if r.upscale == 1:
                min_dim = min(w, h)
                if min_dim < 48:
                    patch_kw["upscale"] = 4
                elif min_dim < 120:
                    patch_kw["upscale"] = 2
            out_regions.append(replace(r, **patch_kw) if patch_kw else r)
            continue
        box = r.box
        ink_hex, plate_hex, ink_h = measure_source_ink(src, box)
        solid_plate = _box_opacity(src, box) > 0.6 or (
            plate_hex is not None and _luma_hex(ink_hex) < _luma_hex(plate_hex) - 40
        )
        new_box = tighten_glyph_box(src, box, ink_hex, pad=1) if (solid_plate and tighten_box) else box
        erase_method = plate_erase if solid_plate else "clear"
        stroke = r.stroke
        if solid_plate:
            stroke = None
        elif stroke and int(stroke.get("width", 0)) > 2:
            stroke = {"color": stroke.get("color", "#101010"), "width": 1}

        chosen_font = font or r.font
        font_px = r.font_px
        if r.en.strip():
            font_path = resolve_font(chosen_font, registry)
            sw = int(stroke["width"]) if stroke else 0
            _x, _y, bw, bh = new_box
            fitted_text = fit_font_px(
                font_path, r.en, bw, bh, stroke_width=sw, pad=max(1, r.pad_px)
            )
            fitted_cap = fit_font_px(font_path, "H", bw, ink_h + 4, stroke_width=0, pad=0)
            if fitted_text > 0 and fitted_cap > 0:
                font_px = min(fitted_text, fitted_cap)
            elif fitted_text > 0:
                font_px = fitted_text

        out_regions.append(
            replace(
                r,
                box=new_box,
                method="render",
                alpha_policy="replace",
                erase_method=erase_method,
                fill=ink_hex if (force or not r.fill) else r.fill,
                stroke=stroke,
                font=chosen_font,
                align=r.align or "center",
                font_px=font_px,
            )
        )
    return Sidecar(image=sidecar.image, regions=out_regions)


def collect_status(
    root: Path,
    *,
    recursive: bool = False,
    output_dir: Path | None = None,
) -> dict:
    """Summarize sidecar translation and render progress under ``root``."""
    root = Path(root)
    base = root.parent if root.is_file() else root
    sidecars = iter_sidecars(root, recursive=recursive)
    total_regions = 0
    translated_regions = 0
    rendered_files = 0
    by_method: dict[str, int] = {}

    for sc_path in sidecars:
        sc = load_sidecar(sc_path)
        for r in sc.regions:
            total_regions += 1
            if r.en.strip():
                translated_regions += 1
            by_method[r.method] = by_method.get(r.method, 0) + 1
        stem = sc_path.name[: -len(".tl.json")]
        if output_dir is not None:
            rel_parent = sc_path.parent.relative_to(base)
            out_png = Path(output_dir) / rel_parent / f"{stem}.png"
        else:
            out_png = sc_path.with_name(f"{stem}.en.png")
        if out_png.is_file():
            rendered_files += 1

    return {
        "sidecars": len(sidecars),
        "rendered_files": rendered_files,
        "total_regions": total_regions,
        "translated_regions": translated_regions,
        "untranslated_regions": total_regions - translated_regions,
        "by_method": dict(sorted(by_method.items())),
    }


def _img_data_uri(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.convert("RGBA").save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def build_folder_review_html(
    root: Path,
    *,
    recursive: bool = False,
    output_dir: Path | None = None,
) -> str:
    """Build a self-contained HTML QA sheet comparing full Original vs. Translated
    screens side-by-side alongside region translation status for every sidecar."""
    root = Path(root)
    base = root.parent if root.is_file() else root
    sidecars = iter_sidecars(root, recursive=recursive)
    summary = collect_status(root, recursive=recursive, output_dir=output_dir)

    sections: list[str] = []
    for sc_path in sidecars:
        sc = load_sidecar(sc_path)
        stem = sc_path.name[: -len(".tl.json")]
        src_png = sc_path.with_name(f"{stem}.png")
        if output_dir is not None:
            rel_parent = sc_path.parent.relative_to(base)
            out_png = Path(output_dir) / rel_parent / f"{stem}.png"
        else:
            out_png = sc_path.with_name(f"{stem}.en.png")

        rel_label = sc_path.relative_to(base).as_posix()
        orig_img = Image.open(src_png).convert("RGBA") if src_png.is_file() else None
        out_img = Image.open(out_png).convert("RGBA") if out_png.is_file() else None

        orig_html = (
            f'<img class="full" src="{_img_data_uri(orig_img)}">'
            if orig_img is not None
            else '<div class="missing">missing source PNG</div>'
        )
        out_html = (
            f'<img class="full" src="{_img_data_uri(out_img)}">'
            if out_img is not None
            else '<div class="missing">not rendered yet</div>'
        )

        rows_html: list[str] = []
        for r in sc.regions:
            badge = (
                '<span class="ok">TRANSLATED</span>'
                if r.en.strip()
                else '<span class="warn">UNTRANSLATED</span>'
            )
            crop_orig = ""
            crop_out = ""
            if orig_img is not None:
                x, y, w, h = r.box
                crop_orig = f'<img class="crop" src="{_img_data_uri(orig_img.crop((x, y, x + w, y + h)))}">'
            if out_img is not None:
                px, py, pw, ph = r.target or r.box
                crop_out = f'<img class="crop" src="{_img_data_uri(out_img.crop((px, py, px + pw, py + ph)))}">'
            rows_html.append(
                "<tr>"
                f"<td><code>{_html.escape(r.id)}</code></td>"
                f"<td>{badge}</td>"
                f"<td><code>{_html.escape(r.method)}</code> / <code>{_html.escape(r.erase_method)}</code></td>"
                f"<td>{_html.escape(r.jp)}</td>"
                f"<td>{_html.escape(r.en)}</td>"
                f"<td>{crop_orig}</td>"
                f"<td>{crop_out}</td>"
                "</tr>"
            )

        sections.append(
            f'<section class="card"><h2>{_html.escape(rel_label)}</h2>'
            f'<div class="screens"><div><div class="lbl">Original</div>{orig_html}</div>'
            f'<div><div class="lbl">Translated</div>{out_html}</div></div>'
            "<table><thead><tr><th>ID</th><th>Status</th><th>Method</th>"
            "<th>Source</th><th>Target</th><th>Orig Crop</th><th>Out Crop</th></tr></thead>"
            f"<tbody>{''.join(rows_html)}</tbody></table></section>"
        )

    return (
        "<!doctype html>\n<html><head><meta charset='utf-8'><title>img-tl review sheet</title>"
        "<style>"
        "body{font:14px/1.4 system-ui,sans-serif;background:#181a1f;color:#e6e8ec;margin:20px}"
        ".meta{color:#9aa4b2;margin-bottom:18px}"
        ".card{background:#22262e;border:1px solid #323846;border-radius:8px;padding:16px;margin-bottom:20px}"
        ".screens{display:flex;gap:16px;flex-wrap:wrap;margin-bottom:12px}"
        ".lbl{font-size:12px;color:#8ab4f8;margin-bottom:4px}"
        "img.full{max-width:480px;height:auto;image-rendering:pixelated;border:1px solid #444;background:#333}"
        "img.crop{max-width:200px;height:auto;image-rendering:pixelated;border:1px solid #444;background:#333}"
        "table{width:100%;border-collapse:collapse;font-size:13px}"
        "th,td{border:1px solid #323846;padding:6px 8px;text-align:left;vertical-align:middle}"
        "th{background:#2a2f3a}"
        ".ok{background:#1b4332;color:#95d5b2;padding:2px 6px;border-radius:4px;font-size:11px}"
        ".warn{background:#5c3d00;color:#ffd166;padding:2px 6px;border-radius:4px;font-size:11px}"
        ".missing{color:#f28482;font-style:italic}"
        "</style></head><body>"
        "<h1>img-tl Visual Review Sheet</h1>"
        f"<div class='meta'>Sidecars: <b>{summary['sidecars']}</b> | "
        f"Rendered: <b>{summary['rendered_files']}</b> | "
        f"Regions: <b>{summary['translated_regions']}/{summary['total_regions']}</b> translated</div>"
        + "".join(sections)
        + "</body></html>"
    )
