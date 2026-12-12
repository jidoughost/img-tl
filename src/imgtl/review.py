"""Static before/after contact sheet for picking the winning candidate per
region. No server; PNGs embedded as base64 data URIs."""
import base64
import io
import html as _html
from collections import defaultdict


def _data_uri(img):
    buf = io.BytesIO()
    img.convert("RGBA").save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _cell(label, img):
    return f'<td><div class="lbl">{_html.escape(label)}</div><img src="{_data_uri(img)}"></td>'


def build_review_html(results, regions_by_id):
    by_region = defaultdict(list)
    for r in results:
        by_region[r.region_id].append(r)

    rows = []
    for rid, items in by_region.items():
        region = regions_by_id.get(rid)
        jp = _html.escape(region.jp if region else "")
        en = _html.escape(region.en if region else "")
        cells = [_cell("original", items[0].original_crop)]
        plate = next((it.clean_plate for it in items if it.clean_plate is not None), None)
        if plate is not None:
            cells.append(_cell("clean plate", plate))
        for it in items:
            cells.append(_cell(it.method, it.crop))
        rows.append(
            f'<tr><th>{_html.escape(rid)}<br><small>jp: {jp}<br>en: {en}</small></th>'
            + "".join(cells) + "</tr>")

    return (
        "<!doctype html>\n<html><head><meta charset='utf-8'>"
        "<style>body{font:14px sans-serif;background:#222;color:#eee}"
        "img{image-rendering:pixelated;background:#444;border:1px solid #555;max-width:240px}"
        "td{padding:6px;text-align:center;vertical-align:top}"
        ".lbl{font-size:11px;color:#9cf;margin-bottom:2px}"
        "th{text-align:left;padding:6px;vertical-align:top}</style></head>"
        "<body><h1>imgtl review</h1><table>" + "".join(rows) + "</table></body></html>")
