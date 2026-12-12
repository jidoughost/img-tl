import base64
import io
from dataclasses import replace

from PIL import Image

from imgtl.preview import (
    PreviewResult,
    crop,
    clean_plate,
    preview_region,
    nano_preview,
)
from imgtl.provider import CachingProvider
from imgtl.sidecar import Region


def test_previewresult_roundtrip():
    r = PreviewResult(
        region_id="r0", method="render", box=(1, 2, 3, 4), png_b64="AAAA", cost="free"
    )
    d = r.to_dict()
    assert d["box"] == [1, 2, 3, 4]
    assert d["cost"] == "free"
    assert PreviewResult.from_dict(d) == r


def _cached(fake_provider, tmp_path):
    return CachingProvider(fake_provider, cache_dir=tmp_path)


def test_crop_makes_no_calls_and_returns_png(canvas, fake_provider, tmp_path):
    prov = _cached(fake_provider, tmp_path)
    data = crop(canvas, (2, 2, 4, 4))
    assert Image.open(io.BytesIO(data)).size == (4, 4)
    assert prov.billed_calls == 0


def test_render_preview_billed_then_free_on_text_tweak(
    canvas, fake_provider, font_registry, tmp_path
):
    prov = _cached(fake_provider, tmp_path)
    region = Region(
        id="a", box=(2, 2, 4, 4), jp="あ", en="A", method="render", font="sans"
    )
    p1 = preview_region(canvas, region, prov, font_registry)
    assert p1.cost == "billed"  # first render: 1 erase
    assert Image.open(io.BytesIO(base64.b64decode(p1.png_b64))).size == (4, 4)
    # same box, different English -> clean plate cache hit -> free
    p2 = preview_region(canvas, replace(region, en="B"), prov, font_registry)
    assert p2.cost == "free"


def test_render_preview_box_change_is_billed(fake_provider, font_registry, tmp_path):
    from PIL import Image

    # non-uniform image so moving the box actually changes the cropped pixels
    img = Image.new("RGBA", (16, 16))
    px = img.load()
    for y in range(16):
        for x in range(16):
            px[x, y] = (x * 15, y * 15, 100, 255)
    prov = _cached(fake_provider, tmp_path)
    r1 = Region(id="a", box=(2, 2, 4, 4), jp="あ", en="A", method="render", font="sans")
    preview_region(img, r1, prov, font_registry)
    r2 = replace(
        r1, box=(6, 6, 4, 4)
    )  # moved to a region with different pixels -> new erase
    p = preview_region(img, r2, prov, font_registry)
    assert p.cost == "billed"


def test_nano_preview_billed_then_cached(canvas, fake_provider, tmp_path):
    prov = _cached(fake_provider, tmp_path)
    region = Region(id="a", box=(2, 2, 4, 4), jp="あ", en="A", method="nano-oneshot")
    assert nano_preview(canvas, region, prov).cost == "billed"
    assert nano_preview(canvas, region, prov).cost == "free"


def test_clean_plate_returns_png_and_prewarms(
    canvas, fake_provider, font_registry, tmp_path
):
    prov = _cached(fake_provider, tmp_path)
    region = Region(
        id="a", box=(2, 2, 4, 4), jp="あ", en="A", method="render", font="sans"
    )
    data = clean_plate(canvas, region, prov)
    plate = Image.open(io.BytesIO(data))
    assert plate.mode in ("RGB", "RGBA")
    assert plate.size == (4, 4)
    assert prov.billed_calls == 1
    # subsequent render reuses the warmed plate -> free
    assert preview_region(canvas, region, prov, font_registry).cost == "free"


def test_clean_plate_honors_edge_fill_without_model_call(
    canvas, fake_provider, tmp_path
):
    prov = _cached(fake_provider, tmp_path)
    region = Region(
        id="a",
        box=(2, 2, 4, 4),
        jp="あ",
        en="A",
        method="render",
        font="sans",
        erase_method="edge-fill",
    )
    data = clean_plate(canvas, region, prov)
    assert Image.open(io.BytesIO(data)).size == (4, 4)
    assert prov.billed_calls == 0


def test_orientation_toggle_is_free_after_first_render(
    canvas, fake_provider, tmp_path, font_registry
):
    from imgtl.preview import orientation_preview

    prov = _cached(fake_provider, tmp_path)
    r = Region("r0", (2, 2, 6, 10), "たて", "Hello there", method="render", font="sans")
    v = orientation_preview(
        canvas, r, prov, font_registry, "vertical"
    )  # 1st: erase billed
    h = orientation_preview(
        canvas, r, prov, font_registry, "horizontal"
    )  # same box: free
    assert v.cost == "billed"
    assert h.cost == "free"
    assert v.png_b64 != h.png_b64  # the two orientations really differ


def test_place_preview_relocate_is_free_after_first_wipe(
    canvas, fake_provider, tmp_path, font_registry
):
    from imgtl.preview import place_preview

    prov = _cached(fake_provider, tmp_path)
    r = Region("r0", (2, 2, 6, 8), "たて", "Hi", method="render", font="sans")
    a = place_preview(
        canvas, r, prov, font_registry, target=(9, 1, 6, 6)
    )  # wipe billed
    b = place_preview(
        canvas, r, prov, font_registry, target=(1, 9, 8, 5)
    )  # same source: free
    assert a.cost == "billed"
    assert b.cost == "free"
    assert a.box == (9, 1, 6, 6) and b.box == (1, 9, 8, 5)


def test_place_preview_reports_target_box(
    canvas, fake_provider, tmp_path, font_registry
):
    from imgtl.preview import place_preview

    prov = _cached(fake_provider, tmp_path)
    r = Region("r0", (2, 2, 6, 8), "たて", "Hi", method="render", font="sans")
    pv = place_preview(
        canvas, r, prov, font_registry, target=(8, 8, 6, 6), orientation="horizontal"
    )
    assert pv.box == (8, 8, 6, 6)
    assert Image.open(io.BytesIO(base64.b64decode(pv.png_b64))).size == (6, 6)
