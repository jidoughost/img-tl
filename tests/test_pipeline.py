import io

import pytest
from PIL import Image
from imgtl.provider import ImageProvider
from imgtl.sidecar import Sidecar, Region
from imgtl.pipeline import translate_region, translate_image


def test_translate_region_one_result_per_method(canvas, fake_provider):
    r = Region(id="a", box=(2, 2, 4, 4), jp="あ", en="A", method="nano-oneshot")
    results = translate_region(
        canvas,
        r,
        fake_provider,
        registry=None,
        methods=["nano-oneshot", "nano-twostep"],
    )
    assert {x.method for x in results} == {"nano-oneshot", "nano-twostep"}
    for x in results:
        assert x.crop.size == (4, 4)


def test_translate_image_preserves_size_and_outside_pixels(canvas, fake_provider):
    sc = Sidecar(
        image="x.png",
        regions=[
            Region(id="a", box=(2, 2, 4, 4), jp="あ", en="A", method="nano-oneshot")
        ],
    )
    out, results = translate_image(canvas, sc, fake_provider, registry=None)
    assert out.size == canvas.size
    # every pixel outside the box is unchanged
    for y in range(16):
        for x in range(16):
            inside = 2 <= x < 6 and 2 <= y < 6
            if not inside:
                assert out.getpixel((x, y)) == canvas.getpixel((x, y))
    # inside the box, something changed
    assert any(
        out.getpixel((x, y)) != canvas.getpixel((x, y))
        for y in range(2, 6)
        for x in range(2, 6)
    )


def test_collect_candidates_returns_extra_methods(canvas, fake_provider):
    r = Region(
        id="a",
        box=(2, 2, 4, 4),
        jp="あ",
        en="A",
        method="nano-oneshot",
        candidates=["nano-oneshot", "nano-twostep"],
    )
    sc = Sidecar(image="x.png", regions=[r])
    out, results = translate_image(
        canvas, sc, fake_provider, registry=None, collect_candidates=True
    )
    methods = {x.method for x in results if x.region_id == "a"}
    assert methods == {"nano-oneshot", "nano-twostep"}


def test_translate_region_render_method(canvas, fake_provider, font_registry):
    r = Region(id="a", box=(2, 2, 4, 4), jp="あ", en="A", method="render", font="sans")
    results = translate_region(
        canvas, r, fake_provider, registry=font_registry, methods=["render"]
    )
    assert len(results) == 1
    assert results[0].method == "render"
    assert results[0].crop.size == (4, 4)


def test_translate_image_render_preserves_size_and_outside_pixels(
    canvas, fake_provider, font_registry
):
    sc = Sidecar(
        image="x.png",
        regions=[
            Region(
                id="a", box=(2, 2, 4, 4), jp="あ", en="A", method="render", font="sans"
            )
        ],
    )
    out, results = translate_image(canvas, sc, fake_provider, registry=font_registry)
    assert out.size == canvas.size
    for y in range(16):
        for x in range(16):
            inside = 2 <= x < 6 and 2 <= y < 6
            if not inside:
                assert out.getpixel((x, y)) == canvas.getpixel((x, y))
    assert any(
        out.getpixel((x, y)) != canvas.getpixel((x, y))
        for y in range(2, 6)
        for x in range(2, 6)
    )


def _canvas_with_hole():
    # 16x16 opaque blue; the 4x4 region box is (2,2,4,4) i.e. x,y in [2,6).
    # Punch a fully-transparent 2x2 hole INSIDE the box at absolute (3,3)-(4,4),
    # which is box-local (1,1)-(2,2).
    img = Image.new("RGBA", (16, 16), (0, 0, 255, 255))
    for y in range(3, 5):
        for x in range(3, 5):
            img.putpixel((x, y), (0, 0, 255, 0))
    return img


@pytest.mark.parametrize("method", ["render", "nano-twostep"])
def test_translate_region_preserves_in_box_transparency(
    fake_provider, font_registry, method
):
    img = _canvas_with_hole()
    kwargs = dict(id="a", box=(2, 2, 4, 4), jp="あ", en="A", method=method)
    if method == "render":
        kwargs["font"] = "sans"
    r = Region(**kwargs)
    results = translate_region(
        img, r, fake_provider, registry=font_registry, methods=[method]
    )
    crop = results[0].crop
    assert crop.size == (4, 4)
    # hole pixels (box-local (1,1)-(2,2)) stay transparent
    for ly in (1, 2):
        for lx in (1, 2):
            assert crop.getpixel((lx, ly))[3] == 0, (
                f"expected transparent at local ({lx},{ly})"
            )
    # a pixel that was opaque in the original stays opaque
    assert crop.getpixel((0, 0))[3] == 255


class CountingProvider(ImageProvider):
    """Same deterministic behavior as FakeProvider (erase -> solid gray,
    edit -> solid red, both size-preserving) but tracks call counts so tests
    can assert the clean plate is shared across render/nano-twostep."""

    def __init__(self):
        self.erase_calls = 0
        self.edit_calls = 0
        self.erase_hints = []

    def cache_tag(self):
        return "counting-v1"

    def _png(self, size, color):
        buf = io.BytesIO()
        Image.new("RGB", size, color).save(buf, "PNG")
        return buf.getvalue()

    def _size(self, png):
        return Image.open(io.BytesIO(png)).size

    def erase(self, png, hint):
        self.erase_calls += 1
        self.erase_hints.append(hint)
        return self._png(self._size(png), (128, 128, 128))

    def edit(self, png, prompt):
        self.edit_calls += 1
        return self._png(self._size(png), (255, 0, 0))


def test_translate_region_shares_clean_plate_across_methods(canvas, font_registry):
    provider = CountingProvider()
    r = Region(
        id="a",
        box=(2, 2, 4, 4),
        jp="あ",
        en="A",
        method="render",
        font="sans",
        candidates=["render", "nano-oneshot", "nano-twostep"],
    )
    results = translate_region(
        canvas,
        r,
        provider,
        registry=font_registry,
        methods=["render", "nano-oneshot", "nano-twostep"],
    )
    assert len(results) == 3
    # render + nano-twostep share a single erase call; nano-oneshot skips
    # erase entirely; nano-oneshot + nano-twostep each make one edit call.
    assert provider.erase_calls == 1
    assert provider.edit_calls == 2


def test_erase_prompt_never_receives_redraw_notes(canvas, font_registry):
    provider = CountingProvider()
    r = Region(
        id="a",
        box=(2, 2, 4, 4),
        jp="Japanese source",
        en="English",
        method="render",
        font="sans",
        erase_notes="empty panel",
        notes="draw the English in orange",
    )
    translate_region(canvas, r, provider, registry=font_registry, methods=["render"])
    assert provider.erase_hints == ["empty panel"]


def test_edge_fill_is_local_deterministic_and_preserves_perimeter(font_registry):
    provider = CountingProvider()
    img = Image.new("RGBA", (12, 10), (0, 0, 0, 255))
    px = img.load()
    for y in range(10):
        for x in range(12):
            px[x, y] = (30 + x * 3, 60 + y * 4, 90 + x + y, 255)
    for y in range(3, 7):
        for x in range(3, 9):
            px[x, y] = (0, 0, 0, 255)
    perimeter = {
        (x, y): img.getpixel((x, y))[:3]
        for y in range(10)
        for x in range(12)
        if x in (0, 11) or y in (0, 9)
    }
    r = Region(
        id="a",
        box=(0, 0, 12, 10),
        jp="text",
        en="A",
        method="render",
        font="sans",
        erase_method="edge-fill",
    )
    result = translate_region(img, r, provider, font_registry, ["render"])[0]
    assert provider.erase_calls == 0
    assert result.clean_plate is not None
    for xy, expected in perimeter.items():
        assert result.clean_plate.getpixel(xy) == expected
    assert result.clean_plate.getpixel((5, 5)) != (0, 0, 0)


def test_replace_alpha_clears_japanese_mask_and_draws_fresh_english_alpha(
    font_registry,
):
    provider = CountingProvider()
    img = Image.new("RGBA", (64, 32), (20, 40, 60, 0))
    # Put an old Japanese-shaped opaque block at the far right of the authored
    # box. Its zero-alpha perimeter lets edge-fill recover a clear sprite plate.
    for y in range(10, 20):
        for x in range(42, 50):
            img.putpixel((x, y), (240, 240, 240, 255))
    original = img.copy()
    region = Region(
        id="sprite-text",
        box=(8, 6, 44, 20),
        jp="字",
        en="A",
        method="render",
        font="sans",
        font_px=16,
        fill="#FFFFFF",
        erase_method="edge-fill",
        alpha_policy="replace",
    )
    out, _results = translate_image(
        img,
        Sidecar(image="sprite.png", regions=[region]),
        provider,
        font_registry,
    )

    # Every pixel outside the approved box is byte-identical.
    for y in range(img.height):
        for x in range(img.width):
            inside = 8 <= x < 52 and 6 <= y < 26
            if not inside:
                assert out.getpixel((x, y)) == original.getpixel((x, y))

    # New English coverage exists where the original alpha was zero: it was
    # freshly rasterized, not clipped to the Japanese alpha silhouette.
    assert any(
        original.getpixel((x, y))[3] == 0 and out.getpixel((x, y))[3] > 0
        for y in range(6, 26)
        for x in range(8, 38)
    )
    # The old glyph block was cleared because the replacement did not reach it.
    assert out.getpixel((46, 15))[3] == 0
    assert provider.erase_calls == 0


def test_replace_alpha_rejects_unverifiable_model_output(canvas):
    region = Region(
        id="sprite-text",
        box=(2, 2, 8, 8),
        jp="字",
        en="A",
        method="nano-oneshot",
        alpha_policy="replace",
    )
    with pytest.raises(ValueError, match="requires render"):
        translate_region(canvas, region, CountingProvider(), None, ["nano-oneshot"])


def test_replace_alpha_normalizes_arbitrary_nano_erase_size(font_registry):
    class LargeEraseProvider(CountingProvider):
        def erase(self, png, hint):
            self.erase_calls += 1
            self.erase_hints.append(hint)
            return self._png((128, 96), (128, 128, 128))

    image = Image.new("RGBA", (64, 32), (20, 40, 60, 0))
    region = Region(
        id="sprite-text",
        box=(8, 6, 44, 20),
        jp="字",
        en="A",
        method="render",
        font="sans",
        font_px=16,
        erase_method="nano",
        alpha_policy="replace",
    )
    provider = LargeEraseProvider()

    result = translate_region(image, region, provider, font_registry, ["render"])[0]

    assert result.crop.size == (44, 20)
    assert result.clean_plate.size == (44, 20)
    assert provider.erase_calls == 1


def test_translate_image_multi_region_composite(fake_provider):
    img = Image.new("RGBA", (20, 20), (0, 255, 0, 255))
    regions = [
        Region(id="a", box=(1, 1, 4, 4), jp="あ", en="A", method="nano-oneshot"),
        Region(id="b", box=(10, 10, 4, 4), jp="い", en="B", method="nano-oneshot"),
    ]
    sc = Sidecar(image="x.png", regions=regions)
    out, results = translate_image(img, sc, fake_provider, registry=None)
    assert out.size == img.size

    def in_box(x, y, box):
        bx, by, bw, bh = box
        return bx <= x < bx + bw and by <= y < by + bh

    assert any(
        out.getpixel((x, y)) != img.getpixel((x, y))
        for y in range(20)
        for x in range(20)
        if in_box(x, y, regions[0].box)
    )
    assert any(
        out.getpixel((x, y)) != img.getpixel((x, y))
        for y in range(20)
        for x in range(20)
        if in_box(x, y, regions[1].box)
    )
    for y in range(20):
        for x in range(20):
            if not in_box(x, y, regions[0].box) and not in_box(x, y, regions[1].box):
                assert out.getpixel((x, y)) == img.getpixel((x, y))


def test_decoupled_target_wipes_source_and_inserts_elsewhere(
    fake_provider, font_registry
):
    from imgtl.pipeline import translate_image
    from imgtl.sidecar import Region, Sidecar

    # source at top-left, target far away bottom-right
    img = Image.new("RGBA", (80, 80), (0, 0, 200, 255))
    r = Region(
        "r0",
        (4, 4, 20, 12),
        "たて",
        "Hi",
        method="render",
        font="sans",
        target=(50, 60, 24, 14),
    )
    out, results = translate_image(
        img, Sidecar("x.png", [r]), fake_provider, font_registry
    )
    res = results[0]
    assert res.paste_box == (50, 60, 24, 14)  # inserted at target
    assert res.wipe_box == (4, 4, 20, 12)  # wiped the source
    assert res.wipe is not None
    # source area no longer the original blue (it was wiped to the fake gray plate)
    assert out.convert("RGB").getpixel((10, 8)) != (0, 0, 200)


def test_decoupled_target_none_is_unchanged_behavior(fake_provider, font_registry):
    from imgtl.pipeline import translate_region
    from imgtl.sidecar import Region

    img = Image.new("RGBA", (40, 40), (0, 0, 200, 255))
    r = Region("r0", (4, 4, 16, 10), "x", "Hi", method="render", font="sans")
    res = translate_region(img, r, fake_provider, font_registry, ["render"])[0]
    assert res.wipe is None and res.paste_box in (None, (4, 4, 16, 10))


def test_clear_erase_leaves_nothing_behind():
    """Sprite glyphs carry a glow that reaches the region's own edge, so
    interpolating that edge inward smears the glow back over the plate."""
    from PIL import Image

    from imgtl.pipeline import _clean_plate, _clean_plate_alpha
    from imgtl.sidecar import Region

    crop = Image.new("RGBA", (24, 12), (255, 255, 255, 90))
    region = Region(id="r", box=(0, 0, 24, 12), jp="あ", en="A",
                    erase_method="clear", alpha_policy="replace")
    plate = _clean_plate(crop, None, region, provider=None)
    assert plate.size == crop.size
    assert plate.getextrema()[3] == (0, 0)
    assert _clean_plate_alpha(crop, region).getextrema() == (0, 0)

    # edge-fill on the same crop keeps the haze, which is what it left behind
    smeared = Region(id="r", box=(0, 0, 24, 12), jp="あ", en="A",
                     erase_method="edge-fill", alpha_policy="replace")
    assert _clean_plate_alpha(crop, smeared).getextrema()[1] > 0


def test_glow_blooms_outward_without_moving_the_glyphs():
    """A stroke is a hard ring at one distance; emissive sprite text fades
    outward over several pixels."""
    from PIL import Image

    from imgtl.render import render_text

    path = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
    plate = Image.new("RGBA", (120, 40), (0, 0, 0, 0))
    plain = render_text(plate, "AB", path, fill="#FFFFFF")
    lit = render_text(plate, "AB", path, fill="#FFFFFF",
                      glow={"color": "#FFFFFF", "radius": 4, "strength": 0.9})
    plain_alpha, lit_alpha = plain.getchannel("A"), lit.getchannel("A")
    assert sum(lit_alpha.getdata()) > sum(plain_alpha.getdata())
    # soft, not a ring: pixels that were empty are now partially lit
    soft = sum(1 for p, l in zip(plain_alpha.getdata(), lit_alpha.getdata())
               if p == 0 and 0 < l < 255)
    assert soft > 50
    # and the glyph cores stay fully opaque
    assert lit_alpha.getextrema()[1] == 255
    # radius 0 is a no-op rather than an error
    assert render_text(plate, "AB", path, fill="#FFFFFF",
                       glow={"radius": 0}).tobytes() == plain.tobytes()


def test_upscale_4x_sends_4x_input_and_returns_exact_1x_output(tmp_path):
    from imgtl.provider import CachingProvider

    class RecordingProvider(ImageProvider):
        def __init__(self):
            self.edit_sizes = []
            self.erase_sizes = []

        def cache_tag(self):
            return "rec-v1"

        def _png(self, img):
            buf = io.BytesIO()
            img.save(buf, "PNG")
            return buf.getvalue()

        def erase(self, png, hint):
            im = Image.open(io.BytesIO(png)).convert("RGB")
            self.erase_sizes.append(im.size)
            return self._png(Image.new("RGB", im.size, (100, 100, 100)))

        def edit(self, png, prompt):
            im = Image.open(io.BytesIO(png)).convert("RGB")
            self.edit_sizes.append(im.size)
            # Paint left half red, right half blue so BOX vs NEAREST is distinguishable
            out = Image.new("RGB", im.size, (200, 0, 0))
            for y in range(im.height):
                for x in range(im.width // 2, im.width):
                    out.putpixel((x, y), (0, 0, 200))
            return self._png(out)

    img = Image.new("RGBA", (32, 24), (20, 40, 60, 255))
    inner = RecordingProvider()
    cached = CachingProvider(inner, tmp_path / "cache")

    # 1) nano-oneshot with upscale=4 -> 4x input (32, 24), 1x output (8, 6)
    r4 = Region(id="a", box=(4, 4, 8, 6), jp="あ", en="A", method="nano-oneshot", upscale=4)
    res4 = translate_region(img, r4, cached, None, ["nano-oneshot"])[0]
    assert inner.edit_sizes[-1] == (32, 24)
    assert res4.crop.size == (8, 6)
    assert cached.billed_calls == 1

    # 2) upscale=1 must NOT collide with the upscale=4 cache entry
    r1 = Region(id="a", box=(4, 4, 8, 6), jp="あ", en="A", method="nano-oneshot", upscale=1)
    res1 = translate_region(img, r1, cached, None, ["nano-oneshot"])[0]
    assert inner.edit_sizes[-1] == (8, 6)
    assert res1.crop.size == (8, 6)
    assert cached.billed_calls == 2

    # 3) nano-twostep with upscale=4 and crisp=True -> both erase and edit get 4x, output is 1x
    r_two = Region(
        id="b", box=(4, 4, 8, 6), jp="い", en="B",
        method="nano-twostep", upscale=4, crisp=True,
    )
    res_two = translate_region(img, r_two, cached, None, ["nano-twostep"])[0]
    assert inner.erase_sizes[-1] == (32, 24)
    assert inner.edit_sizes[-1] == (32, 24)
    assert res_two.crop.size == (8, 6)
    assert res_two.clean_plate.size == (8, 6)


def test_backdrop_chroma_key_allows_replace_alpha_on_nano():
    class BackdropProvider(ImageProvider):
        def __init__(self):
            self.seen_inputs = []

        def erase(self, png, hint):
            raise AssertionError("oneshot should not call erase")

        def edit(self, png, prompt):
            im = Image.open(io.BytesIO(png)).convert("RGB")
            self.seen_inputs.append(im)
            # Return green backdrop with slight compression noise + a white glyph block at center
            out = Image.new("RGB", im.size, (0, 250, 5))  # within tol=28 of #00FF00
            for y in range(im.height // 4, 3 * im.height // 4):
                for x in range(im.width // 4, 3 * im.width // 4):
                    out.putpixel((x, y), (255, 255, 255))
            buf = io.BytesIO()
            out.save(buf, "PNG")
            return buf.getvalue()

    # Transparent sprite with an old Japanese pixel at top-left (0, 0) of box
    img = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
    img.putpixel((2, 2), (240, 200, 100, 255))

    provider = BackdropProvider()
    r = Region(
        id="sprite",
        box=(2, 2, 8, 8),
        jp="字",
        en="A",
        method="nano-oneshot",
        alpha_policy="replace",
        backdrop="#00FF00",
        backdrop_tol=28,
        upscale=2,
        crisp=True,
    )
    out, results = translate_image(img, Sidecar("s.png", [r]), provider, None)

    # Provider received transparent pixels flattened onto #00FF00 at 2x resolution
    seen = provider.seen_inputs[0]
    assert seen.size == (16, 16)
    assert seen.getpixel((15, 15)) == (0, 255, 0)

    # Output crop has clean 1-bit sprite alpha: (0,0,0,0) on backdrop, (255,255,255,255) on glyph
    crop = results[0].crop
    assert crop.size == (8, 8)
    assert crop.getpixel((0, 0)) == (0, 0, 0, 0)
    assert crop.getpixel((4, 4)) == (255, 255, 255, 255)
    assert all(a in (0, 255) for a in crop.getchannel("A").getdata())

    # Old opaque Japanese pixel at (2, 2) was cleared by alpha_policy="replace"
    assert out.getpixel((2, 2)) == (0, 0, 0, 0)
    assert out.getpixel((6, 6)) == (255, 255, 255, 255)


def test_solid_erase_rejects_perimeter_dark_stroke_streaks(font_registry):
    provider = CountingProvider()
    bg = (40, 80, 120)
    img = Image.new("RGBA", (16, 12), bg + (255,))
    # Put dark Japanese stroke pixels touching part of the top & left perimeter
    for x in range(3, 6):
        img.putpixel((x, 0), (10, 10, 10, 255))
    for y in range(2, 5):
        img.putpixel((0, y), (10, 10, 10, 255))
    # Plus interior dark text
    for y in range(3, 9):
        for x in range(4, 12):
            img.putpixel((x, y), (10, 10, 10, 255))

    r_solid = Region(
        id="s", box=(0, 0, 16, 12), jp="漢", en="A",
        method="render", font="sans", erase_method="solid",
    )
    res_solid = translate_region(img, r_solid, provider, font_registry, ["render"])[0]
    assert provider.erase_calls == 0
    assert res_solid.clean_plate.size == (16, 12)
    # Every single pixel on the clean plate is the exact median background color (no streaks!)
    assert set(res_solid.clean_plate.getdata()) == {bg}

    # Contrast with edge-fill on the same crop, which streaks dark pixels into the interior
    r_edge = Region(
        id="e", box=(0, 0, 16, 12), jp="漢", en="A",
        method="render", font="sans", erase_method="edge-fill",
    )
    res_edge = translate_region(img, r_edge, provider, font_registry, ["render"])[0]
    assert res_edge.clean_plate.getpixel((4, 1)) != bg


def test_render_fit_shrink_and_pad_px_via_pipeline(font_registry):
    img = Image.new("RGBA", (32, 32), (0, 0, 0, 0))
    r = Region(
        id="tight",
        box=(4, 4, 16, 16),
        jp="始",
        en="GO",
        method="render",
        font="sans",
        erase_method="clear",
        alpha_policy="replace",
        align="center",
        font_px=20,
        pad_px=2,
        fit="shrink",
    )
    res = translate_region(img, r, CountingProvider(), font_registry, ["render"])[0]
    bbox = res.crop.getchannel("A").getbbox()
    assert bbox is not None
    left, top, right, bottom = bbox
    assert left >= 2 and top >= 2 and right <= 14 and bottom <= 14


def test_solid_erase_color_override_and_crisp_render_via_pipeline(font_registry):
    provider = CountingProvider()
    # Striped background whose perimeter median is NOT #222222
    img = Image.new("RGBA", (40, 16), (200, 200, 200, 255))
    for y in range(0, 16, 2):
        for x in range(40):
            img.putpixel((x, y), (100, 150, 200, 255))

    r = Region(
        id="pill",
        box=(0, 0, 40, 16),
        jp="体力",
        en="HP",
        method="render",
        font="sans",
        fill="#FFFFFF",
        align="center",
        font_px=10,
        erase_method="solid",
        erase_color="#222222",
        crisp=True,
    )
    res = translate_region(img, r, provider, font_registry, ["render"])[0]
    assert provider.erase_calls == 0
    # Clean plate is 100% exact erase_color #222222 = (34, 34, 34)
    assert set(res.clean_plate.getdata()) == {(34, 34, 34)}
    # Crisp render produces strictly 2 exact RGBA colors: #222222 and #FFFFFF
    assert set(res.crop.getdata()) == {(34, 34, 34, 255), (255, 255, 255, 255)}


def test_backdrop_despill_via_pipeline():
    class FringeProvider(ImageProvider):
        def erase(self, png, hint):
            raise AssertionError("oneshot should not call erase")

        def edit(self, png, prompt):
            im = Image.open(io.BytesIO(png)).convert("RGB")
            out = Image.new("RGB", im.size, (0, 255, 0))
            # 3x3 glyph: dark outline with green AA fringe around interior green core
            for y in range(2, 5):
                for x in range(2, 5):
                    out.putpixel((x, y), (10, 90, 12))
            out.putpixel((3, 3), (0, 180, 0))
            buf = io.BytesIO()
            out.save(buf, "PNG")
            return buf.getvalue()

    img = Image.new("RGBA", (8, 8), (0, 0, 0, 0))
    r_despill = Region(
        id="s",
        box=(0, 0, 8, 8),
        jp="字",
        en="A",
        method="nano-oneshot",
        alpha_policy="replace",
        backdrop="#00FF00",
        backdrop_tol=28,
        backdrop_despill=True,
    )
    res = translate_region(img, r_despill, FringeProvider(), None, ["nano-oneshot"])[0]
    assert res.crop.getpixel((0, 0)) == (0, 0, 0, 0)
    assert res.crop.getpixel((2, 2)) == (10, 12, 12, 255)
    assert res.crop.getpixel((3, 3)) == (0, 180, 0, 255)

    r_no_despill = Region(
        id="s",
        box=(0, 0, 8, 8),
        jp="字",
        en="A",
        method="nano-oneshot",
        alpha_policy="replace",
        backdrop="#00FF00",
        backdrop_tol=28,
        backdrop_despill=False,
    )
    res_raw = translate_region(img, r_no_despill, FringeProvider(), None, ["nano-oneshot"])[0]
    assert res_raw.crop.getpixel((2, 2)) == (10, 90, 12, 255)
