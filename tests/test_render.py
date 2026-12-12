import pytest
from PIL import Image, ImageFont
from imgtl.render import render_text


def _a_font_path():
    for name in ("DejaVuSans.ttf", "Arial.ttf", "LiberationSans-Regular.ttf"):
        try:
            f = ImageFont.truetype(name, 12)
            return f.path
        except OSError:
            continue
    return None


FONT = _a_font_path()
pytestmark = pytest.mark.skipif(FONT is None, reason="no TrueType font available")


def test_output_matches_plate_size_and_mode():
    plate = Image.new("RGBA", (120, 40), (10, 20, 30, 255))
    out = render_text(plate, "HELLO", FONT, fill="#FFFFFF")
    assert out.mode == "RGBA"
    assert out.size == plate.size


def test_text_draws_pixels():
    plate = Image.new("RGBA", (120, 40), (0, 0, 0, 255))
    out = render_text(plate, "HELLO", FONT, fill="#FFFFFF")
    whites = sum(1 for p in out.convert("RGB").getdata() if p == (255, 255, 255))
    assert whites > 0  # something was drawn


def test_long_text_fits_within_bounds():
    plate = Image.new("RGBA", (60, 20), (0, 0, 0, 255))
    out = render_text(plate, "A VERY LONG STRING THAT MUST SHRINK", FONT, fill="#FFFFFF")
    assert out.size == (60, 20)  # never overflows the plate canvas


def test_horizontal_font_px_forces_requested_glyph_size():
    plate = Image.new("RGBA", (120, 40), (0, 0, 0, 0))
    small = render_text(plate, "A", FONT, fill="#FFFFFF", font_px=8)
    large = render_text(plate, "A", FONT, fill="#FFFFFF", font_px=24)
    assert small.getchannel("A").getbbox() is not None
    assert large.getchannel("A").getbbox() is not None
    assert large.getchannel("A").getbbox()[3] - large.getchannel("A").getbbox()[1] > (
        small.getchannel("A").getbbox()[3] - small.getchannel("A").getbbox()[1]
    )


def test_vertical_output_matches_plate_size():
    plate = Image.new("RGBA", (100, 200), (10, 20, 30, 255))
    out = render_text(plate, "Uncle is Yuusaku", FONT, fill="#FFFFFF",
                      orientation="vertical")
    assert out.mode == "RGBA"
    assert out.size == plate.size  # exact box, never overflows


def test_vertical_draws_pixels_and_stacks_taller_than_wide():
    plate = Image.new("RGBA", (100, 200), (0, 0, 0, 255))
    out = render_text(plate, "Uncle is Yuusaku", FONT, fill="#FFFFFF",
                      orientation="vertical")
    px = out.convert("RGB").load()
    whites = [(x, y) for y in range(out.height) for x in range(out.width)
              if px[x, y] == (255, 255, 255)]
    assert whites, "nothing drawn"
    xs = [p[0] for p in whites]
    ys = [p[1] for p in whites]
    # tategaki fills a tall column: ink spans more rows than columns
    assert (max(ys) - min(ys)) > (max(xs) - min(xs))


def test_fit_shrink_and_pad_px_prevents_edge_clipping_on_tight_box():
    plate = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
    shrunk = render_text(
        plate,
        "GO",
        FONT,
        fill="#FFFFFF",
        align="center",
        pad=2,
        font_px=20,
        fit="shrink",
    )
    bbox = shrunk.getchannel("A").getbbox()
    assert bbox is not None
    left, top, right, bottom = bbox
    # Strictly inside [pad, w - pad) x [pad, h - pad) = [2, 14) x [2, 14): zero edge clipping
    assert left >= 2
    assert top >= 2
    assert right <= 14
    assert bottom <= 14

    # By contrast, fit="clip" with oversized font_px=20 spills into the outer margin
    clipped = render_text(
        plate,
        "GO",
        FONT,
        fill="#FFFFFF",
        align="center",
        pad=2,
        font_px=20,
        fit="clip",
    )
    cl, ct, cr, cb = clipped.getchannel("A").getbbox()
    assert cl < 2 or ct < 2 or cr > 14 or cb > 14


def test_crisp_render_produces_exact_2_colors_with_zero_aa_shades():
    bg = (34, 34, 34, 255)
    plate = Image.new("RGBA", (40, 16), bg)
    crisp_out = render_text(
        plate, "HP", FONT, fill="#FFFFFF", align="center", font_px=10, crisp=True
    )
    colors = set(crisp_out.getdata())
    assert colors == {bg, (255, 255, 255, 255)}

    # Non-crisp default produces intermediate anti-aliased shades
    aa_out = render_text(
        plate, "HP", FONT, fill="#FFFFFF", align="center", font_px=10, crisp=False
    )
    assert len(set(aa_out.getdata())) > 2

    # Crisp with stroke produces strictly 3 exact colors (bg, fill, stroke)
    stroked = render_text(
        plate,
        "HP",
        FONT,
        fill="#FFFFFF",
        stroke={"color": "#FF0000", "width": 1},
        align="center",
        font_px=10,
        crisp=True,
    )
    assert set(stroked.getdata()) == {bg, (255, 255, 255, 255), (255, 0, 0, 255)}

    # Vertical orientation with crisp=True also produces exact 2 colors
    vplate = Image.new("RGBA", (16, 40), bg)
    vout = render_text(
        vplate, "HP", FONT, fill="#FFFFFF", orientation="vertical", font_px=10, crisp=True
    )
    assert set(vout.getdata()) == {bg, (255, 255, 255, 255)}


def test_fit_vertical_allows_shrinking_down_to_5px():
    from imgtl.render import fitted_vertical_px

    # Extremely tight vertical box forces _fit_vertical all the way down to its floor (5px)
    size = fitted_vertical_px(FONT, "ABCDEFGHIJ", w=8, h=12, pad=0)
    assert size == 5
