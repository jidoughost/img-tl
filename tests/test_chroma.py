from PIL import Image
from imgtl.chroma import KEY_COLORS, pick_key_color, flatten_onto_plate, key_out


def test_pick_avoids_dominant_color():
    # image is solid lime -> pick must NOT be lime
    img = Image.new("RGBA", (4, 4), (0, 255, 0, 255))
    name, rgb = pick_key_color(img)
    assert name != "lime"
    assert rgb == KEY_COLORS[name]


def test_flatten_composites_over_key():
    # fully transparent pixel -> becomes key color; opaque -> unchanged
    img = Image.new("RGBA", (2, 1), (200, 100, 50, 255))
    img.putpixel((1, 0), (0, 0, 0, 0))
    flat = flatten_onto_plate(img, (255, 0, 255))
    assert flat.mode == "RGB"
    assert flat.getpixel((0, 0)) == (200, 100, 50)
    assert flat.getpixel((1, 0)) == (255, 0, 255)


def test_key_out_restores_alpha():
    img = Image.new("RGB", (2, 1), (255, 0, 255))
    img.putpixel((0, 0), (10, 20, 30))  # far from key -> opaque
    out = key_out(img, (255, 0, 255), tol=40)
    assert out.mode == "RGBA"
    assert out.getpixel((0, 0))[3] == 255
    assert out.getpixel((1, 0))[3] == 0


def test_key_out_despill_suppresses_green_edge_fringe_and_preserves_interior_green():
    # 5x5 image:
    # - outer border: #00FF00 backdrop (keyed out to alpha 0)
    # - 1px edge ring (1..3, 1..3 excluding center): dark outline with green AA spill (10, 90, 12)
    # - center pixel (2, 2): legitimate interior green art (0, 180, 0) not adjacent to transparency
    img = Image.new("RGB", (5, 5), (0, 255, 0))
    for y in range(1, 4):
        for x in range(1, 4):
            img.putpixel((x, y), (10, 90, 12))
    img.putpixel((2, 2), (0, 180, 0))

    despilled = key_out(img, (0, 255, 0), tol=40, despill=True)
    assert despilled.getpixel((0, 0)) == (0, 0, 0, 0)
    # Edge pixel has green clamped to max(R, B) = 12
    assert despilled.getpixel((1, 1)) == (10, 12, 12, 255)
    assert despilled.getpixel((2, 1)) == (10, 12, 12, 255)
    # Interior green art is completely untouched
    assert despilled.getpixel((2, 2)) == (0, 180, 0, 255)

    # With despill=False, edge green fringe is left untouched
    raw = key_out(img, (0, 255, 0), tol=40, despill=False)
    assert raw.getpixel((1, 1)) == (10, 90, 12, 255)
    assert raw.getpixel((2, 2)) == (0, 180, 0, 255)


def test_key_out_despill_dual_channel_magenta_preserves_red_edge():
    # Magenta backdrop (255, 0, 255):
    # (0, 0) magenta fringe (100, 10, 100) -> neutral (10, 10, 10, 255)
    # (1, 0) pure red edge (200, 10, 10) -> untouched (200, 10, 10, 255)
    # (2, 0) backdrop (255, 0, 255) -> transparent
    img = Image.new("RGB", (3, 2), (255, 0, 255))
    img.putpixel((0, 0), (100, 10, 100))
    img.putpixel((1, 0), (200, 10, 10))
    out = key_out(img, (255, 0, 255), tol=40, despill=True)
    assert out.getpixel((0, 0)) == (10, 10, 10, 255)
    assert out.getpixel((1, 0)) == (200, 10, 10, 255)
    assert out.getpixel((2, 0)) == (0, 0, 0, 0)
