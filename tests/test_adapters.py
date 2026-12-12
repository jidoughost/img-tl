from PIL import Image
from imgtl import to_image, to_rgba


def test_rgba_roundtrips_exactly():
    w, h = 3, 2
    rgba = bytes(range(w * h * 4))  # 24 distinct bytes
    img = to_image(w, h, rgba)
    assert img.mode == "RGBA"
    assert img.size == (w, h)
    w2, h2, rgba2 = to_rgba(img)
    assert (w2, h2) == (w, h)
    assert rgba2 == rgba
