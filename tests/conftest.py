import pytest
from pathlib import Path
from PIL import Image
from imgtl.provider import ImageProvider


class FakeProvider(ImageProvider):
    """Deterministic stand-in: erase() paints the crop solid gray (keeping the
    incoming chroma untouched at the border is not needed for these tests);
    edit() paints it solid red. Both preserve size."""
    def cache_tag(self):
        return "fake-v1"

    def _png(self, size, color):
        import io
        buf = io.BytesIO()
        Image.new("RGB", size, color).save(buf, "PNG")
        return buf.getvalue()

    def _size(self, png):
        import io
        return Image.open(io.BytesIO(png)).size

    def erase(self, png, hint):
        return self._png(self._size(png), (128, 128, 128))

    def edit(self, png, prompt):
        return self._png(self._size(png), (255, 0, 0))


@pytest.fixture
def fake_provider():
    return FakeProvider()


@pytest.fixture
def canvas():
    # 16x16 opaque blue with a 4x4 target box at (2,2)
    img = Image.new("RGBA", (16, 16), (0, 0, 255, 255))
    return img


@pytest.fixture
def font_registry(tmp_path):
    import shutil
    from PIL import ImageFont
    from imgtl.fonts import FontRegistry

    # Discover an available TrueType font using the same pattern as test_render.py
    font_path = None
    for name in ("DejaVuSans.ttf", "Arial.ttf", "LiberationSans-Regular.ttf"):
        try:
            f = ImageFont.truetype(name, 12)
            font_path = f.path
            break
        except OSError:
            continue

    if not font_path:
        pytest.skip("no TrueType font available")

    # Copy the discovered font to tmp_path and register it
    src = Path(font_path)
    dst = tmp_path / src.name
    shutil.copy(src, dst)
    return FontRegistry({"sans": src.name}, base_dir=tmp_path)
