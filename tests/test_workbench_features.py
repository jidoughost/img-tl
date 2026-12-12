"""Unit tests for workbench-grade features: layered/read-only cache, pixel
conservation verifier, and pure-Pillow source-ink / font-fit helpers."""
from __future__ import annotations

import pytest
from PIL import Image, ImageDraw

import imgtl
from imgtl import cli
from imgtl.inspect import fit_font_px, measure_source_ink, measure_text_ink, tighten_glyph_box
from imgtl.pipeline import translate_image, verify_region_bounds
from imgtl.provider import CachingProvider
from imgtl.sidecar import Region, Sidecar, save_sidecar


def test_caching_provider_layered_read_only_and_work_dirs(tmp_path, fake_provider):
    import io
    approved = tmp_path / "approved"
    work = tmp_path / "work"

    def make_png(color):
        buf = io.BytesIO()
        Image.new("RGB", (8, 8), color).save(buf, "PNG")
        return buf.getvalue()

    # Seed approved cache once
    seeder = CachingProvider(fake_provider, approved)
    png_a = make_png((10, 20, 30))
    png_b = make_png((40, 50, 60))
    out_a = seeder.erase(png_a, "hint-a")
    assert seeder.billed_calls == 1

    # Layered provider reads from approved without billing or writing to approved
    layered = CachingProvider(fake_provider, work, read_only_dirs=[approved])
    assert layered.erase(png_a, "hint-a") == out_a
    assert layered.billed_calls == 0
    assert list(work.glob("*.png")) == []

    # Cache miss writes ONLY to work, never to approved
    approved_before = set(approved.iterdir())
    out_b = layered.erase(png_b, "hint-b")
    assert layered.billed_calls == 1
    assert set(approved.iterdir()) == approved_before
    assert len(list(work.glob("*.png"))) == 1
    assert layered.erase(png_b, "hint-b") == out_b
    assert layered.billed_calls == 1

    # Strict read-only mode (cache_dir=None) replays approved hits and raises KeyError on miss
    ro = CachingProvider(fake_provider, None, read_only_dirs=[approved])
    assert ro.erase(png_a, "hint-a") == out_a
    assert ro.billed_calls == 0
    with pytest.raises(KeyError, match="read-only mode"):
        ro.erase(png_b, "hint-b")
    assert ro.billed_calls == 0


def test_verify_region_bounds_detects_inside_and_outside_changes(tmp_path, font_registry):
    img = Image.new("RGBA", (64, 32), (10, 20, 30, 255))
    sc = Sidecar(
        image="menu.png",
        regions=[
            Region(
                id="r0",
                box=(8, 4, 48, 20),
                jp="開始",
                en="START",
                method="render",
                erase_method="solid",
                erase_color="#203040",
            )
        ],
    )
    out, _ = translate_image(img, sc, provider=None, registry=font_registry)
    inside, outside = verify_region_bounds(img, out, sc)
    assert inside > 0
    assert outside == 0

    # Mutating 1 pixel outside declared box is caught immediately
    corrupted = out.copy()
    corrupted.putpixel((0, 0), (255, 0, 0, 255))
    inside2, outside2 = verify_region_bounds(img, corrupted, sc)
    assert inside2 == inside
    assert outside2 == 1

    # Size mismatch raises ValueError
    with pytest.raises(ValueError, match="size mismatch"):
        verify_region_bounds(img, Image.new("RGBA", (32, 16)), sc)


def test_cli_verify_flag_passes_on_clean_render(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    img_path = tmp_path / "ui.png"
    Image.new("RGBA", (48, 20), (30, 30, 30, 255)).save(img_path)
    save_sidecar(
        Sidecar(
            image="ui.png",
            regions=[Region(id="r0", box=(4, 2, 40, 16), jp="設定", en="OPTS", method="render", erase_method="solid")],
        ),
        tmp_path / "ui.tl.json",
    )
    rc = cli.main(["run", str(img_path), "--verify", "--env", str(tmp_path / "missing.env")])
    assert rc == 0
    assert (tmp_path / "ui.en.png").is_file()


def test_measure_source_ink_and_tighten_glyph_box():
    # White button plate (60x24) with dark 2px border and dark-navy lettering inside
    img = Image.new("RGBA", (60, 24), (20, 20, 20, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle([2, 2, 57, 21], fill=(240, 240, 240, 255))
    draw.rectangle([14, 7, 45, 16], fill=(10, 20, 80, 255))  # simulated glyph ink

    ink_hex, plate_hex, ink_h = measure_source_ink(img, (2, 2, 56, 20))
    assert plate_hex == "#F0F0F0"
    assert ink_hex == "#0A1450"
    assert ink_h == 20

    tight = tighten_glyph_box(img, (2, 2, 56, 20), ink_hex, pad=1)
    assert tight == (13, 6, 34, 12)

    # Fully transparent box falls back safely
    blank = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
    assert measure_source_ink(blank, (0, 0, 16, 16)) == ("#FFFFFF", None, 16)


def test_measure_text_ink_and_fit_font_px(font_registry):
    font_path = font_registry.resolve("sans")
    w12, h12 = measure_text_ink(font_path, "START", 12)
    w24, h24 = measure_text_ink(font_path, "START", 24)
    assert w24 > w12 and h24 > h12

    px = fit_font_px(font_path, "START", max_w=60, max_h=20, pad=1)
    assert 6 <= px <= 20
    iw, ih = measure_text_ink(font_path, "START", px)
    assert iw <= 58 and ih <= 18

    # Impossible box returns 0
    assert fit_font_px(font_path, "START", max_w=2, max_h=2, pad=1) == 0


def test_new_helpers_exported_at_top_level():
    for name in (
        "verify_region_bounds",
        "measure_source_ink",
        "tighten_glyph_box",
        "measure_text_ink",
        "fit_font_px",
    ):
        assert hasattr(imgtl, name)
