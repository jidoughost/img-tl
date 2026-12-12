from PIL import Image
from imgtl.sidecar import Region
from imgtl.pipeline import RegionResult
from imgtl.review import build_review_html


def test_review_embeds_candidates_and_labels():
    crop = Image.new("RGBA", (4, 4), (255, 0, 0, 255))
    orig = Image.new("RGBA", (4, 4), (0, 0, 255, 255))
    results = [
        RegionResult("a", "nano-oneshot", crop, None, orig),
        RegionResult("a", "render", crop, orig, orig),
    ]
    regions = {"a": Region(id="a", box=(0, 0, 4, 4), jp="あ", en="HELLO")}
    html = build_review_html(results, regions)
    assert "data:image/png;base64," in html
    assert "nano-oneshot" in html and "render" in html
    assert "HELLO" in html and "あ" in html
    assert html.strip().startswith("<!doctype html>") or html.strip().startswith("<!DOCTYPE html>")
