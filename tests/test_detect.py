import pytest
from PIL import Image
from imgtl.detect import DraftRegion, _clamp_box, parse_detection, STYLE_TO_METHOD


def test_draftregion_roundtrip():
    r = DraftRegion(id="r0", box=(1, 2, 3, 4), jp="あ", method_hint="render")
    d = r.to_dict()
    assert d["box"] == [1, 2, 3, 4]
    assert DraftRegion.from_dict(d) == r


def test_clamp_box_converts_and_clamps():
    # full-width box in a 100x50 image
    assert _clamp_box([0, 0, 1000, 1000], 100, 50) == (0, 0, 100, 50)
    # a centered box
    assert _clamp_box([200, 100, 400, 500], 100, 50) == (10, 10, 40, 10)
    # out-of-range coords clamp to bounds
    assert _clamp_box([-100, -100, 1200, 1200], 100, 50) == (0, 0, 100, 50)


def test_clamp_box_zero_area_is_none():
    assert _clamp_box([500, 500, 500, 900], 100, 50) is None  # ymin==ymax


def test_parse_detection_happy_with_fences():
    text = '```json\n[{"box_2d":[0,0,1000,1000],"jp":"はじめ","style":"flat"}]\n```'
    regs = parse_detection(text, (100, 50))
    assert len(regs) == 1
    assert regs[0].id == "r0"
    assert regs[0].box == (0, 0, 100, 50)
    assert regs[0].jp == "はじめ"
    assert regs[0].method_hint == "render"  # flat -> render


def test_parse_detection_style_map_and_default():
    text = '[{"box_2d":[0,0,500,500],"jp":"A","style":"stylized"},{"box_2d":[0,0,500,500],"jp":"B"}]'
    regs = parse_detection(text, (100, 100))
    assert regs[0].method_hint == "nano-oneshot"   # stylized
    assert regs[1].method_hint == "nano-oneshot"   # missing style -> default


def test_parse_detection_skips_malformed_and_zero_area():
    text = ('[{"box_2d":[0,0,100,100],"jp":"ok"},'
            '{"jp":"no box"},'                         # missing box_2d -> skip
            '{"box_2d":[500,0,500,100],"jp":"flat"}]')  # zero-height -> skip
    regs = parse_detection(text, (100, 100))
    assert [r.jp for r in regs] == ["ok"]
    assert regs[0].id == "r0"


def test_parse_detection_no_json_returns_empty():
    assert parse_detection("sorry, I can't help with that", (10, 10)) == []


def test_style_to_method_constant():
    assert STYLE_TO_METHOD == {"flat": "render", "stylized": "nano-oneshot"}


def test_parse_detection_ignores_trailing_bracket_text():
    text = ('Here are the regions: [{"box_2d":[0,0,1000,1000],"jp":"あ"}] '
            '(coordinates given in [0,1000] range).')
    regs = parse_detection(text, (100, 50))
    assert len(regs) == 1
    assert regs[0].box == (0, 0, 100, 50)


def test_parse_detection_allows_brackets_inside_jp_string():
    text = '[{"box_2d":[0,0,500,500],"jp":"[開始]","style":"stylized"}]'
    regs = parse_detection(text, (100, 100))
    assert len(regs) == 1
    assert regs[0].jp == "[開始]"


import io
from imgtl.detect import RegionDetector, FakeDetector, GeminiDetector, detect_regions


def test_fake_detector_returns_its_regions():
    regs = [DraftRegion("r0", (0, 0, 4, 4), "あ", "render")]
    det = FakeDetector(regs)
    assert det.detect(b"ignored") == regs


def test_detect_regions_accepts_pil_and_bytes():
    det = FakeDetector([DraftRegion("r0", (0, 0, 2, 2), "x", "render")])
    img = Image.new("RGBA", (8, 8), (0, 0, 0, 255))
    assert detect_regions(img, det)[0].id == "r0"
    buf = io.BytesIO(); img.save(buf, "PNG")
    assert detect_regions(buf.getvalue(), det)[0].id == "r0"


def test_detect_regions_accepts_path(tmp_path):
    p = tmp_path / "x.png"
    Image.new("RGB", (8, 8), (10, 20, 30)).save(p)
    det = FakeDetector([DraftRegion("r0", (0, 0, 2, 2), "x", "render")])
    assert detect_regions(p, det)[0].id == "r0"


def test_gemini_detector_constructs_without_genai():
    # constructing must not import google.genai (lazy)
    det = GeminiDetector(api_key="k", model="gemini-3.5-flash")
    assert det.model == "gemini-3.5-flash"
    assert isinstance(det, RegionDetector)


def test_parse_detection_orientation_size_color():
    text = ('[{"box_2d":[0,0,500,200],"jp":"たて","style":"stylized",'
            '"orientation":"vertical","font_px":18,"color":"#FFFFFF","outline":"#000000"}]')
    regs = parse_detection(text, (100, 100))
    r = regs[0]
    assert r.orientation == "vertical"
    assert r.font_px == 18
    assert r.fill == "#FFFFFF"
    assert r.stroke == {"color": "#000000", "width": 2}


def test_parse_detection_orientation_defaults_horizontal():
    text = '[{"box_2d":[0,0,100,500],"jp":"よこ","style":"flat"}]'
    r = parse_detection(text, (100, 100))[0]
    assert r.orientation == "horizontal"
    assert r.font_px is None and r.fill is None and r.stroke is None


def test_draftregion_roundtrip_with_new_fields():
    r = DraftRegion(id="r0", box=(1, 2, 3, 4), jp="あ", method_hint="render",
                    orientation="vertical", font_px=16, fill="#FF0000",
                    stroke={"color": "#000000", "width": 1})
    assert DraftRegion.from_dict(r.to_dict()) == r
