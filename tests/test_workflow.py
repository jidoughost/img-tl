"""End-to-end tests for the full img-tl localization workflow:
detect-dir -> export-strings -> import-strings -> auto-style -> run-dir -o --verify -> status -> review-sheet.
"""
from __future__ import annotations

import csv
import json
import pytest
from PIL import Image, ImageDraw

from imgtl import cli
from imgtl.detect import DraftRegion
from imgtl.sidecar import Region, Sidecar, load_sidecar, save_sidecar
from imgtl.workflow import (
    auto_style_sidecar,
    build_folder_review_html,
    collect_status,
    export_strings,
    import_strings,
)


def _make_button_png(path, bg=(235, 235, 235, 255), ink=(15, 20, 60, 255)):
    img = Image.new("RGBA", (80, 30), (30, 30, 30, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle([4, 4, 75, 25], fill=bg)
    draw.rectangle([18, 10, 60, 19], fill=ink)
    img.save(path)


def test_full_end_to_end_folder_workflow(tmp_path, monkeypatch, capsys):
    assets = tmp_path / "assets"
    sub = assets / "ui"
    sub.mkdir(parents=True)
    btn_png = sub / "start.png"
    _make_button_png(btn_png)

    # 1. detect-dir (with mocked detector) writes draft sidecar with empty 'en'
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-key")
    calls = []

    def fake_detect(img_path, _det):
        calls.append(img_path.name)
        return [
            DraftRegion(id="r0", box=(4, 4, 72, 22), jp="はじめから", method_hint="render"),
            DraftRegion(id="r1", box=(4, 4, 20, 10), jp="つづき", method_hint="render"),
        ]

    monkeypatch.setattr(cli, "detect_regions", fake_detect)
    assert cli.main(["detect-dir", str(assets), "-r"]) == 0
    assert calls == ["start.png"]
    # Second detect-dir without --overwrite skips existing sidecar
    assert cli.main(["detect-dir", str(assets), "-r"]) == 0
    assert calls == ["start.png"]

    # 2. export-strings -> edit CSV (translate r0, leave r1 blank) -> import-strings
    csv_path = tmp_path / "strings.csv"
    assert cli.main(["export-strings", str(assets), "-r", "-o", str(csv_path)]) == 0
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 2
    assert rows[0]["sidecar"] == "ui/start.tl.json"
    rows[0]["en"] = "NEW GAME"
    rows[0]["notes"] = "main button"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    assert cli.main(["import-strings", str(assets), "-i", str(csv_path)]) == 0
    sc = load_sidecar(sub / "start.tl.json")
    assert sc.regions[0].en == "NEW GAME"
    assert sc.regions[0].notes == "main button"
    assert sc.regions[1].en == ""

    # 3. auto-style offline (samples ink, tightens box, fits font_px)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert cli.main(["auto-style", str(assets), "-r"]) == 0
    styled = load_sidecar(sub / "start.tl.json")
    assert styled.regions[0].erase_method == "solid"
    assert styled.regions[0].alpha_policy == "replace"
    assert styled.regions[0].fill == "#0F143C"
    assert styled.regions[0].font_px is not None and styled.regions[0].font_px >= 6

    # 4. run-dir -r -o build/ --verify (skips untranslated r1 safely, writes original filename!)
    build_dir = tmp_path / "build"
    assert (
        cli.main(
            [
                "run-dir",
                str(assets),
                "-r",
                "-o",
                str(build_dir),
                "--verify",
                "--env",
                str(tmp_path / "missing.env"),
            ]
        )
        == 0
    )
    out_png = build_dir / "ui" / "start.png"
    assert out_png.is_file()
    assert not (sub / "start.en.png").exists()

    # 5. status --json
    capsys.readouterr()
    assert cli.main(["status", str(assets), "-r", "--output-dir", str(build_dir), "--json"]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["sidecars"] == 1
    assert status["rendered_files"] == 1
    assert status["total_regions"] == 2
    assert status["translated_regions"] == 1
    assert status["untranslated_regions"] == 1

    # 6. review-sheet
    html_path = tmp_path / "review.html"
    assert cli.main(["review-sheet", str(assets), "-r", "--output-dir", str(build_dir), "-o", str(html_path)]) == 0
    html = html_path.read_text(encoding="utf-8")
    assert "ui/start.tl.json" in html
    assert "NEW GAME" in html
    assert "TRANSLATED" in html
    assert "UNTRANSLATED" in html
    assert "data:image/png;base64," in html


def test_export_and_import_strings_json_and_path_escape_guard(tmp_path):
    sc_path = tmp_path / "a.tl.json"
    save_sidecar(
        Sidecar(
            image="a.png",
            regions=[Region(id="r0", box=(0, 0, 10, 10), jp="あ", en="", method="render")],
        ),
        sc_path,
    )
    json_path = tmp_path / "strings.json"
    assert export_strings(tmp_path, json_path) == 1
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["schema"] == "img-tl.strings/1"
    data["entries"][0]["en"] = "A"
    json_path.write_text(json.dumps(data), encoding="utf-8")

    files, regs = import_strings(tmp_path, json_path)
    assert (files, regs) == (1, 1)
    assert load_sidecar(sc_path).regions[0].en == "A"

    # Path traversal in sidecar column must be rejected
    bad_json = tmp_path / "bad.json"
    bad_json.write_text(
        json.dumps({"entries": [{"sidecar": "../escape.tl.json", "region_id": "r0", "en": "X"}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="escapes root"):
        import_strings(tmp_path, bad_json)


def test_cli_skips_empty_en_by_default_unless_allow_empty(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    img_path = tmp_path / "m.png"
    _make_button_png(img_path)
    save_sidecar(
        Sidecar(
            image="m.png",
            regions=[
                Region(
                    id="r0",
                    box=(10, 8, 50, 14),
                    jp="未翻訳",
                    en="",
                    method="render",
                    erase_method="solid",
                    erase_color="#FF0000",
                )
            ],
        ),
        tmp_path / "m.tl.json",
    )
    # Default: empty 'en' is skipped -> output is pixel-identical to original
    assert cli.main(["run", str(img_path), "--env", str(tmp_path / "missing.env")]) == 0
    orig = Image.open(img_path).convert("RGBA")
    out1 = Image.open(tmp_path / "m.en.png").convert("RGBA")
    assert out1.tobytes() == orig.tobytes()

    # With --allow-empty: region IS erased to solid red
    assert cli.main(["run", str(img_path), "--allow-empty", "--env", str(tmp_path / "missing.env")]) == 0
    out2 = Image.open(tmp_path / "m.en.png").convert("RGBA")
    assert out2.getpixel((20, 12))[:3] == (255, 0, 0)


def test_logo_workflow_variations_context_pad_and_auto_style(tmp_path, monkeypatch):
    import io
    from imgtl.pipeline import translate_image, verify_region_bounds
    from imgtl.provider import CachingProvider, ImageProvider

    seen_sizes = []
    seen_prompts = []

    class RecordingProvider(ImageProvider):
        def erase(self, png: bytes, hint: str) -> bytes:
            im = Image.open(io.BytesIO(png)).convert("RGB")
            buf = io.BytesIO()
            Image.new("RGB", im.size, (10, 20, 30)).save(buf, "PNG")
            return buf.getvalue()

        def edit(self, png: bytes, prompt: str) -> bytes:
            im = Image.open(io.BytesIO(png)).convert("RGB")
            seen_sizes.append(im.size)
            seen_prompts.append(prompt)
            # Distinct solid color per variation so we can verify winner selection
            color = (200, 50, 50) if "[variation 2]" in prompt else (50, 200, 50)
            buf = io.BytesIO()
            Image.new("RGB", im.size, color).save(buf, "PNG")
            return buf.getvalue()

    # 1. Smart logo auto-style on a transparent low-res nano-oneshot logo
    logo_img = Image.new("RGBA", (80, 40), (0, 0, 0, 0))
    draw = ImageDraw.Draw(logo_img)
    draw.rectangle([24, 14, 55, 25], fill=(220, 40, 40, 255))
    raw_sc = Sidecar(
        image="title.png",
        regions=[Region(id="logo", box=(20, 10, 40, 20), jp="星海", en="STAR SEA", method="nano-oneshot")],
    )
    styled = auto_style_sidecar(logo_img, raw_sc)
    lr = styled.regions[0]
    assert lr.method == "nano-oneshot"
    assert lr.alpha_policy == "replace"
    assert lr.backdrop is not None
    assert lr.upscale == 4  # min(40, 20) < 48

    # 2. context_pad sends expanded crop to provider, trims back to exact box (0 pixels changed outside)
    #    and --variations 3 generates 3 distinct cached takes, pinning variation=2 cleanly
    prov = CachingProvider(RecordingProvider(), tmp_path / "cache")
    sc_logo = Sidecar(
        image="title.png",
        regions=[
            Region(
                id="logo",
                box=(20, 10, 40, 20),
                jp="星海",
                en="STAR SEA",
                method="nano-oneshot",
                context_pad=8,
                variation=2,
            )
        ],
    )
    out, results = translate_image(logo_img, sc_logo, prov, registry=None, variations=3)
    assert [r.method for r in results] == ["nano-oneshot#1", "nano-oneshot#2", "nano-oneshot#3"]
    assert prov.billed_calls == 3
    # Expanded box is (12..68, 2..38) => 56x36 sent to provider
    assert seen_sizes == [(56, 36), (56, 36), (56, 36)]
    # Winner is variation 2 (red = 200, 50, 50)
    assert out.getpixel((30, 15))[:3] == (200, 50, 50)
    # Zero pixels changed outside (20, 10, 40, 20)
    inside, outside = verify_region_bounds(logo_img, out, sc_logo)
    assert inside > 0 and outside == 0

    # Re-running with variations=1 replays pinned variation=2 from cache with 0 billed calls!
    out_replay, _ = translate_image(logo_img, sc_logo, prov, registry=None, variations=1)
    assert prov.billed_calls == 3
    assert out_replay.tobytes() == out.tobytes()


def test_rotate_90_270_180_preserves_box_bounds_and_rejects_invalid(font_registry):
    from imgtl.pipeline import translate_image, verify_region_bounds

    with pytest.raises(ValueError, match="rotate"):
        Region(id="bad", box=(0, 0, 10, 10), jp="a", en="A", rotate=45)
    with pytest.raises(ValueError, match="rotate"):
        Region(id="bad_bool", box=(0, 0, 10, 10), jp="a", en="A", rotate=True)

    # Tall narrow box (16x64) representing a 90-degree rotated banner on a tate screen
    img = Image.new("RGBA", (40, 80), (15, 25, 35, 255))
    for angle in (90, 180, 270):
        sc = Sidecar(
            image="tate.png",
            regions=[
                Region(
                    id=f"r_{angle}",
                    box=(12, 8, 16, 64),
                    jp="開始",
                    en="START",
                    method="render",
                    erase_method="solid",
                    erase_color="#102030",
                    fill="#FFFFFF",
                    align="center",
                    rotate=angle,
                )
            ],
        )
        out, results = translate_image(img, sc, provider=None, registry=font_registry)
        assert out.size == img.size
        assert results[0].crop.size == (16, 64)
        inside, outside = verify_region_bounds(img, out, sc)
        assert inside > 0 and outside == 0


def test_run_and_run_dir_json_and_summary_stdout(tmp_path, fake_provider, monkeypatch, capsys):
    from imgtl.provider import CachingProvider

    img_path = tmp_path / "menu.png"
    _make_button_png(img_path)
    save_sidecar(
        Sidecar(
            image="menu.png",
            regions=[
                Region(id="r0", box=(4, 4, 72, 22), jp="開始", en="START", method="nano-oneshot"),
                Region(id="r1", box=(4, 4, 20, 10), jp="未翻訳", en="", method="render"),
            ],
        ),
        tmp_path / "menu.tl.json",
    )

    cache_dir = tmp_path / ".imgtl-cache"
    monkeypatch.setattr(cli, "build_provider", lambda env, cdir, **kw: CachingProvider(fake_provider, cache_dir))

    # 1. Human summary stdout (non-empty) on first run -> 1 cache miss, 0 hits
    capsys.readouterr()
    assert cli.main(["run", str(img_path), "--verify"]) == 0
    line = capsys.readouterr().out.strip()
    assert "menu.png -> menu.en.png" in line
    assert "regions=1/2 (skipped=1)" in line
    assert "outside=0" in line
    assert "cache=0h/1m" in line
    assert "verified=ok" in line

    # 2. JSON stdout on second run -> 1 cache hit, 0 misses
    assert cli.main(["run", str(img_path), "--verify", "--json"]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["schema"] == "img-tl.run/1"
    assert rep["ok"] is True
    assert rep["verified"] is True
    assert rep["regions_total"] == 2
    assert rep["regions_rendered"] == 1
    assert rep["regions_skipped"] == 1
    assert rep["changed_inside"] > 0
    assert rep["changed_outside"] == 0
    assert rep["cache_hits"] == 1
    assert rep["cache_misses"] == 0

    # 3. run-dir --verify --json aggregate
    assert cli.main(["run-dir", str(tmp_path), "--verify", "--json"]) == 0
    drep = json.loads(capsys.readouterr().out)
    assert drep["schema"] == "img-tl.run-dir/1"
    assert drep["ok"] is True
    assert drep["files_processed"] == 1
    assert drep["cache_hits"] == 1
    assert drep["cache_misses"] == 0
    assert len(drep["files"]) == 1
