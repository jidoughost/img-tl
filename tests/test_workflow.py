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
