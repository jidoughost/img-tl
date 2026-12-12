"""Regression tests for standalone img-tl fixes and public CLI/API behavior."""
from __future__ import annotations

import json
import pytest
from PIL import Image

import imgtl
from imgtl import cli
from imgtl.detect import DraftRegion
from imgtl.preview import clean_plate, preview_region
from imgtl.provider import CachingProvider
from imgtl.sidecar import Region, Sidecar, load_sidecar, save_sidecar


def test_public_top_level_exports():
    assert imgtl.__version__ == "0.1.1"
    for name in ("Region", "Sidecar", "translate_image", "FontRegistry", "CachingProvider", "detect_regions"):
        assert hasattr(imgtl, name)


def test_env_precedence_os_environ_overrides_dotenv(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text(
        'GEMINI_API_KEY="from-file"\nNANO_MODEL=\'file-model\'\n',
        encoding="utf-8",
    )
    loaded = cli.load_env(env_file)
    assert loaded["GEMINI_API_KEY"] == "from-file"
    assert loaded["NANO_MODEL"] == "file-model"

    monkeypatch.setenv("GEMINI_API_KEY", "from-env")
    monkeypatch.setenv("NANO_MODEL", "env-model")
    prov = cli.build_provider(loaded, tmp_path / "cache")
    assert isinstance(prov, CachingProvider)
    assert prov.inner.api_key == "from-env"
    assert prov.inner.edit_model == "env-model"

    # Explicit CLI flag beats both os.environ and .env
    prov2 = cli.build_provider(loaded, tmp_path / "cache", edit_model="cli-model", erase_model="cli-erase")
    assert prov2.inner.edit_model == "cli-model"
    assert prov2.inner.erase_model == "cli-erase"


def test_default_env_path_has_no_private_references():
    assert "homenet" not in str(cli.DEFAULT_ENV)
    assert "gametl" not in str(cli.DEFAULT_ENV)
    assert cli.DEFAULT_ENV.name == ".env"


def test_clean_plate_cache_key_matches_preview_with_backdrop_and_upscale(tmp_path, fake_provider, font_registry):
    img = Image.new("RGBA", (32, 16), (0, 0, 0, 0))
    prov = CachingProvider(fake_provider, tmp_path / "cache")
    reg = Region(
        id="r0",
        box=(0, 0, 16, 8),
        jp="テスト",
        en="TEST",
        method="render",
        erase_method="nano",
        backdrop="#00FF00",
        upscale=2,
        crisp=True,
    )
    clean_plate(img, reg, prov)
    assert prov.billed_calls == 1
    res = preview_region(img, reg, prov, font_registry)
    # Must hit the exact same erase cache key — zero extra billed calls!
    assert prov.billed_calls == 1
    assert res.cost == "free"


def test_region_strict_validation_rejects_bad_rects_align_orientation():
    with pytest.raises(ValueError, match="width and height must be > 0"):
        Region(id="r0", box=(0, 0, 0, 10), jp="a", en="b")
    with pytest.raises(ValueError, match="width and height must be > 0"):
        Region(id="r0", box=(0, 0, 10, -2), jp="a", en="b")
    with pytest.raises(ValueError, match="box must be 4 ints"):
        Region(id="r0", box=(True, 0, 10, 10), jp="a", en="b")
    with pytest.raises(ValueError, match="align"):
        Region(id="r0", box=(0, 0, 10, 10), jp="a", en="b", align="middle")
    with pytest.raises(ValueError, match="orientation"):
        Region(id="r0", box=(0, 0, 10, 10), jp="a", en="b", orientation="vert")


def test_cli_run_dir_recursive(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    sub = tmp_path / "nested" / "ui"
    sub.mkdir(parents=True)
    img_path = sub / "btn.png"
    Image.new("RGBA", (32, 16), (20, 40, 80, 255)).save(img_path)
    save_sidecar(
        Sidecar(
            image="btn.png",
            regions=[Region(id="r0", box=(2, 2, 28, 12), jp="開始", en="START", method="render", erase_method="solid")],
        ),
        sub / "btn.tl.json",
    )
    rc = cli.main(["run-dir", str(tmp_path), "--recursive", "--env", str(tmp_path / "missing.env")])
    assert rc == 0
    assert (sub / "btn.en.png").is_file()


def test_cli_detect_write_sidecar(tmp_path, monkeypatch):
    img_path = tmp_path / "title.png"
    Image.new("RGBA", (64, 32), (10, 20, 30, 255)).save(img_path)
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-key")
    monkeypatch.setattr(
        cli,
        "detect_regions",
        lambda _target, _det: [DraftRegion(id="r0", box=(4, 4, 40, 16), jp="開始", method_hint="render")],
    )
    rc = cli.main(["detect", str(img_path), "--write-sidecar"])
    assert rc == 0
    sc = load_sidecar(tmp_path / "title.tl.json")
    assert sc.image == "title.png"
    assert len(sc.regions) == 1
    assert sc.regions[0].box == (4, 4, 40, 16)
    assert sc.regions[0].jp == "開始"
    assert sc.regions[0].en == ""
